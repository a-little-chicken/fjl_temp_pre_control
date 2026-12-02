#!/usr/bin/env python3
"""控制导向 15 分钟分解炉温度轨迹预测核心模型（V8 纯净架构版）。

=============================================================================
模块架构与文件章节导览
=============================================================================
- Section 1: 全局只读配置 `ForecastConfig` 与窗口辅助函数 (`num_patches`)
- Section 2: 状态自适应多基阶跃响应模块 (`StateAdaptiveCoalFOPDT`)
             * 构建 6 档多死区-多时间常数二阶 S 型阶跃基库 `build_multi_lag_step_basis_bank`；
             * 严格线性一致因果卷积：`ΔT_forced(t) = sum_{s<=t} Δu(s) * S_φ(t - s)`；
             * 含中心锚定 + 15% 边距排斥 + Logit L2 + 基权重 KL 熵防坍塌正则。
- Section 3: 联合时空多变量编码器 (`JointMultiVarPatchEncoder`) 与
             平滑连续傅里叶解码器 (`FourierDilatedConvDecoder`)
             * 15s 原生因果 Conv1d 模态茎 + 同时间戳 GLU 融合 + Patch Transformer + 因果空洞 TCN；
             * 连续傅里叶 Query + 工作点注入 + `replicate` 空洞卷积 + OLS 去趋势条件阻尼 FFT 先验；
             * 非交叉 `(P10, P50, P90)` 不确定性风险带输出。
- Section 4: 顶层控制导向预测主模型 (`ControlOrientedForecaster`) 与 `load_v8_state_dict`
- Section 5: 因果特征工程与抗断偶阶梯炉聚合器 (`aggregate_healthy_ladder_temps`)

安全边界：推理输入仅允许历史测点与起点已知候选未来煤量；
未来真实煤量仅用于离线闭环训练或 Oracle 评估；不访问 IOT、不下发动作。
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from loss_and_metrics import (
    ConditionalGMMIVLoss,
    V8TrajectoryLoss,
    base_metrics,
    build_dmc_first_move_gain,
    calibrate_controller_scale,
    evaluate_controller_fit,
    evaluate_sp_step_subset,
    find_turns,
    kpi_metrics,
    match_turns_one_to_one,
    pinball_quantile_loss,
    quantile_coverage_metrics,
    simulate_known_closed_loop_rollout,
    simulate_known_closed_loop_rollout_torch,
    virtual_step_check,
)


# ===========================================================================
# Section 1: 全局只读超参数配置 (ForecastConfig)
# ===========================================================================

@dataclass(frozen=True)
class ForecastConfig:
    """V8 控制导向温度轨迹预测模型全局只读配置。"""

    # --- 1. 时间窗与采样步长配置 ---
    history_steps: int = 240               # 历史观测步数：60 min @ 15s = 240 步
    horizon_steps: int = 60                # 未来预测步数：15 min @ 15s = 60 步
    dt_seconds: float = 15.0               # 离散控制与预测步长（秒）

    # --- 2. 联合多变量编码器与解码器超参数 ---
    patch_len: int = 8                     # 单个 Patch 覆盖步数：8 步 = 2 min
    patch_stride: int = 4                  # Patch 滑动步长：4 步 = 1 min（共 59 个 Patch）
    d_model: int = 96                      # Transformer 与空洞卷积隐层维度
    n_heads: int = 4                       # 多头注意力头数
    n_layers: int = 3                      # Patch Transformer Encoder 层数
    dropout: float = 0.10                  # 基础 Dropout 比例

    # --- 3. 状态自适应多基阶跃响应序列参数（时间量纲统一为秒 s，滞后与响应正交解耦） ---
    gain_low: float = 10.0                 # 状态自适应稳态增益下限 ℃/(t/h)
    gain_high: float = 20.0                # 状态自适应稳态增益上限 ℃/(t/h)
    dead_time_low: float = 15.0            # 多基阶跃纯滞后时间下界（秒）
    dead_time_high: float = 60.0           # 多基阶跃纯滞后时间上界（秒）
    tau_low: float = 110.0                 # 多基阶跃响应时间常数下界（秒）
    tau_high: float = 300.0                # 多基阶跃响应时间常数上界（秒）
    dead_time_grid_s: tuple[float, ...] = (
        15.0,
        30.0,
        45.0,
        60.0,
    )                                      # 4 档正交纯滞后时间网格（秒）
    tau_grid_s: tuple[float, ...] = (
        110.0,
        200.0,
        300.0,
    )                                      # 3 档正交响应时间常数网格（秒）
    state_logit_scale: float = 1.0         # 状态调度网络 Logit 缩放系数

    # --- 4. 物理量纲归一化与因果特征窗口 ---
    temperature_scale_c: float = 50.0      # 温度特征缩放尺度（℃）
    coal_mean_tph: float = 10.0            # 尾煤流量训练集均值（t/h）
    coal_scale_tph: float = 5.0            # 尾煤流量训练集标准差（t/h）
    coal_mean_window: int = 120            # 尾煤 30min (120步) 因果滚动均值窗口
    coal_std_window: int = 20              # 尾煤 5min (20步) 因果滚动标准差窗口
    sat_low_tph: float = 5.0               # 尾煤低负荷触底阈值（t/h）
    sat_low_max_steps: int = 12            # 尾煤持续触底饱和计时上限（12 步 = 3min）

    # --- 5. 外生热平衡、气体分析仪特征、起点门控与物理给煤机限幅 ---
    use_exogenous: bool = True             # 是否启用防漂移外生+热平衡特征流
    use_gas_features: bool = False         # 是否启用气体分析仪燃烧前馈特征流
    gas_feature_mode: str = "all3_dedrifted"  # "none" | "c1_only"(3ch) | "c1_v3_compact"(4ch) | "c1_v4_lean"(5ch) | "c1_v3"(6ch) | "c1_v4_phys"(7ch) | "all3_dedrifted"(7ch)
    exog_channels: int = 26                # 外生流通道数（经典 26；c1_only=29；c1_v3_compact=30；c1_v4_lean=31；c1_v3=32；c1_v4_phys/all3_dedrifted=33）
    state_extra_dim: int = 5               # 慢变负荷摘要维度（含起点温偏）
    origin_ramp_steps: float = 3.0         # 预测起点热惯性门控过渡步数（3 步 = 45s）
    max_step_delta_c: float = 6.0          # 单步（15s）物理最大合理温变阈值（℃）
    heat_balance_beta: tuple[float, float, float] = (
        9.02755,
        0.02919,
        -0.67598,
    )                                      # 训练集纯物料/燃料稳态热平衡系数 (β0, β_kf, β_af)，严禁含分料阀
    u_min_tph: float = 2.0                 # 现场尾煤给煤机物理下限连锁（t/h）
    u_max_tph: float = 28.0                # 现场尾煤给煤机物理上限（t/h）
    prior_gain_c_per_tph: float = 15.0     # 扰动观测器先验稳态增益 K0 ℃/(t/h)
    prior_tau_s: float = 200.0             # 扰动观测器先验时间常数 tau0（秒）
    prior_delay_steps: int = 2             # 扰动观测器先验纯滞后步数（2 步 = 30s）


def num_patches(cfg: ForecastConfig) -> int:
    """计算历史窗口切分出的 Patch Token 数量。

    公式: N_patch = floor((L - patch_len) / patch_stride) + 1
    """
    return (cfg.history_steps - cfg.patch_len) // cfg.patch_stride + 1


# ===========================================================================
# Section 2: 状态自适应多基阶跃响应与严格线性因果卷积 (StateAdaptiveCoalFOPDT)
# ===========================================================================

def build_multi_lag_step_basis_bank(
    horizon_steps: int = 60,
    dt_seconds: float = 15.0,
    dead_time_grid_s: tuple[float, ...] = (15.0, 30.0, 45.0, 60.0),
    tau_grid_s: tuple[float, ...] = (110.0, 200.0, 300.0),
    return_dead_times: bool = False,
) -> tuple[torch.Tensor, ...]:
    """构造全秒级（s）正交笛卡尔积 12-基归一化二阶 S 型阶跃响应矩阵与时间常数/滞后向量：
    - 滞后时间与响应时间统一以秒（s）计数，采用 4 × 3 = 12 正交笛卡尔积：
      `dead_time_s ∈ {15.0, 30.0, 45.0, 60.0}s` × `tau_s ∈ {110.0, 200.0, 300.0}s`；
    - 彻底解耦纯滞后时间与响应时间，完整覆盖“长滞后+短响应 (60s, 110s)”与“短滞后+长响应 (15s, 300s)”；
    - 每条基在 t <= dead_time_s 内严格为 0.0（保证闭环滚动无代数环），之后单调递增至 r_b(H-1) = 1.0。

    计算公式（二阶 Erlang S 型曲线，时间单位全为秒 s）：
        t_sec(k) = max(0.0, (k + 1) * dt_s - dead_time_s),   tau2 = 0.85 * tau_s
        r_b(k) = (1 - (1 + t_sec/tau2) * exp(-t_sec/tau2)) / r_raw(H-1)
    默认返回 `(basis_bank [M, H], basis_taus [M])`；当 `return_dead_times=True` 时附加返回 `basis_deads [M]`。
    """
    m = torch.arange(horizon_steps, dtype=torch.float32)
    rows: list[torch.Tensor] = []
    taus: list[float] = []
    deads: list[float] = []
    for dead_s in dead_time_grid_s:
        for tau_s in tau_grid_s:
            t_sec = torch.clamp((m + 1.0) * float(dt_seconds) - float(dead_s), min=0.0)
            tau2 = max(float(tau_s) * 0.85, 1.0)
            x = t_sec / tau2
            r = 1.0 - (1.0 + x) * torch.exp(-x)
            r = r / r[-1].clamp(min=1e-6)
            rows.append(r)
            taus.append(float(tau_s))
            deads.append(float(dead_s))
    bank_t = torch.stack(rows, dim=0)
    taus_t = torch.tensor(taus, dtype=torch.float32)
    if return_dead_times:
        return bank_t, taus_t, torch.tensor(deads, dtype=torch.float32)
    return bank_t, taus_t


def build_inflight_tail_kernel(basis_bank: torch.Tensor) -> torch.Tensor:
    """根据杜哈梅线性卷积叠加定理，从阶跃基矩阵 `B` [M, H] 预计算历史在途煤粉尾迹卷积核 `W_tail` [M, H, H-1]。

    物理意义与计算公式：
        过去第 j 步（j ∈ {0, ..., H-2}，对应时刻 -j*dt）发生的历史煤量增量 Δu_hist(-j)，
        到当前 t=0 已释放 B_m(j)，到未来第 k 步（k ∈ {0, ..., H-1}）将累计释放 B_m(min(k+1+j, H-1))，
        故其在未来第 k 步相对 t=0 继续释放的未尽余热核权重为：
            W_tail[m, k, j] = B_m(min(k + 1 + j, H - 1)) - B_m(j) >= 0
    """
    m_bases, h = basis_bank.shape
    if h <= 1:
        return torch.zeros(m_bases, h, 1, dtype=basis_bank.dtype, device=basis_bank.device)
    k_idx = torch.arange(h, device=basis_bank.device)[:, None]        # [H, 1]
    j_idx = torch.arange(h - 1, device=basis_bank.device)[None, :]    # [1, H-1]
    fut_idx = (k_idx + 1 + j_idx).clamp(max=h - 1)                    # [H, H-1]
    b_fut = basis_bank[:, fut_idx]                                    # [M, H, H-1]
    b_cur = basis_bank[:, : h - 1].unsqueeze(1)                       # [M, 1, H-1]
    return (b_fut - b_cur).clamp(min=0.0)


def causal_linear_step_convolution(
    delta_u: torch.Tensor,
    step_seq_full: torch.Tensor,
) -> torch.Tensor:
    """对候选煤量相对起点增量 `delta_u = u_cand - u_0` [B, H] 与实时阶跃序列 `step_seq_full` [B, H]
    执行严格因果下三角 Toeplitz 线性卷积，保证严格正增益、单调性与线性叠加一致性。

    计算公式：
        h(0) = S(0),  h(k) = S(k) - S(k - 1)   (k >= 1)
        ΔT_forced(t) = sum_{s=0}^{t} h(t - s) * Δu(s)
    """
    b, h = delta_u.shape
    if step_seq_full.ndim == 1:
        step_seq_full = step_seq_full.unsqueeze(0)
    if step_seq_full.shape[0] == 1 and b > 1:
        step_seq_full = step_seq_full.expand(b, -1)

    s_prev = F.pad(step_seq_full[:, :-1], (1, 0), value=0.0)
    h_imp = (step_seq_full - s_prev).clamp(min=0.0)

    t_idx = torch.arange(h, device=delta_u.device)[:, None]
    s_idx = torch.arange(h, device=delta_u.device)[None, :]
    lag = (t_idx - s_idx).clamp(0, h - 1)
    causal_mask = (t_idx >= s_idx).to(h_imp.dtype)
    w_fut = h_imp[:, lag] * causal_mask.unsqueeze(0)  # [B, H, H]
    return torch.bmm(w_fut.to(delta_u.dtype), delta_u.unsqueeze(-1)).squeeze(-1)


class StateAdaptiveCoalFOPDT(nn.Module):
    """V8.1 状态自适应 12-基正交阶跃响应生成器、在途煤粉尾迹卷积与严格线性受迫卷积模块：
    - 由全局状态上下文与慢变工况特征实时调制稳态增益 `K_t ∈ [gain_low, gain_high]` 与
      12 基正交凸组合权重 `w_basis ∈ Δ^11`，独立解耦输出等效时间常数 `tau_t` (s) 与等效滞后时间 `dead_time_t` (s)；
    - 基于同源阶跃基核对过去 60 步历史煤量增量执行因果尾迹卷积，输出未来 60 步在途余热卷积特征 `[B, H, 4]`；
    - 内含动态读取配置的中心锚定 + 15% 边距二次排斥 + 纯滞后软锚定 + Logit L2 + 基权重 KL 熵防坍塌正则。
    """

    def __init__(self, cfg: ForecastConfig):
        super().__init__()
        self.cfg = cfg
        multi_bank, multi_taus, multi_deads = build_multi_lag_step_basis_bank(
            horizon_steps=cfg.horizon_steps,
            dt_seconds=cfg.dt_seconds,
            dead_time_grid_s=cfg.dead_time_grid_s,
            tau_grid_s=cfg.tau_grid_s,
            return_dead_times=True,
        )
        self.n_dead = len(cfg.dead_time_grid_s)
        self.n_tau = len(cfg.tau_grid_s)
        self.n_bases = int(multi_bank.shape[0])
        self.register_buffer("multi_basis_bank", multi_bank)  # [M, H]
        self.register_buffer("multi_basis_taus", multi_taus)  # [M]
        self.register_buffer("multi_basis_deads", multi_deads, persistent=False)  # [M]
        self.register_buffer(
            "inflight_tail_kernel",
            build_inflight_tail_kernel(multi_bank),
            persistent=False,
        )  # [M, H, H-1]

        sched_in_dim = cfg.d_model + 2 + (cfg.state_extra_dim if cfg.use_exogenous else 0)
        self.scheduler = nn.Sequential(
            nn.Linear(sched_in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1 + self.n_bases),  # 1 维增益 logit + M 维正交阶跃基权重 logits
        )
        nn.init.normal_(self.scheduler[2].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.scheduler[2].bias)

    def _params_and_basis(
        self,
        context: torch.Tensor,
        coal_recent_mean: torch.Tensor,
        coal_recent_std: torch.Tensor,
        state_extra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """根据工况特征计算 `(K_t, tau_t, dead_t, raw_logits, w_basis)`（时间单位全为秒 s）。

        公式:
            K_t = 0.5*(K_lo + K_hi) + 0.5*(K_hi - K_lo) * tanh(scale * z_0)
            w_basis = softmax(scale * z_{1:M})
            tau_t = sum_m w_{basis,m} * tau_m (s),   dead_t = sum_m w_{basis,m} * dead_m (s)
        """
        if coal_recent_mean.ndim == 1:
            coal_recent_mean = coal_recent_mean[:, None]
        if coal_recent_std.ndim == 1:
            coal_recent_std = coal_recent_std[:, None]
        feats = [context, coal_recent_mean, coal_recent_std]
        if self.cfg.use_exogenous:
            if state_extra is None:
                extra = torch.zeros(
                    context.shape[0],
                    self.cfg.state_extra_dim,
                    device=context.device,
                    dtype=context.dtype,
                )
            else:
                extra = state_extra.to(device=context.device, dtype=context.dtype)
                if extra.ndim == 1:
                    extra = extra[:, None]
            feats.append(extra)
        raw_logits = self.scheduler(torch.cat(feats, dim=-1))  # [B, 1 + M]

        cfg = self.cfg
        scaled = cfg.state_logit_scale * raw_logits
        k_center = 0.5 * (cfg.gain_low + cfg.gain_high)
        k_half = 0.5 * (cfg.gain_high - cfg.gain_low)
        k_t = (k_center + k_half * torch.tanh(scaled[:, 0])).clamp(cfg.gain_low, cfg.gain_high)
        w_basis = F.softmax(scaled[:, 1:], dim=-1)  # [B, M]
        tau_t = torch.matmul(w_basis, self.multi_basis_taus.to(k_t.dtype))
        dead_t = torch.matmul(w_basis, self.multi_basis_deads.to(k_t.dtype))
        return k_t, tau_t, dead_t, raw_logits, w_basis

    def params(
        self,
        context: torch.Tensor,
        coal_recent_mean: torch.Tensor,
        coal_recent_std: torch.Tensor,
        state_extra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """生成状态自适应总增益 `K_t`、等效时间常数 `tau_t` (s) 与一阶惯性系数 `alpha_t`。"""
        k_t, tau_t, _, _, _ = self._params_and_basis(
            context, coal_recent_mean, coal_recent_std, state_extra=state_extra
        )
        alpha_t = torch.exp(-self.cfg.dt_seconds / tau_t)
        return k_t, tau_t, alpha_t

    def build_state_step_sequence(
        self,
        context: torch.Tensor,
        coal_recent_mean: torch.Tensor,
        coal_recent_std: torch.Tensor,
        state_extra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """根据当前工况状态实时合成 60 步单调 S 型阶跃响应序列 `step_seq_full` [B, H]。

        公式: S_φ(s_0) = K_t * (w_basis @ multi_basis_bank)
        """
        k_t, tau_t, _, _, w_basis = self._params_and_basis(
            context, coal_recent_mean, coal_recent_std, state_extra=state_extra
        )
        step_seq_full = k_t[:, None] * torch.matmul(w_basis, self.multi_basis_bank.to(k_t.dtype))
        alpha_t = torch.exp(-self.cfg.dt_seconds / tau_t)
        return step_seq_full, k_t, tau_t, alpha_t

    def compute_inflight_convolution(
        self,
        coal_hist: torch.Tensor,
        k_t: torch.Tensor,
        w_basis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """对历史最后 H 步（15min）已入炉煤量增量执行因果阶跃尾迹卷积，生成未来 60 步在途余热序列。

        计算公式：
            Δu_norm(-j) = uf(L-1-j) - uf(L-2-j),   j ∈ {0, ..., H-2}
            Ψ_inflight[b, m, k] = sum_{j=0}^{H-2} W_tail[m, k, j] * Δu_norm[b, j]
            C_inflight[b, k] = sum_{m=1}^{M} w_basis[b, m] * Ψ_inflight[b, m, k]
            ΔT_inflight_c[b, k] = K_t[b] * coal_scale_tph * C_inflight[b, k]
        返回 `(inflight_seq [B, H, 4], inflight_delta_c [B, H])`。
        """
        b = coal_hist.shape[0]
        h = self.cfg.horizon_steps
        tail_len = h - 1
        if tail_len <= 0 or coal_hist.shape[1] < 2:
            return (
                torch.zeros(b, h, 4, device=coal_hist.device, dtype=coal_hist.dtype),
                torch.zeros(b, h, device=coal_hist.device, dtype=coal_hist.dtype),
            )
        uf = coal_hist[:, :, 0]
        du_all = uf[:, 1:] - uf[:, :-1]  # [B, L-1]
        if du_all.shape[1] >= tail_len:
            du_recent = du_all[:, -tail_len:]
        else:
            du_recent = F.pad(du_all, (tail_len - du_all.shape[1], 0), value=0.0)
        # 翻转为 j=0 对应最新一步 Δu(0) = u(0) - u(-1)，j=H-2 对应最老一步
        du_lag = du_recent.flip(dims=[1])  # [B, H-1]
        kernel = self.inflight_tail_kernel.to(device=du_lag.device, dtype=du_lag.dtype)  # [M, H, H-1]
        psi_all = torch.einsum("mhk,bk->bmh", kernel, du_lag)  # [B, M, H]

        if self.n_dead * self.n_tau == self.n_bases and self.n_tau == 3:
            psi_grid = psi_all.view(b, self.n_dead, self.n_tau, h)
            psi_3tau = psi_grid.mean(dim=1).transpose(1, 2)  # [B, H, 3] (快/中/慢三档响应时间在途曲线)
        else:
            psi_mean = psi_all.mean(dim=1, keepdim=True).transpose(1, 2)
            psi_3tau = psi_mean.expand(b, h, 3)

        c_inflight = torch.einsum("bm,bmh->bh", w_basis.to(psi_all.dtype), psi_all)  # [B, H]
        inflight_seq = torch.cat([psi_3tau, c_inflight.unsqueeze(-1)], dim=-1)  # [B, H, 4]
        inflight_delta_c = k_t[:, None].to(c_inflight.dtype) * (c_inflight * self.cfg.coal_scale_tph)
        return inflight_seq, inflight_delta_c

    def prior_loss(
        self,
        k_t: torch.Tensor,
        tau_t: torch.Tensor,
        raw_logits: torch.Tensor,
        basis_weights: torch.Tensor,
        dead_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """动态读取配置的物理先验中心锚定 + 15% 边距排斥 + 滞后软锚定 + Logit L2 + 基权重 KL 熵防坍塌正则。

        公式:
            L_prior = ((K_t - K_ref)/K_ref)^2 + 0.25*bound(K_t)
                    + ((τ_t - τ_ref)/τ_ref)^2 + 0.25*bound(τ_t)
                    + 0.25*((θ_t - θ_ref)/θ_ref)^2
                    + 0.05*mean(raw_logits^2) + 0.10*KL(w_basis || Uniform)
        """
        cfg = self.cfg
        k_ref = 0.5 * (cfg.gain_low + cfg.gain_high)
        k_anchor = ((k_t - k_ref) / max(k_ref, 1.0)).square().mean()
        k_margin = 0.15 * max(cfg.gain_high - cfg.gain_low, 1e-3)
        k_bound = (
            F.relu(cfg.gain_low + k_margin - k_t).square()
            + F.relu(k_t - (cfg.gain_high - k_margin)).square()
        ).mean() / (k_margin ** 2)

        tau_lo = float(cfg.tau_low)
        tau_hi = float(cfg.tau_high)
        tau_ref = 0.5 * (tau_lo + tau_hi)
        tau_anchor = ((tau_t - tau_ref) / max(tau_ref, 1.0)).square().mean()
        t_margin = 0.15 * max(tau_hi - tau_lo, 1.0)
        t_bound = (
            F.relu(tau_lo + t_margin - tau_t).square()
            + F.relu(tau_t - (tau_hi - t_margin)).square()
        ).mean() / (t_margin ** 2)

        if dead_t is not None:
            dead_ref = 0.5 * (float(cfg.dead_time_low) + float(cfg.dead_time_high))
            dead_anchor = 0.25 * ((dead_t - dead_ref) / max(dead_ref, 1.0)).square().mean()
        else:
            dead_anchor = torch.tensor(0.0, device=k_t.device, dtype=k_t.dtype)

        n_b = float(basis_weights.shape[-1])
        kl_uniform = (
            basis_weights * (torch.log(basis_weights.clamp(min=1e-6)) + math.log(n_b))
        ).sum(dim=-1).mean()
        return (
            k_anchor
            + 0.25 * k_bound
            + tau_anchor
            + 0.25 * t_bound
            + dead_anchor
            + 0.05 * raw_logits.square().mean()
            + 0.10 * kl_uniform
        )

    def forward(
        self,
        context: torch.Tensor,
        current_coal: torch.Tensor,
        candidate_future_coal: torch.Tensor,
        coal_recent_mean: torch.Tensor,
        coal_recent_std: torch.Tensor,
        state_extra: torch.Tensor | None = None,
        coal_hist: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """合成实时阶跃序列、计算未来受迫响应 `forced_delta_c` 及历史在途尾迹卷积序列。"""
        if candidate_future_coal.ndim != 2:
            raise ValueError("candidate_future_coal 形状应为 [batch, horizon]")
        if current_coal.ndim == 1:
            current_coal = current_coal[:, None]
        if not (torch.isfinite(candidate_future_coal).all() and torch.isfinite(current_coal).all()):
            raise ValueError("煤量输入必须有限")

        k_t, tau_t, dead_t, raw_logits, w_basis = self._params_and_basis(
            context, coal_recent_mean, coal_recent_std, state_extra=state_extra
        )
        step_seq_full = k_t[:, None] * torch.matmul(w_basis, self.multi_basis_bank.to(k_t.dtype))
        delta_u = candidate_future_coal - current_coal
        forced_delta = causal_linear_step_convolution(delta_u, step_seq_full)

        out: dict[str, torch.Tensor] = {
            "forced_delta_c": forced_delta,
            "step_response_full": step_seq_full,
            "k_t": k_t,
            "tau_t": tau_t,
            "dead_time_t": dead_t,
            "w_basis": w_basis,
            "prior_loss": self.prior_loss(k_t, tau_t, raw_logits, w_basis, dead_t=dead_t),
        }
        if coal_hist is not None:
            inflight_seq, inflight_delta_c = self.compute_inflight_convolution(coal_hist, k_t, w_basis)
            out["inflight_seq"] = inflight_seq
            out["inflight_delta_c"] = inflight_delta_c
        return out


# ===========================================================================
# Section 3: 联合时空多变量编码器与平滑连续傅里叶解码器
# ===========================================================================

def causal_phase_tensor(temp_hist: torch.Tensor, history_steps: int) -> torch.Tensor:
    """从相对温度序列张量 `[B, L, C]` 严格因果地提取 15~30min 准周期同相与正交分量 `[B, L, 2]`。

    公式:
        in_phase(t) = MA_{2m}(T_rel)(t) - MA_{10m}(T_rel)(t)
        quad(t) = (in_phase(t) - in_phase(t - 4)) * (3 / 4)
    """
    rel = temp_hist[:, :, 0:1].transpose(1, 2)  # [B, 1, L]
    k_fast = min(8, history_steps)
    k_slow = min(40, history_steps)
    fast = F.avg_pool1d(F.pad(rel, (k_fast - 1, 0), mode="replicate"), k_fast, stride=1)
    slow = F.avg_pool1d(F.pad(rel, (k_slow - 1, 0), mode="replicate"), k_slow, stride=1)
    in_phase = (fast - slow).transpose(1, 2)  # [B, L, 1]
    quad = torch.zeros_like(in_phase)
    step = min(4, history_steps - 1)
    if step > 0:
        quad[:, step:] = (in_phase[:, step:] - in_phase[:, :-step]) * (3.0 / step)
    return torch.cat([in_phase, quad], dim=-1)


class CausalDilatedTCNBlock(nn.Module):
    """严格因果多尺度 1D 空洞时序卷积残差块（左填充 replicate + dilation=1/2/4），
    补强 Patch Transformer 对局部滞后与拐点相位的精细捕捉能力。
    """

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.dilations = (1, 2, 4)
        self.convs = nn.ModuleList(
            [nn.Conv1d(d_model, d_model, kernel_size=3, padding=0, dilation=d) for d in self.dilations]
        )
        self.fuse = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)  # [B, D, N]
        acc = None
        for d, conv in zip(self.dilations, self.convs):
            out_d = conv(F.pad(xt, (2 * d, 0), mode="replicate"))
            acc = out_d if acc is None else (acc + out_d)
        out = self.fuse(acc / float(len(self.dilations))).transpose(1, 2)
        return self.norm(x + out)


class JointMultiVarPatchEncoder(nn.Module):
    """V8 联合时空多变量编码器：
    1. 因果 Conv1d 模态茎：将温度（附带 2ch 因果相位）、尾煤、外生热平衡流分别映射至 `d_t/d_c/d_e`；
    2. 同时间戳 GLU 门控融合：在 15s 原生步长下先做跨变量耦合（如阶梯炉负压骤降 + 温偏联动）；
    3. Patch Transformer + 因果空洞 TCN 双支路融合长程周期与局部拐点相位；
    4. 三视图多尺度池化（末点 + 近 10min 均值 + 全小时注意力摘要）汇总全局上下文。
    """

    def __init__(
        self,
        cfg: ForecastConfig,
        c_temp: int,
        c_coal: int,
        c_exog: int | None = None,
    ):
        super().__init__()
        if cfg.d_model < 12:
            raise ValueError("JointMultiVarPatchEncoder 要求 d_model >= 12")
        self.cfg = cfg
        self.c_exog = int(c_exog if c_exog is not None else cfg.exog_channels)

        d_t = max(4, cfg.d_model // 3)
        d_c = max(4, cfg.d_model // 4)
        d_e = cfg.d_model - d_t - d_c

        self.temp_stem = nn.Conv1d(c_temp + 2, d_t, kernel_size=3, padding=0)
        self.coal_stem = nn.Conv1d(c_coal, d_c, kernel_size=3, padding=0)
        self.exog_stem = nn.Conv1d(self.c_exog, d_e, kernel_size=3, padding=0)

        self.fusion_norm = nn.LayerNorm(cfg.d_model)
        self.fusion_gate = nn.Linear(cfg.d_model, 2 * cfg.d_model)

        n_patch = num_patches(cfg)
        self.patch_proj = nn.Linear(cfg.patch_len * cfg.d_model, cfg.d_model)
        self.position = nn.Parameter(torch.zeros(1, n_patch, cfg.d_model))
        self.recency_bias = nn.Parameter(torch.zeros(n_patch))

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=2 * cfg.d_model,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=cfg.n_layers, enable_nested_tensor=False
        )
        self.tcn_branch = CausalDilatedTCNBlock(cfg.d_model, dropout=cfg.dropout)
        self.post_norm = nn.LayerNorm(cfg.d_model)

        self.attn_pool = nn.Linear(cfg.d_model, 1)
        self.context_proj = nn.Sequential(
            nn.Linear(3 * cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )

    @staticmethod
    def _causal_stem(x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        xt = F.pad(x.transpose(1, 2), (2, 0), mode="replicate")
        return F.gelu(conv(xt)).transpose(1, 2)

    def forward(
        self,
        temp_hist: torch.Tensor,
        coal_hist: torch.Tensor,
        exog_hist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """编码历史多变量时序，返回 `(序列特征 h_fused [B, N_patch, D], 全局上下文 context [B, D])`。"""
        if temp_hist.ndim != 3 or coal_hist.ndim != 3:
            raise ValueError("历史输入必须是 [batch, history, C]")
        if (
            temp_hist.shape[1] != self.cfg.history_steps
            or coal_hist.shape[1] != self.cfg.history_steps
        ):
            raise ValueError("历史长度不匹配")
        if not (torch.isfinite(temp_hist).all() and torch.isfinite(coal_hist).all()):
            raise ValueError("历史输入必须有限")

        phase_ch = causal_phase_tensor(temp_hist, self.cfg.history_steps)
        temp_aug = torch.cat([temp_hist, phase_ch], dim=-1)

        if exog_hist is None or not self.cfg.use_exogenous:
            exog_in = torch.zeros(
                temp_hist.shape[0],
                self.cfg.history_steps,
                self.c_exog,
                device=temp_hist.device,
                dtype=temp_hist.dtype,
            )
        else:
            exog_in = exog_hist.to(device=temp_hist.device, dtype=temp_hist.dtype)
            if not torch.isfinite(exog_in).all():
                raise ValueError("exog_hist 输入必须有限")

        s_temp = self._causal_stem(temp_aug, self.temp_stem)
        s_coal = self._causal_stem(coal_hist, self.coal_stem)
        s_exog = self._causal_stem(exog_in, self.exog_stem)

        # 公式: GLU(z) = a * sigmoid(b), [a, b] = W_gate(LayerNorm(cat(s_temp, s_coal, s_exog)))
        fused_t = torch.cat([s_temp, s_coal, s_exog], dim=-1)
        g_a, g_b = self.fusion_gate(self.fusion_norm(fused_t)).chunk(2, dim=-1)
        fused_t = fused_t + g_a * torch.sigmoid(g_b)

        p = fused_t.unfold(1, self.cfg.patch_len, self.cfg.patch_stride)
        p = p.permute(0, 1, 3, 2).contiguous().flatten(2)
        tokens = self.patch_proj(p) + self.position.to(fused_t.dtype)

        h_tr = self.transformer(tokens)
        h_tcn = self.tcn_branch(tokens)
        ramp = torch.linspace(0.0, 1.0, num_patches(self.cfg), device=h_tr.device)
        boost = (self.recency_bias.to(h_tr.dtype) * ramp).view(1, -1, 1)
        h_fused = self.post_norm(h_tr + 0.5 * h_tcn + boost)

        h_last = h_fused[:, -1]
        h_recent = h_fused[:, -min(8, h_fused.shape[1]) :].mean(dim=1)
        attn_w = F.softmax(self.attn_pool(h_fused), dim=1)
        h_attn = (attn_w * h_fused).sum(dim=1)
        context = self.context_proj(torch.cat([h_last, h_recent, h_attn], dim=-1))
        return h_fused, context


class MultiScaleDilatedResBlock(nn.Module):
    """多尺度 1D 空洞时序卷积残差块（dilation = 3 / 6 / 12，覆盖 1.5m / 3m / 6m 感受野）。
    V8 默认采用 `padding_mode="replicate"` 彻底消除边界零填充导致的离散台阶断崖。
    """

    def __init__(self, d_model: int, dropout: float = 0.1, padding_mode: str = "replicate"):
        super().__init__()
        self.conv_1m5 = nn.Conv1d(
            d_model, d_model, kernel_size=3, padding=3, dilation=3, padding_mode=padding_mode
        )
        self.conv_3m = nn.Conv1d(
            d_model, d_model, kernel_size=3, padding=6, dilation=6, padding_mode=padding_mode
        )
        self.conv_6m = nn.Conv1d(
            d_model, d_model, kernel_size=3, padding=12, dilation=12, padding_mode=padding_mode
        )
        self.fuse = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        ms = (self.conv_1m5(xt) + self.conv_3m(xt) + self.conv_6m(xt)) / 3.0
        out = self.fuse(ms).transpose(1, 2)
        return self.norm(x + out)


def _build_matched_harmonic_bank(
    history_steps: int = 240,
    horizon_steps: int = 60,
    dt_seconds: float = 15.0,
    n_periods: int = 17,
    period_low_s: float = 600.0,
    period_high_s: float = 1800.0,
    recency_tau_steps: float = 120.0,
    ridge: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """预计算以历史末端 τ=0 为相位原点的 17 档连续周期匹配谐波滤波组 `(A_bank [M, 2, L], Phi_fut_rel [M, 2, H])`。
    既彻底消除离散矩形窗 FFT 在非整除周期（如 17min/23min）下的窗口拼接相位断裂，
    又通过单频独立求解 + 谱共振 Softmax 注意力避免多频联合最小二乘的拍频龙格发散。

    计算公式（对第 m 个候选周期 P_m ∈ [600s, 1800s]）：
        τ_hist = [-(L-1), ..., 0]^T,   τ_fut = [1, ..., H]^T,   w(τ) = exp(τ / recency_tau) / Z
        Φ_hist,m(τ) = [cos(ω_m τ), sin(ω_m τ)],   Φ_fut_rel,m(k) = [cos(ω_m k) - 1, sin(ω_m k)]
        A_m = (Φ_hist,m^T W Φ_hist,m + λ I_2)^{-1} Φ_hist,m^T W   ∈ R^{2 × L}
    """
    periods = torch.linspace(float(period_low_s), float(period_high_s), int(n_periods), dtype=torch.float64)
    tau_hist = torch.arange(-(history_steps - 1), 1, dtype=torch.float64)  # [L], 末端为 0.0
    tau_fut = torch.arange(1, horizon_steps + 1, dtype=torch.float64)      # [H]
    w_rec = torch.exp(tau_hist / max(float(recency_tau_steps), 1.0))
    w_rec = w_rec / w_rec.sum().clamp(min=1e-12)

    a_list: list[torch.Tensor] = []
    f_list: list[torch.Tensor] = []
    eye2 = float(ridge) * torch.eye(2, dtype=torch.float64)
    for p_s in periods:
        omega = 2.0 * math.pi * float(dt_seconds) / max(float(p_s), 1.0)
        phi_h = torch.stack([torch.cos(omega * tau_hist), torch.sin(omega * tau_hist)], dim=-1)  # [L, 2]
        phi_f = torch.stack(
            [torch.cos(omega * tau_fut) - 1.0, torch.sin(omega * tau_fut)], dim=-1
        )  # [H, 2], τ=0 处严格为 0
        w_phi = phi_h * w_rec[:, None]
        gram = phi_h.transpose(0, 1) @ w_phi + eye2
        a_m = torch.linalg.solve(gram, w_phi.transpose(0, 1))  # [2, L]
        a_list.append(a_m.to(torch.float32))
        f_list.append(phi_f.transpose(0, 1).to(torch.float32))  # [2, H]
    return torch.stack(a_list, dim=0), torch.stack(f_list, dim=0)


class FourierDilatedConvDecoder(nn.Module):
    """连续傅里叶 Query + 工作点条件注入 + 端点连续匹配谐波滤波组先验 + 60 步在途尾迹卷积注入 + replicate 空洞残差解码器，
    同步输出严格非交叉 `(P10, P50, P90)` 分位数风险带。
    """

    def __init__(self, cfg: ForecastConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.horizon_steps
        tau = torch.linspace(1.0 / h, 1.0, h, dtype=torch.float32)

        fourier_list = [tau, tau.square()]
        for k in (1.0, 2.0, 3.0, 4.0):
            fourier_list.append(torch.sin(k * np.pi * tau))
            fourier_list.append(torch.cos(k * np.pi * tau))
        self.register_buffer("fourier_feats", torch.stack(fourier_list, dim=-1).unsqueeze(0))  # [1, H, 10]
        a_bank, f_bank = _build_matched_harmonic_bank(
            history_steps=cfg.history_steps,
            horizon_steps=cfg.horizon_steps,
            dt_seconds=cfg.dt_seconds,
        )
        self.register_buffer("harmonic_a_bank", a_bank, persistent=False)  # [M, 2, L]
        self.register_buffer("harmonic_f_bank", f_bank, persistent=False)  # [M, 2, H]

        self.query_pos_proj = nn.Linear(10, cfg.d_model)
        self.recent_kinematics_proj = nn.Linear(3, cfg.d_model)
        self.op_point_proj = nn.Linear(2, cfg.d_model)
        nn.init.zeros_(self.op_point_proj.weight)
        nn.init.zeros_(self.op_point_proj.bias)

        # 未来 60 步逐时间步对齐的历史在途煤粉尾迹卷积特征流 [B, H, 4] -> [B, H, d_model]
        self.inflight_conv_proj = nn.Linear(4, cfg.d_model)
        nn.init.zeros_(self.inflight_conv_proj.weight)
        nn.init.zeros_(self.inflight_conv_proj.bias)

        self.dilated_blocks = nn.ModuleList(
            [
                MultiScaleDilatedResBlock(cfg.d_model, dropout=cfg.dropout, padding_mode="replicate"),
                MultiScaleDilatedResBlock(cfg.d_model, dropout=cfg.dropout, padding_mode="replicate"),
            ]
        )
        self.out_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, 3),  # [raw_center, raw_lower_spread, raw_upper_spread]
        )
        with torch.no_grad():
            self.out_head[2].bias.copy_(torch.tensor([0.0, -0.5, -0.5]))

        self.wave_prior_scale = nn.Parameter(torch.tensor(0.25))
        self.wave_damp_logit = nn.Parameter(torch.tensor(-1.0))

    def extract_harmonic_wave_prior(self, temp_hist: torch.Tensor) -> torch.Tensor:
        """从过去 60min 温度序列做 OLS 线性去趋势并通过端点连续加权谐波岭回归提取 10~30min 周期外推先验：
        - 消除矩形窗 FFT 在非整周期截断处的相位跳变；
        - 仅在振幅趋于收敛衰减（alpha_wave < 0.90）时激活远期指数阻尼；
        - 在持续震荡期（alpha_wave >= 0.90）保持衰减强度为 0，完整保留周期峰谷幅值。
        """
        x = temp_hist[:, :, 0].float()
        n_hist = x.shape[1]
        h = self.cfg.horizon_steps
        if n_hist < 16:
            return torch.zeros(x.shape[0], h, device=x.device, dtype=temp_hist.dtype)

        # 公式: x_detrend = x_c - slope * n_c,  slope = sum(x_c * n_c) / sum(n_c^2)
        x_centered = x - x.mean(dim=1, keepdim=True)
        n_grid = torch.arange(n_hist, device=x.device, dtype=torch.float32)
        n_c = n_grid - n_grid.mean()
        slope = (x_centered * n_c[None, :]).sum(dim=1, keepdim=True) / n_c.square().sum().clamp(min=1e-6)
        x_detrend = x_centered - slope * n_c[None, :]

        if (
            self.harmonic_a_bank.shape[2] == n_hist
            and self.harmonic_f_bank.shape[2] == h
        ):
            a_bank = self.harmonic_a_bank.to(device=x.device, dtype=x_detrend.dtype)
            f_bank = self.harmonic_f_bank.to(device=x.device, dtype=x_detrend.dtype)
        else:
            a_b, f_b = _build_matched_harmonic_bank(
                history_steps=n_hist,
                horizon_steps=h,
                dt_seconds=self.cfg.dt_seconds,
            )
            a_bank = a_b.to(device=x.device, dtype=x_detrend.dtype)
            f_bank = f_b.to(device=x.device, dtype=x_detrend.dtype)

        # 公式: c_{b,m} = A_m @ x_detrend[b] ∈ R^2,   E_{b,m} = ||c_{b,m}||^2
        #       w_{b,m} = softmax(12.0 * E_{b,m} / Var(x_detrend[b]))
        #       wave_fut[b, k] = sum_{m=1}^{M} w_{b,m} * (c_{b,m}^T Φ_fut_rel,m(k))
        coeff = torch.einsum("mkl,bl->bmk", a_bank, x_detrend)         # [B, M, 2]
        amp_sq = coeff.square().sum(dim=-1)                            # [B, M]
        var_x = x_detrend.square().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        w_spec = F.softmax(12.0 * amp_sq / var_x, dim=-1)              # [B, M]
        y_candidates = torch.einsum("bmk,mkh->bmh", coeff, f_bank)     # [B, M, H]
        wave_fut = (w_spec.unsqueeze(-1) * y_candidates).sum(dim=1)    # [B, H]

        if n_hist >= 80:
            recent_len = min(60, max(16, n_hist // 4))
            early_std = x_detrend[:, : n_hist - recent_len].std(dim=1, keepdim=True)
            recent_std = x_detrend[:, -recent_len:].std(dim=1, keepdim=True)
            alpha_wave = (recent_std / early_std.clamp(min=1.5 / self.cfg.temperature_scale_c)).clamp(
                0.25, 1.15
            )
            damp_rate = F.softplus(self.wave_damp_logit.float())
            step_frac = torch.arange(1, h + 1, device=x.device, dtype=torch.float32) / float(max(h, 1))
            decay_strength = ((0.90 - alpha_wave) / 0.65).clamp(0.0, 1.0)
            step_decay = torch.exp(-damp_rate * decay_strength * step_frac.unsqueeze(0))
            wave_fut = wave_fut * alpha_wave * step_decay
        return wave_fut.to(temp_hist.dtype)

    def build_queries(
        self,
        context: torch.Tensor,
        temp_hist: torch.Tensor,
        query_ctx_proj: nn.Linear,
        op_point: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """结合连续傅里叶位置基、全局上下文、近 1/3/6m 变化率与工作点构造平滑 Query [B, H, D]。"""
        pos_emb = self.query_pos_proj(self.fourier_feats.to(context.dtype))
        rel_t = temp_hist[:, :, 0]
        slope_1m = -rel_t[:, -min(4, rel_t.shape[1])]
        slope_3m = -rel_t[:, -min(12, rel_t.shape[1])]
        slope_6m = -rel_t[:, -min(24, rel_t.shape[1])]
        kin = self.recent_kinematics_proj(
            torch.stack([slope_1m, slope_3m, slope_6m], dim=-1)
        ).unsqueeze(1)
        q = pos_emb + query_ctx_proj(context).unsqueeze(1) + kin
        if op_point is not None:
            q = q + self.op_point_proj(op_point.to(context.dtype)).unsqueeze(1)
        return q

    def forward_with_quantiles(
        self,
        decoded_seq: torch.Tensor,
        origin_gate: torch.Tensor,
        temp_hist: torch.Tensor | None = None,
        inflight_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """将 60 步在途煤粉尾迹卷积序列逐拍注入空洞残差块，并输出严格非交叉 `(free_delta_c, lower_spread_c, upper_spread_c)`。
        注：仅将 `inflight_seq` 注入空洞卷积层作为条件输入，不在输出端显式硬加 `inflight_delta_c`，避免与编码器历史特征重复叠加。

        公式:
            h_in(k) = decoded_seq(k) + W_inflight * Ψ_inflight(k)
            free = (raw_0 + γ_wave * wave_prior) * temp_scale * origin_gate
            spread_lo/hi = softplus(raw_1/2) * (0.5 * temp_scale) * origin_gate >= 0
        """
        h = decoded_seq
        if inflight_seq is not None:
            h = h + self.inflight_conv_proj(inflight_seq.to(h.dtype))
        for block in self.dilated_blocks:
            h = block(h)
        raw_out = self.out_head(h)
        raw_disturb = raw_out[:, :, 0]
        if temp_hist is not None:
            wave_prior = self.extract_harmonic_wave_prior(temp_hist)
            raw_disturb = raw_disturb + self.wave_prior_scale.clamp(0.0, 0.8) * wave_prior
        gate = origin_gate.to(raw_disturb.dtype)
        disturb = raw_disturb * self.cfg.temperature_scale_c * gate
        spread_scale = 0.5 * self.cfg.temperature_scale_c
        lower_spread = F.softplus(raw_out[:, :, 1]).to(gate.dtype) * spread_scale * gate
        upper_spread = F.softplus(raw_out[:, :, 2]).to(gate.dtype) * spread_scale * gate
        return disturb, lower_spread, upper_spread


# ===========================================================================
# Section 4: 顶层控制导向预测主模型 (ControlOrientedForecaster)
# ===========================================================================

_LEGACY_ARCHIVE_KEY_PREFIXES: tuple[str, ...] = (
    "query",
    "coal_response.basis_bank",
    "coal_response.tau_grid",
    "coal_response.running_logit_mean",
    "coal_response.num_batches_tracked",
    "decoder.inflight_prior_scale",
)


def load_v8_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """加载 V8 / V8.1 模型权重，自动兼容早期归档中已废弃的缓存键以及 6-基 -> 12-基正交阶跃库的平滑升级。"""
    filtered = {
        k: v
        for k, v in state_dict.items()
        if not (k == "query" or k.startswith(_LEGACY_ARCHIVE_KEY_PREFIXES[1:]))
    }
    model_sd = model.state_dict()

    # 兼容旧 6-基归档权重 (dead∈{15s,30s} × 3档tau) 加载至 12-基正交模型 (dead∈{15s,30s,45s,60s} × 3档tau)
    w_key = "coal_response.scheduler.2.weight"
    b_key = "coal_response.scheduler.2.bias"
    if (
        w_key in filtered
        and w_key in model_sd
        and filtered[w_key].shape[0] == 7
        and model_sd[w_key].shape[0] == 13
    ):
        old_w = filtered[w_key]
        old_b = filtered[b_key]
        new_w = torch.zeros_like(model_sd[w_key], device=old_w.device, dtype=old_w.dtype)
        new_b = torch.full_like(model_sd[b_key], -20.0, device=old_b.device, dtype=old_b.dtype)
        new_w[:7] = old_w
        new_b[:7] = old_b
        filtered[w_key] = new_w
        filtered[b_key] = new_b

    for buf_key in ("coal_response.multi_basis_bank", "coal_response.multi_basis_taus"):
        if (
            buf_key in filtered
            and buf_key in model_sd
            and filtered[buf_key].shape != model_sd[buf_key].shape
        ):
            filtered[buf_key] = model_sd[buf_key].clone()

    for opt_key in (
        "decoder.inflight_conv_proj.weight",
        "decoder.inflight_conv_proj.bias",
    ):
        if opt_key not in filtered and opt_key in model_sd:
            filtered[opt_key] = model_sd[opt_key].clone()

    model.load_state_dict(filtered, strict=True)


class ControlOrientedForecaster(nn.Module):
    """V8 控制导向分解炉温度轨迹预测主模型：
    - 物理二分分解：`ΔT_pred = ΔT_free + ΔT_forced`；
    - `ΔT_free` 仅由过去 60min 多变量历史决定；
    - `ΔT_forced` 由实时 6-基状态自适应阶跃序列 `step_response_full` 与未来候选煤量线性卷积得到；
    - 同步输出严格非交叉 `(P10, P50, P90)` 风险分位数。
    """

    def __init__(
        self,
        cfg: ForecastConfig,
        c_temp: int = 5,
        c_coal: int = 5,
        c_exog: int | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.use_exogenous = bool(cfg.use_exogenous)
        self.c_exog = int(c_exog if c_exog is not None else cfg.exog_channels)

        self.coal_response = StateAdaptiveCoalFOPDT(cfg)
        self.query_ctx = nn.Linear(cfg.d_model, cfg.d_model)
        self.encoder = JointMultiVarPatchEncoder(cfg, c_temp, c_coal, c_exog=self.c_exog)
        self.cross_fused = nn.MultiheadAttention(
            cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.fused_attn_drop = nn.Dropout(cfg.dropout)
        self.decoder = FourierDilatedConvDecoder(cfg)

        steps = torch.arange(1, cfg.horizon_steps + 1, dtype=torch.float32)
        origin_gate = 1.0 - torch.exp(-steps / max(cfg.origin_ramp_steps, 1e-3))
        self.register_buffer("origin_gate", origin_gate.view(1, -1))

    def encode_context(
        self,
        temp_hist: torch.Tensor,
        coal_hist: torch.Tensor,
        exog_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """编码历史多变量特征并返回全局上下文 `context` [B, d_model]。"""
        _, context = self.encoder(temp_hist, coal_hist, exog_hist=exog_hist)
        return context

    def forward(
        self,
        temp_hist: torch.Tensor,
        coal_hist: torch.Tensor,
        current_coal: torch.Tensor,
        candidate_future_coal: torch.Tensor,
        coal_recent_mean: torch.Tensor,
        coal_recent_std: torch.Tensor,
        exog_hist: torch.Tensor | None = None,
        state_extra: torch.Tensor | None = None,
        detach_forced: bool = False,
        current_temp: torch.Tensor | None = None,
        current_sp: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """前向推理主入口，返回二分轨迹分量、分位数风险带及实时阶跃响应序列。"""
        h_fused, context = self.encoder(temp_hist, coal_hist, exog_hist=exog_hist)

        forced = self.coal_response(
            context,
            current_coal,
            candidate_future_coal,
            coal_recent_mean,
            coal_recent_std,
            state_extra=state_extra,
            coal_hist=coal_hist,
        )
        forced_delta = forced["forced_delta_c"]

        op_point = None
        if current_temp is not None and current_sp is not None:
            inv_s = 1.0 / max(self.cfg.temperature_scale_c, 1.0)
            ct = current_temp.reshape(-1).to(device=temp_hist.device, dtype=temp_hist.dtype)
            csp = current_sp.reshape(-1).to(device=temp_hist.device, dtype=temp_hist.dtype)
            op_point = torch.stack(
                [
                    ((ct - csp) * inv_s).clamp(-6.0, 6.0),
                    ((ct - 900.0) * inv_s).clamp(-6.0, 6.0),
                ],
                dim=-1,
            )

        q = self.decoder.build_queries(context, temp_hist, self.query_ctx, op_point=op_point)
        a_f, _ = self.cross_fused(q, h_fused, h_fused, need_weights=False)
        decoded = q + self.fused_attn_drop(a_f)

        free, lower_spread, upper_spread = self.decoder.forward_with_quantiles(
            decoded,
            self.origin_gate,
            temp_hist=temp_hist,
            inflight_seq=forced.get("inflight_seq"),
        )

        forced_used = forced_delta.detach() if detach_forced else forced_delta
        temperature_delta = free + forced_used
        return {
            "disturb_delta_c": free,
            "free_delta_c": free,
            "forced_delta_c": forced_delta,
            "temperature_delta_c": temperature_delta,
            "lower_spread_c": lower_spread,
            "upper_spread_c": upper_spread,
            "pred_q10_delta_c": temperature_delta - lower_spread,
            "pred_q50_delta_c": temperature_delta,
            "pred_q90_delta_c": temperature_delta + upper_spread,
            "step_response_full": forced["step_response_full"],
            "k_t": forced["k_t"],
            "tau_t": forced["tau_t"],
            "dead_time_t": forced["dead_time_t"],
            "inflight_seq": forced.get("inflight_seq"),
            "inflight_delta_c": forced.get("inflight_delta_c"),
            "prior_loss": forced["prior_loss"],
        }


# ===========================================================================
# Section 5: 严格因果特征工程与抗断偶阶梯炉聚合器
# ===========================================================================

def causal_hilbert_phase(t_hist: np.ndarray, cfg: ForecastConfig) -> np.ndarray:
    """因果希尔伯特正交相位提取（NumPy 离线诊断等价接口，慢窗口统一为 40）：返回 `[history_steps, 2]` 的 `(in_phase, quadrature)`。"""
    t = np.asarray(t_hist, dtype=np.float32)
    if t.shape != (cfg.history_steps,):
        raise ValueError("温度历史长度不匹配")
    alpha_fast = 2.0 / (min(8, cfg.history_steps) + 1.0)
    alpha_slow = 2.0 / (min(40, cfg.history_steps) + 1.0)
    fast = np.empty_like(t)
    slow = np.empty_like(t)
    fast[0], slow[0] = t[0], t[0]
    for i in range(1, len(t)):
        fast[i] = (1.0 - alpha_fast) * fast[i - 1] + alpha_fast * t[i]
        slow[i] = (1.0 - alpha_slow) * slow[i - 1] + alpha_slow * t[i]
    in_phase = fast - slow
    quad = np.zeros_like(in_phase)
    lag = min(4, len(t) - 1)
    if lag > 0:
        quad[lag:] = (in_phase[lag:] - in_phase[:-lag]) * (3.0 / lag)
    amp = np.sqrt(in_phase ** 2 + quad ** 2 + 1.0)
    return np.stack([in_phase / amp, quad / amp], axis=-1).astype(np.float32)


def build_temp_features_v8(
    t_hist: np.ndarray, sp_hist: np.ndarray, cfg: ForecastConfig
) -> np.ndarray:
    """构造 V8.1 5 通道因果温度+控制误差特征 `[rel, dt1_10, t_mean_rel, (T-SP)/50, d(T-SP)/10]`。

    公式：
        Ch0: (T(t) - T(L-1)) / 50.0                  (相对当前起点温变)
        Ch1: clip(diff(T) / 10.0, -5.0, 5.0)         (15s 瞬时升温速率，量纲 O(1))
        Ch2: clip((T(t) - mean(T)) / 50.0, -6.0, 6.0)(去均值周期摆动)
        Ch3: clip((T(t) - SP(t)) / 50.0, -6.0, 6.0)  (相对设定值温偏)
        Ch4: clip(diff(T - SP) / 10.0, -5.0, 5.0)    (温偏变化率，PID 微分驱动源)
    """
    t = np.asarray(t_hist, dtype=np.float32)
    sp = np.nan_to_num(np.asarray(sp_hist, dtype=np.float32), nan=900.0, posinf=1050.0, neginf=750.0)
    if t.shape != (cfg.history_steps,) or sp.shape != (cfg.history_steps,):
        raise ValueError("温度或设定值历史长度不匹配")
    inv_scale = 1.0 / max(cfg.temperature_scale_c, 1.0)
    inv_diff_scale = 1.0 / 10.0
    rel = (t - t[-1]) * inv_scale
    dt1 = np.zeros_like(t)
    dt1[1:] = np.clip(np.diff(t) * inv_diff_scale, -5.0, 5.0)
    t_mean_rel = np.clip((t - float(t.mean())) * inv_scale, -6.0, 6.0)
    err = t - sp
    t_sp = np.clip(err * inv_scale, -6.0, 6.0)
    dt_sp = np.zeros_like(t)
    dt_sp[1:] = np.clip(np.diff(err) * inv_diff_scale, -5.0, 5.0)
    return np.stack([rel, dt1, t_mean_rel, t_sp, dt_sp], axis=-1).astype(np.float32)


def build_coal_features(u_hist: np.ndarray, cfg: ForecastConfig) -> np.ndarray:
    """构造 5 通道因果尾煤与负荷包络特征 `[uf, pulse, mean_30m, std_5m, sat_low_counter]`。"""
    u = np.asarray(u_hist, dtype=np.float32)
    if u.shape != (cfg.history_steps,):
        raise ValueError("煤量历史长度不匹配")
    s = 1.0 / cfg.coal_scale_tph
    uf = (u - cfg.coal_mean_tph) * s
    pulse = np.zeros_like(u)
    pulse[1:] = np.diff(u)
    pulse = np.clip(pulse * s, -5.0, 5.0)

    cs = np.r_[0.0, np.cumsum(u, dtype=np.float64)]
    cs2 = np.r_[0.0, np.cumsum(u.astype(np.float64) ** 2)]
    end = np.arange(1, len(u) + 1)

    def _rolling_from_cumsum(window: int) -> tuple[np.ndarray, np.ndarray]:
        start = np.maximum(0, end - window)
        count = end - start
        mean_x = (cs[end] - cs[start]) / count
        var = np.maximum((cs2[end] - cs2[start]) / count - mean_x ** 2, 0.0)
        return mean_x.astype(np.float32), np.sqrt(var).astype(np.float32)

    mean, _ = _rolling_from_cumsum(min(cfg.coal_mean_window, cfg.history_steps))
    mean = (mean - cfg.coal_mean_tph) * s
    _, std = _rolling_from_cumsum(min(cfg.coal_std_window, cfg.history_steps))
    std = np.maximum(std, 1e-4) * s

    below = u < cfg.sat_low_tph
    pos = np.arange(len(u))
    last_reset = np.maximum.accumulate(np.where(~below, pos, -1))
    run = np.where(below, pos - last_reset, 0)
    sat = np.minimum(run, cfg.sat_low_max_steps).astype(np.float32) / cfg.sat_low_max_steps
    return np.stack([uf, pulse, mean, std, sat], axis=-1)


def coal_recent_stats(u_hist: np.ndarray, cfg: ForecastConfig) -> tuple[float, float]:
    """提取最近 3 分钟尾煤均值与最近 5 分钟尾煤波动率标准差。"""
    recent = u_hist[-12:]
    return (
        float((recent.mean() - cfg.coal_mean_tph) / cfg.coal_scale_tph),
        float(u_hist[-cfg.coal_std_window :].std() / cfg.coal_scale_tph),
    )


# 阶梯炉高温区 7 支热电偶测点名（已剔除低温段无相关性测点 ladder_t4）
LADDER_HOT_TC_COLS: tuple[str, ...] = (
    "ladder_t1",
    "ladder_t5",
    "ladder_t6",
    "ladder_t7",
    "ladder_t8",
    "ladder_t9",
    "ladder_t10",
)


def aggregate_healthy_ladder_temps(
    tc_matrix: np.ndarray,
    min_temp: float = 300.0,
    max_temp: float = 1350.0,
    stuck_window: int = 40,
    min_std: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """严格因果、全向量化的抗断偶阶梯炉健康温度聚合器：
    - 仅基于 `t <= now` 剔除坏偶：有限值检查 + 物理量程 `(min_temp, max_temp)` +
      因果 `stuck_window` 步滚动标准差 `> min_std`（拦截量程内卡死冻结假偶）；
    - 对健康传感器集合计算鲁棒中位温 `ladder_med` 与局部热点过热度 `ladder_hot = clip(max - med, 0, 300)`。
    返回 `(ladder_med [N], ladder_hot [N], healthy_count [N])`。
    """
    vals = np.asarray(tc_matrix, dtype=np.float64)
    if vals.ndim != 2 or vals.shape[1] < 1:
        raise ValueError("tc_matrix 形状应为 [N, K]")
    n_rows, n_tc = vals.shape
    finite_vals = np.where(np.isfinite(vals), vals, 0.0)
    range_ok = np.isfinite(vals) & (vals > min_temp) & (vals < max_temp)

    cs = np.vstack([np.zeros((1, n_tc), dtype=np.float64), np.cumsum(finite_vals, axis=0)])
    cs2 = np.vstack([np.zeros((1, n_tc), dtype=np.float64), np.cumsum(finite_vals ** 2, axis=0)])
    end = np.arange(1, n_rows + 1, dtype=np.int64)
    start = np.maximum(0, end - max(int(stuck_window), 1))
    count = (end - start)[:, None].astype(np.float64)
    mean_w = (cs[end] - cs[start]) / count
    std_w = np.sqrt(np.maximum((cs2[end] - cs2[start]) / count - mean_w ** 2, 0.0))

    healthy = range_ok & ((end < 4)[:, None] | (std_w > min_std))
    healthy_count = healthy.sum(axis=1).astype(np.int32)

    masked = np.where(healthy, vals, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        with np.errstate(all="ignore"):
            med = np.nanmedian(masked, axis=1)
            mx = np.nanmax(masked, axis=1)

    fallback_mask = (healthy_count == 0) & (range_ok.sum(axis=1) > 0)
    if np.any(fallback_mask):
        masked_fb = np.where(range_ok[fallback_mask], vals[fallback_mask], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            with np.errstate(all="ignore"):
                med[fallback_mask] = np.nanmedian(masked_fb, axis=1)
                mx[fallback_mask] = np.nanmax(masked_fb, axis=1)

    any_valid = (healthy_count > 0) | fallback_mask
    med_out = np.where(any_valid & np.isfinite(med), med, 950.0).astype(np.float32)
    hot_out = np.where(
        any_valid & np.isfinite(mx) & np.isfinite(med),
        np.clip(mx - med, 0.0, 300.0),
        0.0,
    ).astype(np.float32)
    return med_out, hot_out, healthy_count


# V8 外生 9 通道顺序与物理限幅：
# [kiln_feed, alt_fuel, c5b_valve, sat_temp, kiln_current, decompose_press,
#  ladder_pressure, ladder_temp_med, ladder_temp_hot]
EXOG_V8_CLIP_BOUNDS: tuple[tuple[float, float], ...] = (
    (150.0, 600.0),
    (0.0, 40.0),
    (0.0, 100.0),
    (800.0, 1300.0),
    (300.0, 1400.0),
    (-2500.0, 200.0),
    (-2000.0, 200.0),
    (300.0, 1350.0),
    (0.0, 300.0),
)
# 扩展 4 列气体分析仪通道物理限幅：[c1_o2_clean(%), decomp_o2_clean(%), decomp_co(ppm), decomp_o2_purge_flag(0/1)]
# 上限设为 21.0%（空气氧含量物理上限），以兼容鹰鹏（C1_O2 中位数 ~8.7%）与兴业（~3%）
GAS_EXOG_CLIP_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.0, 21.0),
    (0.0, 21.0),
    (0.0, 30000.0),
    (0.0, 1.0),
)
# 短窗动态分配/瞬态测点（不含 kiln_feed）列索引与归一化典型尺度
_DYNAMIC_EXOG_V8_SPECS: tuple[tuple[int, float], ...] = (
    (2, 15.0),   # c5b_valve: 仅做短期热量分配变化，绝不进入稳态平衡方程
    (1, 5.0),    # alt_fuel
    (3, 40.0),   # sat_temp
    (4, 80.0),   # kiln_current
    (5, 150.0),  # decompose_press
    (6, 150.0),  # ladder_pressure (超前分解炉出口温度 30~60s)
    (7, 80.0),   # ladder_temp_med
    (8, 80.0),   # ladder_temp_hot
)


def causal_clean_o2(
    series: np.ndarray,
    max_normal_o2: float = 8.0,
    max_jump_per_step: float = 1.6,
    cooldown_steps: int = 3,
    max_hold_steps: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """严格因果气体分析仪 O2 抗定期反吹/标定尖峰滤波器（15s 步长，含 45s 回落尾翼保护）。

    物理机理与现场规律：
    - 实测表明分解炉出口分析仪 `AI_441AN02_O2.PV` 每隔约 15 分钟自动反吹一次压缩空气（20.9% O2），
      持续 45~60s 后呈 30~45s 尾翼回落；若直接输入神经网络，信噪比会被拉低 55% 以上。
    - 严格因果处理规则（仅使用 t <= now）：
      1) 若 O2[t] > max_normal_o2 或 < -0.2，或单步跃升 O2[t] - last_good > max_jump_per_step 且 > 4.5%，
         则判定处于反吹态，锁定输出 last_good 并置冷却计数 cooldown = cooldown_steps；
      2) 反吹结束后的 cooldown_steps 步内若读数仍高于 last_good + 1.2%，继续保持以彻底切除下降尾翼；
      3) 最长锁定 max_hold_steps=32 步（8min），防止真实停窑富氧工况被误锁死。
    返回: `(clean_o2 [N] float32, is_purge [N] float32 0/1)`。
    """
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    clean = np.empty(n, dtype=np.float32)
    is_purge = np.zeros(n, dtype=np.float32)
    last_good = 2.5
    hold_steps = 0
    cooldown = 0
    for i in range(n):
        v = x[i]
        if not math.isfinite(v):
            clean[i] = last_good
            is_purge[i] = 1.0
            hold_steps += 1
            continue
        jump_up = (v - last_good) > max_jump_per_step and v > 4.5
        out_of_range = (v > max_normal_o2) or (v < -0.2)
        in_tail = (cooldown > 0) and (v > last_good + 1.2)
        if (out_of_range or jump_up or in_tail) and hold_steps < max_hold_steps:
            clean[i] = last_good
            is_purge[i] = 1.0
            hold_steps += 1
            if out_of_range or jump_up:
                cooldown = cooldown_steps
            else:
                cooldown = cooldown - 1 if cooldown > 0 else 0
        else:
            cv = 0.0 if v < 0.0 else (max_normal_o2 if v > max_normal_o2 else v)
            clean[i] = cv
            last_good = cv
            hold_steps = 0
            cooldown = cooldown - 1 if cooldown > 0 else 0
    return clean, is_purge


def causal_clean_o2_hysteresis(
    series: np.ndarray,
    max_normal_o2: float = 7.5,
    jump_up_thresh: float = 1.2,
    settle_margin: float = 0.7,
    max_fall_step: float = -0.18,
    max_hold_steps: int = 48,
    reentry_blend_steps: int = 4,
    slope_mask_after_steps: int = 8,
    frozen_window: int = 40,
    frozen_min_std: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """严格因果 C1_O2 滞回状态机 + 斜率企稳 + 60s 软着陆 + 探头冻结抗反吹滤波器（15s 步长）。

    相比固定冷却步长版本 `causal_clean_o2`，本版本根治三大工程痛点：
    1. 长回落尾翼假斜率：真实 C1_O2 反吹可拖尾 5~8 分钟，退出反吹态必须同时满足
       (a) 读数回落至反吹前基线附近 `v <= last_good + settle_margin`（或连续 3 步稳定 <= 6.0%），且
       (b) 下降斜率已企稳 `dv >= max_fall_step`（阻止在陡降沿提前释放）；
    2. 退出瞬间阶跃假下行：由反吹态切换回正常态时，在 `reentry_blend_steps=4` 步（60s）内做
       指数软着陆过渡，并在反吹期及退出后 `slope_mask_after_steps=8` 步（2min）置无效掩码 `mask=1.0`，
       彻底杜绝退出阶跃被误判为替代燃料爆燃下行脉冲；
    3. 探头堵塞卡死保护：严格因果滚动 `frozen_window=40` 步（10min）标准差 `< frozen_min_std` 判为冻结并置掩码 `mask=1.0`。

    返回: `(clean_o2 [N] float32, invalid_slope_mask [N] float32 ∈ {0.0, 1.0})`。
    """
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    clean = np.empty(n, dtype=np.float32)
    mask = np.zeros(n, dtype=np.float32)
    last_good = 2.5
    state = 0  # 0=正常, 1=反吹或回落尾翼
    hold = 0
    prev_raw = 2.5
    stable_cnt = 0
    blend_rem = 0
    mask_rem = 0

    for i in range(n):
        v = x[i]
        if not math.isfinite(v):
            clean[i] = last_good
            mask[i] = 1.0
            hold += 1
            continue
        dv = v - prev_raw
        oor = (v > max_normal_o2) or (v < -0.1)
        ju = (v - last_good) > jump_up_thresh and v > 4.0

        if state == 0:
            if oor or ju:
                state = 1
                hold = 1
                stable_cnt = 0
                clean[i] = last_good
                mask[i] = 1.0
            else:
                cv = 0.0 if v < 0.0 else (max_normal_o2 if v > max_normal_o2 else v)
                if blend_rem > 0:
                    # 指数软着陆过渡：避免反吹退出时从 last_good 瞬移到 cv 制造假下行斜率
                    w = 1.0 / float(blend_rem + 1)
                    cv = (1.0 - w) * last_good + w * cv
                    blend_rem -= 1
                clean[i] = cv
                last_good = cv
                if mask_rem > 0:
                    mask[i] = 1.0
                    mask_rem -= 1
        else:
            hold += 1
            near_base = (0.0 <= v <= last_good + settle_margin)
            slope_settled = (dv >= max_fall_step) and (abs(dv) <= 0.6)
            if abs(dv) < 0.15 and 0.0 <= v <= 6.0:
                stable_cnt += 1
            else:
                stable_cnt = 0
            can_exit = (not oor) and (
                (near_base and slope_settled)
                or (stable_cnt >= 3 and slope_settled)
                or (hold >= max_hold_steps)
            )
            if can_exit:
                state = 0
                hold = 0
                target_v = 0.0 if v < 0.0 else (max_normal_o2 if v > max_normal_o2 else v)
                blend_rem = max(reentry_blend_steps - 1, 0)
                mask_rem = max(slope_mask_after_steps - 1, 0)
                w = 1.0 / float(reentry_blend_steps + 1) if reentry_blend_steps > 0 else 1.0
                cv = (1.0 - w) * last_good + w * target_v
                clean[i] = cv
                last_good = cv
                mask[i] = 1.0
            else:
                clean[i] = last_good
                mask[i] = 1.0
        prev_raw = v

    # 严格因果探头冻结检测（向量化前缀和计算滚动标准差）
    if n >= frozen_window:
        raw_f = np.where(np.isfinite(x), x, 0.0)
        cs = np.r_[0.0, np.cumsum(raw_f)]
        cs2 = np.r_[0.0, np.cumsum(raw_f * raw_f)]
        end = np.arange(1, n + 1, dtype=np.int64)
        start = np.maximum(0, end - frozen_window)
        cnt = (end - start).astype(np.float64)
        mu = (cs[end] - cs[start]) / cnt
        std = np.sqrt(np.maximum((cs2[end] - cs2[start]) / cnt - mu * mu, 0.0))
        frozen = (end >= frozen_window) & (std < frozen_min_std)
        mask = np.where(frozen, 1.0, mask).astype(np.float32)

    return clean, mask


def _causal_ols_slope_15s(x: np.ndarray, win: int) -> np.ndarray:
    """计算严格因果局部最小二乘线性回归斜率（单位：%/min，步长 15s = 0.25min）。

    公式: slope[i] = sum_{j=0}^{win-1} w_j * x[i - (win-1) + j],
          其中 t_j = 0.25 * j, w_j = (t_j - t_bar) / sum((t - t_bar)^2)。
    对常数平移 x + c 严格保持斜率不变，且比两点差分抗白噪声强 2~3 倍。
    """
    n = len(x)
    w_eff = min(max(int(win), 2), n)
    t = np.arange(w_eff, dtype=np.float64) * 0.25
    tm = t - t.mean()
    denom = float(np.sum(tm * tm))
    if denom <= 1e-12:
        return np.zeros(n, dtype=np.float32)
    weights = tm / denom
    conv = np.convolve(np.asarray(x, dtype=np.float64), weights[::-1], mode="full")[:n]
    conv[: w_eff - 1] = 0.0
    return conv.astype(np.float32)


def _causal_ema_1d(x: np.ndarray, span_steps: int) -> np.ndarray:
    """严格因果指数滑动平均（对常数平移 x + c 满足 EMA(x+c) = EMA(x) + c）。"""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    alpha = 2.0 / (max(int(span_steps), 1) + 1.0)
    one_m = 1.0 - alpha
    cur = float(arr[0])
    out[0] = cur
    for i in range(1, n):
        cur = alpha * float(arr[i]) + one_m * cur
        out[i] = cur
    return out


def _causal_fopdt_1d(x: np.ndarray, tau_s: float, dt_s: float = 15.0) -> np.ndarray:
    """严格因果一阶惯性低通滤波（零纯滞后），用于计算燃烧放热与炉体吸热的在途热势差。

    公式:
        alpha = exp(-dt_s / tau_s)
        y[0] = x[0],   y[t] = alpha * y[t-1] + (1 - alpha) * x[t]
    平移不变性: 对任意常数漂移 c，FOPDT(x + c) = FOPDT(x) + c，因此 (x - FOPDT(x)) 严格免疫探头基线漂移。
    """
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    alpha = math.exp(-float(dt_s) / max(float(tau_s), 1.0))
    one_m = 1.0 - alpha
    cur = float(arr[0])
    out[0] = cur
    for i in range(1, n):
        cur = alpha * cur + one_m * float(arr[i])
        out[i] = cur
    return out


def clip_exogenous_matrix_v8(raw_exog: np.ndarray) -> np.ndarray:
    """对 V8 原始外生热工测点执行物理合理区间限幅（兼容经典 `[N, 9]` 与含气体分析仪 `[N, 13]`）。"""
    arr = np.asarray(raw_exog, dtype=np.float32)
    n_base = len(EXOG_V8_CLIP_BOUNDS)
    n_ext = n_base + len(GAS_EXOG_CLIP_BOUNDS)
    if arr.ndim != 2 or arr.shape[1] not in (n_base, n_ext):
        raise ValueError(f"raw_exog 形状应为 [N, {n_base}] 或 [N, {n_ext}]，实收 {arr.shape}")
    bounds = EXOG_V8_CLIP_BOUNDS if arr.shape[1] == n_base else (EXOG_V8_CLIP_BOUNDS + GAS_EXOG_CLIP_BOUNDS)
    out = arr.copy()
    for col_idx, (lo, hi) in enumerate(bounds):
        default_v = 2.5 if col_idx in (n_base, n_base + 1) else (0.0 if col_idx >= n_base + 2 else 0.5 * (lo + hi))
        col = np.nan_to_num(out[:, col_idx], nan=default_v, posinf=hi, neginf=lo)
        out[:, col_idx] = np.clip(col, lo, hi)
    return out


def fit_steady_state_heat_balance(
    kiln_feed: np.ndarray,
    alt_fuel: np.ndarray,
    feed_actual: np.ndarray,
    ridge: float = 1e-4,
) -> tuple[float, float, float]:
    """仅用训练集数据拟合纯物料/燃料稳态热平衡基准 `u_eq = β0 + β_kf * kiln_feed + β_af * alt_fuel`。
    根据工艺能量守恒约束，分料阀（c5b_valve）仅短期分配阶梯炉与分解炉热量，严禁纳入稳态平衡方程。
    """
    kf = np.clip(np.asarray(kiln_feed, dtype=np.float64), 150.0, 600.0)
    af = np.clip(np.asarray(alt_fuel, dtype=np.float64), 0.0, 40.0)
    u = np.asarray(feed_actual, dtype=np.float64)
    mask = np.isfinite(kf) & np.isfinite(af) & np.isfinite(u)
    kf, af, u = kf[mask], af[mask], u[mask]
    if kf.size < 10:
        return (9.02755, 0.02919, -0.67598)
    x_mat = np.column_stack([np.ones(kf.size, dtype=np.float64), kf, af])
    beta = np.linalg.solve(x_mat.T @ x_mat + ridge * np.eye(3, dtype=np.float64), x_mat.T @ u)
    return (float(beta[0]), float(beta[1]), float(beta[2]))


def build_exogenous_and_balance_features_v8(
    raw_exog9_win: np.ndarray,
    u_hist: np.ndarray,
    t_hist: np.ndarray,
    sp_hist: np.ndarray,
    cfg: ForecastConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """构造 V8.1 防漂移 26 维外生+因果自适应去漂移热平衡特征 `[L, 26]` 与 5 维慢变负荷态 `state_extra` `[5]`：
    - 通道 0: 扣除 30min (120步) 因果滚动慢变煤质/风温基线 `r_slow(t)` 后的瞬态净超额煤量 `(r(t) - r_slow(t))/scale`；
    - 通道 1: 稳态负荷需求变化与慢变煤质基线演化 `((u_eq(t) - u_eq[-1]) + 0.5*(r_slow(t) - r_slow[0]))/scale`；
    - 通道 2~25: 8 个动态测点各自的 `[窗口去均值, 相对终点, 1min因果差分斜率]`；
    - `state_extra`: `[入窑投料, 替代燃料, 分料阀, 15min温波std, 起点温偏(T-SP)/50]`。
    """
    ex = clip_exogenous_matrix_v8(raw_exog9_win)
    u = np.asarray(u_hist, dtype=np.float32)
    t = np.asarray(t_hist, dtype=np.float32)
    sp = np.asarray(sp_hist, dtype=np.float32)
    l_steps = ex.shape[0]
    if u.shape != (l_steps,) or t.shape != (l_steps,) or sp.shape != (l_steps,):
        raise ValueError("raw_exog9_win, u_hist, t_hist, sp_hist 长度必须一致")

    # 公式: u_eq(t) = β0 + β_kf * kf(t) + β_af * af(t)
    #       r(t) = u(t) - u_eq(t),   r_slow(t) = CausalMA_{120}(r)(t)
    #       ch0(t) = clip((r(t) - r_slow(t)) / coal_scale, -6, 6)
    b0, b_kf, b_af = cfg.heat_balance_beta[:3]
    u_eq = (b0 + b_kf * ex[:, 0] + b_af * ex[:, 1]).astype(np.float32)
    raw_imb = (u - u_eq).astype(np.float64)
    cs_imb = np.r_[0.0, np.cumsum(raw_imb)]
    end_idx = np.arange(1, l_steps + 1, dtype=np.int64)
    start_idx = np.maximum(0, end_idx - min(120, l_steps))
    r_slow = ((cs_imb[end_idx] - cs_imb[start_idx]) / (end_idx - start_idx)).astype(np.float32)
    transient_imb = raw_imb.astype(np.float32) - r_slow

    inv_coal = 1.0 / max(cfg.coal_scale_tph, 1.0)
    chans: list[np.ndarray] = [
        np.clip(transient_imb * inv_coal, -6.0, 6.0),
        np.clip(((u_eq - u_eq[-1]) + 0.5 * (r_slow - r_slow[0])) * inv_coal, -6.0, 6.0),
    ]
    lag = min(4, max(l_steps - 1, 0))
    for col_idx, scale in _DYNAMIC_EXOG_V8_SPECS:
        col = ex[:, col_idx]
        inv_s = 1.0 / max(scale, 1e-3)
        centered = np.clip((col - col.mean()) * inv_s, -6.0, 6.0)
        rel_cur = np.clip((col - col[-1]) * inv_s, -6.0, 6.0)
        slope = np.zeros_like(col)
        if lag > 0:
            slope[lag:] = col[lag:] - col[:-lag]
        chans.extend([centered, rel_cur, np.clip(slope * inv_s, -5.0, 5.0)])

    # 可选扩展：纯窗口/因果去漂移（零绝对水平，100% 免疫月度分析仪漂移）气体分析仪前馈特征
    # - c1_only (3ch): [c1_centered, c1_rel_cur, c1_slope_1m]
    # - c1_v3_compact (4ch): 滞回软着陆清洗 + [c1_rel_cur, 30m因果氧亏, 2m单边下行斜率, 2m单边上行斜率]
    # - c1_v3 (6ch): c1_v3_compact + [1m快速下行斜率, 2m二阶拐点加速度]
    # - c1_v4_phys (7ch): 滞回软着陆清洗 + [c1_rel_cur, 零延迟在途热势差g_90s, 零延迟在途热势差g_210s,
    #                                      30m因果氧亏, 1m快速下行斜率, 1m快速上行斜率, 探头有效位valid]
    # - all3_dedrifted (7ch): c1_only (3ch) + [fjl_o2_centered, fjl_o2_slope_1m, log_co_centered, log_co_slope_1m]
    if cfg.use_gas_features:
        if ex.shape[1] < 13:
            raise ValueError(f"cfg.use_gas_features=True 要求 raw_exog 至少 13 列，实收 {ex.shape[1]}")
        c1_o2 = ex[:, 9]
        fjl_o2 = ex[:, 10]
        co_raw = ex[:, 11]
        invalid_mask = np.clip(ex[:, 12], 0.0, 1.0)
        slope_valid = (1.0 - invalid_mask).astype(np.float32)

        gmode = cfg.gas_feature_mode
        if gmode == "c1_v4_lean":
            # 精简物理 v4.1 (5ch): 保留 v3_compact 低噪 4 通道（不盲屏蔽 c1_deficit）+ 1 路零延迟 150s 在途热势差
            # 公式:
            #   ch1 = clip((O2 - O2[-1]) / 1.0, -5, 5)
            #   ch2 = clip((CausalEMA_30m(O2) - O2) / 1.0, -5, 5)                   (不乘 valid，避免 17% 盲期截断)
            #   ch3 = clip(max(0, -OLS_slope_2m) / 1.0, 0, 5) * slope_valid
            #   ch4 = clip(max(0, +OLS_slope_2m) / 1.0, 0, 5) * slope_valid
            #   ch5 = clip(((-O2) - FOPDT_150s(-O2)) / 1.0, -5, 5)                  (零延迟 150s 在途热势差；反吹平滑自然归零)
            c1_ema30 = _causal_ema_1d(c1_o2, span_steps=min(120, l_steps))
            c1_deficit = np.clip((c1_ema30 - c1_o2) / 1.0, -5.0, 5.0)
            sl2m = _causal_ols_slope_15s(c1_o2, win=8)
            down2m = np.clip(np.maximum(0.0, -sl2m) / 1.0, 0.0, 5.0) * slope_valid
            up2m = np.clip(np.maximum(0.0, sl2m) / 1.0, 0.0, 5.0) * slope_valid
            q_comb = (-c1_o2).astype(np.float64)
            y_150 = _causal_fopdt_1d(q_comb, tau_s=150.0, dt_s=float(cfg.dt_seconds))
            gap_150 = np.clip((q_comb.astype(np.float32) - y_150) / 1.0, -5.0, 5.0)
            chans.extend([
                np.clip((c1_o2 - c1_o2[-1]) / 1.0, -5.0, 5.0),
                c1_deficit,
                down2m,
                up2m,
                gap_150,
            ])
        elif gmode == "c1_v4_phys":
            # 物理零群延迟燃烧在途热势差 + 1min 快速非对称斜率 + 30min 氧亏 + 有效位（全部严格平移不变）
            # 公式:
            #   q(t) = -O2(t)                                                       (瞬时燃烧放热驱力, %)
            #   g_tau(t) = clip((q(t) - FOPDT_tau(q)(t)) / 1.0, -5, 5) * valid      (tau ∈ {90s, 210s} 零延迟在途热势差)
            #   def_30m(t) = clip((CausalEMA_30m(O2)(t) - O2(t)) / 1.0, -5, 5)      (30min 因果氧亏，远期均值回归锚点)
            #   down_1m/up_1m = clip(max(0, ∓OLS_slope_1m) / 1.5, 0, 5) * valid     (1min 快速非对称脉冲)
            q_comb = (-c1_o2).astype(np.float64)
            dt_s = float(cfg.dt_seconds)
            y_90 = _causal_fopdt_1d(q_comb, tau_s=90.0, dt_s=dt_s)
            y_210 = _causal_fopdt_1d(q_comb, tau_s=210.0, dt_s=dt_s)
            gap_90 = np.clip((q_comb.astype(np.float32) - y_90) / 1.0, -5.0, 5.0) * slope_valid
            gap_210 = np.clip((q_comb.astype(np.float32) - y_210) / 1.0, -5.0, 5.0) * slope_valid

            c1_ema30 = _causal_ema_1d(c1_o2, span_steps=min(120, l_steps))
            c1_deficit = np.clip((c1_ema30 - c1_o2) / 1.0, -5.0, 5.0) * slope_valid
            sl1m = _causal_ols_slope_15s(c1_o2, win=4)
            down1m = np.clip(np.maximum(0.0, -sl1m) / 1.5, 0.0, 5.0) * slope_valid
            up1m = np.clip(np.maximum(0.0, sl1m) / 1.5, 0.0, 5.0) * slope_valid
            chans.extend([
                np.clip((c1_o2 - c1_o2[-1]) / 1.0, -5.0, 5.0),
                gap_90,
                gap_210,
                c1_deficit,
                down1m,
                up1m,
                slope_valid,
            ])
        elif gmode in ("c1_v3", "c1_v3_compact"):
            # 公式:
            #   ch1 = clip((O2 - O2[-1]) / 1.0, -5, 5)                              (相对当前点波形)
            #   ch2 = clip((CausalEMA_30m(O2) - O2) / 1.0, -5, 5)                   (30min 严格因果氧亏，中远期反转锚点)
            #   ch3 = clip(max(0, -OLS_slope_2m) / 1.0, 0, 5) * slope_valid         (单边下行斜率：燃料爆燃脉冲)
            #   ch4 = clip(max(0, +OLS_slope_2m) / 1.0, 0, 5) * slope_valid         (单边上行斜率：燃料燃尽断崖)
            #   [c1_v3 附加]
            #   ch5 = clip(max(0, -OLS_slope_1m) / 1.5, 0, 5) * slope_valid         (1min 快速下行急冲击)
            #   ch6 = clip(-(OLS_slope_2m[t] - OLS_slope_2m[t-4]) / 1.0, -5, 5) * slope_valid (二阶拐点加速度)
            c1_ema30 = _causal_ema_1d(c1_o2, span_steps=min(120, l_steps))
            c1_deficit = np.clip((c1_ema30 - c1_o2) / 1.0, -5.0, 5.0)
            sl2m = _causal_ols_slope_15s(c1_o2, win=8)
            down2m = np.clip(np.maximum(0.0, -sl2m) / 1.0, 0.0, 5.0) * slope_valid
            up2m = np.clip(np.maximum(0.0, sl2m) / 1.0, 0.0, 5.0) * slope_valid
            chans.extend([
                np.clip((c1_o2 - c1_o2[-1]) / 1.0, -5.0, 5.0),
                c1_deficit,
                down2m,
                up2m,
            ])
            if gmode == "c1_v3":
                sl1m = _causal_ols_slope_15s(c1_o2, win=4)
                down1m = np.clip(np.maximum(0.0, -sl1m) / 1.5, 0.0, 5.0) * slope_valid
                accel2m = np.zeros_like(sl2m)
                if lag > 0:
                    accel2m[lag:] = -(sl2m[lag:] - sl2m[:-lag])
                accel2m = np.clip(accel2m / 1.0, -5.0, 5.0) * slope_valid
                chans.extend([down1m, accel2m])
        else:
            c1_sl1m = np.zeros_like(c1_o2)
            if lag > 0:
                c1_sl1m[lag:] = c1_o2[lag:] - c1_o2[:-lag]
            chans.extend([
                np.clip((c1_o2 - c1_o2.mean()) / 1.0, -5.0, 5.0),
                np.clip((c1_o2 - c1_o2[-1]) / 1.0, -5.0, 5.0),
                np.clip(c1_sl1m / 1.0, -5.0, 5.0),
            ])

            if gmode != "c1_only":
                fjl_sl1m = np.zeros_like(fjl_o2)
                z_co_f = np.log1p(np.clip(co_raw, 0.0, 30000.0)).astype(np.float32)
                co_sl1m = np.zeros_like(z_co_f)
                if lag > 0:
                    fjl_sl1m[lag:] = fjl_o2[lag:] - fjl_o2[:-lag]
                    co_sl1m[lag:] = z_co_f[lag:] - z_co_f[:-lag]
                chans.extend([
                    np.clip((fjl_o2 - fjl_o2.mean()) / 1.0, -5.0, 5.0),
                    np.clip(fjl_sl1m / 1.0, -5.0, 5.0),
                    np.clip((z_co_f - z_co_f.mean()) / 1.5, -5.0, 5.0),
                    np.clip(co_sl1m / 1.5, -5.0, 5.0),
                ])

    exog_feat = np.stack(chans, axis=-1).astype(np.float32)

    recent_len = min(60, l_steps)
    inv_t = 1.0 / max(cfg.temperature_scale_c, 1.0)
    state_extra = np.array(
        [
            float((ex[-1, 0] - 380.0) / 50.0),
            float(ex[-1, 1] / 20.0),
            float((ex[-1, 2] - 60.0) / 25.0),
            float(np.std(t[-recent_len:]) / 25.0),
            float(np.clip((t[-1] - sp[-1]) * inv_t, -4.0, 4.0)),
        ],
        dtype=np.float32,
    )
    return exog_feat, state_extra


__all__ = [
    "CausalDilatedTCNBlock",
    "ConditionalGMMIVLoss",
    "ControlOrientedForecaster",
    "EXOG_V8_CLIP_BOUNDS",
    "ForecastConfig",
    "FourierDilatedConvDecoder",
    "GAS_EXOG_CLIP_BOUNDS",
    "JointMultiVarPatchEncoder",
    "LADDER_HOT_TC_COLS",
    "MultiScaleDilatedResBlock",
    "StateAdaptiveCoalFOPDT",
    "V8TrajectoryLoss",
    "aggregate_healthy_ladder_temps",
    "base_metrics",
    "build_coal_features",
    "build_dmc_first_move_gain",
    "build_exogenous_and_balance_features_v8",
    "build_inflight_tail_kernel",
    "build_multi_lag_step_basis_bank",
    "build_temp_features_v8",
    "calibrate_controller_scale",
    "causal_clean_o2",
    "causal_clean_o2_hysteresis",
    "causal_hilbert_phase",
    "causal_linear_step_convolution",
    "causal_phase_tensor",
    "clip_exogenous_matrix_v8",
    "coal_recent_stats",
    "evaluate_controller_fit",
    "evaluate_sp_step_subset",
    "find_turns",
    "fit_steady_state_heat_balance",
    "kpi_metrics",
    "load_v8_state_dict",
    "match_turns_one_to_one",
    "num_patches",
    "pinball_quantile_loss",
    "quantile_coverage_metrics",
    "simulate_known_closed_loop_rollout",
    "simulate_known_closed_loop_rollout_torch",
    "virtual_step_check",
]
