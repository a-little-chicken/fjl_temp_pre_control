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

    # --- 3. 状态自适应多基阶跃响应序列参数 ---
    gain_low: float = 10.0                 # 状态自适应稳态增益下限 ℃/(t/h)
    gain_high: float = 20.0                # 状态自适应稳态增益上限 ℃/(t/h)
    tau_low: float = 110.0                 # 多基阶跃时间常数下界（秒）
    tau_high: float = 280.0                # 多基阶跃时间常数上界（秒）
    state_logit_scale: float = 1.0         # 状态调度网络 Logit 缩放系数

    # --- 4. 物理量纲归一化与因果特征窗口 ---
    temperature_scale_c: float = 50.0      # 温度特征缩放尺度（℃）
    coal_mean_tph: float = 10.0            # 尾煤流量训练集均值（t/h）
    coal_scale_tph: float = 5.0            # 尾煤流量训练集标准差（t/h）
    coal_mean_window: int = 120            # 尾煤 30min (120步) 因果滚动均值窗口
    coal_std_window: int = 20              # 尾煤 5min (20步) 因果滚动标准差窗口
    sat_low_tph: float = 5.0               # 尾煤低负荷触底阈值（t/h）
    sat_low_max_steps: int = 12            # 尾煤持续触底饱和计时上限（12 步 = 3min）

    # --- 5. 外生热平衡、起点门控与物理给煤机限幅 ---
    use_exogenous: bool = True             # 是否启用防漂移 26 通道外生+热平衡特征流
    exog_channels: int = 26                # 外生流通道数（含抗断偶阶梯炉聚合特征）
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """构造 V8 多滞后-多时间常数 6-基归一化二阶 S 型阶跃响应矩阵与对应时间常数向量：
    - 涵盖 dead_steps=1（15s 滞后，tau ∈ {110s, 180s, 270s}）与
      dead_steps=2（30s 滞后，tau ∈ {120s, 190s, 280s}）共 6 档基函数；
    - 每条基严格满足 r_b(0) = 0.0（保证闭环滚动无代数环）、单调递增且 r_b(H-1) = 1.0。

    计算公式（二阶 Erlang S 型曲线）：
        t_sec(m) = max(0, (m - dead_steps + 1) * dt),   tau2 = 0.85 * tau_s
        r_b(m) = (1 - (1 + t_sec/tau2) * exp(-t_sec/tau2)) / r_raw(H-1)
    返回 `(basis_bank [6, H], basis_taus [6])`。
    """
    specs = (
        (1, 110.0),
        (1, 180.0),
        (1, 270.0),
        (2, 120.0),
        (2, 190.0),
        (2, 280.0),
    )
    m = torch.arange(horizon_steps, dtype=torch.float32)
    rows = []
    taus = []
    for dead_steps, tau_s in specs:
        t_sec = torch.clamp((m - float(dead_steps) + 1.0) * dt_seconds, min=0.0)
        tau2 = max(float(tau_s) * 0.85, 1.0)
        x = t_sec / tau2
        r = 1.0 - (1.0 + x) * torch.exp(-x)
        r = r / r[-1].clamp(min=1e-6)
        rows.append(r)
        taus.append(float(tau_s))
    return torch.stack(rows, dim=0), torch.tensor(taus, dtype=torch.float32)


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
    """V8 状态自适应 6-基阶跃响应生成器与严格线性卷积模块：
    - 由全局状态上下文与慢变工况特征实时调制稳态增益 `K_t ∈ [gain_low, gain_high]` 与
      6 基凸组合权重 `w_basis ∈ Δ^5`，输出严格单调、零代数环的 60 步阶跃响应 `step_response_full`；
    - 内含中心锚定 + 15% 边距二次排斥 + Logit L2 + 基权重 KL 熵四重防坍塌正则。
    """

    def __init__(self, cfg: ForecastConfig):
        super().__init__()
        self.cfg = cfg
        multi_bank, multi_taus = build_multi_lag_step_basis_bank(
            horizon_steps=cfg.horizon_steps,
            dt_seconds=cfg.dt_seconds,
        )
        self.register_buffer("multi_basis_bank", multi_bank)  # [6, H]
        self.register_buffer("multi_basis_taus", multi_taus)  # [6]

        sched_in_dim = cfg.d_model + 2 + (cfg.state_extra_dim if cfg.use_exogenous else 0)
        self.scheduler = nn.Sequential(
            nn.Linear(sched_in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 7),  # 1 维增益 logit + 6 维阶跃基权重 logits
        )
        nn.init.normal_(self.scheduler[2].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.scheduler[2].bias)

    def _params_and_basis(
        self,
        context: torch.Tensor,
        coal_recent_mean: torch.Tensor,
        coal_recent_std: torch.Tensor,
        state_extra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """根据工况特征计算 `(K_t, tau_t, raw_logits, w_basis)`。

        公式:
            K_t = 0.5*(K_lo + K_hi) + 0.5*(K_hi - K_lo) * tanh(scale * z_0)
            w_basis = softmax(scale * z_{1:6}),   tau_t = sum_m w_{basis,m} * tau_m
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
        raw_logits = self.scheduler(torch.cat(feats, dim=-1))  # [B, 7]

        cfg = self.cfg
        scaled = cfg.state_logit_scale * raw_logits
        k_center = 0.5 * (cfg.gain_low + cfg.gain_high)
        k_half = 0.5 * (cfg.gain_high - cfg.gain_low)
        k_t = (k_center + k_half * torch.tanh(scaled[:, 0])).clamp(cfg.gain_low, cfg.gain_high)
        w_basis = F.softmax(scaled[:, 1:], dim=-1)  # [B, 6]
        tau_t = torch.matmul(w_basis, self.multi_basis_taus.to(k_t.dtype))
        return k_t, tau_t, raw_logits, w_basis

    def params(
        self,
        context: torch.Tensor,
        coal_recent_mean: torch.Tensor,
        coal_recent_std: torch.Tensor,
        state_extra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """生成状态自适应总增益 `K_t`、等效时间常数 `tau_t` 与一阶惯性系数 `alpha_t`。"""
        k_t, tau_t, _, _ = self._params_and_basis(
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
        k_t, tau_t, _, w_basis = self._params_and_basis(
            context, coal_recent_mean, coal_recent_std, state_extra=state_extra
        )
        step_seq_full = k_t[:, None] * torch.matmul(w_basis, self.multi_basis_bank.to(k_t.dtype))
        alpha_t = torch.exp(-self.cfg.dt_seconds / tau_t)
        return step_seq_full, k_t, tau_t, alpha_t

    def prior_loss(
        self,
        k_t: torch.Tensor,
        tau_t: torch.Tensor,
        raw_logits: torch.Tensor,
        basis_weights: torch.Tensor,
    ) -> torch.Tensor:
        """物理先验中心锚定 + 15% 边距排斥 + Logit L2 + 基权重 KL 熵防坍塌正则。

        公式:
            L_prior = ((K_t - K_ref)/K_ref)^2 + 0.25*bound(K_t)
                    + ((τ_t - 185)/185)^2 + 0.25*bound(τ_t)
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

        tau_ref = 185.0
        tau_anchor = ((tau_t - tau_ref) / tau_ref).square().mean()
        t_margin = 0.15 * (280.0 - 110.0)
        t_bound = (
            F.relu(110.0 + t_margin - tau_t).square()
            + F.relu(tau_t - (280.0 - t_margin)).square()
        ).mean() / (t_margin ** 2)

        n_b = float(basis_weights.shape[-1])
        kl_uniform = (
            basis_weights * (torch.log(basis_weights.clamp(min=1e-6)) + math.log(n_b))
        ).sum(dim=-1).mean()
        return (
            k_anchor
            + 0.25 * k_bound
            + tau_anchor
            + 0.25 * t_bound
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
    ) -> dict[str, torch.Tensor]:
        """合成实时阶跃序列并计算未来受迫响应 `forced_delta_c`。"""
        if candidate_future_coal.ndim != 2:
            raise ValueError("candidate_future_coal 形状应为 [batch, horizon]")
        if current_coal.ndim == 1:
            current_coal = current_coal[:, None]
        if not (torch.isfinite(candidate_future_coal).all() and torch.isfinite(current_coal).all()):
            raise ValueError("煤量输入必须有限")

        k_t, tau_t, raw_logits, w_basis = self._params_and_basis(
            context, coal_recent_mean, coal_recent_std, state_extra=state_extra
        )
        step_seq_full = k_t[:, None] * torch.matmul(w_basis, self.multi_basis_bank.to(k_t.dtype))
        delta_u = candidate_future_coal - current_coal
        forced_delta = causal_linear_step_convolution(delta_u, step_seq_full)

        return {
            "forced_delta_c": forced_delta,
            "step_response_full": step_seq_full,
            "k_t": k_t,
            "tau_t": tau_t,
            "prior_loss": self.prior_loss(k_t, tau_t, raw_logits, w_basis),
        }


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


class FourierDilatedConvDecoder(nn.Module):
    """连续傅里叶 Query + 工作点条件注入 + OLS 去趋势条件阻尼 FFT 先验 + replicate 空洞残差解码器，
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

        self.query_pos_proj = nn.Linear(10, cfg.d_model)
        self.recent_kinematics_proj = nn.Linear(3, cfg.d_model)
        self.op_point_proj = nn.Linear(2, cfg.d_model)
        nn.init.zeros_(self.op_point_proj.weight)
        nn.init.zeros_(self.op_point_proj.bias)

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
        """从过去 60min 温度序列做 OLS 线性去趋势并提取 10~30min 主周期谐波外推先验：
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
        x_for_fft = x_centered - slope * n_c[None, :]

        spec = torch.fft.rfft(x_for_fft, n=n_hist, dim=1)
        max_bin = spec.shape[1] - 1
        valid_bins = [k for k in (2, 3, 4, 5, 6) if k <= max_bin]
        if not valid_bins:
            return torch.zeros(x.shape[0], h, device=x.device, dtype=temp_hist.dtype)

        k_bins = torch.tensor(valid_bins, device=x.device, dtype=torch.long)
        spec_band = torch.index_select(spec, dim=1, index=k_bins)
        t_idx = torch.arange(n_hist - 1, n_hist + h, device=x.device, dtype=torch.float32)
        angles = 2.0 * np.pi * k_bins[:, None].float() * t_idx[None, :] / float(n_hist)
        wave_all = (2.0 / float(n_hist)) * (
            torch.matmul(spec_band.real, torch.cos(angles))
            - torch.matmul(spec_band.imag, torch.sin(angles))
        )
        wave_fut = wave_all[:, 1:] - wave_all[:, 0:1]

        if n_hist >= 80:
            recent_len = min(60, max(16, n_hist // 4))
            early_std = x_for_fft[:, : n_hist - recent_len].std(dim=1, keepdim=True)
            recent_std = x_for_fft[:, -recent_len:].std(dim=1, keepdim=True)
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """执行空洞残差解码并输出严格非交叉 `(free_delta_c, lower_spread_c, upper_spread_c)`。

        公式:
            free = (raw_0 + scale * wave_prior) * temp_scale * origin_gate
            spread_lo/hi = softplus(raw_1/2) * (0.5 * temp_scale) * origin_gate >= 0
        """
        h = decoded_seq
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
)


def load_v8_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """加载 V8 模型权重，兼容早期归档中已废弃且不参与计算的冗余缓存键。"""
    filtered = {
        k: v
        for k, v in state_dict.items()
        if not (k == "query" or k.startswith(_LEGACY_ARCHIVE_KEY_PREFIXES[1:]))
    }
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
            decoded, self.origin_gate, temp_hist=temp_hist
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
            "prior_loss": forced["prior_loss"],
        }


# ===========================================================================
# Section 5: 严格因果特征工程与抗断偶阶梯炉聚合器
# ===========================================================================

def causal_hilbert_phase(t_hist: np.ndarray, cfg: ForecastConfig) -> np.ndarray:
    """因果希尔伯特正交相位提取：返回 `[history_steps, 2]` 的归一化 `(in_phase, quadrature)`。"""
    t = np.asarray(t_hist, dtype=np.float32)
    if t.shape != (cfg.history_steps,):
        raise ValueError("温度历史长度不匹配")
    alpha_fast = 2.0 / (min(8, cfg.history_steps) + 1.0)
    alpha_slow = 2.0 / (min(48, cfg.history_steps) + 1.0)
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
    """构造 V8 5 通道因果温度+控制误差特征 `[rel, dt1, dt2, (T-SP)/50, (T-mean_60m)/50]`。"""
    t = np.asarray(t_hist, dtype=np.float32)
    sp = np.nan_to_num(np.asarray(sp_hist, dtype=np.float32), nan=900.0, posinf=1050.0, neginf=750.0)
    if t.shape != (cfg.history_steps,) or sp.shape != (cfg.history_steps,):
        raise ValueError("温度或设定值历史长度不匹配")
    inv_scale = 1.0 / max(cfg.temperature_scale_c, 1.0)
    rel = (t - t[-1]) * inv_scale
    dt1 = np.zeros_like(t)
    dt1[1:] = np.diff(t) * inv_scale
    dt2 = np.zeros_like(t)
    dt2[1:] = np.diff(dt1)
    t_sp = np.clip((t - sp) * inv_scale, -6.0, 6.0)
    t_mean_rel = np.clip((t - float(t.mean())) * inv_scale, -6.0, 6.0)
    return np.stack([rel, dt1, dt2, t_sp, t_mean_rel], axis=-1).astype(np.float32)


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
        float((u_hist[-cfg.coal_std_window :] - cfg.coal_mean_tph).std() / cfg.coal_scale_tph),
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


def clip_exogenous_matrix_v8(raw_exog: np.ndarray) -> np.ndarray:
    """对 9 列 V8 原始外生热工测点执行物理合理区间限幅（`[L, 9]`）。"""
    arr = np.asarray(raw_exog, dtype=np.float32)
    n_cols = len(EXOG_V8_CLIP_BOUNDS)
    if arr.ndim != 2 or arr.shape[1] != n_cols:
        raise ValueError(f"raw_exog 形状应为 [N, {n_cols}]")
    out = arr.copy()
    for col_idx, (lo, hi) in enumerate(EXOG_V8_CLIP_BOUNDS):
        col = np.nan_to_num(out[:, col_idx], nan=0.5 * (lo + hi), posinf=hi, neginf=lo)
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
    """构造 V8 防漂移 26 维外生+热平衡特征 `[L, 26]` 与 5 维慢变负荷态 `state_extra` `[5]`：
    - 通道 0~1: 稳态净超额煤量 `(u - u_eq)/scale` 与稳态基准变化 `(u_eq - u_eq[-1])/scale`；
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

    b0, b_kf, b_af = cfg.heat_balance_beta
    u_eq = (b0 + b_kf * ex[:, 0] + b_af * ex[:, 1]).astype(np.float32)
    inv_coal = 1.0 / max(cfg.coal_scale_tph, 1.0)
    chans: list[np.ndarray] = [
        np.clip((u - u_eq) * inv_coal, -6.0, 6.0),
        np.clip((u_eq - u_eq[-1]) * inv_coal, -6.0, 6.0),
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
    "build_multi_lag_step_basis_bank",
    "build_temp_features_v8",
    "calibrate_controller_scale",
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
