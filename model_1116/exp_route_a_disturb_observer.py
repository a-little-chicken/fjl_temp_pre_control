"""路线 A：热力学扰动观测器 + 纯热扰动空间预测模型与训练脚本。

第一性原理核心思想：
1. 物理诊断证实：原始分解炉温度因受旧控制器反相负反馈拉扯，15~20min 自相关仅 0.058；
   而用能量守恒逆模型剥离尾煤强迫响应后，纯热扰动轨迹 d_temp(t) 的 5~20min 自相关高达 0.42~0.64（提升 5~7 倍）。
2. 本脚本构建严格因果热力学扰动观测器，在历史 60min 实时剥离出控制器无关的纯热扰动通道
   [d_temp, dd_temp, d_power, ma_diff, rolling_std, trend]，并在纯热扰动空间进行 17-周期匹配谐波外推
   与多尺度 TCN-Transformer 序列预测。
3. 训练采用“纯扰动空间无混杂监督（全样本，免疫手动干预污染） + 全自动样本可微动态限幅闭环对齐”双重目标，
   复用 train_control_forecast.py 的 load_data / evaluate / _save_validation_npz，确保与 V8.2/V8.3 100% 同标尺公平对比。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from control_forecast import (
    ForecastConfig,
    MultiScaleDilatedResBlock,
    StateAdaptiveCoalFOPDT,
    _build_matched_harmonic_bank,
)
from loss_and_metrics import (
    ConditionalGMMIVLoss,
    V8TrajectoryLoss,
    pinball_quantile_loss,
    simulate_known_closed_loop_rollout_torch,
)
from train_control_forecast import (
    C_COAL,
    C_EXOG_V8,
    C_TEMP_V8,
    SEED,
    SPStepDataset,
    WindowDataset,
    _save_validation_npz,
    evaluate,
    load_data,
)


def set_seed(seed: int) -> None:
    """固定随机种子，确保实验可复现。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CausalThermalDisturbanceObserver(nn.Module):
    """严格因果热力学扰动观测器（零可学习参数，支持 Step B 辨识后的 12-基脉冲响应核反哺更新）。

    公式:
      h_obs[m]   = sum_{j=1}^{12} w_j * (s_j[m] - s_j[m-1]),   s_j[m] = 1 - exp(-max(0, m*dt - theta_j)/tau_j)
      T_coal(s)  = K_obs * sum_{m=0}^{119} h_obs[m] * u_rel(s - m)
      d_temp(s)  = (T_rel(s) - T_coal(s)) - (T_rel(t0) - T_coal(t0))
      d_power(s) = d_temp(s) + tau_obs * dT/dt(s) - K_obs * u_rel(s - round(dead_obs/dt))
    物理单位: 温度 ℃，尾煤 t/h，时间 s（每步 dt = 15s）。
    """

    def __init__(
        self,
        dt_s: float = 15.0,
        k0_c_per_tph: float = 15.0,
        tau0_s: float = 200.0,
        delay_steps: int = 2,
        temp_scale_c: float = 15.0,
        coal_scale_tph: float = 4.0,
    ):
        super().__init__()
        self.dt_s = float(dt_s)
        self.k_len = 120  # 30 分钟核长已覆盖 9*tau0 (>99.98% 稳态)
        self.temp_scale_c = float(temp_scale_c)
        self.coal_scale_tph = float(coal_scale_tph)

        # 注册为 buffer 以便 Step B 反哺更新后自动随 checkpoint 持久化
        self.register_buffer("k_obs", torch.tensor(float(k0_c_per_tph), dtype=torch.float32))
        self.register_buffer("tau_obs", torch.tensor(float(tau0_s), dtype=torch.float32))
        self.register_buffer("dead_s_obs", torch.tensor(float(delay_steps) * self.dt_s, dtype=torch.float32))
        self.register_buffer("kernel_has_delay", torch.tensor(1, dtype=torch.int64))

        # 构造初始单基脉冲响应核（已内置纯滞后 delay_steps * dt_s，与 12-基反哺接口统一）
        init_kernel = self._build_single_fopdt_impulse(float(tau0_s), float(delay_steps) * self.dt_s)
        self.register_buffer("fopdt_kernel_rev", init_kernel.flip(0).view(1, 1, self.k_len))

    def _build_single_fopdt_impulse(self, tau_s: float, dead_s: float) -> torch.Tensor:
        """构造长度为 k_len 的离散归一化 FOPDT 脉冲响应核（含纯滞后 dead_s）。"""
        # 公式: s[m] = 1 - exp(-max(0, (m+1)*dt - dead_s) / tau_s), h[m] = s[m] - s[m-1]
        t_grid = torch.arange(1, self.k_len + 1, dtype=torch.float64) * self.dt_s
        eff_t = torch.clamp(t_grid - float(dead_s), min=0.0)
        step_resp = 1.0 - torch.exp(-eff_t / max(float(tau_s), 1.0))
        prev_step = F.pad(step_resp[:-1], (1, 0), value=0.0)
        imp = (step_resp - prev_step).to(torch.float32)
        return imp / imp.sum().clamp_min(1e-6)

    @torch.no_grad()
    def update_from_identified_plant(
        self,
        k_mean: float,
        tau_mean: float,
        dead_s_mean: float,
        w_basis_mean: torch.Tensor,
        basis_deads_s: torch.Tensor,
        basis_taus_s: torch.Tensor,
    ) -> None:
        """将 Step B 闭环 GMM-IV 辨识出的 12-基物理响应核反哺同步至前端扰动观测器。

        公式:
          h_obs[m] = sum_{j=1}^{12} w_j * h_j[m],   K_obs <- k_mean,  tau_obs <- tau_mean,  dead_s_obs <- dead_s_mean
        """
        device = self.fopdt_kernel_rev.device
        w = w_basis_mean.detach().to(device="cpu", dtype=torch.float64)
        w = w / w.sum().clamp_min(1e-8)
        deads = basis_deads_s.detach().to(device="cpu", dtype=torch.float64)
        taus = basis_taus_s.detach().to(device="cpu", dtype=torch.float64)

        t_grid = torch.arange(1, self.k_len + 1, dtype=torch.float64) * self.dt_s  # [k_len]
        # 广播计算 12 个基函数的离散脉冲响应 [12, k_len]
        eff_t = torch.clamp(t_grid[None, :] - deads[:, None], min=0.0)
        step_bank = 1.0 - torch.exp(-eff_t / torch.clamp(taus[:, None], min=1.0))
        prev_bank = F.pad(step_bank[:, :-1], (1, 0), value=0.0)
        imp_bank = step_bank - prev_bank  # [12, k_len]

        # 凸组合得到与后端 S_phi 100% 同构的 12-基离散脉冲响应核
        imp_mix = torch.matmul(w, imp_bank).to(torch.float32)
        imp_mix = imp_mix / imp_mix.sum().clamp_min(1e-6)

        self.fopdt_kernel_rev.copy_(imp_mix.flip(0).view(1, 1, self.k_len).to(device))
        self.k_obs.fill_(float(k_mean))
        self.tau_obs.fill_(float(tau_mean))
        self.dead_s_obs.fill_(float(dead_s_mean))
        self.kernel_has_delay.fill_(1)

    def forward(
        self,
        temp_hist: torch.Tensor,
        coal_hist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """从标准化历史温度/煤量张量中因果剥离纯热扰动特征。

        参数:
            temp_hist: [B, L, C_temp]，通道 0 为 (T(s)-T(t0))/temp_scale_c
            coal_hist: [B, L, C_coal]，通道 0 为 (u(s)-u(t0))/coal_scale_tph
        返回:
            disturb_feats: [B, L, 6] 归一化纯热扰动多尺度特征
            d_temp_c     : [B, L]    纯热扰动等效温度轨迹 (℃)，锚定末步 = 0
            regime_amp   : [B, 2]    近期 15min / 30min 纯热扰动波动强度 (℃ / 30)
        """
        t_rel = temp_hist[:, :, 0] * self.temp_scale_c  # [B, L] (℃)
        u_rel = coal_hist[:, :, 0] * self.coal_scale_tph  # [B, L] (t/h)

        k_obs = self.k_obs.to(dtype=u_rel.dtype)
        tau_obs = self.tau_obs.to(dtype=u_rel.dtype)
        delay_steps = max(0, int(round(float(self.dead_s_obs.item()) / self.dt_s)))
        if delay_steps > 0:
            u_del = F.pad(u_rel[:, :-delay_steps], (delay_steps, 0), mode="replicate")
        else:
            u_del = u_rel

        # 1. 因果 FOPDT 脉冲卷积计算尾煤历史强迫温升 T_coal(s) [B, L]
        # 若 kernel_has_delay==1（新版 12-基内置滞后核），直接卷积 u_rel；否则兼容旧版核卷积 u_del
        u_conv_in = u_rel if int(self.kernel_has_delay.item()) == 1 else u_del
        u_padded = F.pad(u_conv_in.unsqueeze(1), (self.k_len - 1, 0), mode="replicate")
        t_coal = F.conv1d(u_padded, self.fopdt_kernel_rev.to(dtype=u_rel.dtype))[:, 0, :] * k_obs

        # 2. 剥离尾煤后的纯热扰动等效温度轨迹（锚定预测原点 t0 为 0）
        raw_d = t_rel - t_coal
        d_temp_c = raw_d - raw_d[:, -1:]  # [B, L] (℃)

        # 3. 瞬时纯热扰动功率等效温升 d_power (同步使用反哺后的 k_obs, tau_obs, delay_steps)
        t_prev = F.pad(t_rel[:, :-3], (3, 0), mode="replicate")
        dt_dt = (t_rel - t_prev) / (3.0 * self.dt_s)  # ℃/s
        d_power_c = d_temp_c + tau_obs * dt_dt - k_obs * u_del  # [B, L] (℃)

        # 5. 多尺度纯扰动斜率与滚动均值差（严格因果）
        d_prev1 = F.pad(d_temp_c[:, :-1], (1, 0), mode="replicate")
        d_diff1 = d_temp_c - d_prev1  # 15s 变化率
        d_prev4 = F.pad(d_temp_c[:, :-4], (4, 0), mode="replicate")
        d_diff4 = d_temp_c - d_prev4  # 1min 变化率
        d_prev12 = F.pad(d_temp_c[:, :-12], (12, 0), mode="replicate")
        d_diff12 = d_temp_c - d_prev12  # 3min 变化率

        # 近期 15min(60步) 与 30min(120步) 因果滚动均值偏移
        ma60 = F.avg_pool1d(F.pad(d_temp_c.unsqueeze(1), (59, 0), mode="replicate"), kernel_size=60, stride=1)[:, 0, :]
        d_vs_ma60 = d_temp_c - ma60

        # 归一化拼接 [B, L, 6]
        disturb_feats = torch.stack(
            [
                (d_temp_c / 30.0).clamp(-6.0, 6.0),
                (d_power_c / 45.0).clamp(-6.0, 6.0),
                (d_diff1 / 4.0).clamp(-6.0, 6.0),
                (d_diff4 / 8.0).clamp(-6.0, 6.0),
                (d_diff12 / 15.0).clamp(-6.0, 6.0),
                (d_vs_ma60 / 30.0).clamp(-6.0, 6.0),
            ],
            dim=-1,
        )

        # 近期 15min / 30min 扰动波动强度，用于工况门控
        std_15m = d_temp_c[:, -60:].std(dim=1) / 30.0
        std_30m = d_temp_c[:, -120:].std(dim=1) / 30.0
        regime_amp = torch.stack([std_15m.clamp(0.0, 4.0), std_30m.clamp(0.0, 4.0)], dim=-1)  # [B, 2]
        return disturb_feats, d_temp_c, regime_amp


class DisturbanceHarmonicPrior(nn.Module):
    """在控制器无关的纯热扰动空间执行 17-周期匹配谐波外推，并按近期扰动幅值自适应门控阻尼。"""

    def __init__(self, history_steps: int = 240, horizon_steps: int = 60, n_harmonics: int = 17):
        super().__init__()
        self.history_steps = history_steps
        self.horizon_steps = horizon_steps
        t_hist = torch.arange(history_steps, dtype=torch.float32)
        t_mean = t_hist.mean()
        t_centered = t_hist - t_mean
        t_var = (t_centered ** 2).sum().clamp_min(1.0)
        self.register_buffer("t_centered", t_centered)
        self.register_buffer("t_var", t_var)

        a_bank, phi_fut = _build_matched_harmonic_bank(
            history_steps=history_steps,
            horizon_steps=horizon_steps,
            n_periods=n_harmonics,
        )
        self.register_buffer("a_bank", a_bank)    # [M, 2, L]
        self.register_buffer("phi_fut", phi_fut)  # [M, 2, H]
        self.register_buffer("h_norm", torch.linspace(0.0, 1.0, horizon_steps))

    def encode_context(
        self,
        temp_hist: torch.Tensor,
        coal_hist: torch.Tensor,
        exog_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """编码历史特征并返回全局上下文 context [B, D]（供 virtual_step_check 复用）。"""
        disturb_feats, _, _ = self.observer(temp_hist, coal_hist)
        parts = [disturb_feats, temp_hist]
        if self.use_exogenous and exog_hist is not None:
            parts.append(exog_hist)
        x_in = torch.cat(parts, dim=-1).transpose(1, 2)
        h = self.in_proj(F.pad(x_in, (2, 0), mode="replicate"))
        for conv, norm, d in zip(self.tcn_blocks, self.tcn_norms, (1, 2, 4, 8)):
            h = h + F.gelu(norm(conv(F.pad(h, (2 * d, 0), mode="replicate"))))
        tokens = self.patch_proj(h).transpose(1, 2) + self.pos_emb
        mem = self.transformer(tokens)
        return self.ctx_norm(0.6 * mem[:, -1, :] + 0.4 * mem.mean(dim=1))

    def forward(
        self,
        d_temp_c: torch.Tensor,
        gate: torch.Tensor,
        damp_rate: torch.Tensor,
    ) -> torch.Tensor:
        """从纯热扰动历史 d_temp_c [B, L] 外推未来 H 步周期先验 [B, H] (℃)。"""
        y = d_temp_c.to(torch.float32)
        y_mean = y.mean(dim=1, keepdim=True)
        slope = ((y - y_mean) * self.t_centered[None, :]).sum(dim=1, keepdim=True) / self.t_var
        y_detrend = (y - y_mean) - slope * self.t_centered[None, :]  # [B, L]

        # 单频匹配滤波 + 谱共振 Softmax 融合（防止多频联合最小二乘发散）
        coeffs = torch.einsum("bl,mcl->bmc", y_detrend, self.a_bank)  # [B, M, 2]
        amp2 = coeffs.square().sum(dim=-1)  # [B, M]
        w_spec = F.softmax(amp2 / (amp2.mean(dim=-1, keepdim=True) + 1e-4) * 2.0, dim=-1)  # [B, M]
        fut_modes = torch.einsum("bmc,mch->bmh", coeffs, self.phi_fut)  # [B, M, H]
        fut_raw = (w_spec[:, :, None] * fut_modes).sum(dim=1)  # [B, H]，τ=0 处严格为 0
        decay = torch.exp(-damp_rate * self.h_norm[None, :])
        prior = fut_raw * decay * gate
        return prior.to(d_temp_c.dtype)


class RouteADisturbanceObserverForecaster(nn.Module):
    """路线 A 主模型：热力学扰动观测器 + 纯热扰动空间编码解码 + 状态自适应 FOPDT 强迫响应。

    完全兼容 ControlOrientedForecaster.forward 接口，便于零改造接入现有闭环评估与 100 样本配对模板。
    """

    def __init__(self, cfg: ForecastConfig, c_temp: int = C_TEMP_V8, c_coal: int = C_COAL, c_exog: int = C_EXOG_V8):
        super().__init__()
        self.cfg = cfg
        self.use_exogenous = bool(cfg.use_exogenous)
        self.c_exog = int(c_exog)
        self.d_model = int(cfg.d_model)

        self.observer = CausalThermalDisturbanceObserver(
            dt_s=float(getattr(cfg, "step_seconds", 15.0)),
            k0_c_per_tph=float(getattr(cfg, "prior_gain_c_per_tph", 15.0)),
            tau0_s=float(getattr(cfg, "prior_tau_s", 200.0)),
            delay_steps=2,
            temp_scale_c=cfg.temperature_scale_c,
            coal_scale_tph=cfg.coal_scale_tph,
        )
        self.coal_response = StateAdaptiveCoalFOPDT(cfg)

        # 多尺度细粒度因果卷积（保留高频热脉冲） + 4步=1min Patch 投影（比 V8 的 2min 更细）
        in_ch = 6 + c_temp + (c_exog if self.use_exogenous else 0)
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_ch, self.d_model, kernel_size=3, padding=0),
            nn.GELU(),
        )
        # 因果扩张残差块（d=1, 2, 4, 8）
        self.tcn_blocks = nn.ModuleList([
            nn.Conv1d(self.d_model, self.d_model, kernel_size=3, dilation=d, padding=0)
            for d in (1, 2, 4, 8)
        ])
        self.tcn_norms = nn.ModuleList([nn.GroupNorm(4, self.d_model) for _ in range(4)])

        # 4步(1分钟) 步幅池化成 60 个 token 进入 2 层 Transformer
        self.patch_proj = nn.Conv1d(self.d_model, self.d_model, kernel_size=4, stride=4)
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.history_steps // 4, self.d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=self.d_model * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.ctx_norm = nn.LayerNorm(self.d_model)

        # 未来 60 步解码查询 + 交叉注意力 + 边界复制空洞残差头
        self.fut_pos = nn.Parameter(torch.randn(1, cfg.horizon_steps, self.d_model) * 0.02)
        self.query_cond = nn.Linear(self.d_model + 4, self.d_model)  # context + [op_point(2), regime_amp(2)]
        self.cross_attn = nn.MultiheadAttention(self.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(self.d_model)
        self.dec_blocks = nn.ModuleList([
            MultiScaleDilatedResBlock(self.d_model, dropout=cfg.dropout)
            for _ in range(3)
        ])

        # 纯热扰动空间谐波先验 + 工况自适应门控
        self.harmonic_prior = DisturbanceHarmonicPrior(cfg.history_steps, cfg.horizon_steps, n_harmonics=17)
        self.harm_gate_net = nn.Sequential(
            nn.Linear(self.d_model + 2, 32),
            nn.GELU(),
            nn.Linear(32, 2),  # [gate_logit, damp_raw]
        )

        # 输出头：纯热扰动残差 + 独立非交叉分位数带宽
        self.disturb_head = nn.Linear(self.d_model, 1)
        self.spread_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 2),
        )

        steps = torch.arange(1, cfg.horizon_steps + 1, dtype=torch.float32)
        origin_gate = 1.0 - torch.exp(-steps / max(cfg.origin_ramp_steps, 1e-3))
        self.register_buffer("origin_gate", origin_gate.view(1, -1))

    def encode_context(
        self,
        temp_hist: torch.Tensor,
        coal_hist: torch.Tensor,
        exog_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """编码历史特征并返回全局上下文 context [B, D]（供 virtual_step_check 复用）。"""
        disturb_feats, _, _ = self.observer(temp_hist, coal_hist)
        parts = [disturb_feats, temp_hist]
        if self.use_exogenous and exog_hist is not None:
            parts.append(exog_hist)
        x_in = torch.cat(parts, dim=-1).transpose(1, 2)
        h = self.in_proj(F.pad(x_in, (2, 0), mode="replicate"))
        for conv, norm, d in zip(self.tcn_blocks, self.tcn_norms, (1, 2, 4, 8)):
            h = h + F.gelu(norm(conv(F.pad(h, (2 * d, 0), mode="replicate"))))
        tokens = self.patch_proj(h).transpose(1, 2) + self.pos_emb
        mem = self.transformer(tokens)
        return self.ctx_norm(0.6 * mem[:, -1, :] + 0.4 * mem.mean(dim=1))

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
        bsz = temp_hist.shape[0]
        # 1. 因果热力学观测器：剥离纯热扰动特征与轨迹
        disturb_feats, d_temp_c, regime_amp = self.observer(temp_hist, coal_hist)

        # 2. 拼接多变量输入并经过因果 TCN + 1min Patch Transformer
        parts = [disturb_feats, temp_hist]
        if self.use_exogenous and exog_hist is not None:
            parts.append(exog_hist)
        x_in = torch.cat(parts, dim=-1).transpose(1, 2)  # [B, C, L]
        h = self.in_proj(F.pad(x_in, (2, 0), mode="replicate"))
        for conv, norm, d in zip(self.tcn_blocks, self.tcn_norms, (1, 2, 4, 8)):
            pad_l = 2 * d
            res = F.gelu(norm(conv(F.pad(h, (pad_l, 0), mode="replicate"))))
            h = h + res

        tokens = self.patch_proj(h).transpose(1, 2) + self.pos_emb  # [B, 60, D]
        mem = self.transformer(tokens)
        # 末步聚焦 + 全局均值池化
        context = self.ctx_norm(0.6 * mem[:, -1, :] + 0.4 * mem.mean(dim=1))  # [B, D]

        # 3. 状态自适应 FOPDT 强迫响应与历史在途煤量尾部响应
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
        inflight_delta_c = forced.get("inflight_delta_c", torch.zeros_like(forced_delta))

        # 4. 构建工作点 + 波动强度条件查询，解码未来 60 步纯热扰动轨迹
        if current_temp is not None and current_sp is not None:
            inv_s = 1.0 / max(self.cfg.temperature_scale_c, 1.0)
            ct = current_temp.reshape(-1).to(temp_hist.dtype)
            csp = current_sp.reshape(-1).to(temp_hist.dtype)
            op_pt = torch.stack([((ct - csp) * inv_s).clamp(-6.0, 6.0), ((ct - 900.0) * inv_s).clamp(-6.0, 6.0)], dim=-1)
        else:
            op_pt = torch.zeros(bsz, 2, device=temp_hist.device, dtype=temp_hist.dtype)

        cond = self.query_cond(torch.cat([context, op_pt, regime_amp], dim=-1))[:, None, :]  # [B, 1, D]
        q = self.fut_pos.expand(bsz, -1, -1) + cond
        a_out, _ = self.cross_attn(q, mem, mem, need_weights=False)
        dec = self.attn_norm(q + a_out)  # [B, H, D]
        for blk in self.dec_blocks:
            dec = blk(dec)

        # 5. 纯热扰动空间谐波先验 + 神经网络残差 -> 纯热扰动预测 delta_d_pred
        gate_raw = self.harm_gate_net(torch.cat([context, regime_amp], dim=-1))
        h_gate = torch.sigmoid(gate_raw[:, 0:1]) * 1.2
        h_damp = F.softplus(gate_raw[:, 1:2]) + 0.15
        d_prior = self.harmonic_prior(d_temp_c, h_gate, h_damp)
        d_resid = self.disturb_head(dec).squeeze(-1) * self.cfg.temperature_scale_c
        pure_disturb_pred = (d_prior + d_resid) * self.origin_gate  # [B, H] (℃)

        # 6. 物理合成自由轨迹: free = 纯热扰动预测 + 历史在途尾煤自然衰减
        free = pure_disturb_pred + inflight_delta_c.detach()

        # 7. 非交叉分位数带宽
        spreads = F.softplus(self.spread_head(dec)) * self.cfg.temperature_scale_c
        lower_spread = spreads[:, :, 0] * self.origin_gate
        upper_spread = spreads[:, :, 1] * self.origin_gate

        forced_used = forced_delta.detach() if detach_forced else forced_delta
        temperature_delta = free + forced_used
        return {
            "pure_disturb_pred_c": pure_disturb_pred,
            "inflight_delta_c": inflight_delta_c,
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
            "prior_loss": forced["prior_loss"],
        }


def route_a_disturbance_loss(pred_d: torch.Tensor, true_d: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """纯热扰动空间无混杂损失：逐点加权 SmoothL1 + 整段振幅对齐 + 水位均值对齐。"""
    w = weights.to(pred_d.dtype)[None, :]
    val = (F.smooth_l1_loss(pred_d, true_d, reduction="none", beta=8.0) * w).mean()
    # 防止纯扰动空间削峰：直接对齐窗口标准差与均值
    amp = F.smooth_l1_loss(pred_d.std(dim=1), true_d.std(dim=1), beta=4.0)
    lvl = F.smooth_l1_loss(pred_d.mean(dim=1), true_d.mean(dim=1), beta=4.0)
    return val + 0.45 * amp + 0.25 * lvl


def train_route_a(args: argparse.Namespace) -> dict:
    """运行路线 A 端到端训练与 Dev 验证（完全复用 V8 数据划分与评估标尺）。"""
    set_seed(SEED)
    device = torch.device(args.device)
    data = load_data(args.csv, stride=args.window_stride, d_model=args.d_model, n_layers=2)
    cfg = data["cfg"]
    ctrl_params = data["ctrl_params"]

    ds_kw = dict(
        exog_raw=data["exog_raw"],
        sp_arr=data["sp"],
        auto_arr=data["auto"],
        u_min_arr=data["u_min_arr"],
        u_max_arr=data["u_max_arr"],
    )
    train_ds = WindowDataset(data["temp"], data["coal"], data["times"], data["train_ids"], cfg, **ds_kw)
    val_ds = WindowDataset(data["temp"], data["coal"], data["times"], data["val_ids"], cfg, **ds_kw)
    train_sp_ds = SPStepDataset(
        data["temp"], data["coal"], data["times"], data["tr_sp_strict"], data["tr_dsp_strict"],
        cfg, iv_state_stats=data["iv_state_stats"], **ds_kw,
    )
    val_sp_strict_ds = SPStepDataset(
        data["temp"], data["coal"], data["times"], data["va_sp_strict"], data["va_dsp_strict"],
        cfg, iv_state_stats=data["iv_state_stats"], **ds_kw,
    )
    val_sp_loose_ds = SPStepDataset(
        data["temp"], data["coal"], data["times"], data["va_sp_loose"], data["va_dsp_loose"],
        cfg, iv_state_stats=data["iv_state_stats"], **ds_kw,
    )

    use_pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=use_pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_pin)
    train_sp_loader = DataLoader(train_sp_ds, batch_size=min(256, max(16, len(train_sp_ds))), shuffle=True, num_workers=0)
    val_sp_strict_loader = DataLoader(val_sp_strict_ds, batch_size=128, shuffle=False, num_workers=0)
    val_sp_loose_loader = DataLoader(val_sp_loose_ds, batch_size=128, shuffle=False, num_workers=0)

    model = RouteADisturbanceObserverForecaster(cfg).to(device)
    loss_fn = V8TrajectoryLoss(horizon=cfg.horizon_steps, high_threshold_c=930.0, low_threshold_c=880.0).to(device)
    iv_loss_fn = ConditionalGMMIVLoss(horizon=cfg.horizon_steps, n_instruments=4).to(device)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 阶段 1: Step A（纯扰动无混杂监督 + 全自动可微闭环对齐）
    for p in model.parameters():
        p.requires_grad_(True)
    for p in model.coal_response.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)

    best_score = float("inf")
    best_rep = None
    history = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss, n_seen = 0.0, 0
        for batch in train_loader:
            th = batch["th"].to(device, non_blocking=True)
            ch = batch["uh"].to(device, non_blocking=True)
            cc = batch["cur_u"].to(device, non_blocking=True)
            fc = batch["fut_u"].to(device, non_blocking=True)
            cm = batch["m"].to(device, non_blocking=True)
            cs = batch["s"].to(device, non_blocking=True)
            ex = batch["exog_h"].to(device, non_blocking=True)
            se = batch["state_extra"].to(device, non_blocking=True)
            ct = batch["cur_t"].to(device, non_blocking=True)
            csp = batch["cur_sp"].to(device, non_blocking=True)
            spf = batch["fut_sp"].to(device, non_blocking=True)
            y_true = (batch["fut_t"].to(device, non_blocking=True) - ct[:, None]).float()
            is_auto = batch["is_full_auto"].to(device, non_blocking=True) > 0.5
            u_min_b = batch["u_min"].to(device, non_blocking=True)
            u_max_b = batch["u_max"].to(device, non_blocking=True)
            prev_err = batch["prev_err"].to(device, non_blocking=True)
            prev_de = batch["prev_de"].to(device, non_blocking=True)
            prev_du = batch["prev_du"].to(device, non_blocking=True)

            out = model(th, ch, cc, fc, cm, cs, exog_hist=ex, state_extra=se, detach_forced=True, current_temp=ct, current_sp=csp)

            # 1) 全样本纯热扰动空间无混杂监督（免疫手动/自动差异！）
            true_pure_disturb = y_true - out["forced_delta_c"].detach() - out["inflight_delta_c"].detach()
            l_disturb = route_a_disturbance_loss(out["pure_disturb_pred_c"], true_pure_disturb, loss_fn.horizon_weights)

            # 2) 可微动态限幅闭环仿真（温度全样本对齐 + 煤量仅在全自动样本上对齐！）
            sim_t, sim_u = simulate_known_closed_loop_rollout_torch(
                out["free_delta_c"],
                out["step_response_full"].detach(),
                ct, cc, spf,
                ctrl_params=ctrl_params,
                dt_s=cfg.dt_seconds,
                prev_error=prev_err,
                prev_de=prev_de,
                prev_du=prev_du,
                u_min=u_min_b,
                u_max=u_max_b,
            )
            cl_terms = loss_fn(sim_t, y_true, ct)
            # 补充窗口振幅与水位对齐，避免大波动削峰
            l_cl_amp = F.smooth_l1_loss(sim_t.std(dim=1), y_true.std(dim=1), beta=4.0)
            l_cl_lvl = F.smooth_l1_loss(sim_t.mean(dim=1), y_true.mean(dim=1), beta=4.0)
            l_cl_temp = cl_terms["total"] + 0.55 * l_cl_amp + 0.25 * l_cl_lvl

            if is_auto.any():
                u_sim_a, u_true_a = sim_u[is_auto], fc[is_auto]
                l_coal = F.smooth_l1_loss(u_sim_a, u_true_a, beta=1.0)
                # 轻量煤量波形相关性
                us0 = u_sim_a - u_sim_a.mean(dim=1, keepdim=True)
                ut0 = u_true_a - u_true_a.mean(dim=1, keepdim=True)
                corr = (us0 * ut0).sum(dim=1) / (us0.norm(dim=1) * ut0.norm(dim=1) + 1e-4)
                l_coal_corr = (1.0 - corr).mean()
            else:
                l_coal = torch.tensor(0.0, device=device)
                l_coal_corr = torch.tensor(0.0, device=device)

            # 3) 独立分位数带宽（detach 中心）
            sim_c = sim_t.detach()
            l_q = pinball_quantile_loss(
                sim_c - out["lower_spread_c"],
                sim_c,
                sim_c + out["upper_spread_c"],
                y_true,
                weights=loss_fn.horizon_weights,
                include_q50=False,
            )

            loss = 0.65 * l_cl_temp + 0.35 * l_disturb + 1.0 * l_coal + 0.35 * l_coal_corr + 0.25 * l_q
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tot_loss += float(loss.item()) * th.shape[0]
            n_seen += th.shape[0]

        sched.step()
        rep, arr = evaluate(
            model, val_loader, cfg, device, loss_fn, with_kpi=True,
            ctrl_params=ctrl_params, val_sp_strict_loader=val_sp_strict_loader, val_sp_loose_loader=val_sp_loose_loader,
        )
        cl = rep["closed_loop_sim_validation"]
        cl_rmse = float(cl["weighted_15min_rmse_c"])
        cl_r = float(cl["kpi"]["mean_pearson_r"])
        cl_body = float(cl["kpi"]["body_p2p_ratio"])
        cl_pv = float(cl["kpi"]["peak_valley_mae_c"])
        cl_red = float(cl["kpi"]["redline_mae_c"])
        cl_coal_r = float(cl["sim_coal_corr"])
        cl_h_bias = float(cl["max_abs_horizon_mean_bias_c"])
        sel = (
            0.70 * cl_rmse + 0.15 * cl_pv + 0.15 * cl_red
            + 8.0 * max(0.0, 0.78 - cl_body) + 6.0 * max(0.0, cl_body - 1.15)
            + 8.0 * max(0.0, 0.50 - cl_r) + 4.0 * max(0.0, 0.38 - cl_coal_r)
            + 0.5 * max(0.0, cl_h_bias - 2.5)
        )
        row = {
            "epoch": epoch,
            "train_loss": round(tot_loss / max(n_seen, 1), 4),
            "cl_w_rmse": round(cl_rmse, 4),
            "cl_r": round(cl_r, 4),
            "cl_body_p2p": round(cl_body, 4),
            "cl_pv_mae": round(cl_pv, 4),
            "cl_redline_mae": round(cl_red, 4),
            "cl_coal_corr": round(cl_coal_r, 4),
            "cl_endpoint_rmse": round(float(cl["endpoint_rmse_c"]), 4),
            "cl_skill": round(float(cl["skill_score_vs_mr"]), 4),
            "cl_turn_2s": round(float(cl["kpi"]["turn_within_2steps_fraction"]), 4),
            "auto_w_rmse": round(float(cl["auto_only"]["weighted_15min_rmse_c"]), 4) if "auto_only" in cl else None,
            "selection_score": round(sel, 4),
            "elapsed_s": round(time.time() - started, 1),
        }
        history.append(row)
        print("RouteA", json.dumps(row, ensure_ascii=False), flush=True)
        if sel < best_score:
            best_score = sel
            best_rep = rep
            torch.save({"state_dict": model.state_dict(), "epoch": epoch}, out_dir / "best.pt")
            _save_validation_npz(out_dir, arr)

    # 阶段 2: 轻量 Step B GMM-IV 辨识（带方差正则防 k_t / tau_t 过度跳变）
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.coal_response.parameters():
        p.requires_grad_(True)
    opt_iv = torch.optim.AdamW(model.coal_response.parameters(), lr=5e-4, weight_decay=1e-4)
    for iv_ep in range(1, args.iv_epochs + 1):
        model.eval()
        model.coal_response.train()
        for batch in train_sp_loader:
            th = batch["th"].to(device)
            ch = batch["uh"].to(device)
            cc = batch["cur_u"].to(device)
            fc = batch["fut_u"].to(device)
            cm = batch["m"].to(device)
            cs = batch["s"].to(device)
            ex = batch["exog_h"].to(device)
            se = batch["state_extra"].to(device)
            ct = batch["cur_t"].to(device)
            csp = batch["cur_sp"].to(device)
            spf = batch["fut_sp"].to(device)
            y_true = (batch["fut_t"].to(device) - ct[:, None]).float()
            z_iv = batch["instruments"].to(device)
            dsp_b = batch["dsp"].to(device)
            u_min_b = batch["u_min"].to(device)
            u_max_b = batch["u_max"].to(device)
            prev_err = batch["prev_err"].to(device)
            prev_de = batch["prev_de"].to(device)
            prev_du = batch["prev_du"].to(device)

            out = model(th, ch, cc, fc, cm, cs, exog_hist=ex, state_extra=se, detach_forced=False, current_temp=ct, current_sp=csp)
            sim_t, sim_u = simulate_known_closed_loop_rollout_torch(
                out["free_delta_c"].detach(), out["step_response_full"], ct, cc, spf,
                ctrl_params=ctrl_params, dt_s=cfg.dt_seconds, prev_error=prev_err, prev_de=prev_de, prev_du=prev_du, u_min=u_min_b, u_max=u_max_b,
            )
            iv_t = iv_loss_fn(y_true - sim_t, z_iv, dsp_b)["gmm_iv_loss"]
            iv_u = iv_loss_fn(15.0 * (fc - sim_u), z_iv, dsp_b)["gmm_iv_loss"]
            # 物理头方差正则：防止 K_t / tau_t 过度跳变
            var_reg = 0.05 * out["k_t"].var(unbiased=False) + 0.0005 * out["tau_t"].var(unbiased=False)
            loss_iv = iv_t + 0.5 * iv_u + 1.5 * out["prior_loss"] + var_reg
            opt_iv.zero_grad(set_to_none=True)
            loss_iv.backward()
            torch.nn.utils.clip_grad_norm_(model.coal_response.parameters(), 1.0)
            opt_iv.step()

    # 最终评估并落盘
    final_rep, final_arr = evaluate(
        model, val_loader, cfg, device, loss_fn, with_kpi=True,
        ctrl_params=ctrl_params, val_sp_strict_loader=val_sp_strict_loader, val_sp_loose_loader=val_sp_loose_loader,
    )
    torch.save({"state_dict": model.state_dict(), "stage": "final"}, out_dir / "best.pt")
    _save_validation_npz(out_dir, final_arr)
    (out_dir / "validation_metrics.json").write_text(json.dumps(final_rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "status.json").write_text(
        json.dumps({
            "status": "completed",
            "route": "RouteA_ThermalDisturbanceObserver",
            "cl_sim_w_rmse": final_rep["closed_loop_sim_validation"]["weighted_15min_rmse_c"],
            "elapsed_seconds": time.time() - started,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("RouteA FINAL:", json.dumps({
        "cl_w_rmse": final_rep["closed_loop_sim_validation"]["weighted_15min_rmse_c"],
        "skill": final_rep["closed_loop_sim_validation"]["skill_score_vs_mr"],
        "endpoint_rmse": final_rep["closed_loop_sim_validation"]["endpoint_rmse_c"],
        "pearson_r": final_rep["closed_loop_sim_validation"]["kpi"]["mean_pearson_r"],
        "body_p2p": final_rep["closed_loop_sim_validation"]["kpi"]["body_p2p_ratio"],
        "turn_2s": final_rep["closed_loop_sim_validation"]["kpi"]["turn_within_2steps_fraction"],
        "sim_coal_corr": final_rep["closed_loop_sim_validation"]["sim_coal_corr"],
        "k_t_mean": final_rep["k_t_mean"],
        "k_t_std": final_rep["k_t_std"],
        "tau_t_mean": final_rep["tau_t_mean"],
        "tau_t_std": final_rep["tau_t_std"],
    }, ensure_ascii=False), flush=True)
    return final_rep


def main() -> None:
    p = argparse.ArgumentParser(description="路线 A：热力学扰动观测器 + 纯扰动空间预测")
    p.add_argument("--csv", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--window-stride", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=384)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--iv-epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    train_route_a(args)


if __name__ == "__main__":
    main()
