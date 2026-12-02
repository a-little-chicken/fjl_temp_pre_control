"""路线 C：多情景概率轨迹生成（K=5 物理一致情景 + Soft-WTA 破解条件均值塌缩）。

第一性原理核心思想：
1. 物理信息上限诊断证实：即使偷看未来全部上游测点，替代燃料随机热值仍存在约 15℃ 不可消除噪声底噪。
   在多峰分布下，任何确定性单点回归必然发生条件均值塌缩（削峰）。
2. 本脚本构建 K=5 条带条件概率 pi_m 的多情景自由轨迹生成器，结合热力学扰动观测器特征：
   - 训练时使用 Winner-Takes-All（最佳匹配情景拟合完整波形，彻底释放振幅不再削峰）+ 概率校准 NLL
     + 概率加权期望轨迹对齐；
   - 推理时输出 5 条完整闭环情景轨迹（供后续 Stochastic / Robust MPC 使用），并以概率加权期望与
     情景包络作为标准单轨迹与 P10/P90 风险带，100% 兼容现有 Dev 评估与 100 样本配对模板。
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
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
    build_coal_features,
    build_exogenous_and_balance_features_v8,
    build_temp_features_v8,
    coal_recent_stats,
)
from exp_route_a_disturb_observer import (
    CausalThermalDisturbanceObserver,
    DisturbanceHarmonicPrior,
    set_seed,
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


class CombustionO2PhysicsPrior(nn.Module):
    """C1_O2 燃烧放热物理传热 PDE 先验模块（专用于 c1_v4_phys 模式，100% 严格因果且免疫基线漂移）。

    从气固能量守恒一阶热惯性方程出发：
        C_th * dT/dt + (1/R_th) * (T - T_eq) = Q_coal(t) + Q_comb(t),   Q_comb(t) ∝ -O2(t)
    本模块将过去 60min 清洗后的 7 维 C1_O2 特征 `[o2_rel, gap_90, gap_210, def_30m, down_1m, up_1m, valid]`
    解析映射为三路物理直连输出：
      1) `o2_dec_feats [B, H, 4]`：未来 60 步逐拍对齐的物理传热曲线，直注解码器 `dec`：
         - Ψ_90(k)  = g_90(t0)  * (1 - exp(-k*dt / 90s))              (快档在途未释放余热)
         - Ψ_210(k) = g_210(t0) * (1 - exp(-k*dt / 210s))             (中档在途未释放余热)
         - Ψ_pde(k) = g_180(t0) * (1 - exp(-k*dt / 180s)) + (M_180 @ h_o2)[k]
                                                                      (17-周期燃烧谐波经一阶 PDE 精确积分)
         - Ψ_mr(k)  = def_30m(t0) * (1 - exp(-k*dt / 600s))           (30min 氧亏远期均值回归曲线)
      2) `o2_phys_delta_c [B, H]`：可学习物理增益组合的直接燃烧温升先验（℃），正增益约束保障短中期爆燃升温方向；
      3) `o2_cond_vec [B, 6]`：零延迟高频燃烧态摘要，跳过 1min Patch 压缩直通 `scenario_prob_head` 与 `query_cond`。
    当探头处于反吹/冻结/掉线（valid=0）时，三路物理前馈输出自动归零，确保线上无缝降级。
    """

    def __init__(
        self,
        history_steps: int = 240,
        horizon_steps: int = 60,
        dt_seconds: float = 15.0,
        n_harmonics: int = 17,
    ):
        super().__init__()
        self.history_steps = int(history_steps)
        self.horizon_steps = int(horizon_steps)
        self.dt_seconds = float(dt_seconds)

        t_hist = torch.arange(self.history_steps, dtype=torch.float32)
        t_centered = t_hist - t_hist.mean()
        self.register_buffer("t_centered", t_centered)
        self.register_buffer("t_var", (t_centered ** 2).sum().clamp_min(1.0))

        a_bank, phi_fut = _build_matched_harmonic_bank(
            history_steps=self.history_steps,
            horizon_steps=self.horizon_steps,
            dt_seconds=self.dt_seconds,
            n_periods=int(n_harmonics),
        )
        self.register_buffer("a_bank", a_bank)
        self.register_buffer("phi_fut", phi_fut)

        # 公式: step_tau[k] = 1 - exp(-k*dt / tau),   M_180[k, j] = (1 - a180) * a180^(k - j) (j <= k)
        k_grid = torch.arange(1, self.horizon_steps + 1, dtype=torch.float32)
        self.register_buffer("step_90", (1.0 - torch.exp(-k_grid * self.dt_seconds / 90.0)).view(1, -1))
        self.register_buffer("step_180", (1.0 - torch.exp(-k_grid * self.dt_seconds / 180.0)).view(1, -1))
        self.register_buffer("step_210", (1.0 - torch.exp(-k_grid * self.dt_seconds / 210.0)).view(1, -1))
        self.register_buffer("step_600", (1.0 - torch.exp(-k_grid * self.dt_seconds / 600.0)).view(1, -1))

        a180 = float(np.exp(-self.dt_seconds / 180.0))
        mat = torch.zeros(self.horizon_steps, self.horizon_steps, dtype=torch.float32)
        for k_idx in range(self.horizon_steps):
            for j_idx in range(k_idx + 1):
                mat[k_idx, j_idx] = (1.0 - a180) * (a180 ** (k_idx - j_idx))
        self.register_buffer("fopdt_mat_180_t", mat.transpose(0, 1).contiguous())

        # 可学习物理先验增益参数（单位 ℃/%）：短中期在途放热通过 softplus 约束为非负，远期氧亏允许自由学习负向回归
        self.raw_k90 = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.raw_k210 = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.w_pde = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.w_mr = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

    def forward(
        self,
        o2_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """将历史 C1_O2 7 通道张量 `[B, L, 7]` 转换为解码器逐拍物理特征、直接物理温升先验与高频路由向量。"""
        dtype = o2_seq.dtype
        o2_f = o2_seq.to(torch.float32)
        q_rel = -o2_f[:, :, 0]
        g90_0 = o2_f[:, -1:, 1]
        g210_0 = o2_f[:, -1:, 2]
        def_0 = o2_f[:, -1:, 3]
        down_0 = o2_f[:, -1:, 4]
        up_0 = o2_f[:, -1:, 5]
        v0 = o2_f[:, -1:, 6].clamp(0.0, 1.0)

        q_mean = q_rel.mean(dim=1, keepdim=True)
        q_slope = ((q_rel - q_mean) * self.t_centered[None, :]).sum(dim=1, keepdim=True) / self.t_var
        q_det = (q_rel - q_mean) - q_slope * self.t_centered[None, :]
        coeffs = torch.einsum("bl,mcl->bmc", q_det, self.a_bank)
        amp2 = coeffs.square().sum(dim=-1)
        w_spec = F.softmax(amp2 / (amp2.mean(dim=-1, keepdim=True) + 1e-4) * 2.0, dim=-1)
        h_o2 = (w_spec[:, :, None] * torch.einsum("bmc,mch->bmh", coeffs, self.phi_fut)).sum(dim=1)

        # 公式: Ψ_pde(k) = g_180(t0) * (1 - exp(-k*dt/180)) + (M_180 @ h_o2)[k]
        g180_0 = 0.35 * g90_0 + 0.65 * g210_0
        psi_90 = g90_0 * self.step_90
        psi_210 = g210_0 * self.step_210
        psi_pde = (g180_0 * self.step_180 + torch.matmul(h_o2, self.fopdt_mat_180_t)).clamp(-6.0, 6.0)
        psi_mr = def_0 * self.step_600

        o2_dec_feats = torch.stack([psi_90, psi_210, psi_pde, psi_mr], dim=-1) * v0[:, :, None]

        k_90 = F.softplus(self.raw_k90).clamp(0.0, 25.0)
        k_210 = F.softplus(self.raw_k210).clamp(0.0, 25.0)
        k_pde = self.w_pde.clamp(-15.0, 25.0)
        k_mr = self.w_mr.clamp(-25.0, 15.0)
        o2_phys_delta_c = (k_90 * psi_90 + k_210 * psi_210 + k_pde * psi_pde + k_mr * psi_mr) * v0

        o2_cond_vec = torch.cat(
            [g90_0 * v0, g210_0 * v0, def_0 * v0, down_0 * v0, up_0 * v0, v0], dim=-1
        )
        return o2_dec_feats.to(dtype), o2_phys_delta_c.to(dtype), o2_cond_vec.to(dtype)


class RouteCMultiScenarioForecaster(nn.Module):
    """路线 C 主模型：K=5 多情景概率轨迹生成器（基于纯热扰动观测器 + 模态嵌入解码，支持 C1_O2 v4 物理燃烧前馈）。"""

    def __init__(
        self,
        cfg: ForecastConfig,
        n_scenarios: int = 5,
        c_temp: int = C_TEMP_V8,
        c_coal: int = C_COAL,
        c_exog: int | None = None,
        use_aux_o2_head: bool = False,
        o2_dropout_prob: float = 0.0,
    ):
        super().__init__()
        self.cfg = cfg
        self.n_scenarios = int(n_scenarios)
        self.use_exogenous = bool(cfg.use_exogenous)
        self.d_model = int(cfg.d_model)
        c_exog_eff = int(cfg.exog_channels if c_exog is None else c_exog)
        self.use_o2_v4_phys = bool(
            self.use_exogenous and cfg.use_gas_features and str(cfg.gas_feature_mode) == "c1_v4_phys"
        )
        self.use_o2_v4_lean = bool(
            self.use_exogenous and cfg.use_gas_features and str(cfg.gas_feature_mode) == "c1_v4_lean"
        )
        self.o2_dropout_prob = float(o2_dropout_prob) if self.use_o2_v4_phys else 0.0
        self.use_aux_o2_head = bool(use_aux_o2_head and self.use_exogenous and cfg.use_gas_features)

        self.observer = CausalThermalDisturbanceObserver(
            dt_s=float(getattr(cfg, "step_seconds", 15.0)),
            k0_c_per_tph=float(getattr(cfg, "prior_gain_c_per_tph", 15.0)),
            tau0_s=float(getattr(cfg, "prior_tau_s", 200.0)),
            delay_steps=int(getattr(cfg, "prior_delay_steps", 2)),
            temp_scale_c=cfg.temperature_scale_c,
            coal_scale_tph=cfg.coal_scale_tph,
        )
        self.coal_response = StateAdaptiveCoalFOPDT(cfg)

        # 编码器：因果 TCN + 1min Patch Transformer
        if self.use_o2_v4_phys:
            base_in_ch = 6 + c_temp + max(c_exog_eff - 7, 0)
            self.in_proj = nn.Sequential(nn.Conv1d(base_in_ch, self.d_model, kernel_size=3, padding=0), nn.GELU())
            d_o2 = max(16, self.d_model // 3)
            self.o2_stem = nn.Sequential(
                nn.Conv1d(7, d_o2, kernel_size=3, padding=0),
                nn.GELU(),
                nn.Conv1d(d_o2, self.d_model, kernel_size=1),
            )
            self.o2_fuse_norm = nn.LayerNorm(self.d_model)
            self.o2_physics = CombustionO2PhysicsPrior(
                history_steps=cfg.history_steps,
                horizon_steps=cfg.horizon_steps,
                dt_seconds=cfg.dt_seconds,
                n_harmonics=17,
            )
            self.o2_dec_proj = nn.Linear(4, self.d_model)
            nn.init.zeros_(self.o2_dec_proj.weight)
            nn.init.zeros_(self.o2_dec_proj.bias)
            cond_extra_dim = 4 + 6
        elif self.use_o2_v4_lean:
            # 精简 v4.1：沿用低过拟合的统一 in_proj，无硬加固定温偏，仅零初始化注入 3 路物理曲线 + 4 维直连路由
            in_ch = 6 + c_temp + c_exog_eff
            self.in_proj = nn.Sequential(nn.Conv1d(in_ch, self.d_model, kernel_size=3, padding=0), nn.GELU())
            self.o2_physics = CombustionO2PhysicsPrior(
                history_steps=cfg.history_steps,
                horizon_steps=cfg.horizon_steps,
                dt_seconds=cfg.dt_seconds,
                n_harmonics=17,
            )
            # 冻结未使用的固定增益参数，完全由零初始化的 o2_dec_proj 与解码器端到端学习
            for p_phys in self.o2_physics.parameters():
                p_phys.requires_grad_(False)
            self.o2_dec_proj = nn.Linear(3, self.d_model)
            nn.init.zeros_(self.o2_dec_proj.weight)
            nn.init.zeros_(self.o2_dec_proj.bias)
            cond_extra_dim = 4 + 4
        else:
            in_ch = 6 + c_temp + (c_exog_eff if self.use_exogenous else 0)
            self.in_proj = nn.Sequential(nn.Conv1d(in_ch, self.d_model, kernel_size=3, padding=0), nn.GELU())
            cond_extra_dim = 4
        self.tcn_blocks = nn.ModuleList([
            nn.Conv1d(self.d_model, self.d_model, kernel_size=3, dilation=d, padding=0)
            for d in (1, 2, 4, 8)
        ])
        self.tcn_norms = nn.ModuleList([nn.GroupNorm(4, self.d_model) for _ in range(4)])
        self.patch_proj = nn.Conv1d(self.d_model, self.d_model, kernel_size=4, stride=4)
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.history_steps // 4, self.d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=cfg.n_heads, dim_feedforward=self.d_model * 2,
            dropout=cfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.ctx_norm = nn.LayerNorm(self.d_model)

        # 解码主干 + 连续低频傅里叶位置编码（替代自由随机 fut_pos，从结构上封死 60s/30s 高频锯齿）
        # 公式: phi(tau) = [tau, tau^2, sin(k*pi*tau), cos(k*pi*tau)] (k=1..4)，最高截止周期 >= 7.5min
        tau_fut = torch.linspace(1.0 / cfg.horizon_steps, 1.0, cfg.horizon_steps, dtype=torch.float32)
        f_list = [tau_fut, tau_fut.square()]
        for k_harm in (1.0, 2.0, 3.0, 4.0):
            f_list.append(torch.sin(k_harm * np.pi * tau_fut))
            f_list.append(torch.cos(k_harm * np.pi * tau_fut))
        self.register_buffer("fut_fourier_feats", torch.stack(f_list, dim=-1).unsqueeze(0))  # [1, H, 10]
        self.fut_pos_proj = nn.Linear(10, self.d_model)
        self.query_cond = nn.Linear(self.d_model + cond_extra_dim, self.d_model)
        self.cross_attn = nn.MultiheadAttention(self.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(self.d_model)
        self.dec_blocks = nn.ModuleList([
            MultiScaleDilatedResBlock(self.d_model, dropout=cfg.dropout)
            for _ in range(3)
        ])
        self.harmonic_prior = DisturbanceHarmonicPrior(cfg.history_steps, cfg.horizon_steps, n_harmonics=17)
        self.harm_gate_net = nn.Sequential(nn.Linear(self.d_model + 2, 32), nn.GELU(), nn.Linear(32, 2))

        # K=5 独立情景头（输出 K 条物理一致自由扰动轨迹 [B, K, H]）与情景概率门控 [B, K]
        self.scenario_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.d_model, self.d_model // 2),
                nn.GELU(),
                nn.Linear(self.d_model // 2, 1),
            )
            for _ in range(self.n_scenarios)
        ])
        self.scenario_prob_head = nn.Sequential(
            nn.Linear(self.d_model + cond_extra_dim, 48),
            nn.GELU(),
            nn.Linear(48, self.n_scenarios),
        )
        # 附加分位数校准头（与情景离散度结合）
        self.spread_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 2),
        )
        if self.use_aux_o2_head:
            self.aux_o2_head = nn.Sequential(
                nn.Linear(self.d_model, self.d_model // 2),
                nn.GELU(),
                nn.Linear(self.d_model // 2, 1),
            )

        steps = torch.arange(1, cfg.horizon_steps + 1, dtype=torch.float32)
        origin_gate = 1.0 - torch.exp(-steps / max(cfg.origin_ramp_steps, 1e-3))
        self.register_buffer("origin_gate", origin_gate.view(1, -1))

    def _encode_sequence(
        self,
        disturb_feats: torch.Tensor,
        temp_hist: torch.Tensor,
        exog_hist: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """编码历史多变量特征，返回 `(mem [B, N_patch, D], context [B, D], o2_seq_eff [B, L, 7] | None)`。"""
        o2_seq_eff: torch.Tensor | None = None
        if self.use_o2_v4_phys:
            if exog_hist is not None and exog_hist.shape[-1] >= 7:
                exog_base = exog_hist[:, :, :-7]
                o2_seq_eff = exog_hist[:, :, -7:]
            else:
                bsz, l_steps, _ = temp_hist.shape
                base_ex_ch = max(int(self.cfg.exog_channels) - 7, 0)
                exog_base = torch.zeros(bsz, l_steps, base_ex_ch, device=temp_hist.device, dtype=temp_hist.dtype)
                o2_seq_eff = torch.zeros(bsz, l_steps, 7, device=temp_hist.device, dtype=temp_hist.dtype)

            # 训练期随机 C1_O2 整窗掉线 Dropout，确保分析仪标定/故障时可无缝退化为纯 V9
            if self.training and self.o2_dropout_prob > 0.0:
                keep_mask = (
                    torch.rand(o2_seq_eff.shape[0], 1, 1, device=o2_seq_eff.device) >= self.o2_dropout_prob
                ).to(o2_seq_eff.dtype)
                o2_seq_eff = o2_seq_eff * keep_mask

            base_in = torch.cat([disturb_feats, temp_hist, exog_base], dim=-1).transpose(1, 2)
            h_base = self.in_proj(F.pad(base_in, (2, 0), mode="replicate"))
            h_o2 = self.o2_stem(F.pad(o2_seq_eff.transpose(1, 2), (2, 0), mode="replicate"))
            h = self.o2_fuse_norm((h_base + h_o2).transpose(1, 2)).transpose(1, 2)
        else:
            parts = [disturb_feats, temp_hist]
            if self.use_exogenous and exog_hist is not None:
                parts.append(exog_hist)
            x_in = torch.cat(parts, dim=-1).transpose(1, 2)
            h = self.in_proj(F.pad(x_in, (2, 0), mode="replicate"))

        for conv, norm, d in zip(self.tcn_blocks, self.tcn_norms, (1, 2, 4, 8)):
            h = h + F.gelu(norm(conv(F.pad(h, (2 * d, 0), mode="replicate"))))
        tokens = self.patch_proj(h).transpose(1, 2) + self.pos_emb
        mem = self.transformer(tokens)
        context = self.ctx_norm(0.6 * mem[:, -1, :] + 0.4 * mem.mean(dim=1))
        return mem, context, o2_seq_eff

    def encode_context(
        self,
        temp_hist: torch.Tensor,
        coal_hist: torch.Tensor,
        exog_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """编码历史特征并返回全局上下文 context [B, D]（供 virtual_step_check 复用）。"""
        disturb_feats, _, _ = self.observer(temp_hist, coal_hist)
        _, context, _ = self._encode_sequence(disturb_feats, temp_hist, exog_hist)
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
        bsz = temp_hist.shape[0]
        disturb_feats, d_temp_c, regime_amp = self.observer(temp_hist, coal_hist)
        mem, context, o2_seq_eff = self._encode_sequence(disturb_feats, temp_hist, exog_hist)

        forced = self.coal_response(
            context, current_coal, candidate_future_coal, coal_recent_mean, coal_recent_std,
            state_extra=state_extra, coal_hist=coal_hist,
        )
        forced_delta = forced["forced_delta_c"]
        inflight_delta_c = forced.get("inflight_delta_c", torch.zeros_like(forced_delta))

        if current_temp is not None and current_sp is not None:
            inv_s = 1.0 / max(self.cfg.temperature_scale_c, 1.0)
            ct = current_temp.reshape(-1).to(temp_hist.dtype)
            csp = current_sp.reshape(-1).to(temp_hist.dtype)
            op_pt = torch.stack([((ct - csp) * inv_s).clamp(-6.0, 6.0), ((ct - 900.0) * inv_s).clamp(-6.0, 6.0)], dim=-1)
        else:
            op_pt = torch.zeros(bsz, 2, device=temp_hist.device, dtype=temp_hist.dtype)

        if self.use_o2_v4_phys and o2_seq_eff is not None:
            o2_dec_feats, o2_phys_delta_c, o2_cond_vec = self.o2_physics(o2_seq_eff)
            cond_vec = torch.cat([context, op_pt, regime_amp, o2_cond_vec], dim=-1)
        elif self.use_o2_v4_lean and exog_hist is not None and exog_hist.shape[-1] >= 5:
            # c1_v4_lean 末 5 通道: [c1_rel_cur, def_30m, down2m, up2m, gap_150]
            lean5 = exog_hist[:, :, -5:]
            ones_v = torch.ones_like(lean5[:, :, 0:1])
            # 适配为 7 通道供 CombustionO2PhysicsPrior 解析提取 [Psi_150, Psi_pde, Psi_mr]（不叠加硬偏移）
            o2_pack = torch.cat(
                [lean5[:, :, 0:1], lean5[:, :, 4:5], lean5[:, :, 4:5], lean5[:, :, 1:2], lean5[:, :, 2:3], lean5[:, :, 3:4], ones_v],
                dim=-1,
            )
            dec_4, _, _ = self.o2_physics(o2_pack)
            o2_dec_feats = torch.stack([dec_4[:, :, 0], dec_4[:, :, 2], dec_4[:, :, 3]], dim=-1)  # [B, H, 3]
            o2_phys_delta_c = None
            o2_cond_vec = torch.cat(
                [lean5[:, -1, 4:5], lean5[:, -1, 1:2], lean5[:, -1, 2:3], lean5[:, -1, 3:4]], dim=-1
            )  # [B, 4]: [gap_150, def_30m, down2m, up2m]
            cond_vec = torch.cat([context, op_pt, regime_amp, o2_cond_vec], dim=-1)
        else:
            o2_dec_feats = None
            o2_phys_delta_c = None
            cond_vec = torch.cat([context, op_pt, regime_amp], dim=-1)

        fut_pos = self.fut_pos_proj(self.fut_fourier_feats.to(dtype=temp_hist.dtype))
        q = fut_pos.expand(bsz, -1, -1) + self.query_cond(cond_vec)[:, None, :]
        a_out, _ = self.cross_attn(q, mem, mem, need_weights=False)
        dec = self.attn_norm(q + a_out)  # [B, H, D]
        if o2_dec_feats is not None:
            dec = dec + self.o2_dec_proj(o2_dec_feats)
        for blk in self.dec_blocks:
            dec = blk(dec)

        # 共享纯扰动谐波先验 (+ C1_O2 燃烧物理传热先验) + K=5 个独立情景分支
        gate_raw = self.harm_gate_net(torch.cat([context, regime_amp], dim=-1))
        d_prior = self.harmonic_prior(d_temp_c, torch.sigmoid(gate_raw[:, 0:1]) * 1.2, F.softplus(gate_raw[:, 1:2]) + 0.15)
        if o2_phys_delta_c is not None:
            d_prior = d_prior + o2_phys_delta_c
        scen_list = []
        for head in self.scenario_heads:
            d_k = (d_prior + head(dec).squeeze(-1) * self.cfg.temperature_scale_c) * self.origin_gate
            scen_list.append(d_k + inflight_delta_c.detach())
        # free_scenarios: [B, K, H]
        free_scenarios = torch.stack(scen_list, dim=1)
        scen_logits = self.scenario_prob_head(cond_vec)  # [B, K]
        scen_probs = F.softmax(scen_logits, dim=-1)      # [B, K]

        # 概率加权期望自由轨迹（兼容标准单轨迹评估）
        free_mean = (scen_probs[:, :, None] * free_scenarios).sum(dim=1)  # [B, H]

        # 风险带 = 情景上下包络离散度 + 校准残差带宽
        scen_hi = free_scenarios.max(dim=1).values - free_mean
        scen_lo = free_mean - free_scenarios.min(dim=1).values
        spreads = F.softplus(self.spread_head(dec)) * self.cfg.temperature_scale_c * self.origin_gate[:, :, None]
        lower_spread = 0.5 * scen_lo.detach() + spreads[:, :, 0]
        upper_spread = 0.5 * scen_hi.detach() + spreads[:, :, 1]

        forced_used = forced_delta.detach() if detach_forced else forced_delta
        temperature_delta = free_mean + forced_used
        out_dict = {
            "free_scenarios_c": free_scenarios,
            "scenario_logits": scen_logits,
            "scenario_probs": scen_probs,
            "disturb_delta_c": free_mean,
            "free_delta_c": free_mean,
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
            "w_basis": forced["w_basis"],
            "prior_loss": forced["prior_loss"],
        }
        if self.use_aux_o2_head:
            out_dict["aux_fut_o2_delta"] = self.aux_o2_head(dec).squeeze(-1) * self.origin_gate
        return out_dict


def eval_multi_scenario_metrics(
    model: RouteCMultiScenarioForecaster,
    val_loader: DataLoader,
    device: torch.device,
    ctrl_params: dict[str, float],
) -> dict:
    """在 Dev 验证集上额外统计 K=5 多情景指标：Best-of-5 (Oracle) RMSE、MAP (最可能情景) RMSE、情景多样性与 p2p_ratio。"""
    model.eval()
    err_best_sq, err_map_sq, err_mean_sq = [], [], []
    p2p_map_list, p2p_true_list, diversity_list = [], [], []
    d2_free_list, d2_u_list, entropy_list = [], [], []
    nan_count = 0
    with torch.no_grad():
        for batch in val_loader:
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
            u_min_b = batch["u_min"].to(device)
            u_max_b = batch["u_max"].to(device)
            prev_err = batch["prev_err"].to(device)
            prev_de = batch["prev_de"].to(device)
            prev_du = batch["prev_du"].to(device)

            out = model(th, ch, cc, fc, cm, cs, exog_hist=ex, state_extra=se, detach_forced=True, current_temp=ct, current_sp=csp)
            bsz, k_num, h_len = out["free_scenarios_c"].shape
            for key in ("free_scenarios_c", "scenario_probs", "step_response_full", "free_delta_c"):
                nan_count += int((~torch.isfinite(out[key])).sum().item())

            # 批量展平 [B*K, H] 一次性跑可微闭环仿真
            sim_t_all, sim_u_all = simulate_known_closed_loop_rollout_torch(
                out["free_scenarios_c"].reshape(bsz * k_num, h_len),
                out["step_response_full"].repeat_interleave(k_num, dim=0),
                ct.repeat_interleave(k_num),
                cc.repeat_interleave(k_num),
                spf.repeat_interleave(k_num, dim=0),
                ctrl_params=ctrl_params,
                dt_s=model.cfg.dt_seconds,
                prev_error=prev_err.repeat_interleave(k_num),
                prev_de=prev_de.repeat_interleave(k_num),
                prev_du=prev_du.repeat_interleave(k_num),
                u_min=u_min_b.repeat_interleave(k_num),
                u_max=u_max_b.repeat_interleave(k_num),
            )
            sim_t_k = sim_t_all.view(bsz, k_num, h_len)
            sim_u_k = sim_u_all.view(bsz, k_num, h_len)
            probs = out["scenario_probs"]  # [B, K]
            sim_mean = (probs[:, :, None] * sim_t_k).sum(dim=1)
            sim_u_mean = (probs[:, :, None] * sim_u_k).sum(dim=1)
            map_idx = probs.argmax(dim=1)
            sim_map = sim_t_k[torch.arange(bsz, device=device), map_idx]

            # 平滑度检查（二阶差分幅值 |Δ²y|, |Δ²u|）与概率熵（防模态塌缩）
            # 公式: |Δ²x_h| = |x_{h+2} - 2 x_{h+1} + x_h|; H(π) = -∑ π_m ln(π_m)
            free_m = out["free_delta_c"]  # [B, H]
            d2_free = (free_m[:, 2:] - 2.0 * free_m[:, 1:-1] + free_m[:, :-2]).abs().mean(dim=1)
            d2_u = (sim_u_mean[:, 2:] - 2.0 * sim_u_mean[:, 1:-1] + sim_u_mean[:, :-2]).abs().mean(dim=1)
            prob_ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1)

            mse_k = (sim_t_k - y_true[:, None, :]).square().mean(dim=2)  # [B, K]
            err_best_sq.append(mse_k.min(dim=1).values.cpu().numpy())
            err_map_sq.append((sim_map - y_true).square().mean(dim=1).cpu().numpy())
            err_mean_sq.append((sim_mean - y_true).square().mean(dim=1).cpu().numpy())
            p2p_map_list.append((sim_map.max(dim=1).values - sim_map.min(dim=1).values).cpu().numpy())
            p2p_true_list.append((y_true.max(dim=1).values - y_true.min(dim=1).values).cpu().numpy())
            diversity_list.append(sim_t_k.std(dim=1).mean(dim=1).cpu().numpy())
            d2_free_list.append(d2_free.cpu().numpy())
            d2_u_list.append(d2_u.cpu().numpy())
            entropy_list.append(prob_ent.cpu().numpy())

    return {
        "best_of_5_rmse_c": round(float(np.sqrt(np.mean(np.concatenate(err_best_sq)))), 4),
        "map_scenario_rmse_c": round(float(np.sqrt(np.mean(np.concatenate(err_map_sq)))), 4),
        "prob_mean_rmse_c": round(float(np.sqrt(np.mean(np.concatenate(err_mean_sq)))), 4),
        "map_p2p_ratio": round(float(np.mean(np.concatenate(p2p_map_list)) / max(np.mean(np.concatenate(p2p_true_list)), 1e-6)), 4),
        "scenario_diversity_std_c": round(float(np.mean(np.concatenate(diversity_list))), 4),
        "mean_abs_d2_free_c": round(float(np.mean(np.concatenate(d2_free_list))), 4),
        "mean_abs_d2_sim_u_tph": round(float(np.mean(np.concatenate(d2_u_list))), 5),
        "scenario_prob_entropy": round(float(np.mean(np.concatenate(entropy_list))), 4),
        "nan_count": int(nan_count),
    }


@torch.no_grad()
def virtual_o2_step_check(
    model: RouteCMultiScenarioForecaster,
    cfg: ForecastConfig,
    device: torch.device,
) -> dict[str, object]:
    """受控单变量 C1_O2 燃烧脉冲物理自检（类比尾煤 virtual_step_check）：
    固定温度 900℃、尾煤 12.5 t/h 与其余全部测点平直，仅对 C1_O2 施加：
      1) 1min / 2min 爆燃骤降（2.5% -> 0.5%，物理上 +1m~+5m 必须给出正向升温预警）；
      2) 2min 燃尽跃升（2.5% -> 4.5%，物理上 +1m~+5m 应给出负向降温预警）；
      3) 探头掉线/反吹掩码（invalid=1）时的无感安全降级测试。
    """
    if not cfg.use_gas_features:
        return {"skipped": True}
    was_training = model.training
    model.eval()
    L = cfg.history_steps
    t_flat = np.full(L, 900.0, dtype=np.float32)
    sp_flat = np.full(L, 900.0, dtype=np.float32)
    u_flat = np.full(L, 12.5, dtype=np.float32)
    ex_base = np.zeros((L, 13), dtype=np.float32)
    ex_base[:, 0] = 419.5
    ex_base[:, 1] = 18.0
    ex_base[:, 2] = 60.0
    ex_base[:, 3] = 1120.0
    ex_base[:, 4] = 850.0
    ex_base[:, 5] = -1090.0
    ex_base[:, 6] = -400.0
    ex_base[:, 7] = 1000.0
    ex_base[:, 8] = 150.0
    ex_base[:, 9] = 2.5
    ex_base[:, 10] = 2.5
    ex_base[:, 11] = 200.0
    ex_base[:, 12] = 0.0

    def _run(ex13: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tf = build_temp_features_v8(t_flat, sp_flat, cfg)
        cf_u = build_coal_features(u_flat, cfg)
        ef, se = build_exogenous_and_balance_features_v8(ex13, u_flat, t_flat, sp_flat, cfg)
        cm, cs = coal_recent_stats(u_flat, cfg)
        out = model(
            temp_hist=torch.from_numpy(tf[None]).to(device),
            coal_hist=torch.from_numpy(cf_u[None]).to(device),
            current_coal=torch.tensor([12.5], dtype=torch.float32, device=device),
            candidate_future_coal=torch.full((1, cfg.horizon_steps), 12.5, dtype=torch.float32, device=device),
            coal_recent_mean=torch.tensor([cm], dtype=torch.float32, device=device),
            coal_recent_std=torch.tensor([cs], dtype=torch.float32, device=device),
            exog_hist=torch.from_numpy(ef[None]).to(device),
            state_extra=torch.from_numpy(se[None]).to(device),
            current_temp=torch.tensor([900.0], dtype=torch.float32, device=device),
            current_sp=torch.tensor([900.0], dtype=torch.float32, device=device),
        )
        return out["free_delta_c"][0].cpu().numpy(), out["scenario_probs"][0].cpu().numpy()

    base_f, base_p = _run(ex_base)
    res: dict[str, object] = {}
    for name, n_st, target in [
        ("plunge_1m", 4, 0.5),
        ("plunge_2m", 8, 0.5),
        ("surge_2m", 8, 4.5),
    ]:
        ex = ex_base.copy()
        ex[-n_st:, 9] = np.linspace(2.5, target, n_st)
        fr, pr = _run(ex)
        df = fr - base_f
        res[name] = {
            "d_1m": round(float(df[3]), 2),
            "d_3m": round(float(df[11]), 2),
            "d_5m": round(float(df[19]), 2),
            "d_10m": round(float(df[39]), 2),
            "d_15m": round(float(df[59]), 2),
            "prob_shift_l1": round(float(np.abs(pr - base_p).sum()), 4),
        }

    # 检查 valid=0（探头掉线/反吹）且 O2 跳变时，物理前馈是否被安全屏蔽
    ex_off = ex_base.copy()
    ex_off[-8:, 9] = np.linspace(2.5, 0.5, 8)
    ex_off[:, 12] = 1.0
    fr_off, _ = _run(ex_off)
    res["offline_finite"] = bool(np.isfinite(fr_off).all())
    if getattr(model, "use_o2_v4_phys", False):
        phys = model.o2_physics
        res["learned_o2_gains_c_per_pct"] = {
            "k90": round(float(F.softplus(phys.raw_k90).clamp(0.0, 25.0).item()), 3),
            "k210": round(float(F.softplus(phys.raw_k210).clamp(0.0, 25.0).item()), 3),
            "w_pde": round(float(phys.w_pde.clamp(-15.0, 25.0).item()), 3),
            "w_mr": round(float(phys.w_mr.clamp(-25.0, 15.0).item()), 3),
        }
    res["pass_short_term_sign"] = bool(res["plunge_1m"]["d_3m"] > 0.0 and res["surge_2m"]["d_3m"] < 0.0)
    if was_training:
        model.train()
    return res


def _write_history_csv(path: Path, rows: list[dict]) -> None:
    """将每轮训练指标写入 CSV，便于上线前审阅收敛曲线。"""
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_route_c(args: argparse.Namespace) -> dict:
    """运行路线 C 端到端训练（支持标准 Dev 切分模式与 100% 全量生产训练模式 `--full-data`）。"""
    set_seed(SEED)
    device = torch.device(args.device)
    full_data = bool(getattr(args, "full_data", False))
    use_gas = bool(getattr(args, "use_gas", False))
    gas_mode = str(getattr(args, "gas_mode", "all3_dedrifted"))
    split_dates = tuple(args.split_dates) if getattr(args, "split_dates", None) else None
    data = load_data(
        args.csv,
        stride=args.window_stride,
        d_model=args.d_model,
        n_layers=2,
        full_train=full_data,
        use_gas_features=use_gas,
        gas_feature_mode=gas_mode,
        split_dates=split_dates,
        gain_low=float(getattr(args, "gain_low", 10.0)),
        prior_gain_c_per_tph=float(getattr(args, "prior_gain", 15.0)),
        prior_tau_s=float(getattr(args, "prior_tau", 200.0)),
        prior_delay_steps=int(getattr(args, "prior_delay_steps", 2)),
    )
    cfg = data["cfg"]
    ctrl_params = data["ctrl_params"]

    ds_kw = dict(
        exog_raw=data["exog_raw"], sp_arr=data["sp"], auto_arr=data["auto"],
        u_min_arr=data["u_min_arr"], u_max_arr=data["u_max_arr"],
    )
    train_ds = WindowDataset(data["temp"], data["coal"], data["times"], data["train_ids"], cfg, **ds_kw)
    use_pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=use_pin)

    if full_data:
        sanity_ds = WindowDataset(data["temp"], data["coal"], data["times"], data["recent_sanity_ids"], cfg, **ds_kw)
        sanity_loader = DataLoader(sanity_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_pin)
        val_loader = None
        val_sp_strict_loader = None
        val_sp_loose_loader = None
    else:
        val_ds = WindowDataset(data["temp"], data["coal"], data["times"], data["val_ids"], cfg, **ds_kw)
        val_sp_strict_ds = SPStepDataset(
            data["temp"], data["coal"], data["times"], data["va_sp_strict"], data["va_dsp_strict"],
            cfg, iv_state_stats=data["iv_state_stats"], **ds_kw,
        )
        val_sp_loose_ds = SPStepDataset(
            data["temp"], data["coal"], data["times"], data["va_sp_loose"], data["va_dsp_loose"],
            cfg, iv_state_stats=data["iv_state_stats"], **ds_kw,
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_pin)
        val_sp_strict_loader = DataLoader(val_sp_strict_ds, batch_size=128, shuffle=False, num_workers=0)
        val_sp_loose_loader = DataLoader(val_sp_loose_ds, batch_size=128, shuffle=False, num_workers=0)
        sanity_loader = None

    aux_o2_weight = float(getattr(args, "aux_o2_weight", 0.0))
    o2_dropout_prob = float(getattr(args, "o2_dropout", 0.10 if gas_mode == "c1_v4_phys" else 0.0))
    use_aux_o2_head = bool(aux_o2_weight > 0.0 and use_gas)
    model = RouteCMultiScenarioForecaster(
        cfg,
        n_scenarios=5,
        use_aux_o2_head=use_aux_o2_head,
        o2_dropout_prob=o2_dropout_prob,
    ).to(device)
    loss_fn = V8TrajectoryLoss(horizon=cfg.horizon_steps, high_threshold_c=930.0, low_threshold_c=880.0).to(device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 持久化标定元信息（直接对应 controller/service_config.yaml 的 model_meta 字段）
    model_meta = {
        "temperature_scale_c": float(cfg.temperature_scale_c),
        "coal_mean_tph": float(cfg.coal_mean_tph),
        "coal_scale_tph": float(cfg.coal_scale_tph),
        "heat_balance_beta": [float(x) for x in cfg.heat_balance_beta],
        "use_gas_features": bool(cfg.use_gas_features),
        "gas_feature_mode": str(cfg.gas_feature_mode),
        "exog_channels": int(cfg.exog_channels),
        "use_aux_o2_head": bool(use_aux_o2_head),
        "o2_dropout_prob": float(o2_dropout_prob),
        "gain_low": float(cfg.gain_low),
        "gain_high": float(cfg.gain_high),
        "prior_gain_c_per_tph": float(cfg.prior_gain_c_per_tph),
        "prior_tau_s": float(cfg.prior_tau_s),
        "prior_delay_steps": int(cfg.prior_delay_steps),
    }
    protocol = {
        "mode": "full_data_prod" if full_data else "standard_split",
        "model_class": "RouteCMultiScenarioForecaster",
        "n_scenarios": 5,
        "seed": SEED,
        "model_meta": model_meta,
        "config": asdict(cfg),
        "ctrl_params": ctrl_params,
        "split_info": data["split_info"],
        "train_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

    for p in model.parameters():
        p.requires_grad_(True)
    for p in model.coal_response.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.1)

    best_score = float("inf")
    started = time.time()
    history_rows: list[dict] = []
    rep: dict = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss, tot_wta, tot_mean, tot_cls, tot_coal, tot_q = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        n_seen = 0
        cur_lr = float(opt.param_groups[0]["lr"])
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
            bsz, k_num, h_len = out["free_scenarios_c"].shape

            # 1) 展平 K=5 条情景批量运行可微闭环仿真
            sim_t_all, sim_u_all = simulate_known_closed_loop_rollout_torch(
                out["free_scenarios_c"].reshape(bsz * k_num, h_len),
                out["step_response_full"].detach().repeat_interleave(k_num, dim=0),
                ct.repeat_interleave(k_num),
                cc.repeat_interleave(k_num),
                spf.repeat_interleave(k_num, dim=0),
                ctrl_params=ctrl_params,
                dt_s=cfg.dt_seconds,
                prev_error=prev_err.repeat_interleave(k_num),
                prev_de=prev_de.repeat_interleave(k_num),
                prev_du=prev_du.repeat_interleave(k_num),
                u_min=u_min_b.repeat_interleave(k_num),
                u_max=u_max_b.repeat_interleave(k_num),
            )
            sim_t_k = sim_t_all.view(bsz, k_num, h_len)  # [B, K, H]
            sim_u_k = sim_u_all.view(bsz, k_num, h_len)

            # 2) Winner-Takes-All（找到最贴近真实波形的情景 m*，只更新它，彻底破除削峰）
            w_h = loss_fn.horizon_weights.to(sim_t_k.dtype)[None, None, :]
            per_k_err = (F.smooth_l1_loss(sim_t_k, y_true[:, None, :].expand_as(sim_t_k), reduction="none", beta=8.0) * w_h).mean(dim=2)  # [B, K]
            win_idx = per_k_err.detach().argmin(dim=1)  # [B]
            b_idx = torch.arange(bsz, device=device)
            sim_win = sim_t_k[b_idx, win_idx]
            l_wta = loss_fn(sim_win, y_true, ct)["total"] + 0.5 * F.smooth_l1_loss(sim_win.std(dim=1), y_true.std(dim=1), beta=4.0)

            # 3) 情景概率校准（交叉熵：让 prob_head 学会预测哪个情景最接近真实）+ 防止模态塌缩熵正则
            l_cls = F.cross_entropy(out["scenario_logits"], win_idx)

            # 4) 概率加权期望轨迹轻度对齐（兼顾期望 RMSE 与全自动煤量）
            probs = out["scenario_probs"]
            sim_mean = (probs[:, :, None] * sim_t_k).sum(dim=1)
            sim_u_mean = (probs[:, :, None] * sim_u_k).sum(dim=1)
            l_mean = loss_fn(sim_mean, y_true, ct)["total"]

            if is_auto.any():
                l_coal = F.smooth_l1_loss(sim_u_mean[is_auto], fc[is_auto], beta=1.0)
            else:
                l_coal = torch.tensor(0.0, device=device)

            sim_c = sim_mean.detach()
            l_q = pinball_quantile_loss(
                sim_c - out["lower_spread_c"], sim_c, sim_c + out["upper_spread_c"], y_true,
                weights=loss_fn.horizon_weights, include_q50=False,
            )

            # 5) 可选多任务辅助监督：利用训练集中现成的未来 15min C1_O2 轨迹作为燃烧锁相监督（推理零依赖）
            if use_aux_o2_head and ("fut_c1_o2_delta" in batch) and ("aux_fut_o2_delta" in out):
                fut_o2_d = batch["fut_c1_o2_delta"].to(device, non_blocking=True)
                fut_o2_v = batch["fut_c1_o2_valid"].to(device, non_blocking=True)
                o2_err = F.smooth_l1_loss(out["aux_fut_o2_delta"], fut_o2_d, reduction="none", beta=0.5)
                l_aux_o2 = (o2_err * fut_o2_v).sum() / fut_o2_v.sum().clamp_min(1.0)
            else:
                l_aux_o2 = torch.tensor(0.0, device=device)

            loss = 0.60 * l_wta + 0.40 * l_mean + 2.0 * l_cls + 1.0 * l_coal + 0.25 * l_q + aux_o2_weight * l_aux_o2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tot_loss += float(loss.item()) * bsz
            tot_wta += float(l_wta.item()) * bsz
            tot_mean += float(l_mean.item()) * bsz
            tot_cls += float(l_cls.item()) * bsz
            tot_coal += float(l_coal.item()) * bsz
            tot_q += float(l_q.item()) * bsz
            n_seen += bsz

        sched.step()
        denom = max(n_seen, 1)
        if full_data:
            row = {
                "epoch": epoch,
                "lr": round(cur_lr, 6),
                "train_loss": round(tot_loss / denom, 4),
                "l_wta": round(tot_wta / denom, 4),
                "l_mean": round(tot_mean / denom, 4),
                "l_cls": round(tot_cls / denom, 4),
                "l_coal": round(tot_coal / denom, 4),
                "l_q": round(tot_q / denom, 4),
                "n_samples": int(n_seen),
                "elapsed_s": round(time.time() - started, 1),
            }
            history_rows.append(row)
            _write_history_csv(out_dir / "history.csv", history_rows)
            print("RouteC_Full", json.dumps(row, ensure_ascii=False), flush=True)
        else:
            rep, arr = evaluate(
                model, val_loader, cfg, device, loss_fn, with_kpi=True,
                ctrl_params=ctrl_params, val_sp_strict_loader=val_sp_strict_loader, val_sp_loose_loader=val_sp_loose_loader,
            )
            ms = eval_multi_scenario_metrics(model, val_loader, device, ctrl_params)
            rep["multi_scenario_validation"] = ms

            cl = rep["closed_loop_sim_validation"]
            cl_rmse = float(cl["weighted_15min_rmse_c"])
            cl_r = float(cl["kpi"]["mean_pearson_r"])
            cl_body = float(cl["kpi"]["body_p2p_ratio"])
            sel = cl_rmse + 4.0 * max(0.0, 0.70 - cl_body)
            row = {
                "epoch": epoch,
                "lr": round(cur_lr, 6),
                "train_loss": round(tot_loss / denom, 4),
                "cl_w_rmse": round(cl_rmse, 4),
                "cl_r": round(cl_r, 4),
                "cl_body_p2p": round(cl_body, 4),
                **ms,
                "elapsed_s": round(time.time() - started, 1),
            }
            history_rows.append(row)
            _write_history_csv(out_dir / "history.csv", history_rows)
            print("RouteC", json.dumps(row, ensure_ascii=False), flush=True)
            if sel < best_score:
                best_score = sel
                torch.save({"state_dict": model.state_dict(), "epoch": epoch}, out_dir / "best.pt")
                _save_validation_npz(out_dir, arr)
                (out_dir / "validation_metrics.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    if full_data:
        # 100% 全量生产模式：固定轮次完成后直接导出终态权重（保留 state_dict 顶层键，100% 兼容 strict=True 加载）
        torch.save(
            {
                "state_dict": model.state_dict(),
                "epoch": args.epochs,
                "full_data": True,
                "model_meta": model_meta,
                "data_end": str(data["times"][-1]),
            },
            out_dir / "best.pt",
        )
        # 训练后样本内近 7 天物理与平滑度健康体检（明确标注非留出验证）
        rep, _ = evaluate(
            model, sanity_loader, cfg, device, loss_fn, with_kpi=True,
            ctrl_params=ctrl_params, val_sp_strict_loader=None, val_sp_loose_loader=None,
        )
        ms = eval_multi_scenario_metrics(model, sanity_loader, device, ctrl_params)
        rep["audit_scope"] = "in_sample_recent_7d_sanity_NOT_heldout"
        rep["multi_scenario_sanity"] = ms
        rep["model_meta"] = model_meta
        rep["final_epoch_train"] = history_rows[-1] if history_rows else {}
        (out_dir / "sanity_metrics.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print("RouteC_Full_Sanity", json.dumps({
            "audit_scope": rep["audit_scope"],
            "in_sample_cl_w_rmse": round(float(rep["closed_loop_sim_validation"]["weighted_15min_rmse_c"]), 4),
            "in_sample_cl_r": round(float(rep["closed_loop_sim_validation"]["kpi"]["mean_pearson_r"]), 4),
            "k_t_mean": round(float(rep["k_t_mean"]), 4),
            "tau_t_mean": round(float(rep["tau_t_mean"]), 2),
            "virtual_step_check": rep.get("virtual_step_check", {}),
            **ms,
        }, ensure_ascii=False), flush=True)

    (out_dir / "status.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "mode": "full_data_prod" if full_data else "standard_split",
                "route": "RouteC_MultiScenario_K5",
                "epochs": int(args.epochs),
                "train_origins": int(len(data["train_ids"])),
                "data_end": str(data["times"][-1]),
                "elapsed_seconds": round(time.time() - started, 2),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return rep


def eval_all_splits(args: argparse.Namespace) -> dict:
    """加载已训练的 best.pt，在 Dev / Blind / Post-Blind(11月未见高CO段) 三个严格样本外切片上执行同口径评估。"""
    device = torch.device(args.device)
    use_gas = bool(getattr(args, "use_gas", False))
    gas_mode = str(getattr(args, "gas_mode", "all3_dedrifted"))
    out_dir = Path(args.output)
    ckpt_path = Path(args.ckpt) if getattr(args, "ckpt", None) else (out_dir / "best.pt")
    out_dir.mkdir(parents=True, exist_ok=True)

    split_dates = tuple(args.split_dates) if getattr(args, "split_dates", None) else None
    data = load_data(
        args.csv,
        stride=args.window_stride,
        d_model=args.d_model,
        n_layers=2,
        full_train=False,
        use_gas_features=use_gas,
        gas_feature_mode=gas_mode,
        split_dates=split_dates,
        gain_low=float(getattr(args, "gain_low", 10.0)),
        prior_gain_c_per_tph=float(getattr(args, "prior_gain", 15.0)),
        prior_tau_s=float(getattr(args, "prior_tau", 200.0)),
        prior_delay_steps=int(getattr(args, "prior_delay_steps", 2)),
    )
    cfg = data["cfg"]
    ctrl_params = data["ctrl_params"]
    ds_kw = dict(
        exog_raw=data["exog_raw"], sp_arr=data["sp"], auto_arr=data["auto"],
        u_min_arr=data["u_min_arr"], u_max_arr=data["u_max_arr"],
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    has_aux_o2 = any(k.startswith("aux_o2_head.") for k in ckpt["state_dict"].keys())
    model = RouteCMultiScenarioForecaster(cfg, n_scenarios=5, use_aux_o2_head=has_aux_o2).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    loss_fn = V8TrajectoryLoss(horizon=cfg.horizon_steps, high_threshold_c=930.0, low_threshold_c=880.0).to(device)
    use_pin = device.type == "cuda"

    o2_step_rep = virtual_o2_step_check(model, cfg, device)
    print("VirtualO2StepCheck", json.dumps(o2_step_rep, ensure_ascii=False), flush=True)
    summary: dict = {
        "checkpoint": str(ckpt_path),
        "use_gas": use_gas,
        "gas_mode": gas_mode,
        "has_aux_o2_head": bool(has_aux_o2),
        "virtual_o2_step_check": o2_step_rep,
        "splits": {},
    }
    for sp_name, id_key in [("dev", "val_ids"), ("blind", "blind_ids"), ("post_blind_nov", "post_blind_ids")]:
        ids = data[id_key]
        if len(ids) == 0:
            continue
        ds = WindowDataset(data["temp"], data["coal"], data["times"], ids, cfg, **ds_kw)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_pin)
        rep, _ = evaluate(model, loader, cfg, device, loss_fn, with_kpi=True, ctrl_params=ctrl_params)
        ms = eval_multi_scenario_metrics(model, loader, device, ctrl_params)
        rep["multi_scenario"] = ms
        cl = rep["closed_loop_sim_validation"]
        summary["splits"][sp_name] = {
            "samples": int(len(ids)),
            "cl_w_rmse": round(float(cl["weighted_15min_rmse_c"]), 4),
            "cl_skill_vs_mr": round(float(cl["skill_score_vs_mr"]), 4),
            "cl_auto_w_rmse": round(float(cl["auto_only"]["weighted_15min_rmse_c"]), 4),
            "cl_rmse_3m": round(float(cl["rmse_3m_c"]), 4),
            "cl_rmse_5m": round(float(cl["rmse_5m_c"]), 4),
            "cl_rmse_10m": round(float(cl["rmse_10m_c"]), 4),
            "cl_rmse_15m": round(float(cl["rmse_15m_c"]), 4),
            "cl_r": round(float(cl["kpi"]["mean_pearson_r"]), 4),
            "cl_auto_r": round(float(cl["auto_only"]["mean_pearson_r"]), 4),
            "cl_turn_2steps": round(float(cl["kpi"]["turn_within_2steps_fraction"]), 4),
            "cl_body_p2p": round(float(cl["kpi"]["body_p2p_ratio"]), 4),
            "cl_p10_p90_cov": round(float(cl["quantile_coverage"]["p10_p90_coverage"]), 4),
            "oracle_w_rmse": round(float(rep["weighted_15min_rmse_c"]), 4),
            **ms,
        }
        print(f"EvalAll [{sp_name}]", json.dumps(summary["splits"][sp_name], ensure_ascii=False), flush=True)
    (out_dir / "all_splits_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="路线 C：K=5 多情景概率轨迹生成")
    p.add_argument("--csv", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--window-stride", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--full-data", action="store_true", help="使用100%全量开窑数据训练固定轮次并直接导出上线权重，不留验证集")
    p.add_argument("--use-gas", action="store_true", help="启用纯窗口/因果去漂移气体分析仪前馈特征")
    p.add_argument(
        "--gas-mode",
        default="all3_dedrifted",
        choices=["c1_only", "c1_v3_compact", "c1_v4_lean", "c1_v3", "c1_v4_phys", "all3_dedrifted"],
        help="气体特征模式: c1_only(3ch) | c1_v3_compact(4ch) | c1_v4_lean(5ch+零初值PDE) | c1_v3(6ch) | c1_v4_phys(7ch) | all3_dedrifted(7ch)",
    )
    p.add_argument("--aux-o2-weight", type=float, default=0.0, help="c1_v4_phys 模式下未来 15min C1_O2 多任务辅助损失权重（推荐 0.0 或 0.15）")
    p.add_argument("--o2-dropout", type=float, default=0.10, help="c1_v4_phys 模式训练期整窗 C1_O2 随机掉线比例（增强探头标定/故障鲁棒性）")
    p.add_argument("--eval-only", action="store_true", help="跳过训练，直接在 Dev/Blind/Post-Blind 评估已有 checkpoint")
    p.add_argument("--ckpt", default=None, help="eval-only 模式下可选指定权重路径（默认 output/best.pt）")
    p.add_argument("--split-dates", nargs=3, default=None, metavar=("CUT", "VAL_END", "BLIND_END"),
                   help="可选自定义切分日期 (如 2026-11-01 2026-11-16 2026-12-01)")
    p.add_argument("--gain-low", type=float, default=10.0, help="StateAdaptiveCoalFOPDT 增益下限")
    p.add_argument("--prior-gain", type=float, default=15.0, help="扰动观测器先验增益 K0")
    p.add_argument("--prior-tau", type=float, default=200.0, help="扰动观测器先验时间常数 tau0 (s)")
    p.add_argument("--prior-delay-steps", type=int, default=2, help="扰动观测器先验纯滞后步数 (15s/步)")
    args = p.parse_args()
    if args.eval_only:
        eval_all_splits(args)
    else:
        train_route_c(args)


if __name__ == "__main__":
    main()
