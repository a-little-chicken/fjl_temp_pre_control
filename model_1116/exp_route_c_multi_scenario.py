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


class RouteCMultiScenarioForecaster(nn.Module):
    """路线 C 主模型：K=5 多情景概率轨迹生成器（基于纯热扰动观测器 + 模态嵌入解码）。"""

    def __init__(
        self,
        cfg: ForecastConfig,
        n_scenarios: int = 5,
        c_temp: int = C_TEMP_V8,
        c_coal: int = C_COAL,
        c_exog: int | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.n_scenarios = int(n_scenarios)
        self.use_exogenous = bool(cfg.use_exogenous)
        self.d_model = int(cfg.d_model)
        c_exog_eff = int(cfg.exog_channels if c_exog is None else c_exog)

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
        in_ch = 6 + c_temp + (c_exog_eff if self.use_exogenous else 0)
        self.in_proj = nn.Sequential(nn.Conv1d(in_ch, self.d_model, kernel_size=3, padding=0), nn.GELU())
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
        self.query_cond = nn.Linear(self.d_model + 4, self.d_model)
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
            nn.Linear(self.d_model + 4, 48),
            nn.GELU(),
            nn.Linear(48, self.n_scenarios),
        )
        # 附加分位数校准头（与情景离散度结合）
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
        disturb_feats, d_temp_c, regime_amp = self.observer(temp_hist, coal_hist)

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

        cond_vec = torch.cat([context, op_pt, regime_amp], dim=-1)
        fut_pos = self.fut_pos_proj(self.fut_fourier_feats.to(dtype=temp_hist.dtype))
        q = fut_pos.expand(bsz, -1, -1) + self.query_cond(cond_vec)[:, None, :]
        a_out, _ = self.cross_attn(q, mem, mem, need_weights=False)
        dec = self.attn_norm(q + a_out)  # [B, H, D]
        for blk in self.dec_blocks:
            dec = blk(dec)

        # 共享纯扰动谐波先验 + K=5 个独立情景分支
        gate_raw = self.harm_gate_net(torch.cat([context, regime_amp], dim=-1))
        d_prior = self.harmonic_prior(d_temp_c, torch.sigmoid(gate_raw[:, 0:1]) * 1.2, F.softplus(gate_raw[:, 1:2]) + 0.15)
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
        return {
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

    model = RouteCMultiScenarioForecaster(cfg, n_scenarios=5).to(device)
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

            loss = 0.60 * l_wta + 0.40 * l_mean + 2.0 * l_cls + 1.0 * l_coal + 0.25 * l_q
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
    model = RouteCMultiScenarioForecaster(cfg, n_scenarios=5).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    loss_fn = V8TrajectoryLoss(horizon=cfg.horizon_steps, high_threshold_c=930.0, low_threshold_c=880.0).to(device)
    use_pin = device.type == "cuda"

    summary: dict = {"checkpoint": str(ckpt_path), "use_gas": use_gas, "splits": {}}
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
        choices=["c1_only", "c1_v3_compact", "c1_v3", "all3_dedrifted"],
        help="气体特征模式: c1_only(3ch) | c1_v3_compact(4ch) | c1_v3(6ch) | all3_dedrifted(7ch)",
    )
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
