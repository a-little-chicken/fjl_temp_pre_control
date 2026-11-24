"""路线 B：多变量耦合热工状态空间（Coupled Thermal State-Space）联合演化预测脚本。

第一性原理核心思想：
1. 因果滞后诊断证实：阶梯炉健康温度、分解炉出口压力、二次风温与分解炉出口温度高度同步耦合（lag=-45s~+30s），
   并非单向静态特征，而是同一热力系统中的耦合状态变量。
2. 本脚本抛弃“一次性并行吐出单变量温度”的静态解码范式，改用隐状态递归欧拉步进状态空间（Neural Coupled SSM）：
   在未来每一步 k=1..60 联合演化 4 维显式物理状态 z_k = [ΔT_fjl, ΔT_ladder, ΔT_sat, ΔP_fjl]：
     h_k = GRUCell([z_{k-1}, inflight_step_k, time_feat_k], h_{k-1})
     z_k = z_{k-1} + Δz(h_k)
3. 训练时除监督分解炉温度外，同时联合监督未来 60 步的阶梯炉健康温度、二次风温与分解炉压力演化，
   强迫隐状态学习真实的“阶梯炉放热 ↔ 压力/风温 ↔ 分解炉温度”耦合热力学动力学。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from control_forecast import (
    ForecastConfig,
    JointMultiVarPatchEncoder,
    StateAdaptiveCoalFOPDT,
    build_coal_features,
    build_exogenous_and_balance_features_v8,
    build_temp_features_v8,
    coal_recent_stats,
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


class CoupledWindowDataset(Dataset):
    """在标准 WindowDataset 基础上额外提供未来 60 步耦合状态真值 [ΔT_ladder, ΔT_sat, ΔP_fjl]。

    raw exog9 列顺序（见 train_control_forecast.py）:
      0: kiln_feed, 1: alt_fuel, 2: c5b_valve, 3: sat_temp, 4: kiln_current,
      5: decompose_press, 6: ladder_pressure, 7: ladder_healthy, 8: ladder_health_frac
    """

    def __init__(
        self,
        temp: np.ndarray,
        coal: np.ndarray,
        times: np.ndarray,
        origins: np.ndarray,
        cfg: ForecastConfig,
        exog_raw: np.ndarray,
        sp_arr: np.ndarray,
        auto_arr: np.ndarray,
        u_min_arr: np.ndarray | None = None,
        u_max_arr: np.ndarray | None = None,
    ):
        self.base_ds = WindowDataset(
            temp, coal, times, origins, cfg,
            exog_raw=exog_raw, sp_arr=sp_arr, auto_arr=auto_arr,
            u_min_arr=u_min_arr, u_max_arr=u_max_arr,
        )
        self.exog = exog_raw
        self.origins = origins
        self.h = cfg.horizon_steps

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item = self.base_ds[i]
        o = int(self.origins[i])
        # 提取未来 H 步的 [ladder_healthy(col 7), sat_temp(col 3), decompose_press(col 5)] 相对 t0 增量并标准化
        fut_ladder = (self.exog[o + 1 : o + 1 + self.h, 7] - self.exog[o, 7]) / 40.0
        fut_sat = (self.exog[o + 1 : o + 1 + self.h, 3] - self.exog[o, 3]) / 30.0
        fut_press = (self.exog[o + 1 : o + 1 + self.h, 5] - self.exog[o, 5]) / 80.0
        aux_fut = np.stack([
            np.clip(fut_ladder, -6.0, 6.0),
            np.clip(fut_sat, -6.0, 6.0),
            np.clip(fut_press, -6.0, 6.0),
        ], axis=-1).astype(np.float32)  # [H, 3]
        item["aux_future_states"] = torch.from_numpy(aux_fut)
        return item


class RouteBCoupledSSMForecaster(nn.Module):
    """路线 B 主模型：多变量耦合热工状态空间（递归步进动力学 + 耦合多变量联合演化）。"""

    def __init__(self, cfg: ForecastConfig, c_temp: int = C_TEMP_V8, c_coal: int = C_COAL, c_exog: int = C_EXOG_V8):
        super().__init__()
        self.cfg = cfg
        self.use_exogenous = bool(cfg.use_exogenous)
        self.c_exog = int(c_exog)
        self.d_model = int(cfg.d_model)

        # 复用多变量编码器提取初始热工隐状态
        self.encoder = JointMultiVarPatchEncoder(cfg, c_temp, c_coal, c_exog=self.c_exog)
        self.coal_response = StateAdaptiveCoalFOPDT(cfg)

        # 初始隐状态投影：由全局 context + 工作点状态 初始化 GRU 动力学状态 h_0
        self.init_state_proj = nn.Sequential(
            nn.Linear(self.d_model + 2, self.d_model),
            nn.Tanh(),
        )
        # 步进动力学单元：每步接收 [上一步 4 维物理状态, 在途煤量微步增量, 时间编码(sin/cos/t_norm), 全局静态上下文残差]
        self.step_in_dim = 4 + 1 + 3 + self.d_model
        self.ssm_cell = nn.GRUCell(self.step_in_dim, self.d_model)
        # 欧拉微分增量头：输出 [dT_fjl, dT_ladder, dT_sat, dP_fjl] 的单步增量（缩放后）
        self.delta_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 4),
        )
        # 非交叉分位数带宽头
        self.spread_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 2),
        )

        # 预计算未来 60 步时间特征 [H, 3]
        t_norm = torch.linspace(0.0, 1.0, cfg.horizon_steps)
        time_feats = torch.stack([t_norm, torch.sin(2.0 * np.pi * t_norm), torch.cos(2.0 * np.pi * t_norm)], dim=-1)
        self.register_buffer("time_feats", time_feats)

        steps = torch.arange(1, cfg.horizon_steps + 1, dtype=torch.float32)
        origin_gate = 1.0 - torch.exp(-steps / max(cfg.origin_ramp_steps, 1e-3))
        self.register_buffer("origin_gate", origin_gate.view(1, -1))

    def encode_context(
        self,
        temp_hist: torch.Tensor,
        coal_hist: torch.Tensor,
        exog_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """编码历史多变量特征并返回全局上下文 context [B, D]。"""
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
        bsz = temp_hist.shape[0]
        h_steps = self.cfg.horizon_steps
        _, context = self.encoder(temp_hist, coal_hist, exog_hist=exog_hist)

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
        # 计算在途煤量每一步的增量，作为外生已知热输入送入状态空间步进
        inflight_prev = F.pad(inflight_delta_c[:, :-1], (1, 0), value=0.0)
        d_inflight = (inflight_delta_c - inflight_prev).detach() / 5.0  # [B, H]

        if current_temp is not None and current_sp is not None:
            inv_s = 1.0 / max(self.cfg.temperature_scale_c, 1.0)
            ct = current_temp.reshape(-1).to(temp_hist.dtype)
            csp = current_sp.reshape(-1).to(temp_hist.dtype)
            op_pt = torch.stack([((ct - csp) * inv_s).clamp(-6.0, 6.0), ((ct - 900.0) * inv_s).clamp(-6.0, 6.0)], dim=-1)
        else:
            op_pt = torch.zeros(bsz, 2, device=temp_hist.device, dtype=temp_hist.dtype)

        # 递归状态空间步进展开 60 步
        h_state = self.init_state_proj(torch.cat([context, op_pt], dim=-1))  # [B, D]
        z_cur = torch.zeros(bsz, 4, device=temp_hist.device, dtype=temp_hist.dtype)  # [ΔT_fjl/15, ΔT_lad/40, ΔT_sat/30, ΔP/80]

        z_list = []
        h_list = []
        tf = self.time_feats.to(dtype=temp_hist.dtype)
        for k in range(h_steps):
            tk = tf[k : k + 1].expand(bsz, -1)
            step_in = torch.cat([z_cur, d_inflight[:, k : k + 1], tk, context], dim=-1)
            h_state = self.ssm_cell(step_in, h_state)
            # 限制单步增量物理平滑性（tanh 软饱和，避免长步积分爆炸）
            dz = 0.25 * torch.tanh(self.delta_head(h_state))
            z_cur = z_cur + dz
            z_list.append(z_cur)
            h_list.append(h_state)

        z_traj = torch.stack(z_list, dim=1)  # [B, H, 4]
        h_traj = torch.stack(h_list, dim=1)  # [B, H, D]

        # 分解炉自由轨迹 = 状态空间积分温度 * scale + 在途尾煤衰减
        free_base = z_traj[:, :, 0] * self.cfg.temperature_scale_c * self.origin_gate
        free = free_base + inflight_delta_c.detach()
        aux_pred = z_traj[:, :, 1:4]  # [B, H, 3] 归一化预测 [ladder, sat, press]

        spreads = F.softplus(self.spread_head(h_traj)) * self.cfg.temperature_scale_c
        lower_spread = spreads[:, :, 0] * self.origin_gate
        upper_spread = spreads[:, :, 1] * self.origin_gate

        forced_used = forced_delta.detach() if detach_forced else forced_delta
        temperature_delta = free + forced_used
        return {
            "aux_future_pred": aux_pred,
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


def train_route_b(args: argparse.Namespace) -> dict:
    """运行路线 B 端到端训练与 Dev 验证（完全复用 V8 数据划分与评估标尺）。"""
    set_seed(SEED)
    device = torch.device(args.device)
    data = load_data(args.csv, stride=args.window_stride, d_model=args.d_model, n_layers=3)
    cfg = data["cfg"]
    ctrl_params = data["ctrl_params"]

    ds_kw = dict(
        exog_raw=data["exog_raw"],
        sp_arr=data["sp"],
        auto_arr=data["auto"],
        u_min_arr=data["u_min_arr"],
        u_max_arr=data["u_max_arr"],
    )
    train_ds = CoupledWindowDataset(data["temp"], data["coal"], data["times"], data["train_ids"], cfg, **ds_kw)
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

    model = RouteBCoupledSSMForecaster(cfg).to(device)
    loss_fn = V8TrajectoryLoss(horizon=cfg.horizon_steps, high_threshold_c=930.0, low_threshold_c=880.0).to(device)
    iv_loss_fn = ConditionalGMMIVLoss(horizon=cfg.horizon_steps, n_instruments=4).to(device)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in model.parameters():
        p.requires_grad_(True)
    for p in model.coal_response.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)

    best_score = float("inf")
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
            aux_true = batch["aux_future_states"].to(device, non_blocking=True)
            is_auto = batch["is_full_auto"].to(device, non_blocking=True) > 0.5
            u_min_b = batch["u_min"].to(device, non_blocking=True)
            u_max_b = batch["u_max"].to(device, non_blocking=True)
            prev_err = batch["prev_err"].to(device, non_blocking=True)
            prev_de = batch["prev_de"].to(device, non_blocking=True)
            prev_du = batch["prev_du"].to(device, non_blocking=True)

            out = model(th, ch, cc, fc, cm, cs, exog_hist=ex, state_extra=se, detach_forced=True, current_temp=ct, current_sp=csp)

            # 1) 可微动态限幅闭环温度损失 + 振幅/水位对齐
            sim_t, sim_u = simulate_known_closed_loop_rollout_torch(
                out["free_delta_c"], out["step_response_full"].detach(), ct, cc, spf,
                ctrl_params=ctrl_params, dt_s=cfg.dt_seconds, prev_error=prev_err, prev_de=prev_de, prev_du=prev_du, u_min=u_min_b, u_max=u_max_b,
            )
            cl_terms = loss_fn(sim_t, y_true, ct)
            l_cl_amp = F.smooth_l1_loss(sim_t.std(dim=1), y_true.std(dim=1), beta=4.0)
            l_cl_lvl = F.smooth_l1_loss(sim_t.mean(dim=1), y_true.mean(dim=1), beta=4.0)
            l_cl_temp = cl_terms["total"] + 0.55 * l_cl_amp + 0.25 * l_cl_lvl

            # 2) 多变量耦合状态联合演化监督 [ladder_healthy, sat_temp, decompose_press]
            l_aux = F.smooth_l1_loss(out["aux_future_pred"], aux_true, beta=0.5)

            # 3) 全自动煤量闭环一致性
            if is_auto.any():
                u_sim_a, u_true_a = sim_u[is_auto], fc[is_auto]
                l_coal = F.smooth_l1_loss(u_sim_a, u_true_a, beta=1.0)
                us0 = u_sim_a - u_sim_a.mean(dim=1, keepdim=True)
                ut0 = u_true_a - u_true_a.mean(dim=1, keepdim=True)
                corr = (us0 * ut0).sum(dim=1) / (us0.norm(dim=1) * ut0.norm(dim=1) + 1e-4)
                l_coal_corr = (1.0 - corr).mean()
            else:
                l_coal = torch.tensor(0.0, device=device)
                l_coal_corr = torch.tensor(0.0, device=device)

            sim_c = sim_t.detach()
            l_q = pinball_quantile_loss(
                sim_c - out["lower_spread_c"], sim_c, sim_c + out["upper_spread_c"], y_true,
                weights=loss_fn.horizon_weights, include_q50=False,
            )

            loss = l_cl_temp + 4.0 * l_aux + 1.0 * l_coal + 0.35 * l_coal_corr + 0.25 * l_q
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
            "selection_score": round(sel, 4),
            "elapsed_s": round(time.time() - started, 1),
        }
        print("RouteB", json.dumps(row, ensure_ascii=False), flush=True)
        if sel < best_score:
            best_score = sel
            torch.save({"state_dict": model.state_dict(), "epoch": epoch}, out_dir / "best.pt")
            _save_validation_npz(out_dir, arr)

    # 轻量 Step B GMM-IV
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.coal_response.parameters():
        p.requires_grad_(True)
    opt_iv = torch.optim.AdamW(model.coal_response.parameters(), lr=5e-4, weight_decay=1e-4)
    for _ in range(args.iv_epochs):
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
            var_reg = 0.05 * out["k_t"].var(unbiased=False) + 0.0005 * out["tau_t"].var(unbiased=False)
            loss_iv = iv_t + 0.5 * iv_u + 1.5 * out["prior_loss"] + var_reg
            opt_iv.zero_grad(set_to_none=True)
            loss_iv.backward()
            torch.nn.utils.clip_grad_norm_(model.coal_response.parameters(), 1.0)
            opt_iv.step()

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
            "route": "RouteB_CoupledThermalSSM",
            "cl_sim_w_rmse": final_rep["closed_loop_sim_validation"]["weighted_15min_rmse_c"],
            "elapsed_seconds": time.time() - started,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("RouteB FINAL:", json.dumps({
        "cl_w_rmse": final_rep["closed_loop_sim_validation"]["weighted_15min_rmse_c"],
        "skill": final_rep["closed_loop_sim_validation"]["skill_score_vs_mr"],
        "endpoint_rmse": final_rep["closed_loop_sim_validation"]["endpoint_rmse_c"],
        "pearson_r": final_rep["closed_loop_sim_validation"]["kpi"]["mean_pearson_r"],
        "body_p2p": final_rep["closed_loop_sim_validation"]["kpi"]["body_p2p_ratio"],
        "turn_2s": final_rep["closed_loop_sim_validation"]["kpi"]["turn_within_2steps_fraction"],
        "sim_coal_corr": final_rep["closed_loop_sim_validation"]["sim_coal_corr"],
    }, ensure_ascii=False), flush=True)
    return final_rep


def main() -> None:
    p = argparse.ArgumentParser(description="路线 B：多变量耦合热工状态空间联合演化预测")
    p.add_argument("--csv", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--window-stride", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=384)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--iv-epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    train_route_b(args)


if __name__ == "__main__":
    main()
