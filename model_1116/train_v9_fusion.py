"""V9.1 极简定型版：热力学扰动观测器 (A) + K=5 多情景概率轨迹 (C) + 方差正则 GMM-IV (Step B) + 8 轮充分 Polish。

第一性原理与消融定型依据：
1. 保留 RouteC 全面胜出（Dev CL w_rmse=21.49℃, 全自动 18.79℃, r=0.479, turn_2s=64.0%, 100样本 56:44）的
   纯净架构与极简 Loss：绝不对概率加权期望曲线强拉振幅，仅由 Winner-Takes-All 最佳单情景承担完整波形振幅；
2. 仅叠加经 V9 消融验证严格有益的 Step B 方差正则闭环 GMM-IV（sp_strict≈1.05℃, k_t≈17.1±1.5, tau_t≈184±8s），
   并将 Step B 后的 Polish 从 4 轮扩充至 8 轮（lr=2e-4 Cosine 退火），彻底消化物理头更新后的闭环增益变化；
3. 严守 Blind Test 零触碰协议：默认仅跑 Dev，确认锁模后再传 --eval-blind-test 或 --blind-only 运行一次性盲测。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from control_forecast import ForecastConfig
from exp_route_a_disturb_observer import set_seed
from exp_route_c_multi_scenario import (
    RouteCMultiScenarioForecaster,
    eval_multi_scenario_metrics,
)
from loss_and_metrics import (
    ConditionalGMMIVLoss,
    V8TrajectoryLoss,
    pinball_quantile_loss,
    simulate_known_closed_loop_rollout_torch,
)
from train_control_forecast import (
    SEED,
    SPStepDataset,
    WindowDataset,
    _save_validation_npz,
    evaluate,
    load_data,
)


# 直接复用已通过全面验证的 RouteC 纯净架构作为 V9.1 主模型
V9FusionForecaster = RouteCMultiScenarioForecaster


def _run_v91_step_a(
    stage_name: str,
    epochs: int,
    lr: float,
    model: V9FusionForecaster,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_sp_strict_loader: DataLoader,
    val_sp_loose_loader: DataLoader,
    cfg: ForecastConfig,
    ctrl_params: dict[str, float],
    loss_fn: V8TrajectoryLoss,
    device: torch.device,
    out_dir: Path,
    history: list[dict],
    save_ckpt_name: str,
    started: float,
) -> tuple[dict, dict, float]:
    """V9.1 Step A / Polish 极简训练循环（100% 忠实于 RouteC 的极简 4+1 项正交 Loss）。

    公式:
      L_total = 0.60 * L_WTA(sim_win, y) + 0.40 * L_traj(sim_mean, y)
              + 2.00 * CE(scen_logits, win_idx) + 1.00 * L_coal(sim_u_auto, u_true_auto)
              + 0.25 * L_pinball(q10, q90 | detach(sim_mean))
    """
    for p in model.parameters():
        p.requires_grad_(True)
    for p in model.coal_response.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)

    best_score = float("inf")
    best_rep, best_arr = None, None
    w_h = loss_fn.horizon_weights.to(device)

    for epoch in range(1, epochs + 1):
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

            out = model(
                th, ch, cc, fc, cm, cs,
                exog_hist=ex, state_extra=se, detach_forced=True,
                current_temp=ct, current_sp=csp,
            )
            bsz, k_num, h_len = out["free_scenarios_c"].shape

            # 1) K=5 条物理一致情景批量可微动态限幅闭环仿真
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
            sim_u_k = sim_u_all.view(bsz, k_num, h_len)  # [B, K, H]

            # 2) Winner-Takes-All：仅最佳单情景拉满振幅拟合完整波形，彻底避免期望削峰冲突
            per_k_err = (
                F.smooth_l1_loss(sim_t_k, y_true[:, None, :].expand_as(sim_t_k), reduction="none", beta=8.0)
                * w_h[None, None, :]
            ).mean(dim=2)
            win_idx = per_k_err.detach().argmin(dim=1)
            b_idx = torch.arange(bsz, device=device)
            sim_win = sim_t_k[b_idx, win_idx]
            l_wta = (
                loss_fn(sim_win, y_true, ct)["total"]
                + 0.50 * F.smooth_l1_loss(sim_win.std(dim=1), y_true.std(dim=1), beta=4.0)
            )

            # 3) 条件情景概率交叉熵校准
            l_cls = F.cross_entropy(out["scenario_logits"], win_idx)

            # 4) 概率加权期望轨迹极简对齐（不强加振幅拉伸）+ 全自动煤量轨迹一致性
            probs = out["scenario_probs"]
            sim_mean = (probs[:, :, None] * sim_t_k).sum(dim=1)
            sim_u_mean = (probs[:, :, None] * sim_u_k).sum(dim=1)
            l_mean = loss_fn(sim_mean, y_true, ct)["total"]
            l_coal = F.smooth_l1_loss(sim_u_mean[is_auto], fc[is_auto], beta=1.0) if is_auto.any() else torch.tensor(0.0, device=device)

            # 5) 独立非交叉分位数风险带（中心 detach）
            sim_c = sim_mean.detach()
            l_q = pinball_quantile_loss(
                sim_c - out["lower_spread_c"],
                sim_c,
                sim_c + out["upper_spread_c"],
                y_true,
                weights=w_h,
                include_q50=False,
            )

            loss = 0.60 * l_wta + 0.40 * l_mean + 2.00 * l_cls + 1.00 * l_coal + 0.25 * l_q
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tot_loss += float(loss.item()) * bsz
            n_seen += bsz

        sched.step()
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
            "stage": f"{stage_name}-{epoch}",
            "train_loss": round(tot_loss / max(n_seen, 1), 4),
            "cl_w_rmse": round(cl_rmse, 4),
            "cl_skill": round(float(cl["skill_score_vs_mr"]), 4),
            "auto_w_rmse": round(float(cl["auto_only"]["weighted_15min_rmse_c"]), 4),
            "rmse_3m": round(float(cl["rmse_3m_c"]), 4),
            "rmse_5m": round(float(cl["rmse_5m_c"]), 4),
            "rmse_10m": round(float(cl["rmse_10m_c"]), 4),
            "rmse_15m": round(float(cl["rmse_15m_c"]), 4),
            "cl_r": round(cl_r, 4),
            "cl_body_p2p": round(cl_body, 4),
            "cl_turn_2s": round(float(cl["kpi"]["turn_within_2steps_fraction"]), 4),
            "cl_coal_corr": round(float(cl["sim_coal_corr"]), 4),
            "p10_p90_cov": round(float(cl["quantile_coverage"]["p10_p90_coverage"]), 4),
            "k_t_mean": round(float(rep["k_t_mean"]), 3),
            "tau_t_mean": round(float(rep["tau_t_mean"]), 1),
            "sp_strict": round(float(rep["sp_step_strict_validation"]["sp_cl_mean_curve_rmse_c"]), 3),
            "best_of_5": ms["best_of_5_rmse_c"],
            "prob_mean_rmse": ms["prob_mean_rmse_c"],
            "sel_score": round(sel, 4),
            "elapsed_s": round(time.time() - started, 1),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        print("V9.1", json.dumps(row, ensure_ascii=False), flush=True)

        if sel < best_score:
            best_score = sel
            best_rep, best_arr = rep, arr
            torch.save({"state_dict": model.state_dict(), "stage": f"{stage_name}-{epoch}"}, out_dir / save_ckpt_name)
            _save_validation_npz(out_dir, arr)

    return best_rep, best_arr, best_score


@torch.no_grad()
def _feedback_step_b_to_observer(
    model: V9FusionForecaster,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """V9.2 核心闭环自洽反哺：汇总 Step B 辨识后的物理响应头 (K_t, tau_t, dead_t, w_basis)
    并同步更新前端 CausalThermalDisturbanceObserver 的 12-基脉冲响应核，彻底消除前后端增益失配。
    """
    model.eval()
    k_list, tau_list, dead_list, w_list = [], [], [], []
    for batch in loader:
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
        out = model(th, ch, cc, fc, cm, cs, exog_hist=ex, state_extra=se, detach_forced=True, current_temp=ct, current_sp=csp)
        k_list.append(out["k_t"].cpu())
        tau_list.append(out["tau_t"].cpu())
        dead_list.append(out["dead_time_t"].cpu())
        w_list.append(out["w_basis"].cpu())

    k_mean = float(torch.cat(k_list).mean().item())
    tau_mean = float(torch.cat(tau_list).mean().item())
    dead_mean = float(torch.cat(dead_list).mean().item())
    w_mean = torch.cat(w_list, dim=0).mean(dim=0)

    before = {
        "k_before": float(model.observer.k_obs.item()),
        "tau_before": float(model.observer.tau_obs.item()),
        "dead_before": float(model.observer.dead_s_obs.item()),
    }
    model.observer.update_from_identified_plant(
        k_mean=k_mean,
        tau_mean=tau_mean,
        dead_s_mean=dead_mean,
        w_basis_mean=w_mean,
        basis_deads_s=model.coal_response.multi_basis_deads,
        basis_taus_s=model.coal_response.multi_basis_taus,
    )
    info = {
        **before,
        "k_after": round(k_mean, 4),
        "tau_after": round(tau_mean, 2),
        "dead_after": round(dead_mean, 2),
    }
    print("V9.2-ObserverFeedback", json.dumps(info, ensure_ascii=False), flush=True)
    return info


def _run_blind_eval(
    model: V9FusionForecaster,
    data: dict,
    ds_kw: dict,
    cfg: ForecastConfig,
    ctrl_params: dict[str, float],
    loss_fn: V8TrajectoryLoss,
    device: torch.device,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict:
    """加载最佳锁模权重并在 Blind Test (10-15~10-30) 运行一次性盲测评估。"""
    best_ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    sd = best_ckpt["state_dict"]
    model.load_state_dict(sd, strict=False)
    if "observer.k_obs" not in sd:
        model.observer.kernel_has_delay.fill_(0)
    use_pin = device.type == "cuda"
    blind_ds = WindowDataset(data["temp"], data["coal"], data["times"], data["blind_ids"], cfg, **ds_kw)
    bl_sp_strict_ds = SPStepDataset(
        data["temp"], data["coal"], data["times"], data["bl_sp_strict"], data["bl_dsp_strict"],
        cfg, iv_state_stats=data["iv_state_stats"], **ds_kw,
    )
    bl_sp_loose_ds = SPStepDataset(
        data["temp"], data["coal"], data["times"], data["bl_sp_loose"], data["bl_dsp_loose"],
        cfg, iv_state_stats=data["iv_state_stats"], **ds_kw,
    )
    blind_loader = DataLoader(blind_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_pin)
    bl_strict_loader = DataLoader(bl_sp_strict_ds, batch_size=128, shuffle=False, num_workers=0)
    bl_loose_loader = DataLoader(bl_sp_loose_ds, batch_size=128, shuffle=False, num_workers=0)
    blind_rep, blind_arr = evaluate(
        model, blind_loader, cfg, device, loss_fn, with_kpi=True,
        ctrl_params=ctrl_params, val_sp_strict_loader=bl_strict_loader, val_sp_loose_loader=bl_loose_loader,
    )
    blind_rep["multi_scenario_validation"] = eval_multi_scenario_metrics(model, blind_loader, device, ctrl_params)
    _save_validation_npz(out_dir, blind_arr, filename="blind_predictions.npz")
    (out_dir / "blind_metrics.json").write_text(json.dumps(blind_rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("V9.1 BLIND:", json.dumps({
        "samples": blind_rep["samples"],
        "cl_w_rmse": blind_rep["closed_loop_sim_validation"]["weighted_15min_rmse_c"],
        "skill": blind_rep["closed_loop_sim_validation"]["skill_score_vs_mr"],
        "auto_w_rmse": blind_rep["closed_loop_sim_validation"]["auto_only"]["weighted_15min_rmse_c"],
        "pearson_r": blind_rep["closed_loop_sim_validation"]["kpi"]["mean_pearson_r"],
        "turn_2s": blind_rep["closed_loop_sim_validation"]["kpi"]["turn_within_2steps_fraction"],
        "body_p2p": blind_rep["closed_loop_sim_validation"]["kpi"]["body_p2p_ratio"],
        "p10_p90_cov": blind_rep["closed_loop_sim_validation"]["quantile_coverage"]["p10_p90_coverage"],
        **blind_rep["multi_scenario_validation"],
    }, ensure_ascii=False), flush=True)
    return blind_rep


def train_v9(args: argparse.Namespace) -> dict:
    """运行 V9.1 极简定型版三阶段 EM 流水线（Step A -> Step B 方差正则 GMM-IV -> 8 轮充分 Polish）。"""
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
    model = V9FusionForecaster(cfg, n_scenarios=5).to(device)
    loss_fn = V8TrajectoryLoss(horizon=cfg.horizon_steps, high_threshold_c=930.0, low_threshold_c=880.0).to(device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 支持锁模后仅补跑一次性 Blind Test（避免重复训练）
    if args.blind_only:
        return _run_blind_eval(model, data, ds_kw, cfg, ctrl_params, loss_fn, device, args, out_dir)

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
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=use_pin, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_pin)
    train_sp_loader = DataLoader(train_sp_ds, batch_size=min(256, max(16, len(train_sp_ds))), shuffle=True, num_workers=0)
    val_sp_strict_loader = DataLoader(val_sp_strict_ds, batch_size=128, shuffle=False, num_workers=0)
    val_sp_loose_loader = DataLoader(val_sp_loose_ds, batch_size=128, shuffle=False, num_workers=0)

    iv_loss_fn = ConditionalGMMIVLoss(horizon=cfg.horizon_steps, n_instruments=4).to(device)
    history: list[dict] = []
    started = time.time()

    if args.resume_from_stepb:
        # 严格控制变量实验模式：直接加载已辨识好的 best_stepB.pt（兼容旧版无 k_obs buffer 的 checkpoint）
        ckpt_b = torch.load(args.resume_from_stepb, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_b["state_dict"], strict=False)
        print("V9.2 loaded StepB checkpoint:", args.resume_from_stepb, flush=True)
    else:
        # 阶段 1: Step A（固定先验 S_0，训练极简多情景主干）
        _run_v91_step_a(
            "sA1", args.epochs, args.lr, model, train_loader, val_loader,
            val_sp_strict_loader, val_sp_loose_loader, cfg, ctrl_params, loss_fn,
            device, out_dir, history, "best_stepA1.pt", started,
        )

        # 阶段 2: Step B（冻结主干，带轻量方差正则的闭环 GMM-IV 无偏辨识 S_phi）
        ckpt_a1 = torch.load(out_dir / "best_stepA1.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt_a1["state_dict"])
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.coal_response.parameters():
            p.requires_grad_(True)
        opt_iv = torch.optim.AdamW(model.coal_response.parameters(), lr=5e-4, weight_decay=1e-4)

        for iv_ep in range(1, args.iv_epochs + 1):
            model.eval()
            model.coal_response.train()
            tot_iv, nb = 0.0, 0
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
                tot_iv += float(loss_iv.item())
                nb += 1
            if iv_ep % 5 == 0 or iv_ep == args.iv_epochs:
                print("V9.2-sB", json.dumps({"iv_epoch": iv_ep, "iv_loss": round(tot_iv / max(nb, 1), 4), "elapsed_s": round(time.time() - started, 1)}), flush=True)
        torch.save({"state_dict": model.state_dict(), "stage": "sB"}, out_dir / "best_stepB.pt")

    # 阶段 2.5 (V9.2 核心升级): 将 Step B 辨识出的 12-基物理核反哺回前端扰动观测器，实现前后端物理自洽！
    fb_info = _feedback_step_b_to_observer(model, train_loader, device)

    # 阶段 3: 反哺后自洽 Polish（默认 4 轮，防后期过拟合）
    final_rep, _, best_polish_score = _run_v91_step_a(
        "polish", args.polish_epochs, args.lr * 0.5, model, train_loader, val_loader,
        val_sp_strict_loader, val_sp_loose_loader, cfg, ctrl_params, loss_fn,
        device, out_dir, history, "best.pt", started,
    )
    final_rep["observer_feedback"] = fb_info
    (out_dir / "validation_metrics.json").write_text(json.dumps(final_rep, ensure_ascii=False, indent=2), encoding="utf-8")

    protocol = {
        "version": "V9.1_Minimal_Observer_MultiScenario_GMMIV",
        "seed": SEED,
        "ctrl_params": ctrl_params,
        "split_info": data["split_info"],
        "epochs": args.epochs,
        "iv_epochs": args.iv_epochs,
        "polish_epochs": args.polish_epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "d_model": args.d_model,
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.eval_blind_test and len(data["blind_ids"]) > 0:
        _run_blind_eval(model, data, ds_kw, cfg, ctrl_params, loss_fn, device, args, out_dir)

    (out_dir / "status.json").write_text(
        json.dumps({
            "status": "completed",
            "version": "V9.1_Minimal_Observer_MultiScenario_GMMIV",
            "cl_sim_w_rmse": final_rep["closed_loop_sim_validation"]["weighted_15min_rmse_c"],
            "best_polish_score": best_polish_score,
            "elapsed_seconds": time.time() - started,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return final_rep


def main() -> None:
    p = argparse.ArgumentParser(description="V9.1 极简定型版（热扰动观测器 + K=5 多情景 + 方差正则 GMM-IV + 8 轮 Polish）")
    p.add_argument("--csv", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--window-stride", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--iv-epochs", type=int, default=25)
    p.add_argument("--polish-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--eval-blind-test", action="store_true")
    p.add_argument("--blind-only", action="store_true", help="仅加载 output/best.pt 在 Blind Test 跑一次性盲测")
    p.add_argument("--resume-from-stepb", default=None, help="可选：直接加载已有 best_stepB.pt 执行 12-基反哺与 Polish")
    args = p.parse_args()
    train_v9(args)


if __name__ == "__main__":
    main()
