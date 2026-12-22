#!/usr/bin/env python3
"""通用多子公司 V10.1 全维度工程验收 CLI（离线三段汇总 + 突发回放 + CPU 延迟 + 6h 三对象闭环 MPC 压测 + 四联图）。

核心特性（零硬编码子公司参数，跨厂通用）：
1. 自动从 `--ckpt` 读取该厂锁模的 `CompactV10Config`（含 `coal_gain / coal_tau / coal_dead`），
   按比例自动生成该厂对应的三组失配被控对象：`Nominal` / `FastHarsh (+33% 增益, 0.65×τ, 0.5×θ)` / `SlowLow (-33% 增益, 1.4×τ, 1.5×θ)`；
2. 若未指定 `--cl-start`，自动在数据末尾 30%（样本外区间）搜索连续 6 小时全自动且波动最剧烈的运行段；
3. 支持可选 `--outage-csv` + `--outage-anchor`（独立未见停料回放），若未传则自动在样本外段截取最大断料/降温事件回放；
4. 输出 `v10_acceptance_summary.json`、`v10_acceptance_report.png`（四联高清中文报告图）并在终端打印标准 Markdown 验收表。

用法示例：
  PYTHONPATH=.:model_1116 python3 controller/eval_v10_acceptance.py \
    --ckpt model_1116/sa208_v10_1_hybrid/best.pt \
    --csv /opt/wwl_temp/fjl_temp_rl/fjl_5s_all.csv \
    --out-dir model_1116/sa208_v10_1_hybrid \
    --baseline-metrics model_1116/sa208_control_forecast_v9_gas_v3_c1_compact/all_splits_metrics.json \
    --outage-csv model_1116/o2_co_study/live_full_20261130_1430_1606.csv \
    --outage-anchor "2026-11-30 15:59:00"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model_1116"
for p in (str(ROOT), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from control_forecast import aggregate_healthy_ladder_temps
from v10_compact_forecaster import (
    CompactTCNScenarioForecaster,
    CompactV10Config,
    _build_fopdt_step_np,
    build_compact_aux_10ch,
    causal_clean_o2_v10,
)
from controller.mpc_controller import MPCConfig, V9ScenarioMPCController
from controller.plant_simulator import (
    CounterfactualCalcinerPlant,
    PlantSpec,
    compute_closed_loop_kpi,
)


def _configure_cjk_font() -> None:
    """自动注册 Linux/macOS 系统已安装的中文字体，彻底避免服务器出图出现方块乱码。"""
    candidate_files = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    registered_names: list[str] = []
    for fpath in candidate_files:
        if Path(fpath).is_file():
            try:
                font_manager.fontManager.addfont(fpath)
                prop = font_manager.FontProperties(fname=fpath)
                name = prop.get_name()
                if name and name not in registered_names:
                    registered_names.append(name)
            except Exception:
                continue
    plt.rcParams["font.sans-serif"] = registered_names + [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Droid Sans Fallback",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
        "PingFang SC",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


_configure_cjk_font()


def build_exog_11_from_df15(df15: pd.DataFrame) -> np.ndarray:
    """按 v10_compact_forecaster 严格列顺序构造 11 维原始外生阵。"""
    n = len(df15)
    c5b_col = "c5b_valve" if "c5b_valve" in df15.columns else "c5b_valve_sp"
    lp_col = "ladder_pressure" if "ladder_pressure" in df15.columns else "ladder_press"
    lad_cols = sorted(c for c in df15.columns if c.startswith("ladder_t") and c[8:].isdigit())
    lad_med, lad_hot, _ = aggregate_healthy_ladder_temps(df15[lad_cols].to_numpy(dtype=np.float64))

    o2_col = "c1_o2" if "c1_o2" in df15.columns else ("decomp_o2" if "decomp_o2" in df15.columns else None)
    c1_raw = df15[o2_col].to_numpy(dtype=np.float64) if o2_col is not None else np.full(n, np.nan)
    c1_fin = c1_raw[np.isfinite(c1_raw) & (c1_raw >= 0.0) & (c1_raw < 19.5)]
    c1_max_norm = 15.0 if (len(c1_fin) > 0 and float(np.median(c1_fin)) > 6.0) else 9.0
    c1_clean, c1_mask = causal_clean_o2_v10(c1_raw, max_normal_o2=c1_max_norm)

    return np.column_stack([
        np.nan_to_num(df15["kiln_feed"].to_numpy(np.float32), nan=400.0),
        np.clip(np.nan_to_num(df15["alt_fuel"].to_numpy(np.float32), nan=0.0), 0.0, 40.0),
        np.nan_to_num(df15[c5b_col].to_numpy(np.float32), nan=0.0) if c5b_col in df15.columns else np.zeros(n, np.float32),
        np.nan_to_num(df15["sat_temp"].to_numpy(np.float32), nan=1050.0),
        np.nan_to_num(df15["kiln_current"].to_numpy(np.float32), nan=700.0),
        np.nan_to_num(df15["decompose_press"].to_numpy(np.float32), nan=-900.0),
        np.nan_to_num(df15[lp_col].to_numpy(np.float32), nan=-400.0) if lp_col in df15.columns else np.full(n, -400.0, np.float32),
        lad_med.astype(np.float32),
        lad_hot.astype(np.float32),
        c1_clean.astype(np.float32),
        c1_mask.astype(np.float32),
    ]).astype(np.float32)


@torch.no_grad()
def infer_v10_step(
    model: CompactTCNScenarioForecaster,
    cfg: CompactV10Config,
    af_imp: np.ndarray,
    t_h: np.ndarray,
    sp_h: np.ndarray,
    u_h: np.ndarray,
    ex_h: np.ndarray,
    device: torch.device,
    fut_u: np.ndarray | None = None,
) -> dict[str, Any]:
    aux, o2_d = build_compact_aux_10ch(t_h, sp_h, u_h, ex_h, cfg, af_imp_kernel=af_imp)
    af_h = ex_h[:, 1].astype(np.float32)
    fu_t = None if fut_u is None else torch.from_numpy(fut_u[None, :].astype(np.float32)).to(device)
    out = model(
        torch.from_numpy(t_h[None, :].astype(np.float32)).to(device),
        torch.from_numpy(u_h[None, :].astype(np.float32)).to(device),
        torch.from_numpy(af_h[None, :]).to(device),
        torch.from_numpy(aux[None, :, :]).to(device),
        torch.tensor([o2_d], dtype=torch.float32, device=device),
        candidate_future_coal=fu_t,
    )
    return {
        "free_scenarios": out["free_scenarios_c"][0].cpu().numpy().astype(np.float64),
        "probs": out["scenario_probs"][0].cpu().numpy().astype(np.float64),
        "sr": out["step_response_full"][0].cpu().numpy().astype(np.float64),
        "free_mean": out["free_delta_c"][0].cpu().numpy().astype(np.float64),
        "temp_delta": out["temperature_delta_c"][0].cpu().numpy().astype(np.float64),
        "tau_t": float(out["tau_t"][0].item()),
        "dead_t": float(out["dead_time_t"][0].item()),
    }


def summarize_metrics_json(path: Path) -> dict[str, Any] | None:
    if not path or not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    sp = d.get("splits", {})
    keys = [k for k in ("dev", "blind", "post_blind_nov") if k in sp and sp[k].get("samples", 0) > 0]
    if not keys:
        return None
    wn = sum(sp[k]["samples"] for k in keys)
    return {
        "params": int(d.get("trainable_params", 0)),
        "total_windows": int(wn),
        "weighted_cl": round(sum(sp[k]["samples"] * sp[k]["cl_w_rmse"] for k in keys) / wn, 4),
        "weighted_auto": round(sum(sp[k]["samples"] * sp[k]["cl_auto_w_rmse"] for k in keys) / wn, 4),
        "weighted_15m": round(sum(sp[k]["samples"] * sp[k]["cl_rmse_15m"] for k in keys) / wn, 4),
        "weighted_free": round(
            sum(sp[k]["samples"] * sp[k].get("free_w_rmse", sp[k].get("oracle_w_rmse", 0.0)) for k in keys) / wn, 4
        ),
        "weighted_map": round(sum(sp[k]["samples"] * sp[k]["map_scenario_rmse_c"] for k in keys) / wn, 4),
        "physics_audit": d.get("physics_audit"),
        "splits": sp,
    }


def find_volatile_auto_segment(
    temp: np.ndarray, sat: np.ndarray, auto: np.ndarray, n_steps: int = 1440, search_tail_frac: float = 0.35
) -> int:
    """在数据后段（默认末尾 35% 样本外区间）自动搜索连续开窑、全自动比例最高且波动最强的 6h 起点索引。"""
    valid = np.isfinite(temp) & np.isfinite(sat) & (temp > 800.0) & (sat > 800.0)
    bp = np.r_[0, np.cumsum(~valid)]
    lo = max(240, int(len(temp) * (1.0 - search_tail_frac)))
    hi = len(temp) - n_steps - 65
    best_sc, best_i = -1.0, -1
    for s in range(lo, hi, 20):
        if bp[s + n_steps] - bp[s - 240] != 0:
            continue
        af_auto = float(np.mean(auto[s : s + n_steps] > 0.5))
        sc = float(np.std(temp[s : s + n_steps])) + 20.0 * af_auto
        if sc > best_sc:
            best_sc, best_i = sc, s
    if best_i < 0:
        # 回退到全表搜索
        for s in range(240, hi, 40):
            if bp[s + n_steps] - bp[s - 240] == 0:
                sc = float(np.std(temp[s : s + n_steps]))
                if sc > best_sc:
                    best_sc, best_i = sc, s
    if best_i < 0:
        raise RuntimeError(f"数据中未找到连续 {n_steps + 240} 步 (7h) 完整开窑段，请缩短 --cl-hours")
    return best_i


def run_event_replay_and_latency(
    model: CompactTCNScenarioForecaster,
    cfg: CompactV10Config,
    af_imp: np.ndarray,
    df15: pd.DataFrame,
    ex11: np.ndarray,
    anchor_str: str | None,
    device: torch.device,
) -> dict[str, Any]:
    """执行真实突发事件回放并测量 50 次纯 CPU P50/P95 推理耗时。"""
    ts = pd.to_datetime(df15["time"] if "time" in df15.columns else df15[df15.columns[0]])
    temp = df15["decompose_temp"].to_numpy(np.float32)
    sp = df15["decompose_temp_sp"].ffill().fillna(900.0).to_numpy(np.float32) if "decompose_temp_sp" in df15 else np.full_like(temp, 900.0)
    u = df15["feed_actual"].to_numpy(np.float32)

    if anchor_str:
        idx = int(np.argmin(np.abs((ts - pd.Timestamp(anchor_str)).dt.total_seconds().to_numpy())))
    else:
        # 自动挑选后段最剧烈 15min 温降事件起点
        lo = max(240, int(len(temp) * 0.70))
        hi = len(temp) - 65
        d15 = temp[lo + 60 : hi + 60] - temp[lo:hi]
        idx = int(lo + int(np.argmin(d15)))

    idx = max(240, min(idx, len(df15) - 10))
    rem = min(60, len(df15) - 1 - idx)
    fut_u = np.zeros(60, dtype=np.float32)
    fut_u[:rem] = u[idx + 1 : idx + 1 + rem]
    fut_u[rem:] = u[idx + rem]

    t_h, sp_h, u_h, ex_h = temp[idx - 239 : idx + 1], sp[idx - 239 : idx + 1], u[idx - 239 : idx + 1], ex11[idx - 239 : idx + 1]
    lats = []
    res = None
    for _ in range(50):
        t0 = time.perf_counter()
        res = infer_v10_step(model, cfg, af_imp, t_h, sp_h, u_h, ex_h, device, fut_u=fut_u)
        lats.append((time.perf_counter() - t0) * 1000.0)
    assert res is not None

    act_drop = float(temp[idx + rem] - temp[idx])
    return {
        "anchor_ts": str(ts.iloc[idx]),
        "horizon_min": round(rem * 0.25, 2),
        "actual_delta_c": round(act_drop, 2),
        "v10_cl_delta_c": round(float(res["temp_delta"][rem - 1]), 2),
        "v10_free_delta_c": round(float(res["free_mean"][rem - 1]), 2),
        "v10_tau_s": round(res["tau_t"], 1),
        "cpu_p50_ms": round(float(np.percentile(lats, 50)), 2),
        "cpu_p95_ms": round(float(np.percentile(lats, 95)), 2),
        "_plot": {"ts": ts, "temp": temp, "af": ex11[:, 1], "idx": idx, "rem": rem, "res": res},
    }


def run_closed_loop_benchmark(
    model: CompactTCNScenarioForecaster,
    cfg: CompactV10Config,
    af_imp: np.ndarray,
    df15: pd.DataFrame,
    ex11: np.ndarray,
    idx0: int,
    n_steps: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """在 Nominal / FastHarsh / SlowLow 三组失配对象上运行 6h 闭环 Robust MPC 对比压测。"""
    t_all = df15["decompose_temp"].to_numpy(np.float64)
    sp_all = df15["decompose_temp_sp"].ffill().fillna(900.0).to_numpy(np.float64) if "decompose_temp_sp" in df15 else np.full_like(t_all, 900.0)
    u_all = df15["feed_actual"].to_numpy(np.float64)
    umin_all = df15["wmc_low_limit"].ffill().bfill().fillna(2.0).to_numpy(np.float64) if "wmc_low_limit" in df15 else np.full_like(u_all, 2.0)
    umax_all = df15["wmc_high_limit"].ffill().bfill().fillna(26.0).to_numpy(np.float64) if "wmc_high_limit" in df15 else np.full_like(u_all, 26.0)
    umax_all = np.maximum(umax_all, umin_all + 0.5)
    ts_all = pd.to_datetime(df15["time"]).to_numpy()

    k0, tau0, dead0 = float(cfg.coal_gain_c_per_tph), float(cfg.coal_tau_s), float(cfg.coal_dead_s)
    plants = [
        PlantSpec(name="Nominal", gain_c_per_tph=k0, tau_s=tau0, dead_time_s=dead0, dt_s=15.0),
        PlantSpec(name="FastHarsh", gain_c_per_tph=round(k0 * 1.33, 2), tau_s=max(90.0, round(tau0 * 0.65, 1)), dead_time_s=max(15.0, round(dead0 * 0.5, 1)), dt_s=15.0),
        PlantSpec(name="SlowLow", gain_c_per_tph=max(3.0, round(k0 * 0.67, 2)), tau_s=round(tau0 * 1.40, 1), dead_time_s=round(dead0 * 1.5, 1), dt_s=15.0),
    ]

    hist_kpi = compute_closed_loop_kpi(
        "Real_History", "Actual",
        t_all[idx0 : idx0 + n_steps], sp_all[idx0 : idx0 + n_steps], u_all[idx0 : idx0 + n_steps],
        umin_all[idx0 : idx0 + n_steps], umax_all[idx0 : idx0 + n_steps],
    )
    results: dict[str, Any] = {
        "segment_start": str(pd.Timestamp(ts_all[idx0])),
        "segment_hours": round(n_steps * 15.0 / 3600.0, 2),
        "Real_History": {
            "std_c": round(float(np.std(t_all[idx0 : idx0 + n_steps])), 2),
            "rmse_sp": round(hist_kpi.sp_rmse_c, 2),
            "in_zone_pct": round(hist_kpi.in_zone_pct, 1),
            "over_930_pct": round(hist_kpi.over_high_pct, 1),
            "under_880_pct": round(hist_kpi.under_low_pct, 1),
            "d2u": round(hist_kpi.coal_d2u_mean, 4),
        },
    }
    trajs: dict[str, Any] = {
        "ts": ts_all[idx0 : idx0 + n_steps],
        "hist_t": t_all[idx0 : idx0 + n_steps],
        "hist_u": u_all[idx0 : idx0 + n_steps],
    }

    for cname, adapt in (("V10_AdaptOFF", False), ("V10_AdaptON", True)):
        results[cname] = {}
        for spec in plants:
            plant = CounterfactualCalcinerPlant(spec)
            mpc = V9ScenarioMPCController(MPCConfig(
                mode="scenario", dt_s=15.0, model_dt_s=15.0, pred_horizon=40, ctrl_horizon=6, pred_start_s=45.0,
                du_max=0.60, w_track=1.0, w_low=12.0, w_high=8.0, w_move=220.0, w_accel=40.0,
                risk_weight=0.35, pred_filter_alpha=0.50, du_deadband=0.02,
                adapt_move_damping=adapt,
                adapt_ref_gain_c_per_tph=k0, adapt_ref_tau_s=tau0, adapt_ref_dead_s=dead0,
            ))
            t_buf = t_all[idx0 - 240 : idx0].copy()
            u_buf = u_all[idx0 - 240 : idx0].copy()
            t_sim = np.empty(n_steps, dtype=np.float64)
            u_sim = np.empty(n_steps, dtype=np.float64)
            tau_tr = np.empty(n_steps, dtype=np.float64)
            sc_tr = np.empty(n_steps, dtype=np.float64)
            qp_ms = []
            max_viol = 0.0

            for k in range(n_steps):
                g = idx0 + k
                sp_h = sp_all[g - 240 : g].astype(np.float32)
                sp_fut = sp_all[g : g + 60]
                if len(sp_fut) < 60:
                    sp_fut = np.pad(sp_fut, (0, 60 - len(sp_fut)), mode="edge")
                pred = infer_v10_step(model, cfg, af_imp, t_buf.astype(np.float32), sp_h, u_buf.astype(np.float32), ex11[g - 240 : g], device)
                u_next, info = mpc.compute_action(
                    float(t_buf[-1]), float(u_buf[-1]), sp_fut, pred["sr"], pred["free_scenarios"], pred["probs"],
                    float(umin_all[g]), float(umax_all[g]),
                )
                tau_tr[k], sc_tr[k] = pred["tau_t"], float(info["move_gain_scale"])
                qp_ms.append(float(info["solve_ms"]))
                max_viol = max(max_viol, float(info.get("max_bound_viol", 0.0)))

                t_next, u_act, _ = plant.step(u_next, float(u_all[g]), float(t_all[g]), float(umin_all[g]), float(umax_all[g]))
                t_sim[k], u_sim[k] = t_next, u_act
                t_buf = np.roll(t_buf, -1); t_buf[-1] = t_next
                u_buf = np.roll(u_buf, -1); u_buf[-1] = u_act

            kpi = compute_closed_loop_kpi(
                cname, spec.name, t_sim, sp_all[idx0 : idx0 + n_steps], u_sim,
                umin_all[idx0 : idx0 + n_steps], umax_all[idx0 : idx0 + n_steps],
            )
            results[cname][spec.name] = {
                "std_c": round(float(np.std(t_sim)), 2),
                "rmse_sp": round(kpi.sp_rmse_c, 2),
                "in_zone_pct": round(kpi.in_zone_pct, 1),
                "over_930_pct": round(kpi.over_high_pct, 1),
                "under_880_pct": round(kpi.under_low_pct, 1),
                "d2u": round(kpi.coal_d2u_mean, 4),
                "qp_p50_ms": round(float(np.percentile(qp_ms, 50)), 2),
                "max_bound_viol": round(max_viol, 6),
                "scale_min_max": [round(float(sc_tr.min()), 3), round(float(sc_tr.max()), 3)],
                "tau_min_max": [round(float(tau_tr.min()), 1), round(float(tau_tr.max()), 1)],
            }
            if spec.name == "Nominal":
                trajs[f"{cname}_t"] = t_sim
                trajs[f"{cname}_u"] = u_sim
                trajs[f"{cname}_tau"] = tau_tr
                trajs[f"{cname}_scale"] = sc_tr
            print(f"[CL {results['segment_hours']}h] {cname:13s} | {spec.name:9s} | RMSE_SP={kpi.sp_rmse_c:5.2f} | "
                  f"走廊={kpi.in_zone_pct:4.1f}% | >930={kpi.over_high_pct:4.1f}% | <880={kpi.under_low_pct:4.1f}% | "
                  f"|d2u|={kpi.coal_d2u_mean:.4f} | scale=[{sc_tr.min():.2f},{sc_tr.max():.2f}]", flush=True)

    return results, trajs


def plot_4panel_report(
    cand_off: dict[str, Any] | None,
    base_off: dict[str, Any] | None,
    replay: dict[str, Any],
    cl_res: dict[str, Any],
    trajs: dict[str, Any],
    out_png: Path,
) -> None:
    fig = plt.figure(figsize=(16, 13), dpi=150)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.15, 0.9], hspace=0.35, wspace=0.22)

    # A: 离线精度对比
    ax_a = fig.add_subplot(gs[0, 0])
    if cand_off:
        lbls = ["加权 CL", "加权 Auto CL", "加权 CL 15m", "加权 Free", "加权 MAP"]
        c_v = [cand_off["weighted_cl"], cand_off["weighted_auto"], cand_off["weighted_15m"], cand_off["weighted_free"], cand_off["weighted_map"]]
        x = np.arange(len(lbls))
        if base_off:
            b_v = [base_off["weighted_cl"], base_off["weighted_auto"], base_off["weighted_15m"], base_off["weighted_free"], base_off["weighted_map"]]
            ax_a.bar(x - 0.18, b_v, width=0.34, color="#7f8c8d", label=f"基线 ({base_off['params']//1000}K)")
            ax_a.bar(x + 0.18, c_v, width=0.34, color="#e74c3c", label=f"本轮 V10.1 ({cand_off['params']//1000}K)")
        else:
            ax_a.bar(x, c_v, width=0.45, color="#e74c3c", label=f"本轮 V10.1 ({cand_off['params']//1000}K)")
        for i, v in enumerate(c_v):
            ax_a.text(i + (0.18 if base_off else 0.0), v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax_a.set_xticks(x); ax_a.set_xticklabels(lbls, fontsize=8.5)
        ax_a.legend(fontsize=8.5)
    else:
        ax_a.text(0.5, 0.5, "未提供 all_splits_metrics.json", ha="center", va="center")
    ax_a.set_ylabel("加权 RMSE (℃)"); ax_a.set_title("A. 样本外多段加权精度对比", fontweight="bold"); ax_a.grid(axis="y", alpha=0.3)

    # B: 突发事件回放
    ax_b = fig.add_subplot(gs[0, 1])
    pl = replay["_plot"]
    idx, rem, res = pl["idx"], pl["rem"], pl["res"]
    ws = max(0, idx - 52)
    ts_w = pl["ts"].iloc[ws : idx + rem + 1]
    ax_b.plot(ts_w, pl["temp"][ws : idx + rem + 1], color="#2c3e50", lw=2.2, label="实测炉温")
    ts_f = pl["ts"].iloc[idx + 1 : idx + 1 + rem]
    t0_v = float(pl["temp"][idx])
    for m in range(5):
        ax_b.plot(ts_f, t0_v + res["free_scenarios"][m, :rem], color="#e74c3c", alpha=0.22, lw=1.0)
    ax_b.plot(ts_f, t0_v + res["temp_delta"][:rem], color="#e74c3c", lw=2.2,
              label=f"V10.1 闭环 ({replay['v10_cl_delta_c']:+.1f}℃ vs 实测 {replay['actual_delta_c']:+.1f}℃)")
    ax_b.axvline(pl["ts"].iloc[idx], color="#e67e22", ls=":", lw=1.5, label="预警锚点")
    ax_b2 = ax_b.twinx()
    ax_b2.fill_between(ts_w, 0, pl["af"][ws : idx + rem + 1], color="#27ae60", alpha=0.14)
    ax_b2.set_ylabel("替代燃料 (t/h)", color="#27ae60", fontsize=8.5)
    ax_b.set_ylabel("分解炉出口温度 (℃)")
    ax_b.set_title(f"B. 突发工况回放 ({replay['anchor_ts']}, CPU P50={replay['cpu_p50_ms']}ms)", fontweight="bold")
    ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); ax_b.legend(loc="lower left", fontsize=8); ax_b.grid(alpha=0.3)

    # C: 闭环温度对决
    ax_c = fig.add_subplot(gs[1, :])
    ts_c = pd.to_datetime(trajs["ts"])
    ax_c.axhspan(880, 930, color="#2ecc71", alpha=0.10, label="安全走廊 [880, 930]℃")
    ax_c.plot(ts_c, trajs["hist_t"], color="#95a5a6", lw=1.2, label=f"原现场 (RMSE={cl_res['Real_History']['rmse_sp']}℃)")
    ax_c.plot(ts_c, trajs["V10_AdaptOFF_t"], color="#3498db", lw=1.3, ls="--",
              label=f"V10.1 固定阻尼 (RMSE={cl_res['V10_AdaptOFF']['Nominal']['rmse_sp']}℃)")
    ax_c.plot(ts_c, trajs["V10_AdaptON_t"], color="#e74c3c", lw=1.8,
              label=f"V10.1 自适应阻尼 (RMSE={cl_res['V10_AdaptON']['Nominal']['rmse_sp']}℃, 走廊={cl_res['V10_AdaptON']['Nominal']['in_zone_pct']}%)")
    ax_c.set_ylabel("分解炉出口温度 (℃)"); ax_c.set_title(f"C. {cl_res['segment_hours']}h 强波动闭环 Robust MPC 对决（Nominal 对象）", fontweight="bold")
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); ax_c.legend(loc="upper right", ncol=2, fontsize=8.5); ax_c.grid(alpha=0.3)

    # D: 尾煤与动力学联动
    ax_d = fig.add_subplot(gs[2, :], sharex=ax_c)
    ax_d.plot(ts_c, trajs["hist_u"], color="#95a5a6", lw=1.1, label=f"原尾煤 (|Δ²u|={cl_res['Real_History']['d2u']})")
    ax_d.plot(ts_c, trajs["V10_AdaptON_u"], color="#e74c3c", lw=1.6, label=f"V10.1 尾煤 (|Δ²u|={cl_res['V10_AdaptON']['Nominal']['d2u']})")
    ax_d.set_ylabel("尾煤流量 (t/h)"); ax_d.set_xlabel("运行时间")
    ax_d2 = ax_d.twinx()
    ax_d2.plot(ts_c, trajs["V10_AdaptON_tau"], color="#8e44ad", lw=1.2, ls="-.", alpha=0.8, label="实时 τ_u(t) (s)")
    ax_d2.plot(ts_c, trajs["V10_AdaptON_scale"] * 200.0, color="#16a085", lw=1.1, ls=":", alpha=0.8, label="200×R_scale")
    ax_d2.set_ylabel("τ_u(s) / 200×R_scale", color="#8e44ad", fontsize=8.5)
    l1, lb1 = ax_d.get_legend_handles_labels(); l2, lb2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=2, fontsize=8.2)
    ax_d.set_title("D. 尾煤动作平滑度与实时燃烧动力学 τ_u(t) / 自适应阻尼 R_eff 联动", fontweight="bold"); ax_d.grid(alpha=0.3)

    fig.suptitle("V10.1 全维度工程验收报告（离线精度 + 突发回放 + 闭环 Robust MPC 压测）", fontsize=13, fontweight="bold", y=0.985)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def evaluate_free_pk_tail(
    model: CompactTCNScenarioForecaster,
    cfg: CompactV10Config,
    af_imp: np.ndarray,
    df15: pd.DataFrame,
    ex11: np.ndarray,
    tail_days: float,
    device: torch.device,
    stride: int = 32,
) -> dict[str, Any]:
    """在最新末尾 tail_days 天开窑窗口上计算策略无关（policy-invariant）反事实自由演进误差，供 Champion vs Challenger 同卷公平 PK。"""
    ts = pd.to_datetime(df15["time"])
    temp = df15["decompose_temp"].to_numpy(np.float32)
    sp = df15["decompose_temp_sp"].ffill().fillna(900.0).to_numpy(np.float32) if "decompose_temp_sp" in df15 else np.full_like(temp, 900.0)
    u = df15["feed_actual"].to_numpy(np.float32)
    sat = df15["sat_temp"].to_numpy(np.float32)

    valid = np.isfinite(temp) & np.isfinite(u) & np.isfinite(sat) & (temp > 800.0) & (sat > 800.0)
    bp = np.r_[0, np.cumsum(~valid)]
    cutoff = ts.iloc[-1] - pd.Timedelta(days=float(tail_days))
    start_idx = max(239, int(np.searchsorted(ts.to_numpy(), cutoff.to_datetime64())))
    origins = np.arange(start_idx, len(df15) - 61, int(stride), dtype=np.int64)
    origins = origins[(bp[origins + 61] - bp[origins - 239]) == 0]
    # 若最近 tail_days 恰逢停窑检修无有效开窑窗，自动回退至最后一个开窑时刻向前取 tail_days 保证公平 PK
    if len(origins) == 0:
        all_o = np.arange(239, len(df15) - 61, int(stride), dtype=np.int64)
        all_o = all_o[(bp[all_o + 61] - bp[all_o - 239]) == 0]
        if len(all_o) > 0:
            last_valid_ts = ts.iloc[int(all_o[-1])]
            fb_cutoff = last_valid_ts - pd.Timedelta(days=float(tail_days))
            fb_start = max(239, int(np.searchsorted(ts.to_numpy(), fb_cutoff.to_datetime64())))
            origins = all_o[all_o >= fb_start]
    if len(origins) == 0:
        return {"windows": 0, "free_w_rmse": None, "free_rmse_15m": None, "map_free_rmse": None}

    x = np.linspace(0.0, 1.0, cfg.horizon_steps)
    w = 0.5 + 1.5 * x ** 2
    w /= w.mean()

    sq_w_list, sq_15m_list, sq_map_list = [], [], []
    for o in origins:
        t_h = temp[o - 239 : o + 1]
        sp_h = sp[o - 239 : o + 1]
        u_h = u[o - 239 : o + 1]
        ex_h = ex11[o - 239 : o + 1]
        fut_u = u[o + 1 : o + 61]
        y_true = (temp[o + 1 : o + 61] - temp[o]).astype(np.float64)
        res = infer_v10_step(model, cfg, af_imp, t_h, sp_h, u_h, ex_h, device, fut_u=fut_u)
        forced = res["temp_delta"] - res["free_mean"]
        y_free_obs = y_true - forced
        err_mean = res["free_mean"] - y_free_obs
        sq_w_list.append(float(np.mean(w * (err_mean ** 2))))
        sq_15m_list.append(float(err_mean[-1] ** 2))
        map_idx = int(np.argmax(res["probs"]))
        err_map = res["free_scenarios"][map_idx] - y_free_obs
        sq_map_list.append(float(np.mean(w * (err_map ** 2))))

    return {
        "windows": int(len(origins)),
        "window_start": str(ts.iloc[int(origins[0])]),
        "window_end": str(ts.iloc[int(origins[-1])]),
        "free_w_rmse": round(float(np.sqrt(np.mean(sq_w_list))), 3),
        "free_rmse_15m": round(float(np.sqrt(np.mean(sq_15m_list))), 3),
        "map_free_rmse": round(float(np.sqrt(np.mean(sq_map_list))), 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="通用多子公司 V10.1 工程验收与 6h 闭环 MPC 压测 CLI")
    p.add_argument("--ckpt", required=True, help="待验收 V10.1 best.pt 路径（Challenger）")
    p.add_argument("--champion-ckpt", default=None, help="可选：现役生产冠军 best.pt（启用定期重训同卷 Champion vs Challenger PK）")
    p.add_argument("--pk-days", type=float, default=14.0, help="同卷 PK 抽取的末尾近期盲测天数（默认 14.0 天）")
    p.add_argument("--csv", required=True, help="标准 5s 宽表路径 (.csv / .csv.gz)")
    p.add_argument("--out-dir", required=True, help="验收 JSON 与四联图输出目录")
    p.add_argument("--metrics-json", default=None, help="可选：待验收模型 all_splits_metrics.json（默认取 ckpt 同目录）")
    p.add_argument("--baseline-metrics", default=None, help="可选：基线模型 all_splits_metrics.json（用于同台对比）")
    p.add_argument("--outage-csv", default=None, help="可选：独立 15s 突发停料回放 CSV")
    p.add_argument("--outage-anchor", default=None, help="可选：突发回放锚点时间 YYYY-MM-DD HH:MM:SS")
    p.add_argument("--cl-start", default=None, help="可选：闭环压测起始时间 YYYY-MM-DD HH:MM:SS（未传自动搜索后段最强波动段）")
    p.add_argument("--cl-hours", type=float, default=6.0, help="闭环压测时长（小时，默认 6.0h）")
    args = p.parse_args()

    device = torch.device("cpu")
    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = CompactV10Config(**ckpt["config"])
    model = CompactTCNScenarioForecaster(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    _, af_imp = _build_fopdt_step_np(cfg.kernel_steps, cfg.dt_seconds, cfg.af_tau_s, cfg.af_dead_s, order=cfg.kernel_order)

    metrics_p = Path(args.metrics_json) if args.metrics_json else (ckpt_path.parent / "all_splits_metrics.json")
    cand_off = summarize_metrics_json(metrics_p)
    base_off = summarize_metrics_json(Path(args.baseline_metrics)) if args.baseline_metrics else None

    df15 = pd.read_csv(args.csv, low_memory=False).iloc[::3].reset_index(drop=True)
    ex11 = build_exog_11_from_df15(df15)

    # 突发回放（独立 CSV 或主 CSV 后段最大降温事件）
    if args.outage_csv:
        df_ev = pd.read_csv(args.outage_csv, low_memory=False)
        ex_ev = build_exog_11_from_df15(df_ev)
        replay = run_event_replay_and_latency(model, cfg, af_imp, df_ev, ex_ev, args.outage_anchor, device)
    else:
        replay = run_event_replay_and_latency(model, cfg, af_imp, df15, ex11, args.outage_anchor, device)

    # 闭环 MPC 压测
    n_steps = max(40, int(round(float(args.cl_hours) * 240)))
    if args.cl_start:
        ts_all = pd.to_datetime(df15["time"])
        idx0 = int(np.argmin(np.abs((ts_all - pd.Timestamp(args.cl_start)).dt.total_seconds().to_numpy())))
    else:
        auto_arr = np.nan_to_num(df15["wmc_auto_switch"].to_numpy(np.float64), nan=1.0) if "wmc_auto_switch" in df15 else np.ones(len(df15))
        idx0 = find_volatile_auto_segment(df15["decompose_temp"].to_numpy(np.float64), df15["sat_temp"].to_numpy(np.float64), auto_arr, n_steps=n_steps)
    cl_res, trajs = run_closed_loop_benchmark(model, cfg, af_imp, df15, ex11, idx0, n_steps, device)

    # 可选：定期重训 Champion vs Challenger 同卷公平 PK（策略无关 free_w_rmse + 同段闭环 MPC 对决）
    pk_report: dict[str, Any] | None = None
    if args.champion_ckpt:
        ch_path = Path(args.champion_ckpt)
        ch_ckpt = torch.load(ch_path, map_location=device, weights_only=False)
        ch_cfg = CompactV10Config(**ch_ckpt["config"])
        ch_model = CompactTCNScenarioForecaster(ch_cfg).to(device)
        ch_model.load_state_dict(ch_ckpt["state_dict"], strict=True)
        ch_model.eval()
        _, ch_af_imp = _build_fopdt_step_np(ch_cfg.kernel_steps, ch_cfg.dt_seconds, ch_cfg.af_tau_s, ch_cfg.af_dead_s, order=ch_cfg.kernel_order)

        cand_pk = evaluate_free_pk_tail(model, cfg, af_imp, df15, ex11, args.pk_days, device)
        champ_pk = evaluate_free_pk_tail(ch_model, ch_cfg, ch_af_imp, df15, ex11, args.pk_days, device)
        ch_cl_res, _ = run_closed_loop_benchmark(ch_model, ch_cfg, ch_af_imp, df15, ex11, idx0, n_steps, device)

        d_free = (
            round(cand_pk["free_w_rmse"] - champ_pk["free_w_rmse"], 3)
            if (cand_pk["free_w_rmse"] is not None and champ_pk["free_w_rmse"] is not None)
            else None
        )
        d_cl_nom = round(
            cl_res["V10_AdaptON"]["Nominal"]["rmse_sp"] - ch_cl_res["V10_AdaptON"]["Nominal"]["rmse_sp"], 3
        )
        d_cl_fh = round(
            cl_res["V10_AdaptON"]["FastHarsh"]["rmse_sp"] - ch_cl_res["V10_AdaptON"]["FastHarsh"]["rmse_sp"], 3
        )
        # 严格五维一票否决晋级门禁：防盲测空窗 / NaN 突发回放 / CPU 超时导致的假阳性晋级
        veto_reasons: list[str] = []
        if cand_off:
            blind_n = int(((cand_off.get("splits") or {}).get("blind") or {}).get("samples") or 0)
            if blind_n <= 0:
                veto_reasons.append("离线盲测集 blind 有效窗数为 0（疑似近期数据全空或停窑）")
        if not np.isfinite(replay.get("actual_delta_c", float("nan"))) or not np.isfinite(replay.get("v10_cl_delta_c", float("nan"))):
            veto_reasons.append("突发事件回放存在 NaN（数据存在断层或缺失）")
        cpu_p50_val = replay.get("cpu_p50_ms")
        if isinstance(cpu_p50_val, (int, float)) and float(cpu_p50_val) > 20.0:
            veto_reasons.append(f"CPU P50 推理延迟 {cpu_p50_val:.2f}ms 超过 20ms 硬门槛")
        if d_free is None:
            veto_reasons.append("近期同卷自由精度为空")
        elif d_free > 0.20:
            veto_reasons.append(f"同卷自由精度劣化 {d_free:+.3f}℃ (> +0.20℃)")
        if d_cl_fh > 0.50:
            veto_reasons.append(f"闭环 FastHarsh 劣化 {d_cl_fh:+.3f}℃ (> +0.50℃)")
        if not (d_free is not None and (d_free < 0.0 or d_cl_nom < 0.0 or d_cl_fh < 0.0)):
            veto_reasons.append("三项核心 PK 指标均无改善")

        promote = len(veto_reasons) == 0
        pk_report = {
            "champion_ckpt": str(ch_path),
            "challenger_ckpt": str(ckpt_path),
            "tail_days": float(args.pk_days),
            "champion_tail_free": champ_pk,
            "challenger_tail_free": cand_pk,
            "delta_free_w_rmse_c": d_free,
            "champion_cl_adapt_on": ch_cl_res["V10_AdaptON"],
            "challenger_cl_adapt_on": cl_res["V10_AdaptON"],
            "delta_cl_nominal_rmse_c": d_cl_nom,
            "delta_cl_fastharsh_rmse_c": d_cl_fh,
            "veto_reasons": veto_reasons,
            "verdict": "PROMOTE_CHALLENGER" if promote else "HOLD_CHAMPION",
        }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_4panel_report(cand_off, base_off, replay, cl_res, trajs, out_dir / "v10_acceptance_report.png")
    replay_clean = {k: v for k, v in replay.items() if k != "_plot"}
    summary = {
        "checkpoint": str(ckpt_path),
        "o2_mode": "on" if bool(getattr(cfg, "use_o2_sensor", True)) else "off",
        "offline": cand_off,
        "baseline": base_off,
        "event_replay": replay_clean,
        "closed_loop": cl_res,
        "champion_vs_challenger": pk_report,
    }
    (out_dir / "v10_acceptance_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 标准验收摘要（可直接贴入汇报） ===", flush=True)
    print(f"模型模式 : V10.1 | O2 传感器={'启用 (on)' if bool(getattr(cfg, 'use_o2_sensor', True)) else '无传感器 (off)'}", flush=True)
    if cand_off:
        print(f"离线加权 ({cand_off['total_windows']} 窗): CL={cand_off['weighted_cl']}℃ | Auto={cand_off['weighted_auto']}℃ | "
              f"15m={cand_off['weighted_15m']}℃ | Free={cand_off['weighted_free']}℃ | MAP={cand_off['weighted_map']}℃", flush=True)
    if pk_report:
        df_s = f"{pk_report['delta_free_w_rmse_c']:+.3f}℃" if pk_report.get("delta_free_w_rmse_c") is not None else "N/A"
        dn_s = f"{pk_report['delta_cl_nominal_rmse_c']:+.3f}℃" if pk_report.get("delta_cl_nominal_rmse_c") is not None else "N/A"
        dfh_s = f"{pk_report['delta_cl_fastharsh_rmse_c']:+.3f}℃" if pk_report.get("delta_cl_fastharsh_rmse_c") is not None else "N/A"
        print(
            f"同卷 PK ({pk_report['challenger_tail_free']['windows']} 窗 / 近{args.pk_days:g}天): "
            f"Free={pk_report['challenger_tail_free']['free_w_rmse']} vs 现役 {pk_report['champion_tail_free']['free_w_rmse']} "
            f"(Δ={df_s}) | 闭环 Nom Δ={dn_s} | FastHarsh Δ={dfh_s} => 判定: {pk_report['verdict']}",
            flush=True,
        )
    print(f"突发回放 ({replay_clean['anchor_ts']}, +{replay_clean['horizon_min']}m): 实测={replay_clean['actual_delta_c']:+.2f}℃ | "
          f"闭环={replay_clean['v10_cl_delta_c']:+.2f}℃ | 自由={replay_clean['v10_free_delta_c']:+.2f}℃ | "
          f"CPU P50={replay_clean['cpu_p50_ms']}ms / P95={replay_clean['cpu_p95_ms']}ms", flush=True)
    print(f"验收报告已生成: {out_dir / 'v10_acceptance_summary.json'} & {out_dir / 'v10_acceptance_report.png'}", flush=True)


if __name__ == "__main__":
    main()
