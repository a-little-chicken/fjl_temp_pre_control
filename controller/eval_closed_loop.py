"""基于 V9 平滑定型版的分解炉尾煤前瞻控制器反事实闭环评测与失配压力测试脚本。

核心评测协议（严格无泄漏、面向真实水泥厂投运决策）：
1. 自动在 Dev (`2026-10-01 ~ 10-15`) 与 Blind (`2026-10-15 ~ 10-30`) 各自选取连续全自动、
   波动最剧烈的长时段（每段含 60min 历史预热 + 6h 闭环控制接管 = 1,440 步 × 15s）；
2. 每一步 (15s) 严格使用仿真出来的闭环历史 `T_sim[t-239..t]` 与 `u_sim[t-239..t]` 重构 V9 特征并滚动推理，
   绝不偷看历史真实温度/煤量；
3. 同台对比 5 组曲线：
   - `Real_History`        : 现场真实运行记录；
   - `Sim_Old_PID_DMC`     : 现场标定旧控制器接入仿真器（作为仿真保真度自检与公平基准）；
   - `M1_Expectation_MPC`  : V9 期望轨迹单轨前瞻 MPC；
   - `M2_Scenario_MPC`     : V9 K=5 多情景单序列随机/鲁棒 MPC；
   - `M3_TwoStage_MPC`     : V9 K=5 两阶段情景树 Recourse MPC；
4. 在 Dev 与 Blind 典型段上运行 7 组被控对象失配压力测试矩阵（高/低增益、长滞后、慢惯性、执行滞后+测量噪声），
   验证闭环稳定性；
5. 自动生成汇总 JSON (`closed_loop_summary.json`) 与高清多子图联动对比图 (`dev_replay_compare.png` / `blind_replay_compare.png`)。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "model_1116"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from control_forecast import (
    ForecastConfig,
    LADDER_HOT_TC_COLS,
    aggregate_healthy_ladder_temps,
    build_coal_features,
    build_exogenous_and_balance_features_v8,
    build_temp_features_v8,
    coal_recent_stats,
)
from exp_route_c_multi_scenario import RouteCMultiScenarioForecaster
from train_control_forecast import load_data

from controller.mpc_controller import (
    BaselinePIDDMCController,
    MPCConfig,
    V9ScenarioMPCController,
)
from controller.plant_simulator import (
    CounterfactualCalcinerPlant,
    PlantSpec,
    compute_closed_loop_kpi,
    default_mismatch_suite,
)

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def find_best_auto_volatile_segment(
    temp: np.ndarray,
    sat: np.ndarray,
    auto: np.ndarray,
    times: pd.DatetimeIndex,
    start_date: str,
    end_date: str,
    warmup_steps: int = 240,
    eval_steps: int = 1440,
) -> tuple[int, int]:
    """在指定日期区间内搜索连续开窑、全自动比例最高且温度波动最剧烈的连续运行段 [seg_start, seg_end)。"""
    t_mask = (times >= pd.Timestamp(start_date)) & (times < pd.Timestamp(end_date))
    valid = t_mask & (temp > 800.0) & (sat > 800.0) & np.isfinite(temp) & np.isfinite(sat)
    total_len = warmup_steps + eval_steps

    best_score = -1.0
    best_range = None
    idxs = np.where(t_mask)[0]
    if len(idxs) < total_len:
        raise RuntimeError(f"区间 {start_date}~{end_date} 样本长度不足 {total_len}")
    lo_i, hi_i = int(idxs[0]), int(idxs[-1]) - total_len

    # 每 20 步 (5min) 滑窗搜索最典型连续全自动大幅波动段
    for s in range(lo_i, hi_i + 1, 20):
        e = s + total_len
        if not valid[s:e].all():
            continue
        # 检查时间连续严格 15s
        dt_span = (times[e - 1] - times[s]).total_seconds()
        if abs(dt_span - (total_len - 1) * 15.0) > 1.0:
            continue
        auto_frac = float(np.mean(auto[s + warmup_steps : e] > 0.5))
        if auto_frac < 0.95:
            continue
        eval_temp = temp[s + warmup_steps : e]
        std_t = float(np.std(eval_temp))
        # 优先全自动 100% 且大幅波动段
        score = std_t + 10.0 * auto_frac
        if score > best_score:
            best_score = score
            best_range = (s, e)

    if best_range is None:
        # 放宽全自动比例至 80% 再搜一次
        for s in range(lo_i, hi_i + 1, 20):
            e = s + total_len
            if not valid[s:e].all():
                continue
            auto_frac = float(np.mean(auto[s + warmup_steps : e] > 0.5))
            if auto_frac < 0.80:
                continue
            std_t = float(np.std(temp[s + warmup_steps : e]))
            score = std_t + 10.0 * auto_frac
            if score > best_score:
                best_score = score
                best_range = (s, e)

    if best_range is None:
        raise RuntimeError(f"区间 {start_date}~{end_date} 未找到满足条件的连续全自动段")
    return best_range


@torch.no_grad()
def predict_v9_one_step(
    model: RouteCMultiScenarioForecaster,
    cfg: ForecastConfig,
    device: torch.device,
    t_hist: np.ndarray,
    u_hist: np.ndarray,
    exog_raw_win: np.ndarray,
    sp_hist: np.ndarray,
    cur_temp: float,
    cur_sp: float,
    cur_coal: float,
) -> dict[str, np.ndarray]:
    """用当前仿真闭环 60min 历史窗口执行一次严格因果 V9 前向推理（返回 K=5 剧本、概率与阶跃响应）。"""
    th = build_temp_features_v8(t_hist, sp_hist, cfg)
    uh = build_coal_features(u_hist, cfg)
    ex_h, st_ex = build_exogenous_and_balance_features_v8(exog_raw_win, u_hist, t_hist, sp_hist, cfg)
    c_mean, c_std = coal_recent_stats(u_hist, cfg)

    th_t = torch.from_numpy(th).unsqueeze(0).to(device)
    uh_t = torch.from_numpy(uh).unsqueeze(0).to(device)
    ex_t = torch.from_numpy(ex_h).unsqueeze(0).to(device)
    se_t = torch.from_numpy(st_ex).unsqueeze(0).to(device)
    cc_t = torch.tensor([cur_coal], dtype=torch.float32, device=device)
    fc_t = torch.full((1, cfg.horizon_steps), cur_coal, dtype=torch.float32, device=device)
    cm_t = torch.tensor([c_mean], dtype=torch.float32, device=device)
    cs_t = torch.tensor([c_std], dtype=torch.float32, device=device)
    ct_t = torch.tensor([cur_temp], dtype=torch.float32, device=device)
    csp_t = torch.tensor([cur_sp], dtype=torch.float32, device=device)

    out = model(
        th_t, uh_t, cc_t, fc_t, cm_t, cs_t,
        exog_hist=ex_t, state_extra=se_t, detach_forced=True,
        current_temp=ct_t, current_sp=csp_t,
    )
    return {
        "free_scenarios_c": out["free_scenarios_c"][0].cpu().numpy().astype(np.float64),  # [5, 60]
        "scenario_probs": out["scenario_probs"][0].cpu().numpy().astype(np.float64),      # [5]
        "free_delta_c": out["free_delta_c"][0].cpu().numpy().astype(np.float64),          # [60]
        "step_response_full": out["step_response_full"][0].cpu().numpy().astype(np.float64),  # [60]
    }


def run_single_replay(
    controller_name: str,
    controller,
    plant_spec: PlantSpec,
    model: RouteCMultiScenarioForecaster | None,
    cfg: ForecastConfig,
    device: torch.device,
    seg_data: dict,
    warmup_steps: int = 240,
) -> dict:
    """在单段真实历史数据上运行反事实闭环接管仿真并返回完整轨迹与 KPI。"""
    t_true = seg_data["temp"].astype(np.float64)
    u_true = seg_data["coal"].astype(np.float64)
    sp = seg_data["sp"].astype(np.float64)
    exog_raw = seg_data["exog_raw"].astype(np.float32)
    u_min = seg_data["u_min"].astype(np.float64)
    u_max = seg_data["u_max"].astype(np.float64)

    n_total = len(t_true)
    t_sim = t_true.copy()
    u_sim = u_true.copy()
    solve_ms = np.zeros(n_total - warmup_steps, dtype=np.float64)
    max_scen_c = np.full(n_total - warmup_steps, np.nan, dtype=np.float64)
    min_scen_c = np.full(n_total - warmup_steps, np.nan, dtype=np.float64)

    plant = CounterfactualCalcinerPlant(plant_spec, seed=42)
    plant.reset()

    if isinstance(controller, BaselinePIDDMCController):
        e_prev = t_true[warmup_steps - 1] - sp[warmup_steps - 1]
        e_prev2 = t_true[warmup_steps - 2] - sp[warmup_steps - 2]
        du_prev = u_true[warmup_steps - 1] - u_true[warmup_steps - 2]
        controller.reset(prev_error=e_prev, prev_de=e_prev - e_prev2, prev_du=du_prev)
    else:
        du_prev = u_true[warmup_steps - 1] - u_true[warmup_steps - 2]
        controller.reset(prev_du=du_prev)

    # 逐步闭环滚动：t ∈ [warmup_steps, n_total - 1)
    for step_idx, t in enumerate(range(warmup_steps, n_total - 1)):
        cur_t = t_sim[t]
        cur_u = u_sim[t]
        cur_sp = sp[t]
        lo_t, hi_t = u_min[t], u_max[t]

        if isinstance(controller, BaselinePIDDMCController):
            u_cmd, info = controller.compute_action(cur_t, cur_sp, cur_u, lo_t, hi_t)
            solve_ms[step_idx] = info["solve_ms"]
        else:
            t_start_total = time.perf_counter()
            # 严格使用仿真出来的历史窗口 (t-239 .. t)，彻底隔离历史真值！
            t_hist_win = t_sim[t - warmup_steps + 1 : t + 1].astype(np.float32)
            u_hist_win = u_sim[t - warmup_steps + 1 : t + 1].astype(np.float32)
            sp_hist_win = sp[t - warmup_steps + 1 : t + 1].astype(np.float32)
            ex_win = exog_raw[t - warmup_steps + 1 : t + 1]

            pred = predict_v9_one_step(
                model, cfg, device, t_hist_win, u_hist_win, ex_win, sp_hist_win,
                cur_temp=cur_t, cur_sp=cur_sp, cur_coal=cur_u,
            )
            # 未来设定值按当前设定值常值外推（在线因果假设：不可偷看未来人工改 SP）
            sp_fut = np.full(cfg.horizon_steps, cur_sp, dtype=np.float64)
            u_cmd, info = controller.compute_action(
                cur_temp_c=cur_t,
                cur_coal_tph=cur_u,
                sp_future_c=sp_fut,
                step_response_full=pred["step_response_full"],
                free_scenarios_c=pred["free_scenarios_c"],
                scenario_probs=pred["scenario_probs"],
                u_min_tph=lo_t,
                u_max_tph=hi_t,
            )
            solve_ms[step_idx] = (time.perf_counter() - t_start_total) * 1000.0
            max_scen_c[step_idx] = info["max_free_c"]
            min_scen_c[step_idx] = info["min_free_c"]

        # 推进反事实被控对象至 t+1
        t_next, u_act, _ = plant.step(u_cmd, u_true[t], t_true[t + 1], lo_t, hi_t)
        u_sim[t + 1] = u_act
        t_sim[t + 1] = t_next

    sl = slice(warmup_steps, n_total)
    kpi = compute_closed_loop_kpi(
        controller_name=controller_name,
        plant_name=plant_spec.name,
        temp_c=t_sim[sl],
        sp_c=sp[sl],
        coal_tph=u_sim[sl],
        u_min_tph=u_min[sl],
        u_max_tph=u_max[sl],
        solve_ms=solve_ms[:-1],
    )
    return {
        "kpi": kpi.to_dict(),
        "temp_sim": t_sim[sl],
        "coal_sim": u_sim[sl],
        "max_scen_c": max_scen_c,
        "min_scen_c": min_scen_c,
    }


def plot_replay_comparison(
    out_png: Path,
    title_prefix: str,
    times_eval: pd.DatetimeIndex,
    seg_data: dict,
    warmup_steps: int,
    runs: dict[str, dict],
) -> None:
    """绘制 3 层共享时间轴高清闭环联动对比图：温度控制效果 + 尾煤动态限幅动作 + 多情景预警带。"""
    sl = slice(warmup_steps, len(seg_data["temp"]))
    t_hrs = np.arange(len(times_eval)) * 15.0 / 3600.0
    t_real = seg_data["temp"][sl]
    u_real = seg_data["coal"][sl]
    sp = seg_data["sp"][sl]
    u_lo = seg_data["u_min"][sl]
    u_hi = seg_data["u_max"][sl]

    fig, axes = plt.subplots(3, 1, figsize=(16, 11.5), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.5, 1.2]})
    fig.patch.set_facecolor("white")

    # 子图 1: 分解炉出口温度闭环对比
    ax = axes[0]
    ax.axhspan(880.0, 930.0, color="#ecfdf5", alpha=0.6, zorder=0, label="安全走廊 880~930℃")
    ax.axhline(930.0, color="#ef4444", lw=1.0, ls="--", alpha=0.6)
    ax.axhline(880.0, color="#2563eb", lw=1.0, ls="--", alpha=0.6)
    ax.plot(t_hrs, sp, color="#94a3b8", lw=1.2, ls=":", label="SP 设定")
    ax.plot(t_hrs, t_real, color="#1e293b", lw=1.8, alpha=0.85, label=f"现场实测 (Std={np.std(t_real):.1f}℃)")

    palette = {
        "Sim_Old_PID_DMC": ("#64748b", "--", 1.4),
        "M1_Expectation_MPC": ("#2563eb", "-.", 1.5),
        "M2_Scenario_V1": ("#ea580c", ":", 1.6),
        "M2_Robust_IMC_V2": ("#16a34a", "-", 2.1),
    }
    for name, (col, ls, lw) in palette.items():
        if name in runs:
            k = runs[name]["kpi"]
            ax.plot(
                t_hrs, runs[name]["temp_sim"], color=col, ls=ls, lw=lw,
                label=f"{name} (Std={k['temp_std_c']:.1f}℃, 合格={k['in_zone_pct']:.1f}%, <880={k['under_low_pct']:.1f}%)",
            )
    ax.set_ylabel("分解炉出口温度 (℃)", fontsize=10.5)
    ax.set_title(
        f"{title_prefix}  |  起止: {times_eval[0].strftime('%Y-%m-%d %H:%M')} ~ {times_eval[-1].strftime('%H:%M')} ({t_hrs[-1]:.1f}h 全自动大波动闭环反事实对比)",
        fontsize=12.5, fontweight="bold", color="#0f172a",
    )
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(True, ls=":", alpha=0.5)

    # 子图 2: 尾煤流量动作对比 + 动态 APC 上下限走廊
    ax2 = axes[1]
    ax2.fill_between(t_hrs, u_lo, u_hi, color="#f1f5f9", alpha=0.8, label="动态 APC 限幅走廊")
    ax2.plot(t_hrs, u_lo, color="#94a3b8", lw=0.9, ls="--")
    ax2.plot(t_hrs, u_hi, color="#94a3b8", lw=0.9, ls="--")
    ax2.plot(t_hrs, u_real, color="#1e293b", lw=1.6, alpha=0.8, label=f"现场尾煤 (|Δu|={np.mean(np.abs(np.diff(u_real))):.3f})")
    for name in ("M1_Expectation_MPC", "M2_Scenario_V1", "M2_Robust_IMC_V2"):
        if name in runs:
            col, ls, lw = palette[name]
            k = runs[name]["kpi"]
            ax2.plot(
                t_hrs, runs[name]["coal_sim"], color=col, ls=ls, lw=lw,
                label=f"{name} (|Δu|={k['coal_abs_du_mean']:.3f}, 翻转={k['coal_reversals_per_hour']:.1f}/h)",
            )
    ax2.set_ylabel("尾煤流量 (t/h)", fontsize=10.5)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)
    ax2.grid(True, ls=":", alpha=0.5)

    # 子图 3: M2_Robust_IMC_V2 实时看到的 5 条 V9 自由情景极值风险包络 vs 最终闭环温度
    ax3 = axes[2]
    best_key = "M2_Robust_IMC_V2" if "M2_Robust_IMC_V2" in runs else "M2_Scenario_V1"
    if best_key in runs:
        ax3.fill_between(
            t_hrs, runs[best_key]["min_scen_c"], runs[best_key]["max_scen_c"],
            color="#fed7aa", alpha=0.55, label=f"{best_key} 实时 K=5 自由剧本极值预警带",
        )
        ax3.plot(t_hrs, runs[best_key]["temp_sim"], color="#16a34a", lw=1.8, label=f"{best_key} 实际闭环稳态温度")
        ax3.axhline(930.0, color="#ef4444", lw=0.9, ls="--", alpha=0.6)
        ax3.axhline(880.0, color="#2563eb", lw=0.9, ls="--", alpha=0.6)
    ax3.set_ylabel("预警与实控 (℃)", fontsize=10.5)
    ax3.set_xlabel("闭环接管运行时间 (小时)", fontsize=10.5)
    ax3.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)
    ax3.grid(True, ls=":", alpha=0.5)

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def load_5s_segments_by_ranges(
    csv_path: str,
    ranges: dict[str, tuple[pd.Timestamp, pd.Timestamp]],
    u_min_default: float = 2.0,
    u_max_default: float = 28.0,
) -> dict[str, dict]:
    """流式分块从 5s 原始 CSV 精确提取指定时间区间片段，构造与训练 100% 同构的 5s 字段字典。"""
    cols = [
        "time", "decompose_temp", "feed_actual", "kiln_feed", "alt_fuel",
        "c5b_valve", "sat_temp", "kiln_current", "decompose_press",
        "decompose_temp_sp", "ladder_pressure", *LADDER_HOT_TC_COLS,
    ]
    header_cols = set(pd.read_csv(csv_path, nrows=0).columns)
    for lim_col in ("wmc_low_limit", "wmc_high_limit"):
        if lim_col in header_cols:
            cols.append(lim_col)

    min_ts = min(s for s, _ in ranges.values())
    max_ts = max(e for _, e in ranges.values())
    buckets: dict[str, list[pd.DataFrame]] = {k: [] for k in ranges}

    for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=300_000, low_memory=False):
        t_col = pd.to_datetime(chunk["time"], errors="coerce")
        if t_col.iloc[-1] < min_ts or t_col.iloc[0] > max_ts:
            continue
        for name, (st, et) in ranges.items():
            m = (t_col >= st) & (t_col <= et)
            if m.any():
                sub = chunk.loc[m].copy()
                sub["time"] = t_col.loc[m]
                buckets[name].append(sub)

    out: dict[str, dict] = {}
    for name, parts in buckets.items():
        df = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
        temp = df["decompose_temp"].ffill().bfill().to_numpy(np.float64)
        coal = df["feed_actual"].ffill().bfill().to_numpy(np.float64)
        sat = df["sat_temp"].ffill().bfill().to_numpy(np.float64)
        sp = np.clip(df["decompose_temp_sp"].ffill().bfill().fillna(900.0).to_numpy(np.float64), 750.0, 1050.0)
        u_min = (
            np.clip(df["wmc_low_limit"].ffill().bfill().fillna(u_min_default).to_numpy(np.float64), 0.0, 28.0)
            if "wmc_low_limit" in df.columns
            else np.full_like(coal, u_min_default)
        )
        u_max = (
            np.clip(df["wmc_high_limit"].ffill().bfill().fillna(u_max_default).to_numpy(np.float64), 0.5, 28.0)
            if "wmc_high_limit" in df.columns
            else np.full_like(coal, u_max_default)
        )
        u_max = np.maximum(u_max, u_min + 0.5)
        tc_mat = np.column_stack([df[c].ffill().bfill().to_numpy(np.float32) for c in LADDER_HOT_TC_COLS])
        ladder_med, ladder_hot, _ = aggregate_healthy_ladder_temps(tc_mat)
        exog_raw = np.column_stack(
            [
                df["kiln_feed"].ffill().bfill().to_numpy(np.float32),
                df["alt_fuel"].ffill().bfill().to_numpy(np.float32),
                df["c5b_valve"].ffill().bfill().to_numpy(np.float32),
                sat.astype(np.float32),
                df["kiln_current"].ffill().bfill().to_numpy(np.float32),
                df["decompose_press"].ffill().bfill().to_numpy(np.float32),
                df["ladder_pressure"].ffill().bfill().to_numpy(np.float32),
                ladder_med.astype(np.float32),
                ladder_hot.astype(np.float32),
            ]
        ).astype(np.float32)
        out[name] = {
            "times": pd.DatetimeIndex(df["time"]),
            "temp": temp,
            "coal": coal,
            "sp": sp,
            "u_min": u_min,
            "u_max": u_max,
            "exog_raw": exog_raw,
        }
    return out


def run_single_replay_5s(
    controller_name: str,
    controller: V9ScenarioMPCController,
    plant_spec_5s: PlantSpec,
    model: RouteCMultiScenarioForecaster,
    cfg: ForecastConfig,
    device: torch.device,
    seg5: dict,
    ctrl_period_steps: int,
    warmup_5s: int = 720,
) -> dict:
    """在统一 5s 反事实物理对象上公平评测不同控制周期（ctrl_period_steps=3 为 15s ZOH，=1 为 5s 高频）。"""
    t_true = seg5["temp"]
    u_true = seg5["coal"]
    sp = seg5["sp"]
    exog_raw = seg5["exog_raw"]
    u_min = seg5["u_min"]
    u_max = seg5["u_max"]

    n_total = len(t_true)
    t_sim = t_true.copy()
    u_sim = u_true.copy()
    solve_ms: list[float] = []

    plant = CounterfactualCalcinerPlant(plant_spec_5s, seed=42)
    plant.reset()
    du_prev = u_true[warmup_5s - 1] - u_true[warmup_5s - 1 - ctrl_period_steps]
    controller.reset(prev_du=du_prev)

    u_cmd = float(u_sim[warmup_5s])
    for step_idx, t in enumerate(range(warmup_5s, n_total - 1)):
        cur_t = float(t_sim[t])
        cur_u = float(u_sim[t])
        cur_sp = float(sp[t])
        lo_t, hi_t = float(u_min[t]), float(u_max[t])

        if step_idx % ctrl_period_steps == 0:
            t_start = time.perf_counter()
            # 从过去 60min (720 步×5s) 闭环历史中以当前最新拍 t 为末端，按步长 3 等距抽样 240 步×15s
            # 索引 [t - 717, t - 714, ..., t] 长度严格为 240，与训练 iloc[::3] 100% 物理同构且零滞后
            s0 = t - (cfg.history_steps - 1) * 3
            idx_240 = slice(s0, t + 1, 3)
            pred = predict_v9_one_step(
                model, cfg, device,
                t_sim[idx_240].astype(np.float32),
                u_sim[idx_240].astype(np.float32),
                exog_raw[idx_240],
                sp[idx_240].astype(np.float32),
                cur_temp=cur_t, cur_sp=cur_sp, cur_coal=cur_u,
            )
            sp_fut = np.full(cfg.horizon_steps, cur_sp, dtype=np.float64)
            u_cmd, _ = controller.compute_action(
                cur_temp_c=cur_t,
                cur_coal_tph=cur_u,
                sp_future_c=sp_fut,
                step_response_full=pred["step_response_full"],
                free_scenarios_c=pred["free_scenarios_c"],
                scenario_probs=pred["scenario_probs"],
                u_min_tph=lo_t,
                u_max_tph=hi_t,
            )
            solve_ms.append((time.perf_counter() - t_start) * 1000.0)

        t_next, u_act, _ = plant.step(u_cmd, float(u_true[t]), float(t_true[t + 1]), lo_t, hi_t)
        u_sim[t + 1] = u_act
        t_sim[t + 1] = t_next

    sl = slice(warmup_5s, n_total)
    kpi = compute_closed_loop_kpi(
        controller_name=controller_name,
        plant_name=plant_spec_5s.name,
        temp_c=t_sim[sl],
        sp_c=sp[sl],
        coal_tph=u_sim[sl],
        u_min_tph=u_min[sl],
        u_max_tph=u_max[sl],
        solve_ms=np.asarray(solve_ms, dtype=np.float64),
        dt_s=5.0,
    ).to_dict()
    # 补充 15s 采样视角与 5s 细粒度视角双口径煤量翻转次数，确保跨周期公平对比
    u_ev = u_sim[sl]
    hours = len(u_ev) * 5.0 / 3600.0
    du_5 = np.diff(u_ev)
    sig5 = np.where(np.abs(du_5) > 0.01, np.sign(du_5), 0.0)
    nz5 = sig5[sig5 != 0.0]
    kpi["coal_reversals_5s_per_hour"] = round(float(np.sum(nz5[1:] * nz5[:-1] < 0)) / hours, 2) if len(nz5) > 1 else 0.0
    du_15 = np.diff(u_ev[::3])
    sig15 = np.where(np.abs(du_15) > 0.02, np.sign(du_15), 0.0)
    nz15 = sig15[sig15 != 0.0]
    kpi["coal_reversals_15s_per_hour"] = round(float(np.sum(nz15[1:] * nz15[:-1] < 0)) / hours, 2) if len(nz15) > 1 else 0.0
    kpi["coal_abs_du_15s_mean"] = round(float(np.mean(np.abs(du_15))), 4)
    return {"kpi": kpi, "temp_sim": t_sim[sl], "coal_sim": u_sim[sl]}


def main() -> None:
    p = argparse.ArgumentParser(description="V9 独立尾煤前瞻控制器反事实闭环仿真与失配压力测试")
    p.add_argument("--csv", required=True, help="5s 原始 CSV 路径")
    p.add_argument("--ckpt", required=True, help="V9 锁模权重 best.pt 路径")
    p.add_argument("--out-dir", required=True, help="评估报告与图表输出目录")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eval-hours", type=float, default=6.0, help="每个测试时段闭环接管时长 (小时)")
    p.add_argument("--du-max", type=float, default=0.80, help="配置项：单步 15s 最大煤量变化速率 (t/h)")
    p.add_argument("--w-low", type=float, default=12.0, help="配置项：欠温 (<880℃) 越界二次罚权重")
    p.add_argument("--w-high", type=float, default=8.0, help="配置项：超温 (>930℃) 越界二次罚权重")
    p.add_argument("--w-move", type=float, default=220.0, help="配置项：煤量动作阻尼权重 R")
    p.add_argument("--w-accel", type=float, default=100.0, help="配置项：煤量加速度平滑权重")
    p.add_argument("--risk-weight", type=float, default=0.35, help="配置项：多情景 CVaR 风险厌恶权重")
    p.add_argument("--pred-alpha", type=float, default=0.55, help="配置项：IMC 前馈一阶低通平滑系数 (0~1)")
    p.add_argument("--du-deadband", type=float, default=0.03, help="配置项：安全走廊核心区防抖死区 (t/h)")
    p.add_argument("--pred-start-s", type=float, default=45.0, help="配置项：DMC 最小预测时域死区屏蔽秒数 N1 (s)")
    p.add_argument("--run-mismatch", action="store_true", help="是否运行 7 组被控对象失配压力测试矩阵")
    p.add_argument("--eval-5s", action="store_true", help="在真实 5s 物理对象上同台对比 15s(N1=0) vs 15s(N1=45s) vs 5s(N1=45s)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("1) 加载全量 15s 数据并标定现场控制器参数...", flush=True)
    data = load_data(args.csv, stride=16, d_model=96, n_layers=2)
    cfg: ForecastConfig = data["cfg"]
    ctrl_params = data["ctrl_params"]

    print(f"2) 加载 V9 平滑定型权重: {args.ckpt}", flush=True)
    model = RouteCMultiScenarioForecaster(cfg, n_scenarios=5).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    warmup_steps = cfg.history_steps  # 240 (60min)
    eval_steps = int(round(args.eval_hours * 3600.0 / 15.0))
    sat_arr = data["exog_raw"][:, 3]  # sat_temp 列

    segments = [
        ("dev_volatile_6h", "2026-10-01 00:00:00", "2026-10-15 00:00:00"),
        ("blind_volatile_6h", "2026-10-15 00:00:00", "2026-10-30 00:00:00"),
    ]

    if args.eval_5s:
        print("\n=== 进入 5s 原生反事实物理对象同台对比模式 (15s N1=0 vs 15s N1=45s vs 5s N1=45s) ===", flush=True)
        seg_ranges: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
        for seg_name, d_start, d_end in segments:
            s, e = find_best_auto_volatile_segment(
                data["temp"], sat_arr, data["auto"], data["times"],
                d_start, d_end, warmup_steps=warmup_steps, eval_steps=eval_steps,
            )
            seg_ranges[seg_name] = (data["times"][s], data["times"][e - 1])
        segs_5s = load_5s_segments_by_ranges(args.csv, seg_ranges)

        plant_5s_nom = PlantSpec(name="nominal_5s_K15_T200_D30", gain_c_per_tph=15.0, tau_s=200.0, dead_time_s=30.0, dt_s=5.0)
        summary_5s: dict = {"segments_5s": {}}

        for seg_name, seg5 in segs_5s.items():
            warmup_5s = warmup_steps * 3  # 720 步 = 60min
            sl5 = slice(warmup_5s, len(seg5["temp"]))
            real_kpi5 = compute_closed_loop_kpi(
                "Real_History_5s", "real_plant_5s",
                seg5["temp"][sl5], seg5["sp"][sl5], seg5["coal"][sl5],
                seg5["u_min"][sl5], seg5["u_max"][sl5], dt_s=5.0,
            ).to_dict()
            u_r = seg5["coal"][sl5]
            hrs = len(u_r) * 5.0 / 3600.0
            du15_r = np.diff(u_r[::3])
            nz15_r = np.where(np.abs(du15_r) > 0.02, np.sign(du15_r), 0.0)
            nz15_r = nz15_r[nz15_r != 0.0]
            real_kpi5["coal_reversals_15s_per_hour"] = round(float(np.sum(nz15_r[1:] * nz15_r[:-1] < 0)) / hrs, 2) if len(nz15_r) > 1 else 0.0
            real_kpi5["coal_abs_du_15s_mean"] = round(float(np.mean(np.abs(du15_r))), 4)

            print(
                f"\n=== 5s 闭环 [{seg_name}] {seg5['times'][warmup_5s]} ~ {seg5['times'][-1]} "
                f"(真实 Std={real_kpi5['temp_std_c']:.2f}℃, 合格={real_kpi5['in_zone_pct']:.1f}%, <880={real_kpi5['under_low_pct']:.1f}%) ===",
                flush=True,
            )

            common_base = dict(
                mode="scenario", w_track=1.2, w_low=args.w_low, w_high=args.w_high,
                w_move=args.w_move, w_accel=args.w_accel, risk_weight=args.risk_weight,
                pred_filter_alpha=args.pred_alpha,
                robust_gain_scales=(1.0, 1.28), robust_gain_weights=(0.65, 0.35),
            )
            cands = [
                ("M2_15s_N1_0", 3, V9ScenarioMPCController(MPCConfig(dt_s=15.0, pred_start_s=0.0, du_max=0.80, du_deadband=0.03, **common_base))),
                ("M2_15s_N1_45s", 3, V9ScenarioMPCController(MPCConfig(dt_s=15.0, pred_start_s=45.0, du_max=0.80, du_deadband=0.03, **common_base))),
                ("M2_5s_N1_45s", 1, V9ScenarioMPCController(MPCConfig(dt_s=5.0, pred_start_s=45.0, du_max=0.27, du_deadband=0.01, **common_base))),
                ("M2_5s_N1_45s_du030", 1, V9ScenarioMPCController(MPCConfig(dt_s=5.0, pred_start_s=45.0, du_max=0.30, du_deadband=0.01, **common_base))),
            ]

            seg_kpis = {"Real_History_5s": real_kpi5}
            npz_out = {
                "times_ns": seg5["times"][sl5].view("int64"),
                "t_real": seg5["temp"][sl5],
                "u_real": seg5["coal"][sl5],
                "sp": seg5["sp"][sl5],
                "u_min": seg5["u_min"][sl5],
                "u_max": seg5["u_max"][sl5],
            }
            for cname, p_steps, cobj in cands:
                res = run_single_replay_5s(cname, cobj, plant_5s_nom, model, cfg, device, seg5, ctrl_period_steps=p_steps, warmup_5s=warmup_5s)
                k = res["kpi"]
                seg_kpis[cname] = k
                npz_out[f"{cname}_temp"] = res["temp_sim"]
                npz_out[f"{cname}_coal"] = res["coal_sim"]
                print(
                    f"  {cname:20s} | Std={k['temp_std_c']:5.2f}℃ | SP_RMSE={k['sp_rmse_c']:5.2f}℃ | "
                    f"合格={k['in_zone_pct']:5.1f}% | >930={k['over_high_pct']:4.1f}% | <880={k['under_low_pct']:4.1f}% | "
                    f"Max={k['temp_max_c']:5.1f} Min={k['temp_min_c']:5.1f} | "
                    f"|Δu15|={k['coal_abs_du_15s_mean']:.3f} | 翻15={k['coal_reversals_15s_per_hour']:4.1f}/h 翻5={k['coal_reversals_5s_per_hour']:4.1f}/h | P99={k['solve_ms_p99']:.1f}ms",
                    flush=True,
                )
            np.savez_compressed(out_dir / f"{seg_name}_5s_traces.npz", **npz_out)
            summary_5s["segments_5s"][seg_name] = seg_kpis

        (out_dir / "closed_loop_5s_ab_summary.json").write_text(json.dumps(summary_5s, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nDONE 5s A/B! 报告已保存至: {out_dir / 'closed_loop_5s_ab_summary.json'}", flush=True)
        return

    mpc_v2 = dict(
        du_max=args.du_max,
        du_deadband=args.du_deadband,
        pred_start_s=args.pred_start_s,
        w_track=1.2,
        w_low=args.w_low,
        w_high=args.w_high,
        w_move=args.w_move,
        w_accel=args.w_accel,
        risk_weight=args.risk_weight,
        pred_filter_alpha=args.pred_alpha,
        robust_gain_scales=(1.0, 1.28),
        robust_gain_weights=(0.65, 0.35),
    )
    mpc_v1 = dict(
        du_max=0.60,
        du_deadband=0.0,
        w_track=1.0,
        w_low=16.0,
        w_high=8.0,
        w_move=180.0,
        w_accel=40.0,
        risk_weight=0.40,
        pred_filter_alpha=1.0,
        robust_gain_scales=(1.0,),
        robust_gain_weights=(1.0,),
    )
    nominal_spec = default_mismatch_suite()[0]
    summary: dict = {"mpc_v2_config": mpc_v2, "segments": {}, "mismatch_stress": {}}

    for seg_name, d_start, d_end in segments:
        s, e = find_best_auto_volatile_segment(
            data["temp"], sat_arr, data["auto"], data["times"],
            d_start, d_end, warmup_steps=warmup_steps, eval_steps=eval_steps,
        )
        seg_data = {
            "temp": data["temp"][s:e],
            "coal": data["coal"][s:e],
            "sp": data["sp"][s:e],
            "exog_raw": data["exog_raw"][s:e],
            "u_min": data["u_min_arr"][s:e],
            "u_max": data["u_max_arr"][s:e],
        }
        times_eval = data["times"][s + warmup_steps : e]
        print(
            f"\n=== 时段 [{seg_name}] {times_eval[0]} ~ {times_eval[-1]} (真实 Temp Std={np.std(seg_data['temp'][warmup_steps:]):.2f}℃) ===",
            flush=True,
        )

        # 真实历史记录 KPI
        sl = slice(warmup_steps, e - s)
        real_kpi = compute_closed_loop_kpi(
            "Real_History", "real_plant",
            seg_data["temp"][sl], seg_data["sp"][sl], seg_data["coal"][sl],
            seg_data["u_min"][sl], seg_data["u_max"][sl],
        ).to_dict()

        controllers = [
            ("Sim_Old_PID_DMC", BaselinePIDDMCController(ctrl_params, dt_s=15.0, du_max=None)),
            ("M1_Expectation_MPC", V9ScenarioMPCController(MPCConfig(mode="expectation", **mpc_v2))),
            ("M2_Scenario_V1", V9ScenarioMPCController(MPCConfig(mode="scenario", **mpc_v1))),
            ("M2_Robust_IMC_V2", V9ScenarioMPCController(MPCConfig(mode="scenario", **mpc_v2))),
        ]

        runs = {}
        seg_kpis = {"Real_History": real_kpi}
        for cname, cobj in controllers:
            res = run_single_replay(cname, cobj, nominal_spec, model, cfg, device, seg_data, warmup_steps=warmup_steps)
            runs[cname] = res
            seg_kpis[cname] = res["kpi"]
            k = res["kpi"]
            print(
                f"  {cname:20s} | Std={k['temp_std_c']:5.2f}℃ | SP_RMSE={k['sp_rmse_c']:5.2f}℃ | "
                f"合格={k['in_zone_pct']:5.1f}% | >930={k['over_high_pct']:4.1f}% | <880={k['under_low_pct']:4.1f}% | "
                f"Max={k['temp_max_c']:5.1f} Min={k['temp_min_c']:5.1f} | "
                f"|Δu|={k['coal_abs_du_mean']:.3f} | 翻转={k['coal_reversals_per_hour']:4.1f}/h | P99={k['solve_ms_p99']:.1f}ms",
                flush=True,
            )

        # 保存轨迹数组 .npz 供本地高清中文绘图（彻底解决远程 Linux 缺中文字体问题）
        npz_payload = {
            "times_ns": times_eval.view("int64"),
            "t_real": seg_data["temp"][sl],
            "u_real": seg_data["coal"][sl],
            "sp": seg_data["sp"][sl],
            "u_min": seg_data["u_min"][sl],
            "u_max": seg_data["u_max"][sl],
        }
        for cname, res in runs.items():
            npz_payload[f"{cname}_temp"] = res["temp_sim"]
            npz_payload[f"{cname}_coal"] = res["coal_sim"]
            npz_payload[f"{cname}_max_scen"] = res["max_scen_c"]
            npz_payload[f"{cname}_min_scen"] = res["min_scen_c"]
        np.savez_compressed(out_dir / f"{seg_name}_traces.npz", **npz_payload)

        # 保真度自检：仿真旧控制器 vs 真实历史
        t_old_sim = runs["Sim_Old_PID_DMC"]["temp_sim"]
        t_real_ev = seg_data["temp"][sl]
        fidelity = {
            "real_temp_std_c": round(float(np.std(t_real_ev)), 3),
            "sim_old_temp_std_c": round(float(np.std(t_old_sim)), 3),
            "sim_old_vs_real_corr": round(float(np.corrcoef(t_real_ev, t_old_sim)[0, 1]), 4),
            "sim_old_vs_real_rmse_c": round(float(np.sqrt(np.mean((t_old_sim - t_real_ev) ** 2))), 3),
        }
        print(f"  [仿真保真度自检] {fidelity}", flush=True)

        summary["segments"][seg_name] = {
            "start_time": str(times_eval[0]),
            "end_time": str(times_eval[-1]),
            "fidelity_check": fidelity,
            "kpis": seg_kpis,
        }

        # 对象失配压力测试矩阵（对比 Old_PID_DMC vs M2_V1 vs M2_Robust_IMC_V2）
        if args.run_mismatch:
            print(f"\n--- [{seg_name}] 7 组被控对象失配压力测试 ---", flush=True)
            mm_rows = []
            for spec in default_mismatch_suite():
                row = {"plant": spec.name}
                for cname, cobj in [
                    ("Old_PID_DMC", BaselinePIDDMCController(ctrl_params, dt_s=15.0, du_max=None)),
                    ("M2_Scenario_V1", V9ScenarioMPCController(MPCConfig(mode="scenario", **mpc_v1))),
                    ("M2_Robust_IMC_V2", V9ScenarioMPCController(MPCConfig(mode="scenario", **mpc_v2))),
                ]:
                    r_mm = run_single_replay(cname, cobj, spec, model, cfg, device, seg_data, warmup_steps=warmup_steps)
                    row[cname] = r_mm["kpi"]
                mm_rows.append(row)
                print(
                    f"  {spec.name:34s} | Old Std={row['Old_PID_DMC']['temp_std_c']:5.2f} (<880:{row['Old_PID_DMC']['under_low_pct']:4.1f}%) | "
                    f"V1 Std={row['M2_Scenario_V1']['temp_std_c']:5.2f} (翻:{row['M2_Scenario_V1']['coal_reversals_per_hour']:4.1f}) | "
                    f"V2 Std={row['M2_Robust_IMC_V2']['temp_std_c']:5.2f} (<880:{row['M2_Robust_IMC_V2']['under_low_pct']:4.1f}%, 翻:{row['M2_Robust_IMC_V2']['coal_reversals_per_hour']:4.1f})",
                    flush=True,
                )
            summary["mismatch_stress"][seg_name] = mm_rows

    (out_dir / "closed_loop_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE! 报告已保存至: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
