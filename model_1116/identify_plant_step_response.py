#!/usr/bin/env python3
"""通用多子公司双燃料（尾煤 + 替代燃料）阶跃响应一键辨识工具。

完全无硬编码日期，适用于任意通过入训质检的标准 5s 宽表 `<site>_5s_all.csv(.gz)`，
仅在训练集（默认前 70% 开窑区间，或显式 `--train-end` 之前）运行四路交叉辨识，零测试集泄漏：
  1. 能量守恒热力学先验：按入窑投料量反比估算尾煤稳态增益 K_{u,est} = 15 * (400 / mean(F_kiln))，
     并拟合稳态热平衡替代率 |β_2|；
  2. 历史手动段（wmc_auto_switch < 0.5）开环煤量阶跃拟合：直接无偏拟合二阶 Erlang (K_u, τ_u0, θ_u0)；
  3. 连续高波动段前端剥离残差网格扫描：在物理合理区间扫描 (K_u, τ_u0, θ_u0)，兼顾 15m 差分平滑与零过剥离；
  4. 历史替代燃料突停事件对齐辨识 + 自动段外生 SP 阶跃高低氧温动力学复核：
     扣除尾煤救火温升后，拟合纯替代燃料断料降温二阶 Erlang 核 (θ_af0, τ_af0, K_af)。

输出产物（写入 --output 目录）：
  - step_response_id.json      : 全四路辨识明细与综合推荐 6 参数 + 一键训练 CLI 参数串
  - step_response_id_demo.png  : 四联中文诊断图（手动阶跃拟合 / 剥离残差热图 / 替代燃料断料拟合 / SP阶跃高低氧温对比）

用法示例：
  PYTHONPATH=.:model_1116 python3 model_1116/identify_plant_step_response.py \
    --csv /opt/wwl_temp/fjl_temp_rl/fjl_5s_all.csv \
    --output model_1116/step_id_xingye
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model_1116"
for p in (str(ROOT), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from control_forecast import _causal_ema_1d, fit_steady_state_heat_balance
from v10_compact_forecaster import _build_fopdt_step_np, causal_clean_o2_v10

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def identify_manual_coal_steps(
    temp: np.ndarray,
    coal: np.ndarray,
    af: np.ndarray,
    auto: np.ndarray,
    valid: np.ndarray,
    k_est: float,
) -> dict[str, Any]:
    """引擎 B：检索历史手动段（auto < 0.5）开环尾煤阶跃事件并拟合二阶 Erlang 核。"""
    n = len(temp)
    manual_ok = valid & (auto < 0.5)
    events: list[tuple[int, float]] = []
    i = 60
    while i < n - 60:
        # 前 10min (40步) 煤量平稳、后 10min (40步) 保持新台阶且替代燃料平稳
        if manual_ok[i - 40 : i + 45].all():
            u_pre = coal[i - 40 : i]
            u_post = coal[i + 4 : i + 44]
            du = float(np.mean(u_post) - np.mean(u_pre))
            af_jump = float(abs(np.mean(af[i : i + 44]) - np.mean(af[i - 40 : i])))
            if abs(du) >= 0.8 and float(np.std(u_pre)) < 0.35 and float(np.std(u_post)) < 0.50 and af_jump < 1.5:
                events.append((i, du))
                i += 60
                continue
        i += 1

    if len(events) < 3:
        return {"n_events": len(events), "available": False, "note": "历史开环手动阶跃事件少于 3 次，跳过手动拟合"}

    # 归一化单位阶跃温升曲线 (℃ per +1 t/h)
    curves = []
    for idx, du in events:
        dt_norm = (temp[idx : idx + 48] - temp[idx]) / du
        if np.all(np.isfinite(dt_norm)) and np.max(np.abs(dt_norm)) < 80.0:
            curves.append(dt_norm)
    if len(curves) < 3:
        return {"n_events": len(curves), "available": False, "note": "有效归一化手动阶跃事件不足 3 次"}

    med = np.median(np.vstack(curves), axis=0)
    k_lo, k_hi = max(3.0, 0.4 * k_est), min(45.0, 2.0 * k_est)
    best = (1e9, k_est, 200.0, 30.0)
    for dead in (15.0, 30.0, 45.0, 60.0):
        for tau in (140.0, 170.0, 200.0, 240.0, 280.0, 320.0):
            s, _ = _build_fopdt_step_np(len(med), 15.0, tau, dead, order=2)
            k_hat = float(np.clip(np.dot(med, s) / max(np.dot(s, s), 1e-6), k_lo, k_hi))
            rmse = float(np.sqrt(np.mean((med - k_hat * s) ** 2)))
            if rmse < best[0]:
                best = (rmse, k_hat, tau, dead)

    return {
        "n_events": int(len(curves)),
        "available": True,
        "k_u": round(best[1], 2),
        "tau_u": round(best[2], 1),
        "dead_u": round(best[3], 1),
        "fit_rmse_c": round(best[0], 3),
        "median_curve_12m": [round(float(x), 3) for x in med],
    }


def identify_stripping_grid_scan(
    temp: np.ndarray,
    coal: np.ndarray,
    af: np.ndarray,
    valid: np.ndarray,
    k_est: float,
    beta_af: float,
) -> dict[str, Any]:
    """引擎 C：在连续高波动开窑长段上扫描前端剥离残差 d_cal 的 15m 差分标准差，防过剥离与欠剥离。"""
    # 自动寻找最长或波动最强的 3~5 段 24h (5760 步×15s) 连续开窑段
    seg_len = 2880  # 12h @ 15s
    segs: list[tuple[float, int]] = []
    bp = np.r_[0, np.cumsum(~valid)]
    for s in range(0, len(temp) - seg_len, seg_len):
        if bp[s + seg_len] - bp[s] == 0:
            segs.append((float(np.std(temp[s : s + seg_len])), s))
    segs.sort(reverse=True)
    chosen = [s for _, s in segs[:6]]
    if not chosen:
        return {"available": False, "note": "未找到连续 12h 开窑段"}

    k_grid = sorted(set(round(k_est * r, 1) for r in (0.65, 0.80, 0.95, 1.05, 1.20, 1.35)))
    tau_grid = (150.0, 200.0, 250.0, 300.0)
    dead_grid = (15.0, 30.0, 45.0)
    _, h_af = _build_fopdt_step_np(120, 15.0, 260.0, 180.0, order=2)

    grid_rows = []
    best = (1e9, k_est, 200.0, 30.0, 0.0)
    for k_c in k_grid:
        k_af_tmp = float(np.clip(abs(beta_af) * k_c * 0.55, 0.0, 0.9 * k_c))
        for tau_c in tau_grid:
            for dead_c in dead_grid:
                _, h_u = _build_fopdt_step_np(120, 15.0, tau_c, dead_c, order=2)
                d15_stds = []
                anti_corrs = []
                for s0 in chosen:
                    t_s = temp[s0 : s0 + seg_len]
                    u_s = coal[s0 : s0 + seg_len]
                    af_s = af[s0 : s0 + seg_len]
                    tu = np.convolve(u_s - u_s[0], h_u, mode="full")[:seg_len] * k_c
                    taf = np.convolve(af_s - af_s[0], h_af, mode="full")[:seg_len] * k_af_tmp
                    d_cal = (t_s - t_s[0]) - tu - taf
                    d_cal = d_cal[120:]  # 跳过前 30m 卷积预热
                    d15 = d_cal[60:] - d_cal[:-60]
                    d15_stds.append(float(np.std(d15)))
                    # 过剥离检验：若 K_u 偏大，d_cal 3m 变化与 u 3m 变化会出现虚假强负相关
                    du3 = u_s[132:] - u_s[120:-12]
                    dd3 = d_cal[12:] - d_cal[:-12]
                    if np.std(du3) > 1e-4 and np.std(dd3) > 1e-4:
                        anti_corrs.append(float(np.corrcoef(du3, dd3)[0, 1]))
                score_std = float(np.mean(d15_stds))
                mean_corr = float(np.mean(anti_corrs)) if anti_corrs else 0.0
                # 综合评分：压低 15m 差分波动同时惩罚过度负相关（过剥离）
                obj = score_std + 15.0 * max(0.0, -mean_corr - 0.15)
                grid_rows.append({"k_u": k_c, "tau_u": tau_c, "dead_u": dead_c, "d15_std": round(score_std, 2), "hf_corr": round(mean_corr, 3), "obj": round(obj, 2)})
                if obj < best[0]:
                    best = (obj, k_c, tau_c, dead_c, score_std)

    return {
        "available": True,
        "n_segments_12h": len(chosen),
        "k_u": round(best[1], 2),
        "tau_u": round(best[2], 1),
        "dead_u": round(best[3], 1),
        "best_d15_std_c": round(best[4], 2),
        "grid_top5": sorted(grid_rows, key=lambda r: r["obj"])[:5],
        "grid_all": grid_rows,
    }


def identify_altfuel_outages(
    temp: np.ndarray,
    coal: np.ndarray,
    af: np.ndarray,
    valid: np.ndarray,
    k_u: float,
    tau_u: float,
    dead_u: float,
    beta_af: float,
) -> dict[str, Any]:
    """引擎 D1：检索历史替代燃料突停事件，扣除尾煤救火温升后拟合纯替代燃料二阶 Erlang 核。"""
    af_on_frac = float((af[valid] > 1.0).mean()) if valid.any() else 0.0
    if af_on_frac < 0.02:
        return {
            "has_alt_fuel": False,
            "af_on_pct": round(af_on_frac * 100, 2),
            "rec_af_gain_scale": 0.0,
            "rec_af_tau": 260.0,
            "rec_af_dead": 180.0,
            "note": "替代燃料投运占比 <2%，建议置 --af-gain-scale 0.0 关闭替代燃料核",
        }

    events = []
    i = 120
    while i < len(af) - 65:
        if valid[i - 40 : i + 60].all() and float(np.mean(af[i - 20 : i])) > 6.0 and float(np.max(af[i + 8 : i + 48])) < 1.5:
            events.append(i)
            i += 80
            continue
        i += 1

    if len(events) < 2:
        return {
            "has_alt_fuel": True,
            "af_on_pct": round(af_on_frac * 100, 2),
            "n_outage_events": len(events),
            "available": False,
            "rec_af_gain_scale": 0.55,
            "rec_af_tau": 260.0,
            "rec_af_dead": 180.0,
            "note": "检出突停事件不足 2 次，沿用默认折算 af_gain_scale=0.55, af_tau=260s, af_dead=180s",
        }

    _, h_u = _build_fopdt_step_np(120, 15.0, tau_u, dead_u, order=2)
    t_u_all = np.convolve(coal - coal[0], h_u, mode="full")[: len(coal)] * k_u
    curves = []
    for idx in events:
        af_drop = float(np.mean(af[idx - 20 : idx]) - np.mean(af[idx + 8 : idx + 48]))
        if af_drop < 4.0:
            continue
        dt_pure = ((temp[idx : idx + 60] - temp[idx]) - (t_u_all[idx : idx + 60] - t_u_all[idx])) / af_drop
        if np.all(np.isfinite(dt_pure)):
            curves.append(dt_pure)

    if len(curves) < 2:
        return {
            "has_alt_fuel": True,
            "af_on_pct": round(af_on_frac * 100, 2),
            "n_outage_events": len(curves),
            "available": False,
            "rec_af_gain_scale": 0.55,
            "rec_af_tau": 260.0,
            "rec_af_dead": 180.0,
        }

    med = np.median(np.vstack(curves), axis=0)
    best = (1e9, 180.0, 260.0, abs(beta_af) * k_u * 0.55)
    for d_af in (45.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0):
        for t_af in (160.0, 200.0, 240.0, 260.0, 300.0, 340.0):
            s_af, _ = _build_fopdt_step_np(60, 15.0, t_af, d_af, order=2)
            k_hat = float(np.clip(-np.dot(med, s_af) / max(np.dot(s_af, s_af), 1e-6), 1.5, 0.9 * k_u))
            rmse = float(np.sqrt(np.mean((med + k_hat * s_af) ** 2)))
            if rmse < best[0]:
                best = (rmse, d_af, t_af, k_hat)

    k_ss = max(abs(beta_af) * k_u, 1.0)
    rec_scale = float(np.clip(best[3] / k_ss, 0.35, 0.75))
    return {
        "has_alt_fuel": True,
        "af_on_pct": round(af_on_frac * 100, 2),
        "n_outage_events": int(len(curves)),
        "available": True,
        "af_dead": round(best[1], 1),
        "af_tau": round(best[2], 1),
        "k_af_event": round(best[3], 2),
        "fit_rmse_c": round(best[0], 3),
        "rec_af_gain_scale": round(rec_scale, 2),
        "rec_af_tau": round(best[2], 1),
        "rec_af_dead": round(best[1], 1),
        "median_unit_drop_15m": [round(float(x), 3) for x in med],
    }


def check_sp_step_kinetics(
    temp: np.ndarray,
    coal: np.ndarray,
    sp: np.ndarray,
    auto: np.ndarray,
    c1_clean: np.ndarray,
    valid: np.ndarray,
) -> dict[str, Any]:
    """引擎 D2：全自动段外生 SP 阶跃分组实证检验（验证高氧/高温 vs 低氧/低温放热速度差）。"""
    dsp = np.zeros_like(sp, dtype=np.float64)
    dsp[1:] = sp[1:] - sp[:-1]
    auto_ok = valid & (auto > 0.5)
    bp = np.r_[0, np.cumsum(~auto_ok)]
    o2_ema = _causal_ema_1d(c1_clean.astype(np.float64), 120.0)
    o2_dev = c1_clean - o2_ema

    cand = np.where((np.abs(dsp) >= 2.0) & (np.abs(dsp) <= 35.0) & auto_ok)[0]
    ev_t0, ev_o2d, ev_dt, ev_du, ev_dsp = [], [], [], [], []
    last_p = -100
    for p in cand:
        o = int(p) - 1
        if o < 60 or o + 60 >= len(temp) or p - last_p < 24:
            continue
        if bp[o + 61] - bp[o - 4] != 0:
            continue
        sign = 1.0 if dsp[p] > 0 else -1.0
        ev_t0.append(float(temp[o]))
        ev_o2d.append(float(o2_dev[o]))
        ev_dsp.append(float(dsp[p]))
        ev_dt.append(sign * (temp[o + 1 : o + 61] - temp[o]))
        ev_du.append(sign * (coal[o + 1 : o + 61] - coal[o]))
        last_p = int(p)

    if len(ev_t0) < 30:
        return {"available": False, "n_sp_events": len(ev_t0)}

    t0_a = np.asarray(ev_t0)
    o2_a = np.asarray(ev_o2d)
    dt_a = np.asarray(ev_dt)
    du_a = np.asarray(ev_du)
    score = np.tanh((t0_a - np.median(t0_a)) / 40.0) + np.tanh(o2_a / 1.2)
    hi = score >= np.percentile(score, 67)
    lo = score <= np.percentile(score, 33)
    dt_hi = dt_a[hi].mean(axis=0)
    dt_lo = dt_a[lo].mean(axis=0)
    du_hi = du_a[hi].mean(axis=0)
    du_lo = du_a[lo].mean(axis=0)

    return {
        "available": True,
        "n_sp_events": int(len(ev_t0)),
        "corr_dsp_t0": round(float(np.corrcoef(ev_dsp, t0_a)[0, 1]), 4),
        "fast_3m_dt_c": round(float(dt_hi[11]), 2),
        "slow_3m_dt_c": round(float(dt_lo[11]), 2),
        "fast_3m_du_tph": round(float(du_hi[11]), 3),
        "slow_3m_du_tph": round(float(du_lo[11]), 3),
        "kinetics_supported": bool(dt_hi[11] > dt_lo[11]),
        "fast_curve_15m": [round(float(x), 3) for x in dt_hi],
        "slow_curve_15m": [round(float(x), 3) for x in dt_lo],
    }


def plot_identification_summary(report: dict[str, Any], out_png: Path) -> None:
    """绘制四联中文阶跃辨识诊断图。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=140)
    rec = report["recommended"]

    # A: 手动段开环阶跃拟合
    ax = axes[0, 0]
    m_res = report["manual_coal_steps"]
    if m_res.get("available"):
        t_m = np.arange(1, len(m_res["median_curve_12m"]) + 1) * 0.25
        ax.plot(t_m, m_res["median_curve_12m"], color="#2c3e50", lw=2.0, label=f"历史手动阶跃中位数 (n={m_res['n_events']})")
        s_fit, _ = _build_fopdt_step_np(len(t_m), 15.0, m_res["tau_u"], m_res["dead_u"], order=2)
        ax.plot(t_m, m_res["k_u"] * s_fit, color="#e74c3c", lw=2.0, ls="--",
                label=f"二阶拟合 K={m_res['k_u']}, τ={m_res['tau_u']}s, θ={m_res['dead_u']}s")
        ax.legend(fontsize=8.5)
    else:
        ax.text(0.5, 0.5, f"手动开环阶跃事件不足 ({m_res.get('n_events', 0)} 次)\n采用热力学锚定 + 剥离扫描定标", ha="center", va="center")
    ax.set_title("A. 尾煤历史手动段开环阶跃拟合 (℃ per +1 t/h)", fontweight="bold")
    ax.set_xlabel("阶跃后时间 (min)"); ax.set_ylabel("单位温升 (℃/(t/h))"); ax.grid(alpha=0.3)

    # B: 剥离残差扫描对比（K_u 维度）
    ax = axes[0, 1]
    sc_res = report["stripping_grid_scan"]
    if sc_res.get("available"):
        df_g = pd.DataFrame(sc_res["grid_all"])
        piv = df_g.groupby("k_u")[["d15_std", "obj"]].min().reset_index()
        ax.plot(piv["k_u"], piv["d15_std"], "o-", color="#3498db", lw=1.8, label="最小 15m 差分标准差 (℃)")
        ax.plot(piv["k_u"], piv["obj"], "s--", color="#e74c3c", lw=1.8, label="含防过剥离罚项总分")
        ax.axvline(rec["coal_gain"], color="#27ae60", ls=":", lw=1.8, label=f"推荐 K_u={rec['coal_gain']}")
        ax.legend(fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "无足够 12h 连续开窑段", ha="center", va="center")
    ax.set_title("B. 连续高波动段前端剥离残差网格扫描", fontweight="bold")
    ax.set_xlabel("候选尾煤稳态增益 K_u (℃/(t/h))"); ax.set_ylabel("剥离残差指标 (℃)"); ax.grid(alpha=0.3)

    # C: 替代燃料历史突停事件对齐拟合
    ax = axes[1, 0]
    af_res = report["altfuel_outages"]
    if af_res.get("available"):
        t_m = np.arange(1, 61) * 0.25
        ax.plot(t_m, af_res["median_unit_drop_15m"], color="#2c3e50", lw=2.0, label=f"纯断料降温中位数 (n={af_res['n_outage_events']})")
        s_af, _ = _build_fopdt_step_np(60, 15.0, af_res["af_tau"], af_res["af_dead"], order=2)
        ax.plot(t_m, -af_res["k_af_event"] * s_af, color="#e67e22", lw=2.0, ls="--",
                label=f"二阶拟合 K_af={af_res['k_af_event']}, τ={af_res['af_tau']}s, θ={af_res['af_dead']}s")
        ax.legend(fontsize=8.5)
    else:
        ax.text(0.5, 0.5, af_res.get("note", "替代燃料突停事件不足，使用热平衡默认先验"), ha="center", va="center")
    ax.set_title("C. 替代燃料突停事件纯降温拟合 (扣救火煤后)", fontweight="bold")
    ax.set_xlabel("突停后时间 (min)"); ax.set_ylabel("单位降温 (℃/(t/h))"); ax.grid(alpha=0.3)

    # D: 外生 SP 阶跃高氧高温 vs 低氧低温动力学实证
    ax = axes[1, 1]
    sp_res = report["sp_step_kinetics"]
    if sp_res.get("available"):
        t_m = np.arange(1, 61) * 0.25
        ax.plot(t_m, sp_res["fast_curve_15m"], color="#e74c3c", lw=2.0,
                label=f"高温高氧组 (+3m={sp_res['fast_3m_dt_c']:+.2f}℃, Δu={sp_res['fast_3m_du_tph']:+.2f})")
        ax.plot(t_m, sp_res["slow_curve_15m"], color="#2980b9", lw=2.0,
                label=f"低温低氧组 (+3m={sp_res['slow_3m_dt_c']:+.2f}℃, Δu={sp_res['slow_3m_du_tph']:+.2f})")
        ax.legend(fontsize=8.5)
    else:
        ax.text(0.5, 0.5, f"外生 SP 阶跃事件不足 ({sp_res.get('n_sp_events', 0)} 次)", ha="center", va="center")
    ax.set_title("D. 全自动外生 SP 阶跃：高氧高温 vs 低氧低温放热速度", fontweight="bold")
    ax.set_xlabel("SP 阶跃后时间 (min)"); ax.set_ylabel("同向温度响应 (℃)"); ax.grid(alpha=0.3)

    fig.suptitle(
        f"双燃料阶跃响应一键辨识报告 | 推荐: K_u={rec['coal_gain']} τ_u={rec['coal_tau']}s θ_u={rec['coal_dead']}s | "
        f"af_scale={rec['af_gain_scale']} τ_af={rec['af_tau']}s θ_af={rec['af_dead']}s",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_identification(csv_path: Path, out_dir: Path, train_end: str | None = None) -> dict[str, Any]:
    """执行完整四路双燃料阶跃响应辨识并输出 JSON + 诊断图 + 训练 CLI 参数建议。"""
    cols = ["time", "decompose_temp", "feed_actual", "alt_fuel", "kiln_feed", "sat_temp", "decompose_temp_sp", "wmc_auto_switch", "c1_o2", "decomp_o2"]
    avail = set(pd.read_csv(csv_path, nrows=0).columns)
    usecols = [c for c in cols if c in avail]
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False).iloc[::3].reset_index(drop=True)
    times = pd.to_datetime(df["time"])

    temp = df["decompose_temp"].to_numpy(np.float64)
    coal = df["feed_actual"].to_numpy(np.float64)
    af = np.clip(np.nan_to_num(df["alt_fuel"].to_numpy(np.float64), nan=0.0), 0.0, 40.0)
    kf = np.nan_to_num(df["kiln_feed"].to_numpy(np.float64), nan=400.0)
    sat = df["sat_temp"].to_numpy(np.float64)
    sp = df["decompose_temp_sp"].ffill().fillna(900.0).to_numpy(np.float64) if "decompose_temp_sp" in df else np.full_like(temp, 900.0)
    auto = np.nan_to_num(df["wmc_auto_switch"].to_numpy(np.float64), nan=0.0) if "wmc_auto_switch" in df else np.ones_like(temp)
    o2_col = "c1_o2" if "c1_o2" in df else ("decomp_o2" if "decomp_o2" in df else None)
    c1_raw = df[o2_col].to_numpy(np.float64) if o2_col is not None else np.full_like(temp, np.nan)
    c1_clean, c1_mask = causal_clean_o2_v10(c1_raw)

    valid_all = np.isfinite(temp) & np.isfinite(coal) & np.isfinite(sat) & (temp > 800.0) & (sat > 800.0)
    if train_end:
        tr_cut = pd.Timestamp(train_end)
    else:
        v_idx = np.where(valid_all)[0]
        if len(v_idx) < 500:
            raise ValueError(f"有效开窑样本过少 ({len(v_idx)} 步)，无法执行辨识")
        tr_cut = times.iloc[v_idx[int(len(v_idx) * 0.70)]]
    tr_sel = np.asarray(times < tr_cut, dtype=bool)
    valid = valid_all & tr_sel

    # 1. 热力学初估 + 稳态热平衡替代率
    kf_mean = float(np.median(kf[valid]))
    k_est = float(np.clip(15.0 * (400.0 / max(kf_mean, 80.0)), 6.0, 32.0))
    hb_beta = fit_steady_state_heat_balance(kf[valid].astype(np.float32), af[valid].astype(np.float32), coal[valid].astype(np.float32))
    beta_af = float(hb_beta[2])

    # 2. 手动段开环阶跃 + 剥离网格扫描
    man_res = identify_manual_coal_steps(temp[tr_sel], coal[tr_sel], af[tr_sel], auto[tr_sel], valid[tr_sel], k_est)
    scan_res = identify_stripping_grid_scan(temp[tr_sel], coal[tr_sel], af[tr_sel], valid[tr_sel], k_est, beta_af)

    # 综合定标尾煤核（若手动段 >= 5 次可信事件则与剥离扫描折中，否则锚定热力学初估 + 剥离扫描）
    if man_res.get("available") and man_res["n_events"] >= 5:
        rec_ku = round(0.5 * man_res["k_u"] + 0.5 * (scan_res["k_u"] if scan_res.get("available") else k_est), 1)
        rec_tau = round(0.5 * man_res["tau_u"] + 0.5 * (scan_res["tau_u"] if scan_res.get("available") else 200.0), 0)
        rec_dead = round(man_res["dead_u"], 0)
        src = "manual_steps + stripping_scan"
    elif scan_res.get("available"):
        rec_ku = round(0.5 * k_est + 0.5 * scan_res["k_u"], 1)
        rec_tau = round(scan_res["tau_u"], 0)
        rec_dead = round(scan_res["dead_u"], 0)
        src = "thermo_prior + stripping_scan"
    else:
        rec_ku, rec_tau, rec_dead, src = round(k_est, 1), 200.0, 30.0, "thermo_prior_only"

    # 3. 替代燃料突停事件拟合 + SP 阶跃动力学复核
    af_res = identify_altfuel_outages(temp[tr_sel], coal[tr_sel], af[tr_sel], valid[tr_sel], rec_ku, rec_tau, rec_dead, beta_af)
    sp_res = check_sp_step_kinetics(temp[tr_sel], coal[tr_sel], sp[tr_sel], auto[tr_sel], c1_clean[tr_sel], valid[tr_sel])
    o2_mask_frac = float(c1_mask[valid].mean()) if valid.any() else 1.0
    o2_finite_frac = float(np.isfinite(c1_raw[valid]).mean()) if valid.any() else 0.0
    o2_healthy = (o2_col is not None) and (o2_mask_frac < 0.40) and (o2_finite_frac >= 0.50)
    o2_mode = "on" if o2_healthy else "off"

    rec = {
        "o2_mode": o2_mode,
        "coal_gain": rec_ku,
        "coal_tau": rec_tau,
        "coal_dead": rec_dead,
        "af_gain_scale": af_res["rec_af_gain_scale"],
        "af_tau": af_res["rec_af_tau"],
        "af_dead": af_res["rec_af_dead"],
        "alpha_o2": 0.20 if o2_healthy else 0.0,
        "aux_o2_weight": 0.15 if o2_healthy else 0.0,
        "source": src,
    }
    cli_flags = (
        f"--o2-mode {rec['o2_mode']} "
        f"--coal-gain {rec['coal_gain']} --coal-tau {rec['coal_tau']:.0f} --coal-dead {rec['coal_dead']:.0f} "
        f"--af-gain-scale {rec['af_gain_scale']} --af-tau {rec['af_tau']:.0f} --af-dead {rec['af_dead']:.0f} "
        f"--alpha-temp 0.20 --alpha-o2 {rec['alpha_o2']} --aux-o2-weight {rec['aux_o2_weight']}"
    )

    report = {
        "csv": str(csv_path),
        "train_cutoff": str(tr_cut),
        "thermo_prior": {
            "median_kiln_feed_tph": round(kf_mean, 1),
            "k_u_est_c_per_tph": round(k_est, 2),
            "heat_balance_beta": [round(float(x), 5) for x in hb_beta],
            "af_sub_ratio_abs_beta2": round(abs(beta_af), 4),
            "o2_source_col": o2_col or "none",
            "o2_finite_frac": round(o2_finite_frac, 4),
            "c1_o2_mask_frac": round(o2_mask_frac, 4),
            "c1_o2_healthy": o2_healthy,
            "recommended_o2_mode": o2_mode,
        },
        "manual_coal_steps": man_res,
        "stripping_grid_scan": {k: v for k, v in scan_res.items() if k != "grid_all"},
        "altfuel_outages": af_res,
        "sp_step_kinetics": sp_res,
        "recommended": rec,
        "recommended_cli_flags": cli_flags,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "step_response_id.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # 绘图时传入含 grid_all 的临时对象
    plot_rep = dict(report)
    plot_rep["stripping_grid_scan"] = scan_res
    plot_identification_summary(plot_rep, out_dir / "step_response_id_demo.png")

    print("=== 双燃料阶跃响应一键辨识结果 ===", flush=True)
    print(f"  热力学初估 : 投料中位={kf_mean:.1f} t/h => K_u_est={k_est:.2f} ℃/(t/h), 替代率 |β2|={abs(beta_af):.4f}", flush=True)
    print(f"  C1_O2 体检 : 开窑掩码率={o2_mask_frac*100:.1f}% => {'健康启用' if o2_healthy else '异常/缺失(自动关闭氧量通路)'}", flush=True)
    print(f"  综合推荐核 : {cli_flags}", flush=True)
    print(f"  结果已保存 : {out_dir / 'step_response_id.json'} & {out_dir / 'step_response_id_demo.png'}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="通用多子公司双燃料阶跃响应一键辨识 CLI")
    p.add_argument("--csv", required=True, help="通过 6 项质检的标准 5s 宽表 (.csv / .csv.gz)")
    p.add_argument("--output", required=True, help="辨识结果与诊断图输出目录")
    p.add_argument("--train-end", default=None, help="可选：训练集截止时间（默认自动取前 70% 开窑数据防泄漏）")
    args = p.parse_args()
    run_identification(Path(args.csv), Path(args.output), train_end=args.train_end)


if __name__ == "__main__":
    main()
