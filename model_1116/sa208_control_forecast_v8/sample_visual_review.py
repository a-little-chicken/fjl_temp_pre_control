#!/usr/bin/env python3
"""V8 控制导向温度轨迹预测配对可视化审查脚本（零 PNG，纯矢量中文 PDF 输出）：
1. Dev 100 样本配对评估（与 V6/V7 同源 100 起点）：对比真实轨迹、V8 CL-Sim（含 P10~P90 风险带）与 V7 CL-Sim，
   完整展示过去 60min 历史工况、三分量物理分解（Hold Free + Forced）、闭环煤量轨迹及实时 S_phi(s0)；
2. Blind Test 50 样本分层评估（2026-10-15 ~ 10-30 零触碰盲测）：覆盖 SP 阶跃、红线越界、高波动与常规工况。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "Hiragino Sans GB",
    "STHeiti",
    "Arial Unicode MS",
    "SimHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
V7_DIR = ROOT.parent / "sa208_control_forecast_v7"
V6_DIR = ROOT.parent / "sa208_control_forecast_v6"
OUT_DEV = ROOT / "100样本肉眼评估"
OUT_BLIND = ROOT / "盲测50样本评估"


def calc_sample_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """计算单条 15min（60步）轨迹的误差、峰谷比与偏差指标。"""
    err = p - y
    return {
        "rmse_c": float(np.sqrt(np.mean(err * err))),
        "mae_c": float(np.abs(err).mean()),
        "endpoint_abs_error_c": float(abs(err[-1])),
        "p2p_true_c": float(np.ptp(y)),
        "p2p_pred_c": float(np.ptp(p)),
        "p2p_ratio": float(np.ptp(p) / max(np.ptp(y), 1e-6)),
        "bias_c": float(err.mean()),
    }


def _plot_sample_panel(
    axs,
    sample_id: int,
    title_prefix: str,
    cur_t: float,
    fut_truth_dt: np.ndarray,
    v8_cl_dt: np.ndarray,
    v8_q10_dt: np.ndarray,
    v8_q90_dt: np.ndarray,
    v8_hold_dt: np.ndarray,
    v7_cl_dt: np.ndarray,
    fut_coal: np.ndarray,
    v8_cl_coal: np.ndarray,
    v7_cl_coal: np.ndarray,
    v8_sr: np.ndarray,
    v7_sr: np.ndarray,
    v8_k: float,
    v8_tau: float,
    v7_k: float,
    v7_tau: float,
    hist_temp_1h: np.ndarray | None = None,
    hist_coal_1h: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """绘制单个样本的四联子图：温度与 P10~P90 风险带、闭环/自由分解、煤量追踪、实时 S_phi(s0)。"""
    ax_t, ax_c, ax_u, ax_s = axs
    y = cur_t + fut_truth_dt
    p8 = cur_t + v8_cl_dt
    p8_lo = cur_t + v8_q10_dt
    p8_hi = cur_t + v8_q90_dt
    p7 = cur_t + v7_cl_dt

    m8 = calc_sample_metrics(y, p8)
    m7 = calc_sample_metrics(y, p7)
    minx = (np.arange(len(y)) + 1) * 0.25
    hist_minx = (np.arange(240) - 239) * 0.25

    # Panel 1: 过去 1h + 未来 15min 温度轨迹及 V8 P10~P90 风险带
    if hist_temp_1h is not None:
        ax_t.axvspan(-60, 0, color="#f2f4f7", alpha=0.75, zorder=0)
        ax_t.plot(hist_minx, hist_temp_1h, color="#4d4d4d", lw=1.0, label="历史 1h 炉温")
        ax_t.plot([0.0, minx[0]], [hist_temp_1h[-1], y[0]], color="#111111", lw=1.1)
    ax_t.fill_between(minx, p8_lo, p8_hi, color="#1f77b4", alpha=0.16, label="V8 P10~P90 风险带")
    ax_t.plot(minx, y, color="#111111", lw=1.55, label="真实未来炉温")
    ax_t.plot(minx, p8, color="#1f77b4", lw=1.5, label="V8 CL-Sim (无未来煤量)")
    ax_t.plot(minx, p7, color="#e6550d", lw=1.1, ls="--", alpha=0.88, label="V7 CL-Sim 对照")
    ax_t.axvline(0, color="#555555", ls="--", lw=0.85, alpha=0.8)
    ax_t.axhline(950, color="#d62728", ls=":", lw=0.7, alpha=0.55)
    ax_t.axhline(880, color="#ff7f0e", ls=":", lw=0.7, alpha=0.55)
    ax_t.set_xlim(-60 if hist_temp_1h is not None else 0, 15)
    ax_t.grid(alpha=0.2)
    ax_t.set_title(
        f"#{sample_id:03d} {title_prefix} | V8 {m8['rmse_c']:.1f}℃ (V7 {m7['rmse_c']:.1f}℃)",
        fontsize=8.0,
    )
    ax_t.set_ylabel("温度 (℃)", fontsize=8)

    # Panel 2: V8 自由轨迹 vs 闭环净响应 ΔT
    if hist_temp_1h is not None:
        ax_c.axvspan(-60, 0, color="#f2f4f7", alpha=0.75, zorder=0)
    ax_c.plot(minx, fut_truth_dt, color="#222222", lw=1.0, alpha=0.75, label="真实温变 ΔT")
    ax_c.plot(minx, v8_hold_dt, color="#9467bd", lw=1.05, label="V8 自由轨迹 (Hold)")
    ax_c.plot(minx, v8_cl_dt, color="#1f77b4", lw=1.1, ls="--", label="V8 闭环总温变 ΔT")
    ax_c.axvline(0, color="#555555", ls="--", lw=0.85, alpha=0.8)
    ax_c.axhline(0, color="#777777", lw=0.6)
    ax_c.set_xlim(-60 if hist_temp_1h is not None else 0, 15)
    ax_c.grid(alpha=0.18)
    ax_c.set_ylabel("温变 ΔT (℃)", fontsize=8)

    # Panel 3: 尾煤轨迹对比
    if hist_coal_1h is not None:
        ax_u.axvspan(-60, 0, color="#f2f4f7", alpha=0.75, zorder=0)
        ax_u.plot(hist_minx, hist_coal_1h, color="#5c3a21", lw=1.0, label="历史 1h 煤量")
        ax_u.plot([0.0, minx[0]], [hist_coal_1h[-1], fut_coal[0]], color="#8c564b", lw=1.0)
    ax_u.plot(minx, fut_coal, color="#8c564b", lw=1.1, label="真实未来煤量")
    ax_u.plot(minx, v8_cl_coal, color="#1f77b4", lw=1.1, ls="--", label="V8 闭环煤量")
    ax_u.plot(minx, v7_cl_coal, color="#e6550d", lw=0.85, ls=":", alpha=0.8, label="V7 闭环煤量")
    ax_u.axvline(0, color="#555555", ls="--", lw=0.85, alpha=0.8)
    ax_u.set_xlim(-60 if hist_coal_1h is not None else 0, 15)
    ax_u.grid(alpha=0.18)
    ax_u.set_ylabel("尾煤 (t/h)", fontsize=8)
    ax_u.set_xlabel("相对起点 t=0 时间 (min)", fontsize=7.6)

    # Panel 4: 实时状态自适应阶跃响应 S_phi(s0)
    ax_s.plot(
        minx, v8_sr, color="#1f77b4", lw=1.25, label=f"V8 多基 IV (K={v8_k:.1f}, τ={v8_tau:.0f}s)"
    )
    ax_s.plot(
        minx,
        v7_sr,
        color="#e6550d",
        lw=1.0,
        ls="--",
        label=f"V7 阶跃参考 (K={v7_k:.1f}, τ={v7_tau:.0f}s)",
    )
    ax_s.set_xlim(0, 15)
    ax_s.grid(alpha=0.18)
    ax_s.set_ylabel("阶跃响应\n(℃ / t/h)", fontsize=7.5)
    ax_s.set_xlabel("响应滞后时间 (min)", fontsize=7.6)
    ax_s.legend(loc="upper left", fontsize=6.0, ncol=2)

    for ax in axs:
        ax.tick_params(labelsize=6.8)
    return m8, m7


def run_dev_100_review() -> dict:
    """生成 Dev 100 样本配对中文 PDF、CSV 与 summary JSON。"""
    OUT_DEV.mkdir(parents=True, exist_ok=True)
    a8 = dict(np.load(ROOT / "validation_predictions.npz"))
    a7 = dict(np.load(V7_DIR / "validation_predictions.npz"))
    if not np.array_equal(a8["time"], a7["time"]):
        raise ValueError("V8 与 V7 验证起点时间轴不一致")

    hist_data = dict(np.load(V6_DIR / "history_100_samples.npz"))
    ids = hist_data["validation_index"].astype(np.int64)
    hist_temp_all = hist_data["hist_temp"]
    hist_coal_all = hist_data["hist_coal"]

    records = []
    for sid, idx in enumerate(ids, 1):
        cur = float(a8["current"][idx])
        y = cur + a8["truth"][idx]
        m8 = calc_sample_metrics(y, cur + a8["sim_cl_free"][idx])
        m7 = calc_sample_metrics(y, cur + a7["sim_cl_free"][idx])
        dt = pd.to_datetime(int(a8["time"][idx]))
        cov_rate = float(
            np.mean(
                (a8["truth"][idx] >= a8["sim_cl_q10"][idx])
                & (a8["truth"][idx] <= a8["sim_cl_q90"][idx])
            )
        )
        records.append(
            {
                "sample_id": sid,
                "validation_index": int(idx),
                "origin_time": dt.isoformat(),
                "is_full_auto": int(a8["is_full_auto"][idx] > 0.5),
                "v8_p10_p90_cov": cov_rate,
                "v8_k_t": float(a8["k_t"][idx]),
                "v8_tau_t": float(a8["tau_t"][idx]),
                **{f"v8_cl_{k}": v for k, v in m8.items()},
                **{f"v7_cl_{k}": v for k, v in m7.items()},
                "v8_better_than_v7": bool(m8["rmse_c"] < m7["rmse_c"]),
            }
        )

    with (OUT_DEV / "100_samples_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(records[0]))
        wr.writeheader()
        wr.writerows(records)

    with PdfPages(OUT_DEV / "100_samples_paired.pdf") as pdf:
        for page in range(10):
            fig, axes = plt.subplots(5, 2, figsize=(15, 23))
            for j, idx in enumerate(ids[page * 10 : (page + 1) * 10]):
                sid = page * 10 + j + 1
                cell = axes.flat[j]
                cell.remove()
                spec = cell.get_subplotspec().subgridspec(
                    4, 1, height_ratios=[2.0, 1.0, 0.9, 0.8], hspace=0.28
                )
                sub_axs = [fig.add_subplot(spec[k]) for k in range(4)]
                dt = pd.to_datetime(int(a8["time"][idx]))
                _plot_sample_panel(
                    sub_axs,
                    sid,
                    f"{dt:%Y-%m-%d %H:%M}",
                    float(a8["current"][idx]),
                    a8["truth"][idx],
                    a8["sim_cl_free"][idx],
                    a8["sim_cl_q10"][idx],
                    a8["sim_cl_q90"][idx],
                    a8["hold"][idx],
                    a7["sim_cl_free"][idx],
                    a8["future_coal"][idx],
                    a8["sim_cl_coal"][idx],
                    a7["sim_cl_coal"][idx],
                    a8["step_response_full"][idx],
                    a7["step_response_full"][idx],
                    float(a8["k_t"][idx]),
                    float(a8["tau_t"][idx]),
                    float(a7["k_t"][idx]),
                    float(a7["tau_t"][idx]),
                    hist_temp_all[sid - 1],
                    hist_coal_all[sid - 1],
                )
                if j == 0:
                    sub_axs[0].legend(loc="upper left", fontsize=4.9, ncol=3)
                    sub_axs[1].legend(loc="upper left", fontsize=4.8, ncol=3)
                    sub_axs[2].legend(loc="upper left", fontsize=4.8, ncol=2)
            fig.suptitle(
                f"V8 (联合多变量编码 + 可微闭环 + 闭环 GMM-IV + P10/P90) Dev 100 样本配对对比 | 第 {page+1}/10 页",
                fontsize=12.5,
            )
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            pdf.savefig(fig)
            plt.close(fig)

    v8_rm = np.array([r["v8_cl_rmse_c"] for r in records])
    v7_rm = np.array([r["v7_cl_rmse_c"] for r in records])
    summary = {
        "population": "3302 development-validation windows (2026-10-01 ~ 2026-10-15)",
        "n": len(ids),
        "v8_cl_sim_sample_rmse_median_c": float(np.median(v8_rm)),
        "v8_cl_sim_sample_rmse_mean_c": float(np.mean(v8_rm)),
        "v7_cl_sim_sample_rmse_median_c": float(np.median(v7_rm)),
        "v7_cl_sim_sample_rmse_mean_c": float(np.mean(v7_rm)),
        "v8_better_than_v7_count": int(np.sum(v8_rm < v7_rm)),
        "paired_median_rmse_change_v8_minus_v7_c": float(np.median(v8_rm - v7_rm)),
        "mean_p10_p90_coverage": float(np.mean([r["v8_p10_p90_cov"] for r in records])),
    }
    (OUT_DEV / "review_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def run_blind_50_review() -> dict:
    """生成 Blind Test 50 样本分层评估中文 PDF 与 CSV。"""
    OUT_BLIND.mkdir(parents=True, exist_ok=True)
    b = dict(np.load(ROOT / "blind_50_samples.npz"))
    n = len(b["origins"])
    records = []
    for i in range(n):
        cur = float(b["current_temp"][i])
        y = cur + b["fut_temp"][i]
        m8 = calc_sample_metrics(y, cur + b["v8_cl_temp"][i])
        m7 = calc_sample_metrics(y, cur + b["v7_cl_temp"][i])
        dt = pd.to_datetime(int(b["times"][i]))
        cov_rate = float(
            np.mean((b["fut_temp"][i] >= b["v8_q10"][i]) & (b["fut_temp"][i] <= b["v8_q90"][i]))
        )
        records.append(
            {
                "sample_id": i + 1,
                "category": str(b["categories"][i]),
                "origin_time": dt.isoformat(),
                "is_full_auto": int(b["is_full_auto"][i] > 0.5),
                "v8_p10_p90_cov": cov_rate,
                "v8_k_t": float(b["v8_k_t"][i]),
                "v8_tau_t": float(b["v8_tau_t"][i]),
                **{f"v8_cl_{k}": v for k, v in m8.items()},
                **{f"v7_cl_{k}": v for k, v in m7.items()},
                "v8_better_than_v7": bool(m8["rmse_c"] < m7["rmse_c"]),
            }
        )

    with (OUT_BLIND / "blind_50_samples_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        wr = csv.DictWriter(f, fieldnames=list(records[0]))
        wr.writeheader()
        wr.writerows(records)

    with PdfPages(OUT_BLIND / "blind_50_samples.pdf") as pdf:
        for page in range(5):
            fig, axes = plt.subplots(5, 2, figsize=(15, 23))
            for j in range(10):
                i = page * 10 + j
                cell = axes.flat[j]
                cell.remove()
                spec = cell.get_subplotspec().subgridspec(
                    4, 1, height_ratios=[2.0, 1.0, 0.9, 0.8], hspace=0.28
                )
                sub_axs = [fig.add_subplot(spec[k]) for k in range(4)]
                dt = pd.to_datetime(int(b["times"][i]))
                cat = str(b["categories"][i])
                _plot_sample_panel(
                    sub_axs,
                    i + 1,
                    f"[{cat}] {dt:%Y-%m-%d %H:%M}",
                    float(b["current_temp"][i]),
                    b["fut_temp"][i],
                    b["v8_cl_temp"][i],
                    b["v8_q10"][i],
                    b["v8_q90"][i],
                    b["v8_hold"][i],
                    b["v7_cl_temp"][i],
                    b["fut_coal"][i],
                    b["v8_cl_coal"][i],
                    b["v7_cl_coal"][i],
                    b["v8_sr"][i],
                    b["v7_sr"][i],
                    float(b["v8_k_t"][i]),
                    float(b["v8_tau_t"][i]),
                    float(b["v7_k_t"][i]),
                    float(b["v7_tau_t"][i]),
                    b["hist_temp"][i],
                    b["hist_coal"][i],
                )
                if j == 0:
                    sub_axs[0].legend(loc="upper left", fontsize=4.9, ncol=3)
                    sub_axs[1].legend(loc="upper left", fontsize=4.8, ncol=3)
                    sub_axs[2].legend(loc="upper left", fontsize=4.8, ncol=2)
            fig.suptitle(
                f"V8 vs V7 零触碰盲测 (2026-10-15 ~ 10-30) 分层 50 样本评估 | 第 {page+1}/5 页",
                fontsize=12.5,
            )
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            pdf.savefig(fig)
            plt.close(fig)

    v8_rm = np.array([r["v8_cl_rmse_c"] for r in records])
    v7_rm = np.array([r["v7_cl_rmse_c"] for r in records])
    return {
        "n": n,
        "v8_median_rmse_c": float(np.median(v8_rm)),
        "v8_mean_rmse_c": float(np.mean(v8_rm)),
        "v7_median_rmse_c": float(np.median(v7_rm)),
        "v7_mean_rmse_c": float(np.mean(v7_rm)),
        "v8_better_than_v7_count": int(np.sum(v8_rm < v7_rm)),
        "mean_p10_p90_coverage": float(np.mean([r["v8_p10_p90_cov"] for r in records])),
    }


def main(save_png: bool = False) -> None:
    del save_png
    dev_sum = run_dev_100_review()
    blind_sum = run_blind_50_review()
    print(json.dumps({"dev_100": dev_sum, "blind_50": blind_sum}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-png", action="store_true", default=False)
    args = parser.parse_args()
    main(save_png=args.save_png)
