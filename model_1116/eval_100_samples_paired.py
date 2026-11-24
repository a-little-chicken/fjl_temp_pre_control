"""标准 100 样本配对肉眼评估报告生成脚本（Dashboard 首页 + 2 样本/页高清卡片）。

用法示例:
    python3 eval_100_samples_paired.py \
        --base-npz sa208_control_forecast_v8_2/validation_predictions.npz \
        --base-name V8.2 \
        --cand-npz run_v8_3_env_dynlim/validation_predictions.npz \
        --cand-name V8.3 \
        --ref-csv sa208_control_forecast_v8_2/100样本肉眼评估/100_samples_metrics.csv \
        --out-dir v8_3_100样本肉眼评估
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """计算单条预测轨迹的 RMSE、Pearson 相关系数 r 与峰谷幅值比 p2p_ratio。

    参数:
        y_true: 真实绝对温度序列 [H] (℃)
        y_pred: 模型预测绝对温度序列 [H] (℃)
    返回:
        (rmse, pearson_r, p2p_ratio)
    """
    # 公式: RMSE = sqrt(mean((y_pred - y_true)^2))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    std_t = float(np.std(y_true))
    std_p = float(np.std(y_pred))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if (std_t > 1e-6 and std_p > 1e-6) else 0.0
    p2p_t = float(np.max(y_true) - np.min(y_true))
    p2p_p = float(np.max(y_pred) - np.min(y_pred))
    # 公式: p2p_ratio = (max(y_pred) - min(y_pred)) / max(max(y_true) - min(y_true), 1e-6)
    p2p_ratio = float(p2p_p / max(p2p_t, 1e-6))
    return rmse, r, p2p_ratio


def style_axes(ax: plt.Axes) -> None:
    """统一坐标轴视觉风格：去除顶部与右侧边框，使用柔和点状网格。"""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#334155", labelsize=9)
    ax.grid(True, linestyle=":", linewidth=0.8, color="#cbd5e1", alpha=0.7)


def select_indices(n_total: int, ref_csv: Path | None, n_samples: int = 100) -> list[int]:
    """加载参考样本索引（保证跨版本严格对齐）；若未提供则等距抽样。"""
    if ref_csv is not None and ref_csv.exists():
        with open(ref_csv, "r", encoding="utf-8") as f:
            rows_ref = list(csv.DictReader(f))
        return [int(r["validation_index"]) for r in rows_ref]
    return np.linspace(0, n_total - 1, min(n_samples, n_total), dtype=int).tolist()


def draw_dashboard(
    pdf: PdfPages,
    records: list[dict],
    summary: dict,
    base_name: str,
    cand_name: str,
    horizon_min: float,
    horizon_steps: int,
    total_pages: int,
) -> None:
    """绘制第 1 页总览看板（KPI 卡片 + 散点/分布/分桶对比 + Top 索引表）。"""
    fig = plt.figure(figsize=(15, 10.5), dpi=150, facecolor="white")
    fig.text(
        0.04, 0.955,
        f"{cand_name} vs {base_name} 分解炉出口温度 {len(records)} 样本配对肉眼评估报告",
        fontsize=18, fontweight="bold", color="#0f172a",
    )
    t_start = records[0]["origin_time"][:10]
    t_end = records[-1]["origin_time"][:10]
    fig.text(
        0.04, 0.928,
        f"评估窗口: {t_start} ~ {t_end}  |  样本数: {len(records)}  |  预测步长: 未来 {horizon_min:.0f} min ({horizon_steps}×15s)  |  每页 2 样本（第 2~{total_pages} 页）",
        fontsize=10.5, color="#475569",
    )

    kpis = [
        ("胜负对比 (RMSE)", f"{summary['cand_win_count']} : {summary['base_win_count']}", f"{cand_name} 胜 : {base_name} 胜", "#eff6ff", "#1d4ed8"),
        ("Mean RMSE", f"{summary['cand_mean_rmse']:.2f} ℃", f"{base_name}: {summary['base_mean_rmse']:.2f} ℃", "#fef2f2", "#b91c1c"),
        ("Median RMSE", f"{summary['cand_median_rmse']:.2f} ℃", f"{base_name}: {summary['base_median_rmse']:.2f} ℃", "#ecfdf5", "#047857"),
        ("Mean Pearson r", f"{summary['cand_mean_r']:.3f}", f"{base_name}: {summary['base_mean_r']:.3f}", "#f8fafc", "#334155"),
        ("Mean p2p_ratio", f"{summary['cand_mean_p2p_ratio']:.3f}", f"{base_name}: {summary['base_mean_p2p_ratio']:.3f}", "#fff7ed", "#c2410c"),
        ("P10-P90 覆盖率", f"{summary['cand_mean_cov']*100:.1f}%", f"{base_name}: {summary['base_mean_cov']*100:.1f}%", "#f8fafc", "#334155"),
    ]
    card_w = 0.145
    gap = 0.012
    for idx_k, (title_k, val_k, sub_k, bg_k, fg_k) in enumerate(kpis):
        x0 = 0.04 + idx_k * (card_w + gap)
        rect = plt.Rectangle((x0, 0.825), card_w, 0.082, transform=fig.transFigure, facecolor=bg_k, edgecolor="#e2e8f0", linewidth=1.0, zorder=1)
        fig.patches.append(rect)
        fig.text(x0 + 0.01, 0.888, title_k, fontsize=9, color="#475569", fontweight="bold")
        fig.text(x0 + 0.01, 0.854, val_k, fontsize=14.5, color=fg_k, fontweight="bold")
        fig.text(x0 + 0.01, 0.833, sub_k, fontsize=8.5, color="#64748b")

    gs = fig.add_gridspec(2, 2, left=0.06, right=0.96, top=0.78, bottom=0.07, wspace=0.22, hspace=0.30)

    # 子图 1: 逐样本 RMSE 散点对比
    ax1 = fig.add_subplot(gs[0, 0])
    style_axes(ax1)
    r_base = np.array([r["base_rmse"] for r in records])
    r_cand = np.array([r["cand_rmse"] for r in records])
    p2p = np.array([r["p2p_true"] for r in records])
    small_mask = p2p < 60.0
    big_mask = ~small_mask
    lim_max = max(float(np.max(r_base)), float(np.max(r_cand))) * 1.06
    ax1.plot([0, lim_max], [0, lim_max], ls="--", color="#64748b", lw=1.2, label="平局线 (y=x)")
    ax1.scatter(r_base[small_mask], r_cand[small_mask], c="#2563eb", alpha=0.7, s=36, label="常规波动 (<60℃)")
    ax1.scatter(r_base[big_mask], r_cand[big_mask], c="#dc2626", alpha=0.85, s=48, marker="^", label="大波动 (≥60℃)")
    ax1.set_xlim(0, lim_max)
    ax1.set_ylim(0, lim_max)
    ax1.set_xlabel(f"{base_name} RMSE (℃)", fontsize=10)
    ax1.set_ylabel(f"{cand_name} RMSE (℃)", fontsize=10)
    ax1.set_title(f"逐样本 RMSE 散点对比（对角线下方为 {cand_name} 胜）", fontsize=11, fontweight="bold", color="#0f172a")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)

    # 子图 2: p2p_ratio 分布对比
    ax2 = fig.add_subplot(gs[0, 1])
    style_axes(ax2)
    p2p_base = np.clip([r["base_p2p_ratio"] for r in records], 0, 2.5)
    p2p_cand = np.clip([r["cand_p2p_ratio"] for r in records], 0, 2.5)
    bins = np.linspace(0, 2.2, 23)
    ax2.hist(p2p_base, bins=bins, alpha=0.55, color="#2563eb", edgecolor="white", label=f"{base_name} (均值 {summary['base_mean_p2p_ratio']:.2f})")
    ax2.hist(p2p_cand, bins=bins, alpha=0.55, color="#dc2626", edgecolor="white", label=f"{cand_name} (均值 {summary['cand_mean_p2p_ratio']:.2f})")
    ax2.axvline(1.0, color="#0f172a", ls="--", lw=1.3, label="理想幅值比 = 1.0")
    ax2.set_xlabel("预测/真实 峰谷比 (p2p_ratio)", fontsize=10)
    ax2.set_ylabel("样本数", fontsize=10)
    ax2.set_title("波动幅值比分布对比", fontsize=11, fontweight="bold", color="#0f172a")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)

    # 子图 3: 按波动强度分桶 Mean RMSE 对比
    ax3 = fig.add_subplot(gs[1, 0])
    style_axes(ax3)
    buckets = [
        ("全部", records),
        ("小波动 <35℃", [r for r in records if r["p2p_true"] < 35.0]),
        ("中波动 35~60℃", [r for r in records if 35.0 <= r["p2p_true"] < 60.0]),
        ("大波动 ≥60℃", [r for r in records if r["p2p_true"] >= 60.0]),
    ]
    labels_b = [f"{name}\n(n={len(sub)})" for name, sub in buckets]
    m_base = [float(np.mean([r["base_rmse"] for r in sub])) if sub else 0.0 for _, sub in buckets]
    m_cand = [float(np.mean([r["cand_rmse"] for r in sub])) if sub else 0.0 for _, sub in buckets]
    x_pos = np.arange(len(buckets))
    w = 0.34
    b1 = ax3.bar(x_pos - w / 2, m_base, width=w, color="#2563eb", alpha=0.85, label=base_name)
    b2 = ax3.bar(x_pos + w / 2, m_cand, width=w, color="#dc2626", alpha=0.85, label=cand_name)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(labels_b, fontsize=9)
    ax3.set_ylabel("Mean RMSE (℃)", fontsize=10)
    ax3.set_ylim(0, max(m_base + m_cand) * 1.18)
    ax3.set_title("分波动强度 Mean RMSE 对比", fontsize=11, fontweight="bold", color="#0f172a")
    ax3.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    # 子图 4: Top 胜出 / 落败速查表
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")
    ax4.set_title("重点翻阅索引（按 RMSE 差值排序，页码 = 2 + (id-1)//2）", fontsize=11, fontweight="bold", color="#0f172a", pad=8)
    sorted_r = sorted(records, key=lambda x: x["rmse_diff_cand_minus_base"])
    top_win = sorted_r[:4]
    top_lose = sorted_r[-4:][::-1]
    table_rows = []
    for tag, grp in [(f"{cand_name} 显著胜出", top_win), (f"{cand_name} 显著落败", top_lose)]:
        for r in grp:
            page = 2 + (r["sample_id"] - 1) // 2
            table_rows.append([
                tag,
                f"#{r['sample_id']} (P.{page})",
                r["origin_time"][5:16],
                f"{r['p2p_true']:.1f}℃",
                f"{r['base_rmse']:.1f} → {r['cand_rmse']:.1f}",
                f"{r['base_p2p_ratio']:.2f} → {r['cand_p2p_ratio']:.2f}",
            ])
    tbl = ax4.table(
        cellText=table_rows,
        colLabels=["类别", "样本(页)", "起始时间", "真实幅值", f"RMSE {base_name}→{cand_name}", f"p2p比 {base_name}→{cand_name}"],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 1.55)
    for (row_i, col_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#e2e8f0")
        if row_i == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif 1 <= row_i <= 4:
            cell.set_facecolor("#f0fdf4" if col_i == 0 else "#ffffff")
            if col_i == 0:
                cell.set_text_props(color="#15803d", fontweight="bold")
        else:
            cell.set_facecolor("#fef2f2" if col_i == 0 else "#ffffff")
            if col_i == 0:
                cell.set_text_props(color="#b91c1c", fontweight="bold")

    pdf.savefig(fig)
    plt.close(fig)


def generate_paired_review(
    base_npz_path: Path,
    cand_npz_path: Path,
    out_dir: Path,
    base_name: str = "Base",
    cand_name: str = "Cand",
    ref_csv: Path | None = None,
    n_samples: int = 100,
) -> dict:
    """生成标准 100 样本配对肉眼评估 PDF、明细 CSV 与汇总 JSON。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_npz = np.load(base_npz_path)
    cand_npz = np.load(cand_npz_path)
    if not np.array_equal(base_npz["time"], cand_npz["time"]):
        raise RuntimeError(f"{base_name} 与 {cand_name} 的验证集时间轴不一致，无法配对对比！")

    indices = select_indices(len(cand_npz["time"]), ref_csv, n_samples=n_samples)
    horizon_steps = int(cand_npz["truth"].shape[1])
    t_min = np.arange(1, horizon_steps + 1) * 0.25  # 15s/步 -> 0.25..15.0 min
    horizon_min = float(t_min[-1])

    records = []
    for sample_id, idx in enumerate(indices, start=1):
        cur_t = float(cand_npz["current"][idx])
        y_true = cur_t + cand_npz["truth"][idx]
        y_base = cur_t + base_npz["sim_cl_free"][idx]
        y_cand = cur_t + cand_npz["sim_cl_free"][idx]
        y_q10 = cur_t + cand_npz["sim_cl_q10"][idx]
        y_q90 = cur_t + cand_npz["sim_cl_q90"][idx]

        rmse_base, r_base, p2p_base = calc_metrics(y_true, y_base)
        rmse_cand, r_cand, p2p_cand = calc_metrics(y_true, y_cand)
        cov_cand = float(np.mean((y_true >= y_q10) & (y_true <= y_q90)))
        cov_base = float(np.mean((y_true >= (cur_t + base_npz["sim_cl_q10"][idx])) & (y_true <= (cur_t + base_npz["sim_cl_q90"][idx]))))
        ts_str = pd.to_datetime(cand_npz["time"][idx]).strftime("%Y-%m-%d %H:%M:%S")

        records.append({
            "sample_id": sample_id,
            "validation_index": idx,
            "origin_time": ts_str,
            "is_full_auto": int(cand_npz["is_full_auto"][idx]),
            "cur_temp": cur_t,
            "p2p_true": float(np.max(y_true) - np.min(y_true)),
            "base_rmse": rmse_base,
            "cand_rmse": rmse_cand,
            "rmse_diff_cand_minus_base": rmse_cand - rmse_base,
            "base_r": r_base,
            "cand_r": r_cand,
            "base_p2p_ratio": p2p_base,
            "cand_p2p_ratio": p2p_cand,
            "base_cov": cov_base,
            "cand_cov": cov_cand,
            "base_k_t": float(base_npz["k_t"][idx]),
            "cand_k_t": float(cand_npz["k_t"][idx]),
            "base_tau_t": float(base_npz["tau_t"][idx]),
            "cand_tau_t": float(cand_npz["tau_t"][idx]),
            "cand_better": bool(rmse_cand < rmse_base),
        })

    with open(out_dir / "100_samples_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    big_wave = [r for r in records if r["p2p_true"] >= 60.0]
    summary = {
        "base_name": base_name,
        "cand_name": cand_name,
        "n_samples": len(records),
        "cand_win_count": sum(1 for r in records if r["cand_better"]),
        "base_win_count": sum(1 for r in records if not r["cand_better"]),
        "base_mean_rmse": float(np.mean([r["base_rmse"] for r in records])),
        "cand_mean_rmse": float(np.mean([r["cand_rmse"] for r in records])),
        "base_median_rmse": float(np.median([r["base_rmse"] for r in records])),
        "cand_median_rmse": float(np.median([r["cand_rmse"] for r in records])),
        "base_mean_r": float(np.mean([r["base_r"] for r in records])),
        "cand_mean_r": float(np.mean([r["cand_r"] for r in records])),
        "base_mean_p2p_ratio": float(np.mean([r["base_p2p_ratio"] for r in records])),
        "cand_mean_p2p_ratio": float(np.mean([r["cand_p2p_ratio"] for r in records])),
        "base_mean_cov": float(np.mean([r["base_cov"] for r in records])),
        "cand_mean_cov": float(np.mean([r["cand_cov"] for r in records])),
        "big_wave_count_p2p_ge_60": len(big_wave),
        "big_wave_cand_wins": sum(1 for r in big_wave if r["cand_better"]),
        "big_wave_base_mean_rmse": float(np.mean([r["base_rmse"] for r in big_wave])) if big_wave else 0.0,
        "big_wave_cand_mean_rmse": float(np.mean([r["cand_rmse"] for r in big_wave])) if big_wave else 0.0,
        "big_wave_base_mean_p2p_ratio": float(np.mean([r["base_p2p_ratio"] for r in big_wave])) if big_wave else 0.0,
        "big_wave_cand_mean_p2p_ratio": float(np.mean([r["cand_p2p_ratio"] for r in big_wave])) if big_wave else 0.0,
    }
    (out_dir / "review_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    pdf_path = out_dir / "100_samples_paired.pdf"
    per_page = 2
    total_pages = 1 + (len(records) + per_page - 1) // per_page

    with PdfPages(pdf_path) as pdf:
        draw_dashboard(pdf, records, summary, base_name, cand_name, horizon_min, horizon_steps, total_pages)

        for page_idx, page_start in enumerate(range(0, len(records), per_page), start=2):
            batch = records[page_start : page_start + per_page]
            fig = plt.figure(figsize=(15, 10.5), dpi=140, facecolor="white")
            fig.text(
                0.05, 0.965,
                f"{base_name} vs {cand_name} 逐样本轨迹对比  |  样本 #{batch[0]['sample_id']} ~ #{batch[-1]['sample_id']}",
                fontsize=12.5, fontweight="bold", color="#0f172a",
            )
            fig.text(0.95, 0.965, f"Page {page_idx} / {total_pages}", fontsize=10.5, color="#64748b", ha="right")

            outer = fig.add_gridspec(len(batch), 1, left=0.06, right=0.96, top=0.93, bottom=0.06, hspace=0.28)
            for i, rec in enumerate(batch):
                inner = outer[i].subgridspec(2, 1, height_ratios=[2.35, 1.0], hspace=0.08)
                idx = rec["validation_index"]
                cur_t = rec["cur_temp"]
                y_true = cur_t + cand_npz["truth"][idx]
                y_base = cur_t + base_npz["sim_cl_free"][idx]
                y_cand = cur_t + cand_npz["sim_cl_free"][idx]
                y_q10 = cur_t + cand_npz["sim_cl_q10"][idx]
                y_q90 = cur_t + cand_npz["sim_cl_q90"][idx]
                y_sp = cand_npz["sp_future"][idx]

                u_true = cand_npz["future_coal"][idx]
                u_base = base_npz["sim_cl_coal"][idx]
                u_cand = cand_npz["sim_cl_coal"][idx]

                ax1 = fig.add_subplot(inner[0])
                style_axes(ax1)
                y_all = np.concatenate([y_true, y_base, y_cand, y_q10, y_q90, y_sp])
                y_min_v, y_max_v = float(np.min(y_all)), float(np.max(y_all))
                span = max(y_max_v - y_min_v, 25.0)
                y_lo = y_min_v - 0.10 * span
                y_hi = y_max_v + 0.28 * span
                ax1.axhspan(max(880.0, y_lo), min(930.0, y_hi), color="#ecfdf5", alpha=0.55, zorder=0)
                if y_hi > 930.0:
                    ax1.axhspan(max(930.0, y_lo), y_hi, color="#fef2f2", alpha=0.55, zorder=0)
                if y_lo < 880.0:
                    ax1.axhspan(y_lo, min(880.0, y_hi), color="#eff6ff", alpha=0.55, zorder=0)
                ax1.axhline(930.0, color="#ef4444", lw=0.9, ls="--", alpha=0.45)
                ax1.axhline(880.0, color="#3b82f6", lw=0.9, ls="--", alpha=0.45)

                ax1.fill_between(t_min, y_q10, y_q90, color="#f97316", alpha=0.14, label=f"{cand_name} P10-P90")
                ax1.plot(t_min, y_sp, color="#94a3b8", lw=1.2, ls=":", label="温度设定 SP")
                ax1.plot(t_min, y_true, color="#0f172a", lw=2.3, label="真实温度")
                ax1.plot(t_min, y_base, color="#2563eb", lw=1.8, ls="--", label=f"{base_name} 闭环预测")
                ax1.plot(t_min, y_cand, color="#dc2626", lw=2.1, label=f"{cand_name} 闭环预测")

                ax1.set_ylim(y_lo, y_hi)
                ax1.set_xlim(0.0, horizon_min)
                ax1.tick_params(labelbottom=False)
                ax1.set_ylabel("出口温度 (℃)", fontsize=9.5, color="#334155")

                diff = rec["rmse_diff_cand_minus_base"]
                win_badge = f"{cand_name} 胜 ({diff:+.1f}℃)" if rec["cand_better"] else f"{base_name} 胜 ({diff:+.1f}℃)"
                badge_color = "#15803d" if rec["cand_better"] else "#b91c1c"
                auto_tag = "全自动" if rec["is_full_auto"] else "含手动"
                ax1.set_title(
                    f"样本 #{rec['sample_id']}  |  {rec['origin_time']}  |  {auto_tag}  |  真实峰谷 ΔT={rec['p2p_true']:.1f}℃  |  [{win_badge}]",
                    loc="left", fontsize=10.5, fontweight="bold", color=badge_color, pad=6,
                )

                info_txt = (
                    f"RMSE: {base_name}={rec['base_rmse']:.1f}  {cand_name}={rec['cand_rmse']:.1f} ℃\n"
                    f"r: {base_name}={rec['base_r']:.2f}  {cand_name}={rec['cand_r']:.2f}\n"
                    f"p2p比: {base_name}={rec['base_p2p_ratio']:.2f}  {cand_name}={rec['cand_p2p_ratio']:.2f}\n"
                    f"K={rec['cand_k_t']:.1f}, τ={rec['cand_tau_t']:.0f}s, Cov={rec['cand_cov']*100:.0f}%"
                )
                ax1.text(
                    0.99, 0.96, info_txt,
                    transform=ax1.transAxes, ha="right", va="top", fontsize=8.5, color="#1e293b",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.88),
                )
                ax1.legend(loc="upper left", ncol=5, fontsize=8.2, frameon=True, facecolor="white", framealpha=0.88, edgecolor="#e2e8f0")

                ax2 = fig.add_subplot(inner[1], sharex=ax1)
                style_axes(ax2)
                ax2.plot(t_min, u_true, color="#0f172a", lw=1.9, label="真实煤量")
                ax2.plot(t_min, u_base, color="#2563eb", lw=1.5, ls="--", label=f"{base_name} 闭环煤量")
                ax2.plot(t_min, u_cand, color="#dc2626", lw=1.7, label=f"{cand_name} 闭环煤量")
                ax2.set_ylabel("尾煤 (t/h)", fontsize=9.5, color="#334155")
                ax2.set_xticks([0, 3, 6, 9, 12, 15])
                ax2.set_xlabel("未来预测时间 (min)", fontsize=9.5, color="#334155")
                ax2.legend(loc="upper left", ncol=3, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.88, edgecolor="#e2e8f0")

            pdf.savefig(fig)
            plt.close(fig)

    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="生成标准 100 样本配对肉眼评估报告（Dashboard + 2样本/页卡片）")
    p.add_argument("--base-npz", required=True, help="基准模型 validation_predictions.npz 路径")
    p.add_argument("--cand-npz", required=True, help="候选模型 validation_predictions.npz 路径")
    p.add_argument("--out-dir", required=True, help="评估报告输出目录")
    p.add_argument("--base-name", default="V8.2", help="基准模型显示名称")
    p.add_argument("--cand-name", default="V8.3", help="候选模型显示名称")
    p.add_argument("--ref-csv", default=None, help="可选：含 validation_index 列的参考 CSV（用于固定 100 样本对齐）")
    p.add_argument("--n-samples", type=int, default=100, help="未指定 ref-csv 时的抽样数量")
    args = p.parse_args()

    summary = generate_paired_review(
        base_npz_path=Path(args.base_npz),
        cand_npz_path=Path(args.cand_npz),
        out_dir=Path(args.out_dir),
        base_name=args.base_name,
        cand_name=args.cand_name,
        ref_csv=Path(args.ref_csv) if args.ref_csv else None,
        n_samples=args.n_samples,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
