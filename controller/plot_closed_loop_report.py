"""将 sa-208 产出的闭环仿真轨迹 .npz 与汇总 JSON 渲染为高清中文多子图联动对比报告图。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def style_ax(ax: plt.Axes) -> None:
    """统一坐标轴视觉风格：去除上/右边框，柔化刻度与网格。"""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#334155", labelsize=9.5)
    ax.grid(True, ls=":", lw=0.8, color="#cbd5e1", alpha=0.8)


def plot_segment_traces(
    npz_path: Path,
    seg_summary: dict,
    out_png: Path,
    seg_label: str,
) -> None:
    """绘制 3 层共享时间轴的闭环控制多子图联动对比图。"""
    d = np.load(npz_path)
    times = pd.to_datetime(d["times_ns"])
    t_hrs = np.arange(len(times)) * 15.0 / 3600.0
    t_real = d["t_real"]
    u_real = d["u_real"]
    sp = d["sp"]
    u_lo = d["u_min"]
    u_hi = d["u_max"]
    kpis = seg_summary["kpis"]
    fid = seg_summary["fidelity_check"]

    fig, axes = plt.subplots(
        3, 1, figsize=(16, 11.2), dpi=160, sharex=True,
        gridspec_kw={"height_ratios": [2.25, 1.45, 1.3]},
    )
    fig.patch.set_facecolor("white")

    # 子图 1：分解炉出口温度闭环控制效果
    ax1 = axes[0]
    style_ax(ax1)
    y_all = [t_real, d["Sim_Old_PID_DMC_temp"], d["M2_Robust_IMC_V2_temp"]]
    y_lo = min(float(np.min(np.concatenate(y_all))) - 10.0, 840.0)
    y_hi = max(float(np.max(np.concatenate(y_all))) + 22.0, 1020.0)
    ax1.axhspan(880.0, 930.0, color="#ecfdf5", alpha=0.65, zorder=0, label="安全走廊 880~930℃")
    ax1.axhspan(930.0, y_hi, color="#fef2f2", alpha=0.45, zorder=0)
    ax1.axhspan(y_lo, 880.0, color="#eff6ff", alpha=0.55, zorder=0)
    ax1.axhline(930.0, color="#ef4444", lw=1.0, ls="--", alpha=0.6)
    ax1.axhline(880.0, color="#2563eb", lw=1.0, ls="--", alpha=0.6)
    ax1.plot(t_hrs, sp, color="#94a3b8", lw=1.2, ls=":", label="温度设定 SP")

    kr = kpis["Real_History"]
    ko = kpis["Sim_Old_PID_DMC"]
    km1 = kpis["M1_Expectation_MPC"]
    km2 = kpis["M2_Robust_IMC_V2"]

    ax1.plot(t_hrs, t_real, color="#0f172a", lw=1.5, alpha=0.65, label=f"现场实测 (Std={kr['temp_std_c']:.1f}℃, 合格={kr['in_zone_pct']:.1f}%)")
    ax1.plot(t_hrs, d["Sim_Old_PID_DMC_temp"], color="#64748b", lw=1.5, ls="--", label=f"仿真旧 PID+DMC (Std={ko['temp_std_c']:.1f}℃, 合格={ko['in_zone_pct']:.1f}%, <880={ko['under_low_pct']:.1f}%)")
    ax1.plot(t_hrs, d["M1_Expectation_MPC_temp"], color="#2563eb", lw=1.4, ls="-.", alpha=0.85, label=f"M1 期望前瞻 MPC (Std={km1['temp_std_c']:.1f}℃, 合格={km1['in_zone_pct']:.1f}%, <880={km1['under_low_pct']:.1f}%)")
    ax1.plot(t_hrs, d["M2_Robust_IMC_V2_temp"], color="#15803d", lw=2.2, label=f"M2 多情景鲁棒 MPC (Std={km2['temp_std_c']:.1f}℃, 合格={km2['in_zone_pct']:.1f}%, <880={km2['under_low_pct']:.1f}%)")

    ax1.set_ylim(y_lo, y_hi)
    ax1.set_xlim(0.0, t_hrs[-1])
    ax1.set_ylabel("分解炉出口温度 (℃)", fontsize=10.5, color="#1e293b")
    ax1.set_title(
        f"{seg_label}  |  {times[0].strftime('%Y-%m-%d %H:%M')} ~ {times[-1].strftime('%H:%M')} ({t_hrs[-1]:.1f}h 全自动大波动闭环接管)  |  仿真保真度 r={fid['sim_old_vs_real_corr']:.4f}",
        fontsize=12.5, fontweight="bold", color="#0f172a", pad=10,
    )
    ax1.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0")

    # 子图 2：尾煤执行器动作与动态 APC 上下限走廊
    ax2 = axes[1]
    style_ax(ax2)
    ax2.fill_between(t_hrs, u_lo, u_hi, color="#f1f5f9", alpha=0.85, label="动态 APC 限幅走廊 [u_min, u_max]")
    ax2.plot(t_hrs, u_lo, color="#94a3b8", lw=0.9, ls="--")
    ax2.plot(t_hrs, u_hi, color="#94a3b8", lw=0.9, ls="--")
    ax2.plot(t_hrs, u_real, color="#0f172a", lw=1.4, alpha=0.65, label=f"现场尾煤 (|Δu|={kr['coal_abs_du_mean']:.3f} t/h, 翻转={kr['coal_reversals_per_hour']:.1f}/h)")
    ax2.plot(t_hrs, d["Sim_Old_PID_DMC_coal"], color="#64748b", lw=1.3, ls="--", label=f"仿真旧 PID+DMC (|Δu|={ko['coal_abs_du_mean']:.3f}, 翻转={ko['coal_reversals_per_hour']:.1f}/h)")
    ax2.plot(t_hrs, d["M2_Robust_IMC_V2_coal"], color="#15803d", lw=1.9, label=f"M2 多情景鲁棒 MPC (|Δu|={km2['coal_abs_du_mean']:.3f}, 翻转={km2['coal_reversals_per_hour']:.1f}/h)")
    ax2.set_ylabel("尾煤流量 (t/h)", fontsize=10.5, color="#1e293b")
    ax2.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0")

    # 子图 3：M2 实时看到的 K=5 自由剧本预警包络 vs 实际闭环稳态温度
    ax3 = axes[2]
    style_ax(ax3)
    ax3.fill_between(
        t_hrs, d["M2_Robust_IMC_V2_min_scen"], d["M2_Robust_IMC_V2_max_scen"],
        color="#fdba74", alpha=0.45, label="V9 实时 K=5 自由剧本极值预警带（若不控煤的未来 10min 风险范围）",
    )
    ax3.plot(t_hrs, d["Sim_Old_PID_DMC_temp"], color="#94a3b8", lw=1.2, ls="--", label="旧 PID+DMC 闭环温度")
    ax3.plot(t_hrs, d["M2_Robust_IMC_V2_temp"], color="#15803d", lw=1.9, label="M2 多情景鲁棒 MPC 闭环实控温度")
    ax3.axhline(930.0, color="#ef4444", lw=0.9, ls="--", alpha=0.6)
    ax3.axhline(880.0, color="#2563eb", lw=0.9, ls="--", alpha=0.6)
    ax3.set_ylabel("预警与实控 (℃)", fontsize=10.5, color="#1e293b")
    ax3.set_xlabel("闭环接管运行时间 (小时)", fontsize=10.5, color="#1e293b")
    ax3.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0")

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_mismatch_matrix(summary: dict, out_png: Path) -> None:
    """绘制 Dev + Blind 共 14 组被控对象失配压力测试的全景对比柱状图。"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 9.5), dpi=160)
    fig.patch.set_facecolor("white")

    short_labels = {
        "nominal_K15_T200_D30": "标称\nK15/T200/D30",
        "high_gain_K19.5_T200_D30": "高增益\nK19.5(+30%)",
        "low_gain_K11.5_T200_D30": "低增益\nK11.5(-23%)",
        "long_delay_K15_T200_D60": "长滞后\nD60s(2×)",
        "slow_inertia_K15_T300_D45": "慢惯性\nT300/D45",
        "fast_harsh_K18_T140_D15": "快高增益\nK18/T140",
        "actuator_lag_noise_K17_T220_D45": "执行滞后\n+噪声",
    }

    for row_i, (seg_key, seg_title) in enumerate([
        ("dev_volatile_6h", "Dev 6h 大波动段"),
        ("blind_volatile_6h", "Blind 6h 极端大波动段"),
    ]):
        rows = summary["mismatch_stress"][seg_key]
        x = np.arange(len(rows))
        labels = [short_labels.get(r["plant"], r["plant"]) for r in rows]
        w = 0.26

        # 左列: Temp Std 对比
        ax_std = axes[row_i, 0]
        style_ax(ax_std)
        old_s = [r["Old_PID_DMC"]["temp_std_c"] for r in rows]
        v1_s = [r["M2_Scenario_V1"]["temp_std_c"] for r in rows]
        v2_s = [r["M2_Robust_IMC_V2"]["temp_std_c"] for r in rows]
        b1 = ax_std.bar(x - w, old_s, width=w, color="#64748b", alpha=0.85, label="旧 PID+DMC")
        b2 = ax_std.bar(x, v1_s, width=w, color="#fb923c", alpha=0.85, label="M2 V1 (单模型)")
        b3 = ax_std.bar(x + w, v2_s, width=w, color="#15803d", alpha=0.92, label="M2 V2 (多模型鲁棒+IMC)")
        for bar in b3:
            h = bar.get_height()
            ax_std.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#15803d")
        ax_std.set_xticks(x)
        ax_std.set_xticklabels(labels, fontsize=8.5)
        ax_std.set_ylabel("温度波动标准差 Std (℃)", fontsize=10)
        ax_std.set_ylim(0, max(old_s + v1_s + v2_s) * 1.18)
        ax_std.set_title(f"{seg_title}：7 组对象失配 Temp Std 对比（越低越稳）", fontsize=11, fontweight="bold", color="#0f172a")
        ax_std.legend(loc="upper right", ncol=3, fontsize=8.2, frameon=True, facecolor="white")

        # 右列: <880℃ 欠温灭火风险时长占比对比
        ax_lo = axes[row_i, 1]
        style_ax(ax_lo)
        old_u = [r["Old_PID_DMC"]["under_low_pct"] for r in rows]
        v1_u = [r["M2_Scenario_V1"]["under_low_pct"] for r in rows]
        v2_u = [r["M2_Robust_IMC_V2"]["under_low_pct"] for r in rows]
        ax_lo.bar(x - w, old_u, width=w, color="#64748b", alpha=0.85, label="旧 PID+DMC")
        ax_lo.bar(x, v1_u, width=w, color="#fb923c", alpha=0.85, label="M2 V1 (单模型)")
        b3u = ax_lo.bar(x + w, v2_u, width=w, color="#2563eb", alpha=0.90, label="M2 V2 (多模型鲁棒+IMC)")
        for bar in b3u:
            h = bar.get_height()
            ax_lo.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1d4ed8")
        ax_lo.set_xticks(x)
        ax_lo.set_xticklabels(labels, fontsize=8.5)
        ax_lo.set_ylabel("<880℃ 欠温占比 (%)", fontsize=10)
        ax_lo.set_ylim(0, max(old_u + v1_u + v2_u) * 1.22)
        ax_lo.set_title(f"{seg_title}：7 组对象失配 <880℃ 防欠温风险对比（越低越安全）", fontsize=11, fontweight="bold", color="#0f172a")
        ax_lo.legend(loc="upper right", ncol=3, fontsize=8.2, frameon=True, facecolor="white")

    fig.suptitle("V9 独立尾煤前瞻控制器：Dev + Blind 14 组被控对象失配鲁棒性压力测试全景", fontsize=13.5, fontweight="bold", color="#0f172a", y=0.995)
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="在本地渲染高清中文闭环仿真联动图与失配压力测试图")
    p.add_argument("--result-dir", default="/Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/eval_results_v2")
    args = p.parse_args()
    rdir = Path(args.result_dir)
    summary = json.loads((rdir / "closed_loop_summary.json").read_text(encoding="utf-8"))

    plot_segment_traces(
        rdir / "dev_volatile_6h_traces.npz",
        summary["segments"]["dev_volatile_6h"],
        rdir / "dev_volatile_6h_compare.png",
        "Dev 典型大幅周期波动段（标称对象）",
    )
    plot_segment_traces(
        rdir / "blind_volatile_6h_traces.npz",
        summary["segments"]["blind_volatile_6h"],
        rdir / "blind_volatile_6h_compare.png",
        "Blind 盲测极端大幅周期波动段（标称对象）",
    )
    plot_mismatch_matrix(summary, rdir / "mismatch_robustness_compare.png")
    print("PLOTTED OK:", rdir)


if __name__ == "__main__":
    main()
