"""崇左汇鑫尾煤核无偏性裁决脚本 v2（SOP Tier 3 条件零残余偏相关检验）。

对齐 identify_plant_step_response.py 的口径：
  - iloc[::3] 降采样到 15s 网格；
  - 12h 高波动开窑段（与剥离扫描同段选择逻辑）；
  - d_cal = (T - T0) - K_u*(h_u*(u-u0)) - K_af*(h_af*(af-af0))，K_af = 0.55*|beta2|*K_u；
  - pcorr(Δfut5m d_cal, Δpast5m u | Δv_c5b, ΔT_lad_max, Δaf)；
  - 5m = 20 步@15s，15m = 60 步@15s。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DT_S = 15.0


def erlang_fopdt_step(dt_s: float, length_s: float, tau: float, dead: float) -> np.ndarray:
    n = int(length_s / dt_s)
    t = np.arange(1, n + 1) * dt_s
    g = np.zeros(n)
    for i, ti in enumerate(t):
        if ti <= dead:
            continue
        x = ti - dead
        g[i] = 1.0 - (1.0 + x / tau) * np.exp(-x / tau)
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--beta-af", type=float, default=-0.6153)
    args = ap.parse_args()

    df = pd.read_csv(args.csv).iloc[::3].reset_index(drop=True)
    t = pd.to_numeric(df["decompose_temp"], errors="coerce").to_numpy(np.float64)
    u = pd.to_numeric(df["feed_actual"], errors="coerce").to_numpy(np.float64)
    af = np.clip(pd.to_numeric(df["alt_fuel"], errors="coerce").fillna(0.0).to_numpy(np.float64), 0.0, 40.0)
    c5b = pd.to_numeric(df["c5b_valve"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    lad_cols = [c for c in df.columns if c.startswith("ladder_t")]
    stack = np.full((len(lad_cols), len(df)), np.nan)
    for i, c in enumerate(lad_cols):
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)
        bad = ~np.isfinite(v) | (v <= 0) | (v == 150.0)  # 断偶/负值/恒定150坏偶
        stack[i] = np.where(bad, np.nan, v)
    with np.errstate(all="ignore"):
        lad = np.nanmax(stack, axis=0)  # 高温热偶取最大值（抗断偶聚合）
    lad = np.where(np.isfinite(lad), lad, np.nan)
    auto = pd.to_numeric(df["wmc_auto_switch"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    sat = pd.to_numeric(df["sat_temp"], errors="coerce").to_numpy(np.float64)

    valid_all = np.isfinite(t) & np.isfinite(u) & np.isfinite(sat) & (t > 800) & (sat > 800)
    n = len(t)
    h_af = erlang_fopdt_step(DT_S, 1800.0, 160.0, 210.0)

    # Train 段：前 70% 有效开窑（与辨识脚本一致）
    v_idx = np.where(valid_all)[0]
    times = pd.to_datetime(df["time"])
    tr_cut = times.iloc[v_idx[int(len(v_idx) * 0.70)]]
    valid = valid_all & (times < tr_cut).to_numpy()

    # 12h 高波动段（与剥离扫描同逻辑）
    seg_len = int(12 * 3600 / DT_S)  # 2880
    bp = np.r_[0, np.cumsum(~valid)]
    segs = []
    for s in range(0, n - seg_len, seg_len):
        if bp[s + seg_len] - bp[s] == 0:
            segs.append((float(np.std(t[s:s + seg_len])), s))
    segs.sort(reverse=True)
    chosen = [s for _, s in segs[:6]]
    if not chosen:
        raise SystemExit("未找到连续 12h 开窑段")
    print(f"选用 {len(chosen)} 段 12h 高波动开窑段（Train 段内）")

    k_grid = [5.5, 6.0, 6.2, 7.0, 7.9, 9.8, 12.0]
    tau_grid = [280.0, 310.0, 340.0]
    dead_grid = [45.0, 60.0]
    results = []
    for k_u in k_grid:
        k_af = float(np.clip(abs(args.beta_af) * k_u * 0.55, 0.0, 0.9 * k_u))
        for tau in tau_grid:
            for dead in dead_grid:
                h_u = erlang_fopdt_step(DT_S, 1800.0, tau, dead)
                d_cals, us, d_c5bs, d_lads, d_afs, d15s = [], [], [], [], [], []
                for s0 in chosen:
                    t_s, u_s, af_s = t[s0:s0 + seg_len], u[s0:s0 + seg_len], af[s0:s0 + seg_len]
                    c5b_s, lad_s = c5b[s0:s0 + seg_len], lad[s0:s0 + seg_len]
                    warm = int(1800.0 / DT_S)  # 卷积核长度 120 步，跳过预热段
                    tu = np.convolve(u_s - u_s[0], h_u, mode="full")[:seg_len] * k_u
                    taf = np.convolve(af_s - af_s[0], h_af, mode="full")[:seg_len] * k_af
                    d_cal = (t_s - t_s[0]) - tu - taf
                    d_cal = d_cal[warm:]
                    u_c, c5b_c, lad_c, af_c = u_s[warm:], c5b_s[warm:], lad_s[warm:], af_s[warm:]
                    ok = np.isfinite(d_cal) & np.isfinite(u_c) & np.isfinite(c5b_c) & np.isfinite(lad_c) & np.isfinite(af_c)
                    if ok.sum() < 100:
                        continue
                    # past5m: Δ 过去 5m (x[i]-x[i-20])；fut5m: Δ 未来 5m (d[i+20]-d[i])
                    m = ok[20:].copy()  # 对齐差分后的长度
                    du = np.where(m, u_c[20:] - u_c[:-20], np.nan)
                    dfut = np.where(m, d_cal[20:] - d_cal[:-20], np.nan)
                    dc5b = np.where(m, c5b_c[20:] - c5b_c[:-20], np.nan)
                    dlad = np.where(m, lad_c[20:] - lad_c[:-20], np.nan)
                    daf = np.where(m, af_c[20:] - af_c[:-20], np.nan)
                    d15s.append(d_cal[60:] - d_cal[:-60])
                    us.append(du); d_cals.append(dfut); d_c5bs.append(dc5b); d_lads.append(dlad); d_afs.append(daf)
                if not us:
                    continue
                a = np.concatenate(d_cals); b = np.concatenate(us)
                C = np.column_stack([np.concatenate(d_c5bs), np.concatenate(d_lads), np.concatenate(d_afs)])
                good = np.isfinite(a) & np.isfinite(b) & np.isfinite(C).all(axis=1)
                a, b, C = a[good], b[good], C[good]
                if len(a) < 500:
                    continue

                def resid(x, X):
                    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(x)), X]), x, rcond=None)
                    return x - np.column_stack([np.ones(len(x)), X]) @ beta

                ra, rb = resid(a, C), resid(b, C)
                pc = float(np.corrcoef(ra, rb)[0, 1])
                d15_all = np.concatenate(d15s)
                results.append({
                    "k_u": k_u, "k_af": round(k_af, 2), "tau_u": tau, "dead_u": dead,
                    "pcorr_5m": round(pc, 4), "d15_std": round(float(np.nanstd(d15_all)), 2),
                    "n_samples": int(len(a)),
                })
    results.sort(key=lambda r: abs(r["pcorr_5m"]))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pcorr_arbitration_v2.json", "w", encoding="utf-8") as f:
        json.dump({"beta_af": args.beta_af, "candidates": results}, f, ensure_ascii=False, indent=1)
    print("=== 汇鑫尾煤核偏相关裁决 v2（15s 网格，SOP Tier 3） ===")
    print(f"{'K_u':>6} {'K_af':>6} {'tau':>6} {'dead':>6} {'pcorr_5m':>10} {'d15_std':>9} {'n':>8}")
    for r in results:
        mark = " <-- 无偏(|pc|<=0.08)" if abs(r["pcorr_5m"]) <= 0.08 else ""
        print(f"{r['k_u']:>6} {r['k_af']:>6.2f} {r['tau_u']:>6.0f} {r['dead_u']:>6.0f} {r['pcorr_5m']:>+10.4f} {r['d15_std']:>9.2f} {r['n_samples']:>8}{mark}")
    unbiased = [r for r in results if abs(r["pcorr_5m"]) <= 0.08]
    if unbiased:
        ks = sorted(r["k_u"] for r in unbiased)
        print(f"\n无偏区间 K_u ∈ [{ks[0]}, {ks[-1]}]，中值 K_u = {float(np.median(ks))}")
    else:
        print("\n警告：所有候选 |pcorr| > 0.08，需人工复核")


if __name__ == "__main__":
    main()
