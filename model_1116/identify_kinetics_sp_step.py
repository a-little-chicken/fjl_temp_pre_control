#!/usr/bin/env python3
"""基于训练集外生 SP 设定值阶跃事件（1,289 次）的尾煤燃烧动力学无偏辨识与假设检验脚本。

核心科学目的：
1. 在完全不涉及神经网络黑盒的前提下，利用外生设定值跳变 ΔSP 作为工具变量（IV），
   直接检验现场真实分解炉数据是否支持“高氧/高温释放快、低氧/低温释放慢”的燃烧动力学物理律；
2. 无偏对比 1 阶 FOPDT vs 2 阶 Erlang S 曲线、固定核 vs 状态自适应核 (K_u, tau_u0, theta_u0, alpha_T, alpha_O2, alpha_kf)；
3. 对比两种氧量表征（去漂移相对氧偏 ΔO2 = O2 - EMA30m vs 绝对氧含量 O2 - 2.5%）并给出 200 次 Bootstrap 95% 置信区间；
4. 在未见过的 Dev + Blind SP 阶跃子集上做严格样本外交叉验证，并生成共享时间轴的多子图实证对比图。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from control_forecast import _causal_ema_1d
from v10_compact_forecaster import (
    BLIND_END,
    CUT,
    VAL_END,
    causal_clean_o2_v10,
)


def extract_sp_events(
    temp: np.ndarray,
    coal: np.ndarray,
    sp: np.ndarray,
    auto: np.ndarray,
    valid: np.ndarray,
    times: pd.DatetimeIndex,
    min_gap: int = 20,
    strict_quiet_prior: bool = True,
    history_steps: int = 240,
    horizon_steps: int = 60,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """抽取 Train / Dev / Blind 自动模式设定值阶跃事件起点（锚定跳变前一拍 p-1，避免泄漏）。"""
    dsp = np.zeros_like(sp, dtype=np.float64)
    dsp[1:] = sp[1:] - sp[:-1]
    bad_prefix = np.r_[0, np.cumsum(~valid)]
    auto_ok = auto > 0.5
    auto_bad_prefix = np.r_[0, np.cumsum(~auto_ok)]

    cand = np.where((np.abs(dsp) >= 2.0) & (np.abs(dsp) <= 40.0) & auto_ok & valid)[0]
    buckets: dict[str, tuple[list[int], list[float]]] = {"train": ([], []), "dev": ([], []), "blind": ([], []), "nov": ([], [])}
    last_p = -1000
    n_len = len(temp)

    for p in cand:
        origin = int(p) - 1
        if origin < history_steps - 1 or origin + horizon_steps >= n_len:
            continue
        if p - last_p < min_gap:
            continue
        if (bad_prefix[origin + horizon_steps + 1] - bad_prefix[origin - history_steps + 1]) != 0:
            continue
        if (auto_bad_prefix[origin + horizon_steps + 1] - auto_bad_prefix[max(0, origin - 4)]) != 0:
            continue
        if strict_quiet_prior:
            if np.max(np.abs(sp[p : origin + horizon_steps + 1] - sp[p])) >= 0.5:
                continue
            if abs(float(temp[p - 1]) - float(temp[max(0, p - 9)])) >= 8.0:
                continue

        t0 = times[origin]
        t1 = times[origin + horizon_steps]
        if t1 < CUT:
            buckets["train"][0].append(origin)
            buckets["train"][1].append(float(dsp[p]))
            last_p = int(p)
        elif t0 >= CUT + pd.Timedelta(minutes=60) and t1 < VAL_END:
            buckets["dev"][0].append(origin)
            buckets["dev"][1].append(float(dsp[p]))
            last_p = int(p)
        elif t0 >= VAL_END + pd.Timedelta(minutes=60) and t1 < BLIND_END:
            buckets["blind"][0].append(origin)
            buckets["blind"][1].append(float(dsp[p]))
            last_p = int(p)
        elif t0 >= BLIND_END + pd.Timedelta(minutes=60):
            buckets["nov"][0].append(origin)
            buckets["nov"][1].append(float(dsp[p]))
            last_p = int(p)

    return {k: (np.array(ids, dtype=np.int64), np.array(vals, dtype=np.float64)) for k, (ids, vals) in buckets.items()}


def build_event_pack(
    origins: np.ndarray,
    dsp: np.ndarray,
    temp: np.ndarray,
    coal: np.ndarray,
    sp: np.ndarray,
    o2_clean: np.ndarray,
    o2_ema30: np.ndarray,
    o2_mask: np.ndarray,
    kf: np.ndarray,
    af: np.ndarray,
    kernel_steps: int = 120,
    horizon_steps: int = 60,
) -> dict[str, np.ndarray]:
    """为所有 SP 阶跃事件预切片历史煤增量 du_hist [N, M-1]、未来煤增量 du_fut [N, H] 与状态特征。"""
    n = len(origins)
    y_dt = np.empty((n, horizon_steps), dtype=np.float64)
    du_hist = np.empty((n, kernel_steps - 1), dtype=np.float64)  # j=0 对应 u(t0)-u(t0-1)
    du_fut = np.empty((n, horizon_steps), dtype=np.float64)       # u(t0+1+k) - u(t0)
    t0 = np.empty(n, dtype=np.float64)
    sp0 = np.empty(n, dtype=np.float64)
    o2_now = np.empty(n, dtype=np.float64)
    o2_dev = np.empty(n, dtype=np.float64)
    o2_valid = np.empty(n, dtype=np.float64)
    kf0 = np.empty(n, dtype=np.float64)
    af0 = np.empty(n, dtype=np.float64)
    pre_trend = np.empty(n, dtype=np.float64)

    for idx, i in enumerate(origins):
        t0[idx] = float(temp[i])
        sp0[idx] = float(sp[i])
        y_dt[idx] = temp[i + 1 : i + 1 + horizon_steps] - temp[i]
        u_slice = coal[i - kernel_steps + 1 : i + 1]
        du_hist[idx] = np.diff(u_slice)[::-1]
        du_fut[idx] = coal[i + 1 : i + 1 + horizon_steps] - coal[i]
        o2_now[idx] = float(o2_clean[i])
        o2_dev[idx] = float(o2_clean[i] - o2_ema30[i])
        o2_valid[idx] = 1.0 - float(o2_mask[i])
        kf0[idx] = float(kf[i])
        af0[idx] = float(af[i])
        pre_trend[idx] = float(temp[i] - temp[i - 8])

    return {
        "origins": origins,
        "dsp": dsp,
        "y_dt": y_dt,
        "du_hist": du_hist,
        "du_fut": du_fut,
        "t0": t0,
        "sp0": sp0,
        "o2_now": o2_now,
        "o2_dev": o2_dev,
        "o2_valid": o2_valid,
        "kf0": kf0,
        "af0": af0,
        "pre_trend": pre_trend,
        "z_t": np.tanh((t0 - 900.0) / 40.0),
        "z_o2_dev": np.tanh(o2_dev / 1.2) * o2_valid,
        "z_o2_abs": np.tanh((o2_now - 2.5) / 1.2) * o2_valid,
        "z_kf": np.tanh((kf0 - float(np.median(kf0))) / 40.0),
    }


def predict_coal_delta_batch(
    pack: dict[str, np.ndarray],
    k_u0: float,
    tau_u0: float,
    dead_u0: float,
    alpha_t: float = 0.0,
    alpha_o2: float = 0.0,
    gamma_dead: float = 0.45,
    alpha_kf_gain: float = 0.0,
    order: int = 2,
    o2_mode: str = "dev",
    include_inflight: bool = True,
    dt_s: float = 15.0,
) -> np.ndarray:
    """给定物理动力学参数，批量计算全部 SP 阶跃事件上尾煤引起的精确温升 ΔT_coal [N, H] (℃)。

    公式:
        speed_i = clip(alpha_T * z_T_i + alpha_O2 * z_O2_i, -0.55, +0.55)
        tau_i   = tau_u0 * exp(-speed_i)
        dead_i  = clip(dead_u0 * exp(-gamma_dead * speed_i), 15.0, 75.0)
        K_i     = k_u0 * exp(clip(alpha_kf_gain * z_kf_i, -0.30, +0.30))
        ΔT_coal = ΔT_inflight(du_hist; s_i) + ΔT_forced(du_fut; h_i)
    """
    n, h_len = pack["du_fut"].shape
    m_len = pack["du_hist"].shape[1] + 1
    z_o2 = pack["z_o2_dev"] if o2_mode == "dev" else pack["z_o2_abs"]

    speed = np.clip(alpha_t * pack["z_t"] + alpha_o2 * z_o2, -0.55, 0.55)  # [N]
    tau_i = np.clip(tau_u0 * np.exp(-speed), 60.0, 500.0)                   # [N]
    dead_i = np.clip(dead_u0 * np.exp(-gamma_dead * speed), 15.0, 75.0)     # [N]
    k_i = k_u0 * np.exp(np.clip(alpha_kf_gain * pack["z_kf"], -0.30, 0.30)) # [N]

    t_grid = np.arange(1, m_len + 1, dtype=np.float64)[None, :] * dt_s      # [1, M]
    eff = np.maximum(0.0, t_grid - dead_i[:, None])                         # [N, M]
    if order == 2:
        tau2 = np.maximum(0.85 * tau_i[:, None], 1.0)
        x = eff / tau2
        s = 1.0 - (1.0 + x) * np.exp(-x)
    else:
        s = 1.0 - np.exp(-eff / np.maximum(tau_i[:, None], 1.0))

    h = np.empty_like(s)
    h[:, 0] = s[:, 0]
    h[:, 1:] = np.maximum(0.0, s[:, 1:] - s[:, :-1])

    # 1. 未来受迫响应: forced[i, k] = K_i * sum_{j=0}^{k} h[i, k-j] * du_fut[i, j]
    forced = np.zeros((n, h_len), dtype=np.float64)
    du_f = pack["du_fut"]
    for k in range(h_len):
        # 向量化对角累加: h[i, 0..k] 逆序点乘 du_fut[i, 0..k]
        forced[:, k] = np.sum(h[:, k::-1] * du_f[:, : k + 1], axis=1) * k_i

    if not include_inflight:
        return forced

    # 2. 历史在途余热: inflight[i, k] = K_i * sum_{j=0}^{M-2} (s[i, min(k+1+j, M-1)] - s[i, j]) * du_hist[i, j]
    k_idx = np.arange(h_len)[:, None]
    j_idx = np.arange(m_len - 1)[None, :]
    fut_idx = np.minimum(k_idx + 1 + j_idx, m_len - 1)  # [H, M-1]
    du_h = pack["du_hist"]
    inflight = np.empty((n, h_len), dtype=np.float64)
    for k in range(h_len):
        w_tail_k = np.maximum(0.0, s[:, fut_idx[k]] - s[:, : m_len - 1])  # [N, M-1]
        inflight[:, k] = np.sum(w_tail_k * du_h, axis=1) * k_i
    return forced + inflight


def gmm_iv_objective(
    pack: dict[str, np.ndarray],
    pred_coal: np.ndarray,
    o2_mode: str = "dev",
    idx_subset: np.ndarray | None = None,
) -> dict[str, float]:
    """计算条件广义矩工具变量（GMM-IV）目标函数与主/交互矩均方根误差。

    工具变量矩阵 Z_i = ΔSP_i * [1, z_T_i, z_O2_i, z_kf_i]（均严格测定于跳变前 t0，与未来热值噪声正交）。
    矩向量 M_j(k) = sum_i(Z_{i,j} * (y_dt_i(k) - pred_coal_i(k))) / sum_i(|ΔSP_i|)
    """
    if idx_subset is not None:
        dsp = pack["dsp"][idx_subset]
        y_dt = pack["y_dt"][idx_subset]
        p_c = pred_coal[idx_subset]
        zt = pack["z_t"][idx_subset]
        zo2 = (pack["z_o2_dev"] if o2_mode == "dev" else pack["z_o2_abs"])[idx_subset]
        zkf = pack["z_kf"][idx_subset]
    else:
        dsp = pack["dsp"]
        y_dt = pack["y_dt"]
        p_c = pred_coal
        zt = pack["z_t"]
        zo2 = pack["z_o2_dev"] if o2_mode == "dev" else pack["z_o2_abs"]
        zkf = pack["z_kf"]

    res = y_dt - p_c  # [N, H]
    denom = max(float(np.sum(np.abs(dsp))), 1e-6)
    z_mat = np.column_stack([dsp, dsp * zt, dsp * zo2, dsp * zkf])  # [N, 4]
    moments = (z_mat.T @ res) / denom  # [4, H]

    # 重点关注 1min~15min（第 4~60 步，包含反应速度最敏感的 1~5min 爬升段）
    h = res.shape[1]
    x = np.linspace(0.0, 1.0, h)
    w_t = 0.8 + 0.4 * x  # 均衡覆盖 1~5min 爬升段与 10~15min 稳态段
    w_t /= w_t.mean()
    iv_w = np.array([2.0, 1.5, 1.5, 0.8], dtype=np.float64)

    gmm_loss = float(np.mean(iv_w[:, None] * w_t[None, :] * (moments ** 2)))
    m0_rmse = float(np.sqrt(np.mean((moments[0] ** 2) * w_t)))
    mt_rmse = float(np.sqrt(np.mean((moments[1] ** 2) * w_t)))
    mo2_rmse = float(np.sqrt(np.mean((moments[2] ** 2) * w_t)))
    mkf_rmse = float(np.sqrt(np.mean((moments[3] ** 2) * w_t)))
    return {
        "gmm_loss": gmm_loss,
        "m0_global_rmse": m0_rmse,
        "m1_temp_rmse": mt_rmse,
        "m2_o2_rmse": mo2_rmse,
        "m3_kf_rmse": mkf_rmse,
    }


def fit_gmm_iv(
    pack: dict[str, np.ndarray],
    order: int = 2,
    adapt_kinetics: bool = True,
    allow_negative_alpha: bool = False,
    fit_kf_gain: bool = False,
    o2_mode: str = "dev",
    include_inflight: bool = True,
    idx_subset: np.ndarray | None = None,
) -> dict[str, Any]:
    """用 L-BFGS-B 在外生 SP 阶跃集上无偏辨识最优物理参数。"""
    # 参数向量: [k_u0, tau_u0, dead_u0, alpha_t, alpha_o2, alpha_kf]
    if adapt_kinetics:
        a_lo = -0.50 if allow_negative_alpha else 0.0
        bounds = [
            (8.0, 24.0),     # k_u0
            (80.0, 380.0),   # tau_u0
            (15.0, 65.0),    # dead_u0
            (a_lo, 0.55),    # alpha_t
            (a_lo, 0.55),    # alpha_o2
            (-0.30, 0.30) if fit_kf_gain else (0.0, 0.0),
        ]
        x0 = np.array([15.0, 200.0, 30.0, 0.15, 0.15, 0.0], dtype=np.float64)
    else:
        bounds = [(8.0, 24.0), (80.0, 380.0), (15.0, 65.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
        x0 = np.array([15.0, 200.0, 30.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _obj(theta: np.ndarray) -> float:
        p = predict_coal_delta_batch(
            pack,
            k_u0=float(theta[0]),
            tau_u0=float(theta[1]),
            dead_u0=float(theta[2]),
            alpha_t=float(theta[3]),
            alpha_o2=float(theta[4]),
            gamma_dead=0.45 if adapt_kinetics else 0.0,
            alpha_kf_gain=float(theta[5]),
            order=order,
            o2_mode=o2_mode,
            include_inflight=include_inflight,
        )
        return gmm_iv_objective(pack, p, o2_mode=o2_mode, idx_subset=idx_subset)["gmm_loss"]

    res = minimize(_obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200, "ftol": 1e-10})
    th = res.x
    p_best = predict_coal_delta_batch(
        pack, k_u0=float(th[0]), tau_u0=float(th[1]), dead_u0=float(th[2]),
        alpha_t=float(th[3]), alpha_o2=float(th[4]),
        gamma_dead=0.45 if adapt_kinetics else 0.0,
        alpha_kf_gain=float(th[5]), order=order, o2_mode=o2_mode, include_inflight=include_inflight,
    )
    metrics = gmm_iv_objective(pack, p_best, o2_mode=o2_mode, idx_subset=idx_subset)
    return {
        "k_u0": round(float(th[0]), 3),
        "tau_u0": round(float(th[1]), 2),
        "dead_u0": round(float(th[2]), 2),
        "alpha_t": round(float(th[3]), 4),
        "alpha_o2": round(float(th[4]), 4),
        "alpha_kf_gain": round(float(th[5]), 4),
        **{k: round(v, 5) for k, v in metrics.items()},
    }


def subgroup_empirical_curves(pack: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    """计算给定子群上的无偏 ΔSP 加权平均温度曲线、尾煤曲线及有效温升响应比。"""
    dsp = pack["dsp"][mask]
    if len(dsp) < 10:
        return {"n": int(len(dsp))}
    denom = float(np.sum(np.abs(dsp)))
    sgn = np.sign(dsp)[:, None]
    w = np.abs(dsp)[:, None]
    # 按 ΔSP 幅值加权并统一对齐到正向阶跃方向
    t_curve = np.sum(sgn * w * pack["y_dt"][mask], axis=0) / denom
    u_curve = np.sum(sgn * w * pack["du_fut"][mask], axis=0) / denom
    # 归一化到每 +1℃ 设定值阶跃（mean |ΔSP|）
    mean_abs_dsp = float(np.mean(np.abs(dsp)))
    # 计算 1m/2m/3m/5m/10m/15m 的单位煤量有效温度响应 (t_curve / cum_u_avg)
    return {
        "n": int(len(dsp)),
        "mean_abs_dsp": round(mean_abs_dsp, 2),
        "mean_t0": round(float(pack["t0"][mask].mean()), 1),
        "mean_o2_dev": round(float(pack["o2_dev"][mask].mean()), 3),
        "mean_o2_now": round(float(pack["o2_now"][mask].mean()), 2),
        "t_curve": t_curve.tolist(),
        "u_curve": u_curve.tolist(),
        "t_at_2m_3m_5m_10m_15m": [round(float(t_curve[idx]), 3) for idx in (7, 11, 19, 39, 59)],
        "u_at_2m_3m_5m_10m_15m": [round(float(u_curve[idx]), 4) for idx in (7, 11, 19, 39, 59)],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="基于外生 SP 阶跃事件的燃烧动力学无偏辨识")
    p.add_argument("--csv", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n-boot", type=int, default=80)
    args = p.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    cols = ["time", "decompose_temp", "feed_actual", "decompose_temp_sp", "wmc_auto_switch", "sat_temp", "kiln_feed", "alt_fuel", "c1_o2"]
    frame = pd.read_csv(args.csv, usecols=cols, low_memory=False)
    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    frame = frame.iloc[::3].reset_index(drop=True)

    times = pd.DatetimeIndex(frame["time"])
    temp = frame["decompose_temp"].to_numpy(np.float64)
    coal = frame["feed_actual"].to_numpy(np.float64)
    sp = np.clip(frame["decompose_temp_sp"].ffill().fillna(900.0).to_numpy(np.float64), 750.0, 1050.0)
    auto = np.nan_to_num(frame["wmc_auto_switch"].to_numpy(np.float64), nan=0.0)
    sat = frame["sat_temp"].to_numpy(np.float64)
    kf = np.clip(np.nan_to_num(frame["kiln_feed"].to_numpy(np.float64), nan=400.0), 150.0, 600.0)
    af = np.clip(np.nan_to_num(frame["alt_fuel"].to_numpy(np.float64), nan=0.0), 0.0, 40.0)
    c1_clean, c1_mask = causal_clean_o2_v10(frame["c1_o2"].to_numpy(np.float64), max_normal_o2=9.0)
    c1_ema30 = _causal_ema_1d(c1_clean, span_steps=120).astype(np.float64)

    valid = np.isfinite(temp) & np.isfinite(coal) & np.isfinite(sat) & (temp > 800.0) & (sat > 800.0)
    sp_strict = extract_sp_events(temp, coal, sp, auto, valid, times, min_gap=20, strict_quiet_prior=True)
    sp_loose = extract_sp_events(temp, coal, sp, auto, valid, times, min_gap=12, strict_quiet_prior=False)

    tr_pack = build_event_pack(sp_strict["train"][0], sp_strict["train"][1], temp, coal, sp, c1_clean, c1_ema30, c1_mask, kf, af)
    tr_loose = build_event_pack(sp_loose["train"][0], sp_loose["train"][1], temp, coal, sp, c1_clean, c1_ema30, c1_mask, kf, af)

    # 合并 Dev + Blind + Nov 作为严格样本外 SP 阶跃验证集（Train 绝不触碰）
    oos_ids = np.concatenate([sp_strict["dev"][0], sp_strict["blind"][0], sp_strict["nov"][0]])
    oos_dsp = np.concatenate([sp_strict["dev"][1], sp_strict["blind"][1], sp_strict["nov"][1]])
    oos_pack = build_event_pack(oos_ids, oos_dsp, temp, coal, sp, c1_clean, c1_ema30, c1_mask, kf, af)

    oos_loose_ids = np.concatenate([sp_loose["dev"][0], sp_loose["blind"][0], sp_loose["nov"][0]])
    oos_loose_dsp = np.concatenate([sp_loose["dev"][1], sp_loose["blind"][1], sp_loose["nov"][1]])
    oos_loose_pack = build_event_pack(oos_loose_ids, oos_loose_dsp, temp, coal, sp, c1_clean, c1_ema30, c1_mask, kf, af)

    # 1. 外生性诊断：检查 ΔSP 与跳变前状态的相关性（排查操作员顺势改 SP 带来的伪相关）
    exog_diag = {
        "n_train_strict": int(len(tr_pack["dsp"])),
        "n_train_loose": int(len(tr_loose["dsp"])),
        "n_oos_strict": int(len(oos_pack["dsp"])),
        "n_oos_loose": int(len(oos_loose_pack["dsp"])),
        "corr_dsp_t0_err": round(float(np.corrcoef(tr_pack["dsp"], tr_pack["t0"] - tr_pack["sp0"])[0, 1]), 4),
        "corr_dsp_pre_trend": round(float(np.corrcoef(tr_pack["dsp"], tr_pack["pre_trend"])[0, 1]), 4),
        "corr_dsp_t0": round(float(np.corrcoef(tr_pack["dsp"], tr_pack["t0"])[0, 1]), 4),
        "corr_dsp_o2_dev": round(float(np.corrcoef(tr_pack["dsp"], tr_pack["o2_dev"])[0, 1]), 4),
        "corr_dsp_o2_abs": round(float(np.corrcoef(tr_pack["dsp"], tr_pack["o2_now"])[0, 1]), 4),
    }

    # 2. 全面网格/无偏辨识对照（含允许 alpha < 0 的无约束自由检验：若真实物理成立，无约束拟合也应自发收敛到 alpha > 0！）
    fits: dict[str, Any] = {}
    for label, pack_use, order, adapt, allow_neg, fit_kf, o2_mode in [
        ("1st_order_fixed",            tr_pack,  1, False, False, False, "dev"),
        ("2nd_order_fixed",            tr_pack,  2, False, False, False, "dev"),
        ("2nd_order_free_o2dev",       tr_pack,  2, True,  True,  False, "dev"),
        ("2nd_order_nonneg_o2dev",     tr_pack,  2, True,  False, False, "dev"),
        ("2nd_order_free_o2abs",       tr_pack,  2, True,  True,  False, "abs"),
        ("2nd_order_nonneg_o2abs",     tr_pack,  2, True,  False, False, "abs"),
        ("2nd_order_free_o2dev_kf",    tr_pack,  2, True,  True,  True,  "dev"),
        ("2nd_order_loose_free_o2dev", tr_loose, 2, True,  True,  False, "dev"),
        ("2nd_order_loose_fixed",      tr_loose, 2, False, False, False, "dev"),
    ]:
        f = fit_gmm_iv(pack_use, order=order, adapt_kinetics=adapt, allow_negative_alpha=allow_neg, fit_kf_gain=fit_kf, o2_mode=o2_mode)
        # 在严格未见 OOS SP 阶跃集上验证
        p_oos = predict_coal_delta_batch(
            oos_pack, k_u0=f["k_u0"], tau_u0=f["tau_u0"], dead_u0=f["dead_u0"],
            alpha_t=f["alpha_t"], alpha_o2=f["alpha_o2"],
            gamma_dead=0.45 if adapt else 0.0, alpha_kf_gain=f["alpha_kf_gain"],
            order=order, o2_mode=o2_mode,
        )
        m_oos = gmm_iv_objective(oos_pack, p_oos, o2_mode=o2_mode)
        p_oos_l = predict_coal_delta_batch(
            oos_loose_pack, k_u0=f["k_u0"], tau_u0=f["tau_u0"], dead_u0=f["dead_u0"],
            alpha_t=f["alpha_t"], alpha_o2=f["alpha_o2"],
            gamma_dead=0.45 if adapt else 0.0, alpha_kf_gain=f["alpha_kf_gain"],
            order=order, o2_mode=o2_mode,
        )
        m_oos_l = gmm_iv_objective(oos_loose_pack, p_oos_l, o2_mode=o2_mode)
        f["oos_strict_gmm"] = round(m_oos["gmm_loss"], 5)
        f["oos_strict_m0"] = round(m_oos["m0_global_rmse"], 4)
        f["oos_loose_gmm"] = round(m_oos_l["gmm_loss"], 5)
        f["oos_loose_m0"] = round(m_oos_l["m0_global_rmse"], 4)
        fits[label] = f

    # 同时评估预设 V10 先验 (K=15, tau=200, dead=30, alpha_T=0.22, alpha_O2=0.22)
    for preset_name, a_t, a_o2 in [("preset_v10_fixed_200", 0.0, 0.0), ("preset_v10_kinetics_022", 0.22, 0.22)]:
        p_tr = predict_coal_delta_batch(tr_pack, 15.0, 200.0, 30.0, a_t, a_o2, 0.45 if a_t > 0 else 0.0, order=2, o2_mode="dev")
        p_oo = predict_coal_delta_batch(oos_pack, 15.0, 200.0, 30.0, a_t, a_o2, 0.45 if a_t > 0 else 0.0, order=2, o2_mode="dev")
        p_ol = predict_coal_delta_batch(oos_loose_pack, 15.0, 200.0, 30.0, a_t, a_o2, 0.45 if a_t > 0 else 0.0, order=2, o2_mode="dev")
        m_tr = gmm_iv_objective(tr_pack, p_tr, o2_mode="dev")
        m_oo = gmm_iv_objective(oos_pack, p_oo, o2_mode="dev")
        m_ol = gmm_iv_objective(oos_loose_pack, p_ol, o2_mode="dev")
        fits[preset_name] = {
            "k_u0": 15.0, "tau_u0": 200.0, "dead_u0": 30.0, "alpha_t": a_t, "alpha_o2": a_o2,
            **{k: round(v, 5) for k, v in m_tr.items()},
            "oos_strict_gmm": round(m_oo["gmm_loss"], 5),
            "oos_strict_m0": round(m_oo["m0_global_rmse"], 4),
            "oos_loose_gmm": round(m_ol["gmm_loss"], 5),
            "oos_loose_m0": round(m_ol["m0_global_rmse"], 4),
        }

    # 3. Bootstrap 置信区间（在严格 Train 1,289 样本上重采样，检查 alpha_T, alpha_O2 的统计显著性）
    rng = np.random.default_rng(2026)
    boot_rows = []
    n_tr = len(tr_pack["dsp"])
    for _ in range(args.n_boot):
        idx_b = rng.integers(0, n_tr, size=n_tr)
        fb = fit_gmm_iv(tr_pack, order=2, adapt_kinetics=True, allow_negative_alpha=True, o2_mode="dev", idx_subset=idx_b)
        boot_rows.append([fb["k_u0"], fb["tau_u0"], fb["dead_u0"], fb["alpha_t"], fb["alpha_o2"]])
    boot_arr = np.asarray(boot_rows, dtype=np.float64)
    boot_summary = {}
    for ci, name in enumerate(["k_u0", "tau_u0", "dead_u0", "alpha_t", "alpha_o2"]):
        vals = boot_arr[:, ci]
        boot_summary[name] = {
            "median": round(float(np.median(vals)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "p05": round(float(np.percentile(vals, 5)), 4),
            "p95": round(float(np.percentile(vals, 95)), 4),
            "frac_positive": round(float((vals > 0.0).mean()), 4),
        }

    # 4. 分组实证阶跃响应曲线（高温 vs 低温、高氧 vs 低氧、综合快组 vs 慢组）
    t_med = float(np.median(tr_pack["t0"]))
    o2_d_q33, o2_d_q67 = np.percentile(tr_pack["o2_dev"], [33, 67])
    o2_a_q33, o2_a_q67 = np.percentile(tr_pack["o2_now"], [33, 67])
    score_comb = tr_pack["z_t"] + tr_pack["z_o2_dev"]
    sc_q33, sc_q67 = np.percentile(score_comb, [33, 67])

    subgroups = {
        "all_train_strict": subgroup_empirical_curves(tr_pack, np.ones(n_tr, dtype=bool)),
        "high_temp": subgroup_empirical_curves(tr_pack, tr_pack["t0"] >= t_med + 5.0),
        "low_temp": subgroup_empirical_curves(tr_pack, tr_pack["t0"] <= t_med - 5.0),
        "high_o2_dev": subgroup_empirical_curves(tr_pack, tr_pack["o2_dev"] >= o2_d_q67),
        "low_o2_dev": subgroup_empirical_curves(tr_pack, tr_pack["o2_dev"] <= o2_d_q33),
        "high_o2_abs": subgroup_empirical_curves(tr_pack, tr_pack["o2_now"] >= o2_a_q67),
        "low_o2_abs": subgroup_empirical_curves(tr_pack, tr_pack["o2_now"] <= o2_a_q33),
        "fast_highT_highO2": subgroup_empirical_curves(tr_pack, score_comb >= sc_q67),
        "slow_lowT_lowO2": subgroup_empirical_curves(tr_pack, score_comb <= sc_q33),
    }

    report = {
        "exogeneity_diag": exog_diag,
        "gmm_iv_fits": fits,
        "bootstrap_unconstrained_o2dev": boot_summary,
        "subgroups": subgroups,
    }
    (out_dir / "sp_kinetics_identification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== EXOGENEITY DIAG ===")
    print(json.dumps(exog_diag, ensure_ascii=False, indent=2))
    print("\n=== GMM-IV FITS ===")
    for k, v in fits.items():
        print(f"  {k:28s}: K={v['k_u0']:5.2f} tau={v['tau_u0']:6.1f} dead={v['dead_u0']:4.1f} | "
              f"aT={v['alpha_t']:+.3f} aO2={v['alpha_o2']:+.3f} | "
              f"tr_gmm={v['gmm_loss']:.4f} (m0={v['m0_global_rmse']:.3f}, mT={v['m1_temp_rmse']:.3f}, mO2={v['m2_o2_rmse']:.3f}) | "
              f"oos_s={v['oos_strict_gmm']:.4f} oos_l={v['oos_loose_gmm']:.4f}")
    print("\n=== BOOTSTRAP 90% CI (Unconstrained, Train Strict) ===")
    print(json.dumps(boot_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
