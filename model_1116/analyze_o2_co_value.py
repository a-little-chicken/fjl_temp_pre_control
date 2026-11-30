"""新增气体分析仪测点（C1 出口 O2、分解炉出口 O2、分解炉出口 CO）预测价值专项诊断脚本。

第一性原理评估框架：
1. 数据质量与分析仪物理特性审查：统计缺失率、死值/冻结率、气体分析仪定期反吹/标定空气尖峰（O2 > 8%~21%）、
   CO 极端右偏/满量程分布，对比原始值与严格因果抗反吹清洗值的信噪比；
2. 燃烧热力学超前/滞后互相关（CCF）：构造与 V9 完全一致的因果尾煤强迫响应剥离器（K=15.0, tau=200s, dead=30s），
   分别计算 3 个新测点与原始温度、纯热扰动 d(t) 在 [-15min, +15min] 的互相关函数，识别物理超前/滞后分钟数，
   并与现有上游测点（阶梯炉温度、替代燃料、阶梯炉负压）横向对比；
3. V9 实盘 Dev 残差增量预测检验（严格时序防泄漏）：对齐 `sa208_control_forecast_v9/validation_predictions.npz`
   中全部 3,302 个 Dev 窗口（2026-10-01 ~ 10-15），检验过去 60min 的 (C1_O2, 炉出口O2, 炉出口CO)
   是否能解释 V9 已有预测的闭环残差与自由扰动残差（单变量消融 + Ridge 线性探针 + HistGBR 非线性探针 +
   高 CO/低 O2 分工况残差偏差检验）；
4. 真实工况多子图物理联动可视化（Show, Don't Just Tell）。
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# 确保直连厂内 InfluxDB，不被本机代理拦截
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "model_1116" / "o2_co_study"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IIOT_SKILL_DIR = Path("/Users/wuweilong/.gemini/config/skills/iiot-platform")
if str(IIOT_SKILL_DIR) not in sys.path:
    sys.path.insert(0, str(IIOT_SKILL_DIR))

from iiot_client import get_company_client, get_data

TAGS = {
    "c1_o2": "AIC1_O2.PV",
    "calciner_o2": "AI_441AN02_O2.PV",
    "calciner_co": "AI_441AN02_CO.PV",
    "decompose_temp": "441PR01T01.PV",
    "feed_actual": "RWM_L1_MFC_LL_FK.VALUE",
    "sat_temp": "471KH01TT01.PV",
    "alt_fuel": "TDRL_PDC_LL_FK.VALUE",
    "kiln_feed": "AIF20AT1_FB.PV",
    "ladder_pressure": "AI_631SB01_P01.PV",
    "ladder_t5": "AI_631SB01_T05.PV",
    "ladder_t7": "AI_631SB01_T07.PV",
    "ladder_t8": "AI_631SB01_T08.PV",
}


def fetch_period_15s(name: str, start_str: str, end_str: str, chunk_days: int = 4) -> pd.DataFrame:
    """分块从兴业 InfluxDB 拉取 15s 重采样对齐宽表，并本地缓存为 parquet/csv。"""
    cache_path = OUT_DIR / f"cache_{name}_15s.csv"
    if cache_path.exists():
        print(f"[Cache Hit] {cache_path}", flush=True)
        df = pd.read_csv(cache_path, parse_dates=["time"]).set_index("time").sort_index()
        return df

    print(f"[Fetch] {name}: {start_str} -> {end_str} ...", flush=True)
    t0 = time.time()
    client = get_company_client("兴业")
    t_start = pd.Timestamp(start_str)
    t_end = pd.Timestamp(end_str)
    full_idx = pd.date_range(t_start, t_end, freq="15s")

    col_frames: dict[str, pd.Series] = {}
    for col, tag in TAGS.items():
        parts = []
        cur = t_start
        while cur < t_end:
            nxt = min(cur + pd.Timedelta(days=chunk_days), t_end)
            df_chunk = get_data(
                tag,
                col,
                cur.strftime("%Y-%m-%d %H:%M:%S"),
                nxt.strftime("%Y-%m-%d %H:%M:%S"),
                client=client,
                interval=15,
            )
            if not df_chunk.empty:
                idx = pd.to_datetime(df_chunk.index)
                if idx.tz is not None:
                    idx = idx.tz_convert("Asia/Shanghai").tz_localize(None)
                s = pd.Series(df_chunk.iloc[:, 0].to_numpy(dtype=np.float64), index=idx, name=col)
                parts.append(s)
            cur = nxt
        if parts:
            s_all = pd.concat(parts)
            s_all = s_all[~s_all.index.duplicated(keep="last")].sort_index()
            col_frames[col] = s_all.reindex(full_idx)
        else:
            col_frames[col] = pd.Series(np.nan, index=full_idx, name=col)
        print(f"  fetched {col} ({tag}): valid={col_frames[col].notna().mean()*100:.2f}%", flush=True)

    wide = pd.DataFrame(col_frames, index=full_idx)
    wide.index.name = "time"
    wide.to_csv(cache_path)
    print(f"[Fetch Done] {name}: shape={wide.shape}, elapsed={time.time()-t0:.1f}s", flush=True)
    return wide


def causal_clean_o2(
    series: np.ndarray,
    max_normal_o2: float = 8.0,
    max_jump_per_step: float = 1.6,
    cooldown_steps: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """严格因果气体分析仪 O2 抗反吹/标定尖峰滤波器（含反吹回落尾翼平滑释放）。

    物理机理：
    - 实测发现 `AI_441AN02_O2.PV` 每隔约 15 分钟自动执行一次气路反吹，压缩空气（20.9% O2）灌入采样管路，
      导致 O2 骤升至 10~21% 持续约 45 秒，随后 30~45 秒呈指数尾翼回落（5~7% -> 2%）。
    - 严格因果清洗规则（只使用当前及历史值）：
      1) 触发条件：当前值 > max_normal_o2 或 < -0.2，或相对上一有效值单步跃升 > max_jump_per_step 且 > 4.5%；
      2) 反吹期间锁定输出为反吹前最后有效值 `last_good`（最长保持 32 步 = 8min 防误锁真实停窑）；
      3) 回落尾翼保护：反吹结束后若仍在 `cooldown_steps=3` 步内且读数仍比 `last_good` 高出 > 1.2%，继续保持，
         彻底切除反吹下降沿的假尖峰尾巴。
    """
    x = np.asarray(series, dtype=np.float64)
    clean = np.empty_like(x)
    is_purge = np.zeros(len(x), dtype=bool)
    last_good = 2.2
    hold_steps = 0
    cooldown = 0
    for i in range(len(x)):
        v = x[i]
        if not np.isfinite(v):
            clean[i] = last_good
            is_purge[i] = True
            hold_steps += 1
            continue
        jump_up = (v - last_good) > max_jump_per_step and v > 4.5
        out_of_range = (v > max_normal_o2) or (v < -0.2)
        in_tail = (cooldown > 0) and (v > last_good + 1.2)
        if (out_of_range or jump_up or in_tail) and hold_steps < 32:
            clean[i] = last_good
            is_purge[i] = True
            hold_steps += 1
            if out_of_range or jump_up:
                cooldown = cooldown_steps
            else:
                cooldown = max(cooldown - 1, 0)
        else:
            clean[i] = np.clip(v, 0.0, max_normal_o2)
            last_good = clean[i]
            hold_steps = 0
            cooldown = max(cooldown - 1, 0)
    return clean, is_purge


def compute_pure_thermal_disturbance(
    temp: np.ndarray,
    coal: np.ndarray,
    k_obs: float = 15.0,
    tau_obs: float = 200.0,
    dead_s: float = 30.0,
    dt_s: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """复现 V9 CausalThermalDisturbanceObserver 的严格因果尾煤剥离公式。

    公式（连续时间 FOPDT + 15s 零阶保持离散递推）：
    - G(s) = K * exp(-theta * s) / (tau * s + 1), K=15.0 ℃/(t/h), tau=200s, theta=30s (d=2 步)
    - alpha = exp(-dt_s / tau_obs) = exp(-15/200) = 0.92774
    - y_coal[t] = alpha * y_coal[t-1] + (1 - alpha) * K * (u[t - d] - u_ref)
    - 纯热扰动: d[t] = T[t] - y_coal[t]
    """
    t = pd.Series(temp).ffill().bfill().to_numpy(dtype=np.float64)
    u = pd.Series(coal).ffill().bfill().to_numpy(dtype=np.float64)
    u_ref = float(np.nanmedian(u))
    alpha = float(np.exp(-dt_s / tau_obs))
    d_steps = int(round(dead_s / dt_s))
    y_coal = np.zeros(len(t), dtype=np.float64)
    for i in range(1, len(t)):
        u_lag = u[i - d_steps] if i >= d_steps else u[0]
        y_coal[i] = alpha * y_coal[i - 1] + (1.0 - alpha) * k_obs * (u_lag - u_ref)
    d_pure = t - y_coal
    return d_pure, y_coal


def audit_data_quality(df: pd.DataFrame, label: str) -> dict:
    """审查 3 个新增气体测点在开窑工况下的缺失、冻结、反吹尖峰与分布特征。"""
    open_mask = (df["decompose_temp"] > 800.0) & (df["sat_temp"] > 800.0)
    sub = df.loc[open_mask]
    report: dict = {
        "label": label,
        "total_rows_15s": int(len(df)),
        "open_kiln_rows_15s": int(open_mask.sum()),
        "open_kiln_frac": round(float(open_mask.mean()), 4),
        "tags": {},
    }
    for col in ("c1_o2", "calciner_o2", "calciner_co"):
        s = sub[col]
        vals = s.to_numpy(dtype=np.float64)
        valid = vals[np.isfinite(vals)]
        # 连续 4 步（1 分钟）完全不动判定为冻结/卡值
        diff_zero = np.abs(np.diff(vals)) < 1e-6
        frozen_run = pd.Series(diff_zero).rolling(4).sum().fillna(0).to_numpy() >= 4
        info = {
            "missing_frac": round(float(s.isna().mean()), 5),
            "frozen_1min_frac": round(float(frozen_run.mean()), 5),
            "mean": round(float(np.mean(valid)), 3),
            "std": round(float(np.std(valid)), 3),
            "p05": round(float(np.percentile(valid, 5)), 3),
            "p50": round(float(np.percentile(valid, 50)), 3),
            "p95": round(float(np.percentile(valid, 95)), 3),
            "p99": round(float(np.percentile(valid, 99)), 3),
            "max": round(float(np.max(valid)), 3),
            "min": round(float(np.min(valid)), 3),
        }
        if "o2" in col:
            _, is_purge = causal_clean_o2(vals)
            info["gt_6pct_frac"] = round(float((valid > 6.0).mean()), 5)
            info["gt_8_5pct_frac"] = round(float((valid > 8.5).mean()), 5)
            info["lt_1pct_frac"] = round(float((valid < 1.0).mean()), 5)
            info["causal_purge_flag_frac"] = round(float(is_purge.mean()), 5)
            # 统计反吹事件次数与平均持续时间
            starts = np.where(np.diff(is_purge.astype(int), prepend=0) == 1)[0]
            ends = np.where(np.diff(is_purge.astype(int), append=0) == -1)[0]
            durs_min = (ends - starts) * 15.0 / 60.0 if len(starts) else np.array([0.0])
            info["purge_events_count"] = int(len(starts))
            info["purge_median_dur_min"] = round(float(np.median(durs_min)), 2) if len(starts) else 0.0
        else:
            info["gt_1000ppm_frac"] = round(float((valid > 1000.0).mean()), 5)
            info["gt_3000ppm_frac"] = round(float((valid > 3000.0).mean()), 5)
            info["gt_10000ppm_frac"] = round(float((valid > 10000.0).mean()), 5)
        report["tags"][col] = info
    return report


def compute_ccf_profile(
    x: np.ndarray,
    y: np.ndarray,
    valid_mask: np.ndarray,
    max_lag_steps: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """计算 x(t) 与 y(t + lag) 在 lag ∈ [-max_lag, +max_lag] 的互相关函数。

    物理方向约定（关键）：
    - lag > 0：x(t) 与【未来】y(t + lag) 的相关系数 -> 峰值落在 lag > 0 说明 x **超前**于 y（具有前馈预警价值）！
    - lag < 0：x(t) 与【过去】y(t + lag) 的相关系数 -> 峰值落在 lag < 0 说明 x **滞后**于 y（分析仪采样管路延迟/事后反映）。
    """
    lags = np.arange(-max_lag_steps, max_lag_steps + 1)
    corrs = np.zeros(len(lags), dtype=np.float64)
    # 局部 60min 去均值（聚焦 15~30min 周期波动，避免慢漂移伪相关）
    xs = pd.Series(x).ffill().bfill()
    ys = pd.Series(y).ffill().bfill()
    xd = (xs - xs.rolling(240, min_periods=60).mean()).to_numpy()
    yd = (ys - ys.rolling(240, min_periods=60).mean()).to_numpy()
    n = len(xd)
    for k, lag in enumerate(lags):
        if lag >= 0:
            a, b, m = xd[: n - lag], yd[lag:], valid_mask[: n - lag] & valid_mask[lag:]
        else:
            a, b, m = xd[-lag:], yd[: n + lag], valid_mask[-lag:] & valid_mask[: n + lag]
        m = m & np.isfinite(a) & np.isfinite(b)
        if m.sum() < 200:
            corrs[k] = np.nan
            continue
        am = a[m] - a[m].mean()
        bm = b[m] - b[m].mean()
        denom = np.sqrt(np.sum(am * am) * np.sum(bm * bm))
        corrs[k] = float(np.sum(am * bm) / denom) if denom > 1e-12 else 0.0
    return lags * 15.0 / 60.0, corrs


def run_ccf_analysis(df: pd.DataFrame, label: str) -> tuple[dict, dict]:
    """执行全测点对原始温度 T(t) 与纯热扰动 d(t) 的超前/滞后互相关分析。"""
    open_mask = (df["decompose_temp"] > 800.0) & (df["sat_temp"] > 800.0)
    valid = open_mask.to_numpy()
    d_pure, y_coal = compute_pure_thermal_disturbance(df["decompose_temp"].to_numpy(), df["feed_actual"].to_numpy())
    c1_o2_clean, _ = causal_clean_o2(df["c1_o2"].to_numpy())
    fjl_o2_clean, _ = causal_clean_o2(df["calciner_o2"].to_numpy())
    co_raw = np.clip(df["calciner_co"].ffill().bfill().to_numpy(dtype=np.float64), 0.0, 25000.0)
    log_co = np.log1p(co_raw)
    o2_drop = c1_o2_clean - fjl_o2_clean
    ladder_med = np.nanmedian(df[["ladder_t5", "ladder_t7", "ladder_t8"]].to_numpy(), axis=1)

    signals = {
        "calciner_o2_clean": fjl_o2_clean,
        "calciner_o2_raw": df["calciner_o2"].to_numpy(),
        "c1_o2_clean": c1_o2_clean,
        "calciner_log_co": log_co,
        "o2_diff_c1_minus_fjl": o2_drop,
        "ref_ladder_med": ladder_med,
        "ref_alt_fuel": df["alt_fuel"].to_numpy(),
        "ref_ladder_pressure": df["ladder_pressure"].to_numpy(),
    }
    targets = {
        "raw_temp": df["decompose_temp"].to_numpy(),
        "pure_disturb": d_pure,
    }
    summary: dict = {"label": label, "targets": {}}
    curves: dict = {}
    for tname, y in targets.items():
        summary["targets"][tname] = {}
        curves[tname] = {}
        for sname, x in signals.items():
            lag_min, corrs = compute_ccf_profile(x, y, valid, max_lag_steps=60)
            curves[tname][sname] = (lag_min, corrs)
            idx_max_abs = int(np.nanargmax(np.abs(corrs)))
            # 只看严格超前区 lag ∈ [+0.25min, +15min]
            pos_mask = lag_min >= 0.25
            pos_corrs = corrs[pos_mask]
            pos_lags = lag_min[pos_mask]
            idx_pos = int(np.nanargmax(np.abs(pos_corrs)))
            # 同时记录 h = 0m, +3m, +5m, +10m 的精确相关系数
            def _at(m: float) -> float:
                k = int(np.argmin(np.abs(lag_min - m)))
                return round(float(corrs[k]), 4)

            summary["targets"][tname][sname] = {
                "peak_lag_min": round(float(lag_min[idx_max_abs]), 2),
                "peak_corr": round(float(corrs[idx_max_abs]), 4),
                "lead_peak_lag_min": round(float(pos_lags[idx_pos]), 2),
                "lead_peak_corr": round(float(pos_corrs[idx_pos]), 4),
                "corr_at_0m": _at(0.0),
                "corr_at_plus3m": _at(3.0),
                "corr_at_plus5m": _at(5.0),
                "corr_at_plus10m": _at(10.0),
            }
    return summary, curves


def build_o2_co_window_features(
    c1_o2: np.ndarray,
    fjl_o2: np.ndarray,
    co_raw: np.ndarray,
    c1_purge: np.ndarray,
    fjl_purge: np.ndarray,
    idx_end: int,
) -> dict[str, np.ndarray]:
    """为单个时刻 idx_end 提取过去 60min (240步×15s) 严格因果的多尺度气体特征（按变量分组便于消融）。"""
    s0 = idx_end - 239
    e0 = idx_end + 1
    w_c1 = c1_o2[s0:e0]
    w_fjl = fjl_o2[s0:e0]
    w_co = np.log1p(np.clip(co_raw[s0:e0], 0.0, 25000.0))
    w_diff = w_c1 - w_fjl

    def _stats(w: np.ndarray) -> list[float]:
        cur = float(w[-1])
        m1 = float(np.mean(w[-4:]))       # 1 min
        m3 = float(np.mean(w[-12:]))      # 3 min
        m5 = float(np.mean(w[-20:]))      # 5 min
        m15 = float(np.mean(w[-60:]))     # 15 min
        m60 = float(np.mean(w))           # 60 min
        std15 = float(np.std(w[-60:]))
        sl1 = float(w[-1] - w[-5])        # 1 min 差分
        sl3 = float(w[-1] - w[-13])       # 3 min 差分
        sl5 = float(w[-1] - w[-21])       # 5 min 差分
        sl15 = float(w[-1] - w[-61])      # 15 min 差分
        mx5 = float(np.max(w[-20:]))
        mn5 = float(np.min(w[-20:]))
        return [cur, m1, m3, m5, m15, m60, cur - m15, cur - m60, std15, sl1, sl3, sl5, sl15, mx5 - m15, mn5 - m15]

    f_c1 = np.array(_stats(w_c1) + [float(c1_purge[idx_end]), float(np.mean(c1_purge[e0 - 20 : e0]))], dtype=np.float64)
    f_fjl = np.array(_stats(w_fjl) + [float(fjl_purge[idx_end]), float(np.mean(fjl_purge[e0 - 20 : e0]))], dtype=np.float64)
    f_co = np.array(
        _stats(w_co)
        + [
            float(co_raw[idx_end] > 1000.0),
            float(co_raw[idx_end] > 3000.0),
            float(np.mean(co_raw[e0 - 20 : e0] > 1000.0)),
        ],
        dtype=np.float64,
    )
    f_diff = np.array(_stats(w_diff), dtype=np.float64)
    return {
        "c1_o2_only": f_c1,
        "calciner_o2_only": f_fjl,
        "calciner_co_only": f_co,
        "all_3_gas": np.concatenate([f_c1, f_fjl, f_co, f_diff]),
    }


def run_v9_residual_increment_test(df_dev: pd.DataFrame) -> dict:
    """核心实验：在 V9 全部 3,302 个 Dev 窗口上，检验过去 60min 的 (C1_O2, 炉出口O2, CO)
    能否在严格时序防泄漏 CV 下预测并修正 V9 的实际预测残差！"""
    npz = np.load(ROOT / "model_1116/sa208_control_forecast_v9/validation_predictions.npz", allow_pickle=True)
    win_times = pd.to_datetime(npz["time"])
    truth = npz["truth"].astype(np.float64)           # [3302, 60] ΔT_true (℃)
    sim_cl = npz["sim_cl_free"].astype(np.float64)    # [3302, 60] V9 闭环预测 ΔT
    pred_oracle = npz["free"].astype(np.float64)      # 注：npz["free"] 已是 free_delta + forced_delta (Oracle总预测)
    pred_hold = npz["hold"].astype(np.float64)        # V9 纯自由轨迹（假设煤量不动）
    is_auto = npz["is_full_auto"].astype(np.float64) > 0.5
    e_cl = truth - sim_cl                             # V9 闭环预测残差（正=V9低估了温度）
    e_oracle = truth - pred_oracle                    # V9 Oracle（已知真实未来煤量）纯自由扰动残差

    # 清洗 O2 信号并对齐时间索引
    c1_clean, c1_purge = causal_clean_o2(df_dev["c1_o2"].to_numpy())
    fjl_clean, fjl_purge = causal_clean_o2(df_dev["calciner_o2"].to_numpy())
    co_raw = np.clip(df_dev["calciner_co"].ffill().bfill().to_numpy(dtype=np.float64), 0.0, 25000.0)

    time_to_pos = {ts: i for i, ts in enumerate(df_dev.index)}
    valid_rows = []
    feat_groups: dict[str, list[np.ndarray]] = {
        "c1_o2_only": [],
        "calciner_o2_only": [],
        "calciner_co_only": [],
        "all_3_gas": [],
    }
    raw_cur_co, raw_cur_fjl_o2, raw_cur_c1_o2 = [], [], []
    for i, ts in enumerate(win_times):
        pos = time_to_pos.get(ts, -1)
        if pos >= 239:
            valid_rows.append(i)
            fg = build_o2_co_window_features(c1_clean, fjl_clean, co_raw, c1_purge, fjl_purge, pos)
            for k, v in fg.items():
                feat_groups[k].append(v)
            raw_cur_co.append(co_raw[pos])
            raw_cur_fjl_o2.append(fjl_clean[pos])
            raw_cur_c1_o2.append(c1_clean[pos])

    valid_rows = np.asarray(valid_rows, dtype=np.int64)
    e_cl = e_cl[valid_rows]
    e_oracle = e_oracle[valid_rows]
    is_auto = is_auto[valid_rows]
    raw_cur_co = np.asarray(raw_cur_co)
    raw_cur_fjl_o2 = np.asarray(raw_cur_fjl_o2)
    raw_cur_c1_o2 = np.asarray(raw_cur_c1_o2)
    X_map = {k: np.vstack(v) for k, v in feat_groups.items()}

    # 严格 5 折分块时序交叉验证（块间留出 30 个窗口 ≈ 2 小时隔离带，防止滑动窗口重叠泄漏）
    n = len(valid_rows)
    n_folds = 5
    fold_size = n // n_folds
    embargo = 30  # stride=16 × 15s = 4min/window -> 30 windows = 2h > 75min 窗口总长

    horizons = {"1m": 3, "3m": 11, "5m": 19, "10m": 39, "15m": 59}
    # 同时计算加权 15min 综合指标（与 V9 一致：后 10min 权重更高）
    h_weights = np.linspace(0.5, 1.5, 60)
    h_weights = h_weights / h_weights.mean()

    results: dict = {
        "aligned_dev_windows": int(n),
        "total_dev_windows": int(len(win_times)),
        "embargo_windows": embargo,
        "baseline_v9_cl_rmse_by_h": {},
        "probe_results_cl_residual": {},
        "probe_results_oracle_residual": {},
        "regime_residual_diagnostics": {},
    }

    for hname, hidx in horizons.items():
        results["baseline_v9_cl_rmse_by_h"][hname] = round(float(np.sqrt(np.mean(e_cl[:, hidx] ** 2))), 4)
    base_w_rmse = float(np.sqrt(np.mean((e_cl ** 2) * h_weights[None, :])))
    results["baseline_v9_cl_w_rmse"] = round(base_w_rmse, 4)

    # 分别评估 Ridge 线性探针 与 HistGBR 非线性探针
    for target_name, E_mat in [("cl_residual", e_cl), ("oracle_residual", e_oracle)]:
        out_block = {}
        for gname, X in X_map.items():
            # 1) Ridge 预测全部 60 步（或代表步长）
            pred_ridge_60 = np.zeros_like(E_mat)
            pred_gbr_h = {hname: np.zeros(n) for hname in horizons}

            for f in range(n_folds):
                te_s = f * fold_size
                te_e = (f + 1) * fold_size if f < n_folds - 1 else n
                tr_mask = np.ones(n, dtype=bool)
                tr_mask[max(0, te_s - embargo) : min(n, te_e + embargo)] = False

                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X[tr_mask])
                X_te = scaler.transform(X[te_s:te_e])

                # Ridge（强正则防过拟合）
                reg = Ridge(alpha=500.0)
                reg.fit(X_tr, E_mat[tr_mask])
                pred_ridge_60[te_s:te_e] = reg.predict(X_te)

                # HistGBR 仅在代表步长跑（浅树 + 强正则）
                for hname, hidx in horizons.items():
                    gbr = HistGradientBoostingRegressor(
                        max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=60, l2_regularization=20.0, random_state=42
                    )
                    gbr.fit(X_tr, E_mat[tr_mask, hidx])
                    pred_gbr_h[hname][te_s:te_e] = gbr.predict(X_te)

            base_w = float(np.sqrt(np.mean((E_mat ** 2) * h_weights[None, :])))
            new_w_ridge = float(np.sqrt(np.mean(((E_mat - pred_ridge_60) ** 2) * h_weights[None, :])))
            per_h = {}
            for hname, hidx in horizons.items():
                y_e = E_mat[:, hidx]
                base_r = float(np.sqrt(np.mean(y_e ** 2)))
                ridge_r = float(np.sqrt(np.mean((y_e - pred_ridge_60[:, hidx]) ** 2)))
                gbr_r = float(np.sqrt(np.mean((y_e - pred_gbr_h[hname]) ** 2)))
                r2_ridge = 1.0 - (ridge_r ** 2) / (base_r ** 2)
                r2_gbr = 1.0 - (gbr_r ** 2) / (base_r ** 2)
                corr_ridge = float(np.corrcoef(y_e, pred_ridge_60[:, hidx])[0, 1]) if np.std(pred_ridge_60[:, hidx]) > 1e-8 else 0.0
                per_h[hname] = {
                    "base_rmse": round(base_r, 4),
                    "ridge_rmse": round(ridge_r, 4),
                    "ridge_delta_rmse": round(ridge_r - base_r, 4),
                    "ridge_r2": round(r2_ridge, 4),
                    "ridge_corr": round(corr_ridge, 4),
                    "gbr_rmse": round(gbr_r, 4),
                    "gbr_delta_rmse": round(gbr_r - base_r, 4),
                    "gbr_r2": round(r2_gbr, 4),
                }
            out_block[gname] = {
                "base_w_rmse": round(base_w, 4),
                "ridge_w_rmse": round(new_w_ridge, 4),
                "ridge_delta_w_rmse": round(new_w_ridge - base_w, 4),
                "per_horizon": per_h,
            }
        results[f"probe_results_{target_name}"] = out_block

    # 分工况残差系统偏差诊断（检验高 CO 还原态 / 低 O2 缺氧态下 V9 是否存在系统低估或高估！）
    regimes = {
        "CO < 300 ppm (正常充分燃烧)": raw_cur_co < 300.0,
        "300 <= CO < 1000 ppm (轻度不完全燃烧)": (raw_cur_co >= 300.0) & (raw_cur_co < 1000.0),
        "CO >= 1000 ppm (高CO还原态/燃尽滞后)": raw_cur_co >= 1000.0,
        "炉出口 O2 < 1.5% (缺氧强放热)": raw_cur_fjl_o2 < 1.5,
        "炉出口 O2 1.5~3.5% (正常氧量)": (raw_cur_fjl_o2 >= 1.5) & (raw_cur_fjl_o2 <= 3.5),
        "炉出口 O2 > 3.5% (富氧低负荷/冷料)": raw_cur_fjl_o2 > 3.5,
    }
    for rname, rmask in regimes.items():
        if rmask.sum() < 20:
            continue
        results["regime_residual_diagnostics"][rname] = {
            "count": int(rmask.sum()),
            "frac": round(float(rmask.mean()), 4),
            "cl_w_rmse": round(float(np.sqrt(np.mean((e_cl[rmask] ** 2) * h_weights[None, :]))), 3),
            "mean_bias_3m_c": round(float(np.mean(e_cl[rmask, 11])), 3),
            "mean_bias_5m_c": round(float(np.mean(e_cl[rmask, 19])), 3),
            "mean_bias_10m_c": round(float(np.mean(e_cl[rmask, 39])), 3),
            "mean_bias_15m_c": round(float(np.mean(e_cl[rmask, 59])), 3),
            "mean_truth_delta_5m_c": round(float(np.mean(truth[valid_rows][rmask, 19])), 3),
            "mean_truth_delta_10m_c": round(float(np.mean(truth[valid_rows][rmask, 39])), 3),
        }
    return results


def plot_real_case_and_ccf(df_recent: pd.DataFrame, ccf_recent: dict, ccf_curves_recent: dict) -> Path:
    """绘制真实工况 3 小时多子图物理联动 + 超前滞后 CCF 诊断图（Show, Don't Just Tell）。"""
    # 自动寻找 3 小时窗口（720 步×15s），满足全开窑且同时具有高温度波动和明显 O2/CO 波动
    open_mask = (df_recent["decompose_temp"] > 800.0) & (df_recent["sat_temp"] > 800.0)
    win = 720  # 3 小时
    best_i, best_score = 0, -1.0
    t_arr = df_recent["decompose_temp"].to_numpy()
    co_arr = np.clip(df_recent["calciner_co"].ffill().bfill().to_numpy(), 0.0, 25000.0)
    o2_arr = df_recent["calciner_o2"].to_numpy()
    op_arr = open_mask.to_numpy()
    for i in range(0, len(df_recent) - win, 60):
        if op_arr[i : i + win].mean() < 0.999:
            continue
        t_std = np.nanstd(t_arr[i : i + win])
        co_p95 = np.nanpercentile(co_arr[i : i + win], 95)
        o2_has_purge = (np.nanmax(o2_arr[i : i + win]) > 8.5)
        score = t_std * (1.0 + 0.3 * min(co_p95 / 3000.0, 2.0)) * (1.15 if o2_has_purge else 1.0)
        if score > best_score:
            best_score = score
            best_i = i

    seg = df_recent.iloc[best_i : best_i + win].copy()
    d_pure, _ = compute_pure_thermal_disturbance(df_recent["decompose_temp"].to_numpy(), df_recent["feed_actual"].to_numpy())
    d_seg = d_pure[best_i : best_i + win]
    d_seg = d_seg - np.mean(d_seg) + np.mean(seg["decompose_temp"])

    c1_clean, c1_purge = causal_clean_o2(df_recent["c1_o2"].to_numpy())
    fjl_clean, fjl_purge = causal_clean_o2(df_recent["calciner_o2"].to_numpy())
    c1_c_seg = c1_clean[best_i : best_i + win]
    fjl_c_seg = fjl_clean[best_i : best_i + win]
    fjl_p_seg = fjl_purge[best_i : best_i + win]

    fig = plt.figure(figsize=(15, 13.5), dpi=150)
    gs = fig.add_gridspec(5, 2, width_ratios=[2.3, 1.0], height_ratios=[1.1, 1.0, 1.1, 1.0, 0.05], hspace=0.28, wspace=0.22)

    ts = seg.index
    # 左列 4 个共享时间轴物理子图
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(ts, seg["decompose_temp"], color="#d62728", lw=1.6, label="分解炉出口温度 T(t) (℃)")
    ax1.axhline(930, color="#d62728", ls="--", lw=0.8, alpha=0.5)
    ax1.axhline(880, color="#1f77b4", ls="--", lw=0.8, alpha=0.5)
    ax1.set_ylabel("出口温度 (℃)", color="#d62728")
    ax1.set_title(f"真实强周期波动工况联动分析（{ts[0].strftime('%Y-%m-%d %H:%M')} ~ {ts[-1].strftime('%H:%M')}）", fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.25)
    ax1r = ax1.twinx()
    ax1r.plot(ts, seg["feed_actual"], color="#2ca02c", lw=1.2, alpha=0.85, label="尾煤实际流量 u(t) (t/h)")
    ax1r.set_ylabel("尾煤流量 (t/h)", color="#2ca02c")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.5, framealpha=0.85)

    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax2.plot(ts, seg["decompose_temp"], color="#d62728", lw=1.0, alpha=0.45, label="原始温度 T(t)")
    ax2.plot(ts, d_seg, color="#9467bd", lw=1.8, label="V9 因果剥离尾煤后纯热扰动 d(t)（中心对齐）")
    ax2.set_ylabel("温度 / 热扰动 (℃)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.85)

    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    ax3.plot(ts, seg["calciner_o2"], color="#ff7f0e", lw=0.9, alpha=0.35, label="炉出口 O2 原始值（含分析仪反吹尖峰）")
    ax3.plot(ts, fjl_c_seg, color="#ff7f0e", lw=1.6, label="炉出口 O2 因果抗反吹清洗值 (%)")
    ax3.plot(ts, c1_c_seg, color="#1f77b4", lw=1.5, label="C1 出口 O2 清洗值 (%)")
    if fjl_p_seg.any():
        ax3.fill_between(ts, 0, np.nanmax(seg["calciner_o2"]) * 1.05, where=fjl_p_seg, color="#ff7f0e", alpha=0.14, label="检测到反吹/异常区间")
    ax3.set_ylim(-0.3, min(14.0, max(7.0, float(np.nanpercentile(seg["calciner_o2"], 99.5)) * 1.1)))
    ax3.set_ylabel("O2 含量 (%)")
    ax3.grid(True, alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.85)

    ax4 = fig.add_subplot(gs[3, 0], sharex=ax1)
    co_seg = np.clip(seg["calciner_co"].ffill().bfill().to_numpy(), 0.0, 25000.0)
    ax4.plot(ts, co_seg, color="#8c564b", lw=1.5, label="分解炉出口 CO (ppm)")
    ax4.axhline(1000, color="#e377c2", ls="--", lw=0.9, label="1000 ppm 不完全燃烧警戒线")
    ax4.set_yscale("symlog", linthresh=300)
    ax4.set_ylim(bottom=0.0)
    ax4.set_ylabel("CO (ppm, symlog)")
    ax4.set_xlabel("时间（北京时间）")
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax4.grid(True, alpha=0.25)
    ax4.legend(loc="upper right", fontsize=8.5, framealpha=0.85)
    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    plt.setp(ax3.get_xticklabels(), visible=False)

    # 右列：超前/滞后互相关 CCF 图（上：对原始温度 T(t)；下：对纯热扰动 d(t)）
    ax_ccf1 = fig.add_subplot(gs[0:2, 1])
    ax_ccf2 = fig.add_subplot(gs[2:4, 1], sharex=ax_ccf1)
    plot_items = [
        ("calciner_o2_clean", "炉出口 O2 (清洗)", "#ff7f0e", "-", 2.0),
        ("c1_o2_clean", "C1 出口 O2 (清洗)", "#1f77b4", "-", 1.8),
        ("calciner_log_co", "炉出口 log(1+CO)", "#8c564b", "-", 1.8),
        ("o2_diff_c1_minus_fjl", "氧差 (C1 - 炉出口)", "#17becf", "--", 1.3),
        ("ref_ladder_med", "[参考] 阶梯炉中位温", "#2ca02c", ":", 1.5),
    ]
    for ax_c, tkey, title in [
        (ax_ccf1, "raw_temp", "CCF：各测点 vs 原始温度 T(t+lag)"),
        (ax_ccf2, "pure_disturb", "CCF：各测点 vs 纯热扰动 d(t+lag)"),
    ]:
        ax_c.axvline(0.0, color="black", lw=1.0, ls="--", alpha=0.7)
        ax_c.axhline(0.0, color="gray", lw=0.8, alpha=0.6)
        ax_c.axvspan(0.0, 15.0, color="#2ca02c", alpha=0.06)
        ax_c.axvspan(-15.0, 0.0, color="#d62728", alpha=0.05)
        for skey, sname, col, ls, lw in plot_items:
            lags, cs = ccf_curves_recent[tkey][skey]
            st = ccf_recent["targets"][tkey][skey]
            ax_c.plot(lags, cs, color=col, ls=ls, lw=lw, label=f"{sname} (峰 {st['peak_lag_min']:+.1f}m, r={st['peak_corr']:+.2f})")
        ax_c.set_title(title, fontsize=10.5, fontweight="bold")
        ax_c.set_ylabel("相关系数 r")
        ax_c.set_xlim(-15, 15)
        ax_c.grid(True, alpha=0.25)
        ax_c.legend(loc="lower left", fontsize=7.5, framealpha=0.88)
        ax_c.text(7.5, ax_c.get_ylim()[1] * 0.88, "← 滞后 | 超前预警 →", ha="center", fontsize=8, color="#333333")
    ax_ccf2.set_xlabel("滞后时间 lag (分钟)  [lag > 0 表示测点超前于温度/热扰动]")

    out_path = OUT_DIR / "o2_co_physics_and_ccf.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def fetch_recent_v9_extra_15s(start_str: str, end_str: str, full_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """补充拉取近期 8 天回放 V9 所需的其余测点（分料阀/窑电流/分解炉压力/SP/全量阶梯炉热电偶）。"""
    cache_path = OUT_DIR / "cache_recent_v9extra_15s.csv"
    if cache_path.exists():
        print(f"[Cache Hit] {cache_path}", flush=True)
        return pd.read_csv(cache_path, parse_dates=["time"]).set_index("time").sort_index().reindex(full_idx)

    extra_tags = {
        "c5b_valve": "AO441DA5BS01_1.VALUE",
        "kiln_current": "AIF50MT1I.PV",
        "decompose_press": "441PR01P01.PV",
        "decompose_temp_sp": "APC_WMC_SP.VALUE",
        "wmc_low_limit": "APC_WMC_MVL.VALUE",
        "wmc_high_limit": "APC_WMC_MVH.VALUE",
        "ladder_t1": "AI_631SB01_T01.PV",
        "ladder_t6": "AI_631SB01_T06.PV",
        "ladder_t9": "AI_631SB01_T09.PV",
        "ladder_t10": "AI_631SB01_T10.PV",
    }
    print(f"[Fetch V9 Extra] {start_str} -> {end_str} ...", flush=True)
    client = get_company_client("兴业")
    t_start, t_end = pd.Timestamp(start_str), pd.Timestamp(end_str)
    cols_out: dict[str, pd.Series] = {}
    for col, tag in extra_tags.items():
        parts = []
        cur = t_start
        while cur < t_end:
            nxt = min(cur + pd.Timedelta(days=4), t_end)
            dfc = get_data(tag, col, cur.strftime("%Y-%m-%d %H:%M:%S"), nxt.strftime("%Y-%m-%d %H:%M:%S"), client=client, interval=15)
            if not dfc.empty:
                idx = pd.to_datetime(dfc.index)
                if idx.tz is not None:
                    idx = idx.tz_convert("Asia/Shanghai").tz_localize(None)
                parts.append(pd.Series(dfc.iloc[:, 0].to_numpy(dtype=np.float64), index=idx, name=col))
            cur = nxt
        if parts:
            s_all = pd.concat(parts)
            s_all = s_all[~s_all.index.duplicated(keep="last")].sort_index()
            cols_out[col] = s_all.reindex(full_idx)
        else:
            cols_out[col] = pd.Series(np.nan, index=full_idx, name=col)
    df_ex = pd.DataFrame(cols_out, index=full_idx)
    df_ex.index.name = "time"
    df_ex.to_csv(cache_path)
    return df_ex


def run_recent_v9_zeroshot_residual_test(df_recent: pd.DataFrame) -> dict:
    """在 2026-11-22 ~ 11-29 高 CO 强波动工况上零样本回放 V9 基线模型（仅训练至 10-01，100% 未见过），
    检验新增 3 个气体测点在当前现场高 CO 强波动工况下对 V9 实际闭环残差的增量预测价值！"""
    import torch
    sys.path.insert(0, str(ROOT / "model_1116"))
    from control_forecast import (
        ForecastConfig,
        aggregate_healthy_ladder_temps,
        build_coal_features,
        build_exogenous_and_balance_features_v8,
        build_temp_features_v8,
        coal_recent_stats,
    )
    from exp_route_c_multi_scenario import RouteCMultiScenarioForecaster
    from loss_and_metrics import simulate_known_closed_loop_rollout_torch

    df_ex = fetch_recent_v9_extra_15s("2026-11-22 00:00:00", "2026-11-29 23:59:59", df_recent.index)
    df = pd.concat([df_recent, df_ex], axis=1)

    # 加载仅训练至 2026-10-01 的历史 V9 锁模基线权重（确保 Nov 22-29 是 100% 严格零样本盲测）
    meta_v9 = {
        "temperature_scale_c": 50.0,
        "coal_mean_tph": 10.529467582702637,
        "coal_scale_tph": 5.303619384765625,
        "heat_balance_beta": (9.086435483670037, 0.028976260005033932, -0.6747474070366711),
    }
    cfg = ForecastConfig(
        history_steps=240, horizon_steps=60, dt_seconds=15.0,
        d_model=96, n_heads=4, n_layers=2, origin_ramp_steps=3.0, **meta_v9,
    )
    ckpt = torch.load(ROOT / "model_1116/sa208_control_forecast_v9/best.pt", map_location="cpu", weights_only=False)
    model = RouteCMultiScenarioForecaster(cfg, n_scenarios=5)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    # 读取与历史 V9 一致的 ctrl_params
    v9_val_metrics = json.loads((ROOT / "model_1116/sa208_control_forecast_v9/validation_metrics.json").read_text(encoding="utf-8"))
    ctrl_params = v9_val_metrics["closed_loop_sim_validation"]["ctrl_params"]

    temp = df["decompose_temp"].ffill().bfill().to_numpy(np.float32)
    coal = df["feed_actual"].ffill().bfill().to_numpy(np.float32)
    sat = df["sat_temp"].ffill().bfill().to_numpy(np.float32)
    sp = np.clip(df["decompose_temp_sp"].ffill().bfill().fillna(900.0).to_numpy(np.float32), 750.0, 1050.0)
    u_min = np.clip(df["wmc_low_limit"].ffill().bfill().fillna(2.0).to_numpy(np.float32), 0.0, 28.0)
    u_max = np.maximum(np.clip(df["wmc_high_limit"].ffill().bfill().fillna(24.0).to_numpy(np.float32), 0.5, 28.0), u_min + 0.5)
    tc_cols = ["ladder_t1", "ladder_t5", "ladder_t6", "ladder_t7", "ladder_t8", "ladder_t9", "ladder_t10"]
    tc_mat = np.column_stack([df[c].ffill().bfill().fillna(850.0).to_numpy(np.float32) for c in tc_cols])
    l_med, l_hot, _ = aggregate_healthy_ladder_temps(tc_mat)
    exog_raw = np.column_stack([
        df["kiln_feed"].ffill().bfill().to_numpy(np.float32),
        df["alt_fuel"].ffill().bfill().to_numpy(np.float32),
        df["c5b_valve"].ffill().bfill().fillna(50.0).to_numpy(np.float32),
        sat,
        df["kiln_current"].ffill().bfill().fillna(750.0).to_numpy(np.float32),
        df["decompose_press"].ffill().bfill().fillna(-900.0).to_numpy(np.float32),
        df["ladder_pressure"].ffill().bfill().fillna(-300.0).to_numpy(np.float32),
        l_med,
        l_hot,
    ]).astype(np.float32)

    valid = (temp > 800.0) & (sat > 800.0)
    bad_prefix = np.r_[0, np.cumsum(~valid)]
    origins = np.arange(239, len(df) - 61, 16, dtype=np.int64)
    keep = (bad_prefix[origins + 61] - bad_prefix[origins - 239]) == 0
    origins = origins[keep]

    c1_clean, c1_purge = causal_clean_o2(df["c1_o2"].to_numpy())
    fjl_clean, fjl_purge = causal_clean_o2(df["calciner_o2"].to_numpy())
    co_raw = np.clip(df["calciner_co"].ffill().bfill().to_numpy(dtype=np.float64), 0.0, 25000.0)

    # 批量前向推理 + 闭环仿真
    bsz = 128
    truth_list, cl_list, oracle_list = [], [], []
    feat_groups: dict[str, list[np.ndarray]] = {"c1_o2_only": [], "calciner_o2_only": [], "calciner_co_only": [], "all_3_gas": []}
    raw_cur_co, raw_cur_fjl_o2 = [], []
    with torch.inference_mode():
        for s0 in range(0, len(origins), bsz):
            batch_o = origins[s0 : s0 + bsz]
            th_b, uh_b, ex_b, se_b, cm_b, cs_b = [], [], [], [], [], []
            ct_b, cc_b, csp_b, fc_b, spf_b, umin_b, umax_b = [], [], [], [], [], [], []
            pe_b, pde_b, pdu_b, yt_b = [], [], [], []
            for o in batch_o:
                t_h = temp[o - 239 : o + 1]
                u_h = coal[o - 239 : o + 1]
                sp_h = sp[o - 239 : o + 1]
                ex_h = exog_raw[o - 239 : o + 1]
                th_b.append(build_temp_features_v8(t_h, sp_h, cfg))
                uh_b.append(build_coal_features(u_h, cfg))
                ef, sf = build_exogenous_and_balance_features_v8(ex_h, u_h, t_h, sp_h, cfg)
                ex_b.append(ef)
                se_b.append(sf)
                cm, cs = coal_recent_stats(u_h, cfg)
                cm_b.append(cm)
                cs_b.append(cs)
                ct_b.append(temp[o])
                cc_b.append(coal[o])
                csp_b.append(sp[o])
                fc_b.append(coal[o + 1 : o + 61])
                spf_b.append(sp[o + 1 : o + 61])
                umin_b.append(u_min[o])
                umax_b.append(u_max[o])
                pe = float(temp[o] - sp[o])
                pe_prev = float(temp[o - 1] - sp[o - 1])
                pe_b.append(pe)
                pde_b.append(pe - pe_prev)
                pdu_b.append(float(coal[o] - coal[o - 1]))
                yt_b.append(temp[o + 1 : o + 61] - temp[o])

                fg = build_o2_co_window_features(c1_clean, fjl_clean, co_raw, c1_purge, fjl_purge, int(o))
                for k, v in fg.items():
                    feat_groups[k].append(v)
                raw_cur_co.append(co_raw[o])
                raw_cur_fjl_o2.append(fjl_clean[o])

            out = model(
                torch.from_numpy(np.stack(th_b)),
                torch.from_numpy(np.stack(uh_b)),
                torch.tensor(cc_b, dtype=torch.float32),
                torch.from_numpy(np.stack(fc_b)),
                torch.tensor(cm_b, dtype=torch.float32),
                torch.tensor(cs_b, dtype=torch.float32),
                exog_hist=torch.from_numpy(np.stack(ex_b)),
                state_extra=torch.from_numpy(np.stack(se_b)),
                detach_forced=True,
                current_temp=torch.tensor(ct_b, dtype=torch.float32),
                current_sp=torch.tensor(csp_b, dtype=torch.float32),
            )
            sim_t, _ = simulate_known_closed_loop_rollout_torch(
                out["free_delta_c"],
                out["step_response_full"],
                torch.tensor(ct_b, dtype=torch.float32),
                torch.tensor(cc_b, dtype=torch.float32),
                torch.from_numpy(np.stack(spf_b)),
                ctrl_params=ctrl_params,
                dt_s=15.0,
                prev_error=torch.tensor(pe_b, dtype=torch.float32),
                prev_de=torch.tensor(pde_b, dtype=torch.float32),
                prev_du=torch.tensor(pdu_b, dtype=torch.float32),
                u_min=torch.tensor(umin_b, dtype=torch.float32),
                u_max=torch.tensor(umax_b, dtype=torch.float32),
            )
            truth_list.append(np.stack(yt_b).astype(np.float64))
            cl_list.append(sim_t.numpy().astype(np.float64))
            oracle_list.append(out["temperature_delta_c"].numpy().astype(np.float64))

    truth = np.vstack(truth_list)
    sim_cl = np.vstack(cl_list)
    pred_oracle = np.vstack(oracle_list)
    e_cl = truth - sim_cl
    e_oracle = truth - pred_oracle
    raw_cur_co = np.asarray(raw_cur_co)
    raw_cur_fjl_o2 = np.asarray(raw_cur_fjl_o2)
    X_map = {k: np.vstack(v) for k, v in feat_groups.items()}

    n = len(origins)
    n_folds, embargo = 5, 30
    fold_size = n // n_folds
    horizons = {"1m": 3, "3m": 11, "5m": 19, "10m": 39, "15m": 59}
    h_weights = np.linspace(0.5, 1.5, 60)
    h_weights = h_weights / h_weights.mean()

    res: dict = {
        "aligned_recent_windows": int(n),
        "baseline_v9_cl_w_rmse": round(float(np.sqrt(np.mean((e_cl ** 2) * h_weights[None, :]))), 4),
        "baseline_v9_cl_rmse_by_h": {h: round(float(np.sqrt(np.mean(e_cl[:, i] ** 2))), 4) for h, i in horizons.items()},
        "probe_results_cl_residual": {},
        "probe_results_oracle_residual": {},
        "regime_residual_diagnostics": {},
    }
    for target_name, E_mat in [("cl_residual", e_cl), ("oracle_residual", e_oracle)]:
        out_block = {}
        for gname, X in X_map.items():
            pred_ridge_60 = np.zeros_like(E_mat)
            pred_gbr_h = {hname: np.zeros(n) for hname in horizons}
            for f in range(n_folds):
                te_s = f * fold_size
                te_e = (f + 1) * fold_size if f < n_folds - 1 else n
                tr_mask = np.ones(n, dtype=bool)
                tr_mask[max(0, te_s - embargo) : min(n, te_e + embargo)] = False
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X[tr_mask])
                X_te = scaler.transform(X[te_s:te_e])
                reg = Ridge(alpha=500.0)
                reg.fit(X_tr, E_mat[tr_mask])
                pred_ridge_60[te_s:te_e] = reg.predict(X_te)
                for hname, hidx in horizons.items():
                    gbr = HistGradientBoostingRegressor(
                        max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=60, l2_regularization=20.0, random_state=42
                    )
                    gbr.fit(X_tr, E_mat[tr_mask, hidx])
                    pred_gbr_h[hname][te_s:te_e] = gbr.predict(X_te)
            base_w = float(np.sqrt(np.mean((E_mat ** 2) * h_weights[None, :])))
            new_w = float(np.sqrt(np.mean(((E_mat - pred_ridge_60) ** 2) * h_weights[None, :])))
            per_h = {}
            for hname, hidx in horizons.items():
                y_e = E_mat[:, hidx]
                base_r = float(np.sqrt(np.mean(y_e ** 2)))
                ridge_r = float(np.sqrt(np.mean((y_e - pred_ridge_60[:, hidx]) ** 2)))
                gbr_r = float(np.sqrt(np.mean((y_e - pred_gbr_h[hname]) ** 2)))
                per_h[hname] = {
                    "base_rmse": round(base_r, 4),
                    "ridge_rmse": round(ridge_r, 4),
                    "ridge_delta_rmse": round(ridge_r - base_r, 4),
                    "ridge_r2": round(1.0 - (ridge_r ** 2) / (base_r ** 2), 4),
                    "gbr_rmse": round(gbr_r, 4),
                    "gbr_delta_rmse": round(gbr_r - base_r, 4),
                    "gbr_r2": round(1.0 - (gbr_r ** 2) / (base_r ** 2), 4),
                }
            out_block[gname] = {
                "base_w_rmse": round(base_w, 4),
                "ridge_w_rmse": round(new_w, 4),
                "ridge_delta_w_rmse": round(new_w - base_w, 4),
                "per_horizon": per_h,
            }
        res[f"probe_results_{target_name}"] = out_block

    regimes = {
        "CO < 300 ppm": raw_cur_co < 300.0,
        "300 <= CO < 1500 ppm": (raw_cur_co >= 300.0) & (raw_cur_co < 1500.0),
        "CO >= 1500 ppm (强还原/未燃尽)": raw_cur_co >= 1500.0,
        "炉出口 O2 < 1.0% (严重缺氧)": raw_cur_fjl_o2 < 1.0,
        "炉出口 O2 1.0~2.5% (正常)": (raw_cur_fjl_o2 >= 1.0) & (raw_cur_fjl_o2 <= 2.5),
        "炉出口 O2 > 2.5% (富氧)": raw_cur_fjl_o2 > 2.5,
    }
    for rname, rmask in regimes.items():
        if rmask.sum() < 20:
            continue
        res["regime_residual_diagnostics"][rname] = {
            "count": int(rmask.sum()),
            "frac": round(float(rmask.mean()), 4),
            "cl_w_rmse": round(float(np.sqrt(np.mean((e_cl[rmask] ** 2) * h_weights[None, :]))), 3),
            "mean_bias_3m_c": round(float(np.mean(e_cl[rmask, 11])), 3),
            "mean_bias_5m_c": round(float(np.mean(e_cl[rmask, 19])), 3),
            "mean_bias_10m_c": round(float(np.mean(e_cl[rmask, 39])), 3),
            "mean_bias_15m_c": round(float(np.mean(e_cl[rmask, 59])), 3),
        }
    return res


def plot_residual_probe_summary(res_dev: dict, res_recent: dict) -> Path:
    """绘制 Dev（10月温和CO）与近期（11月高CO强波动）双工况 V9 残差增量预测对比图。"""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=150)
    horizons = ["1m", "3m", "5m", "10m", "15m"]
    x = np.arange(len(horizons))
    groups = [
        ("c1_o2_only", "仅 C1 出口 O2", "#1f77b4"),
        ("calciner_o2_only", "仅炉出口 O2", "#ff7f0e"),
        ("calciner_co_only", "仅炉出口 CO", "#8c564b"),
        ("all_3_gas", "3 测点联合 (Ridge)", "#2ca02c"),
    ]

    for row_idx, (res, rlabel) in enumerate([
        (res_dev, "10月 Dev 集（温和 CO，n=3,302）"),
        (res_recent, f"11月 22-29 日近期工况（高 CO 强波动，n={res_recent['aligned_recent_windows']}）"),
    ]):
        probe = res["probe_results_cl_residual"]
        ax = axes[row_idx, 0]
        for gkey, glabel, col in groups:
            vals = [probe[gkey]["per_horizon"][h]["ridge_delta_rmse"] for h in horizons]
            ax.plot(x, vals, marker="o", lw=1.8, color=col, label=glabel)
        vals_gbr = [probe["all_3_gas"]["per_horizon"][h]["gbr_delta_rmse"] for h in horizons]
        ax.plot(x, vals_gbr, marker="s", lw=1.8, ls="--", color="#d62728", label="3 测点联合 (GBR非线性)")
        ax.axhline(0.0, color="black", lw=1.0, ls="--")
        ax.set_xticks(x, [f"+{h}" for h in horizons])
        ax.set_ylabel("ΔRMSE (℃)（越负改善越大）")
        ax.set_title(f"{rlabel}\nV9 闭环残差增量修正 ΔRMSE", fontsize=10.0, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.8, loc="best")

        ax = axes[row_idx, 1]
        width = 0.18
        for idx, (gkey, glabel, col) in enumerate(groups):
            r2s = [probe[gkey]["per_horizon"][h]["ridge_r2"] * 100.0 for h in horizons]
            ax.bar(x + (idx - 1.5) * width, r2s, width=width, color=col, alpha=0.85, label=glabel)
        ax.axhline(0.0, color="black", lw=0.9)
        ax.set_xticks(x, [f"+{h}" for h in horizons])
        ax.set_ylabel("Out-of-Sample R^2 (%)")
        ax.set_title(f"{rlabel}\n对 V9 闭环残差的独立解释力 (%)", fontsize=10.0, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=7.8, loc="best")

        ax = axes[row_idx, 2]
        reg = res["regime_residual_diagnostics"]
        rnames = list(reg.keys())
        b3 = [reg[r]["mean_bias_3m_c"] for r in rnames]
        b5 = [reg[r]["mean_bias_5m_c"] for r in rnames]
        b10 = [reg[r]["mean_bias_10m_c"] for r in rnames]
        y_pos = np.arange(len(rnames))
        ax.barh(y_pos - 0.24, b3, height=0.22, color="#2ca02c", alpha=0.85, label="+3m 残差均值")
        ax.barh(y_pos, b5, height=0.22, color="#1f77b4", alpha=0.85, label="+5m 残差均值")
        ax.barh(y_pos + 0.24, b10, height=0.22, color="#ff7f0e", alpha=0.85, label="+10m 残差均值")
        ax.axvline(0.0, color="black", lw=1.0, ls="--")
        ax.set_yticks(y_pos, [f"{r.split(' (')[0]}\n(n={reg[r]['count']})" for r in rnames], fontsize=7.8)
        ax.set_xlabel("mean(T_true - T_V9) (℃)（正=V9低估）")
        ax.set_title(f"{rlabel}\n不同 CO/O2 燃烧态下 V9 系统偏差", fontsize=10.0, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.25)
        ax.legend(fontsize=7.8, loc="best")

    fig.tight_layout()
    out_path = OUT_DIR / "o2_co_v9_residual_probe.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    df_dev = fetch_period_15s("dev_oct01_15", "2026-09-30 22:00:00", "2026-10-15 01:00:00", chunk_days=4)
    df_recent = fetch_period_15s("recent_nov22_29", "2026-11-22 00:00:00", "2026-11-29 23:59:59", chunk_days=4)

    qa_dev = audit_data_quality(df_dev, "Oct_Dev_20261001_1015")
    qa_recent = audit_data_quality(df_recent, "Nov_Recent_20261122_1129")

    ccf_dev, _ = run_ccf_analysis(df_dev, "Oct_Dev_20261001_1015")
    ccf_recent, ccf_curves_recent = run_ccf_analysis(df_recent, "Nov_Recent_20261122_1129")

    res_probe_dev = run_v9_residual_increment_test(df_dev)
    res_probe_recent = run_recent_v9_zeroshot_residual_test(df_recent)

    fig1 = plot_real_case_and_ccf(df_recent, ccf_recent, ccf_curves_recent)
    fig2 = plot_residual_probe_summary(res_probe_dev, res_probe_recent)

    full_report = {
        "data_quality": {"dev": qa_dev, "recent": qa_recent},
        "ccf_lead_lag": {"dev": ccf_dev, "recent": ccf_recent},
        "v9_dev_residual_increment_test": res_probe_dev,
        "v9_recent_zeroshot_residual_increment_test": res_probe_recent,
        "figures": {"physics_and_ccf": str(fig1), "residual_probe": str(fig2)},
    }
    out_json = OUT_DIR / "o2_co_analysis_report.json"
    out_json.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== DONE ===", flush=True)
    print(f"Report JSON: {out_json}", flush=True)
    print(f"Fig 1: {fig1}", flush=True)
    print(f"Fig 2: {fig2}", flush=True)


if __name__ == "__main__":
    main()
