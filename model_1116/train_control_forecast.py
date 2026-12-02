#!/usr/bin/env python3
"""控制导向分解炉温度轨迹预测（V8）：多变量抗断偶加载、可微闭环联合训练与三标尺评估流水线。

=============================================================================
文件章节导览
=============================================================================
- Section 1: 5s->15s 严格时间轴校验、抗断偶阶梯炉因果聚合 (`aggregate_healthy_ladder_temps`)、
             Train/Dev/Blind 三段隔离切分 (`load_data`)、纯物料/燃料稳态热平衡拟合、
             `feed_actual` 控制器标定、跳变前锚定 SP 阶跃抽取 (`extract_sp_step_origins`) 与数据集
- Section 2: 三标尺 + 分位数覆盖正交评估器 (`evaluate`)
- Section 3: V8 可微闭环 Step A + 闭环简约型联合 (T, u) GMM-IV Step B 训练流水线 (`train_one_fold`)

安全边界：离线只读 CSV，不访问 IOT、不下发动作；
Blind Test (2026-10-15 ~ 2026-10-30) 严禁参与任何超参调节或早停选优，仅作锁模后一次性评估。
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from control_forecast import (
    ControlOrientedForecaster,
    ForecastConfig,
    LADDER_HOT_TC_COLS,
    aggregate_healthy_ladder_temps,
    build_exogenous_and_balance_features_v8,
    causal_clean_o2,
    causal_clean_o2_hysteresis,
    clip_exogenous_matrix_v8,
    fit_steady_state_heat_balance,
)
from loss_and_metrics import (
    ConditionalGMMIVLoss,
    V8TrajectoryLoss,
    base_metrics,
    calibrate_controller_scale,
    evaluate_controller_fit,
    evaluate_sp_step_subset,
    kpi_metrics,
    pinball_quantile_loss,
    quantile_coverage_metrics,
    simulate_known_closed_loop_rollout,
    simulate_known_closed_loop_rollout_torch,
    virtual_step_check,
)

# 训练集 / 开发验证集 / 零触碰盲测集时间边界（中间各预留 60min 隔离带防止历史窗口重叠）
CUT = pd.Timestamp("2026-10-01 00:00:00")
VAL_END = pd.Timestamp("2026-10-15 00:00:00")
BLIND_END = pd.Timestamp("2026-10-30 00:00:00")
SEED = 20261116
C_TEMP_V8, C_COAL, C_EXOG_V8 = 5, 5, 26


# ===========================================================================
# Section 1: 数据加载、因果清洗、SP 阶跃抽取与高速滑动窗口数据集
# ===========================================================================

class WindowDataset(Dataset):
    """V8 高速滑动窗口数据集（5 通道温度+温偏 / 5 通道尾煤 / 26 通道外生热平衡 / 5 维负荷态）。"""

    def __init__(
        self,
        temp: np.ndarray,
        coal: np.ndarray,
        times: pd.DatetimeIndex,
        origins: np.ndarray,
        config: ForecastConfig,
        exog_raw: np.ndarray | None = None,
        sp_arr: np.ndarray | None = None,
        auto_arr: np.ndarray | None = None,
        u_min_arr: np.ndarray | None = None,
        u_max_arr: np.ndarray | None = None,
        subsample: int | None = None,
    ):
        self.temp = np.asarray(temp, dtype=np.float32)
        self.coal = np.asarray(coal, dtype=np.float32)
        self.times = times
        self.config = config
        self.origins = origins[::subsample] if subsample else origins

        self.exog_clipped = (
            clip_exogenous_matrix_v8(exog_raw) if exog_raw is not None else None
        )
        self.sp = (
            np.nan_to_num(
                np.asarray(sp_arr, dtype=np.float32), nan=900.0, posinf=1050.0, neginf=750.0
            )
            if sp_arr is not None
            else np.full_like(self.temp, 900.0)
        )
        self.auto = (
            np.nan_to_num(np.asarray(auto_arr, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
            if auto_arr is not None
            else np.ones_like(self.temp)
        )
        self.u_min_arr = (
            np.asarray(u_min_arr, dtype=np.float32)
            if u_min_arr is not None
            else np.full_like(self.temp, float(config.u_min_tph))
        )
        self.u_max_arr = (
            np.asarray(u_max_arr, dtype=np.float32)
            if u_max_arr is not None
            else np.full_like(self.temp, float(config.u_max_tph))
        )

        # 全局预计算差分与前缀和，确保 __getitem__ 以 O(L) 完成切片且严格因果隔离
        inv_t_scale = 1.0 / max(config.temperature_scale_c, 1.0)
        inv_diff_scale = 1.0 / 10.0
        self._t_scaled = self.temp * inv_t_scale
        self._dt1 = np.zeros_like(self.temp)
        self._dt1[1:] = np.clip(np.diff(self.temp) * inv_diff_scale, -5.0, 5.0)
        err_all = self.temp - self.sp
        self._t_sp = np.clip(err_all * inv_t_scale, -6.0, 6.0)
        self._dt_sp = np.zeros_like(self.temp)
        self._dt_sp[1:] = np.clip(np.diff(err_all) * inv_diff_scale, -5.0, 5.0)

        inv_u_scale = 1.0 / config.coal_scale_tph
        self._uf = (self.coal - config.coal_mean_tph) * inv_u_scale
        self._pulse = np.zeros_like(self.coal)
        self._pulse[1:] = np.clip(np.diff(self.coal) * inv_u_scale, -5.0, 5.0)
        coal_for_prefix = np.nan_to_num(self.coal, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float64
        )
        self._coal_cs = np.r_[0.0, np.cumsum(coal_for_prefix, dtype=np.float64)]
        self._coal_cs2 = np.r_[0.0, np.cumsum(coal_for_prefix ** 2)]
        self._below = self.coal < config.sat_low_tph
        self._win_pos = np.arange(config.history_steps, dtype=np.int32)
        self._win_end = np.arange(1, config.history_steps + 1, dtype=np.int64)
        self._mean_win = min(config.coal_mean_window, config.history_steps)
        self._std_win = min(config.coal_std_window, config.history_steps)
        self._mean_start = np.maximum(0, self._win_end - self._mean_win)
        self._mean_count = (self._win_end - self._mean_start).astype(np.float64)
        self._std_start = np.maximum(0, self._win_end - self._std_win)
        self._std_count = (self._win_end - self._std_start).astype(np.float64)

    def __len__(self) -> int:
        return len(self.origins)

    def _fast_temp_features(self, s_idx: int, e_idx: int) -> np.ndarray:
        """切片构造 5 通道因果温度+温偏特征 `[rel, dt1_10, t_mean_rel, (T-SP)/50, d(T-SP)/10]`（与 build_temp_features_v8 严格一致）。"""
        t_win = self._t_scaled[s_idx:e_idx]
        rel = t_win - t_win[-1]
        dt1 = self._dt1[s_idx:e_idx].copy()
        dt1[0] = 0.0

        inv_s = 1.0 / max(self.config.temperature_scale_c, 1.0)
        t_raw = self.temp[s_idx:e_idx]
        t_mean_rel = np.clip((t_raw - float(t_raw.mean())) * inv_s, -6.0, 6.0)
        t_sp = self._t_sp[s_idx:e_idx]
        dt_sp = self._dt_sp[s_idx:e_idx].copy()
        dt_sp[0] = 0.0
        return np.stack([rel, dt1, t_mean_rel, t_sp, dt_sp], axis=-1).astype(np.float32)

    def _fast_coal_features(self, s_idx: int, e_idx: int) -> np.ndarray:
        """基于前缀和在 O(L) 内构造 5 通道因果尾煤特征 `[uf, pulse, mean_30m, std_5m, sat]`。"""
        cfg = self.config
        inv_u_scale = 1.0 / cfg.coal_scale_tph
        uf = self._uf[s_idx:e_idx]
        pulse = self._pulse[s_idx:e_idx].copy()
        pulse[0] = 0.0

        cs_win = self._coal_cs[s_idx : e_idx + 1] - self._coal_cs[s_idx]
        cs2_win = self._coal_cs2[s_idx : e_idx + 1] - self._coal_cs2[s_idx]

        mean_x = (cs_win[self._win_end] - cs_win[self._mean_start]) / self._mean_count
        mean_feat = ((mean_x.astype(np.float32) - cfg.coal_mean_tph) * inv_u_scale).astype(
            np.float32
        )

        std_mean = (cs_win[self._win_end] - cs_win[self._std_start]) / self._std_count
        std_var = np.maximum(
            (cs2_win[self._win_end] - cs2_win[self._std_start]) / self._std_count - std_mean ** 2,
            0.0,
        )
        std_feat = (np.maximum(np.sqrt(std_var).astype(np.float32), 1e-4) * inv_u_scale).astype(
            np.float32
        )

        below_win = self._below[s_idx:e_idx]
        last_reset = np.maximum.accumulate(np.where(~below_win, self._win_pos, -1))
        run = np.where(below_win, self._win_pos - last_reset, 0)
        sat = np.minimum(run, cfg.sat_low_max_steps).astype(np.float32) / cfg.sat_low_max_steps
        return np.stack([uf, pulse, mean_feat, std_feat, sat], axis=-1)

    def _fast_exog_features(
        self, s_idx: int, e_idx: int, u_hist: np.ndarray, t_hist: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """构造 V8 26 维外生热平衡流 `[L, 26]` 与 5 维慢变负荷态 `state_extra` `[5]`。"""
        if self.exog_clipped is None or not self.config.use_exogenous:
            return (
                np.zeros((self.config.history_steps, self.config.exog_channels), dtype=np.float32),
                np.zeros((self.config.state_extra_dim,), dtype=np.float32),
            )
        return build_exogenous_and_balance_features_v8(
            self.exog_clipped[s_idx:e_idx],
            u_hist,
            t_hist,
            self.sp[s_idx:e_idx],
            self.config,
        )

    def _slice_sample(self, i: int) -> dict[str, torch.Tensor]:
        """统一抽取原点 `i` 的历史输入、未来真值及控制器递推初值。"""
        cfg = self.config
        s_idx = i - cfg.history_steps + 1
        e_idx = i + 1
        fut_slice = slice(i + 1, i + cfg.horizon_steps + 1)

        th = self._fast_temp_features(s_idx, e_idx)
        uh = self._fast_coal_features(s_idx, e_idx)
        u_hist = self.coal[s_idx:e_idx]
        t_hist = self.temp[s_idx:e_idx]
        ex_hist, st_extra = self._fast_exog_features(s_idx, e_idx, u_hist, t_hist)

        inv_u_scale = 1.0 / cfg.coal_scale_tph
        m = float((u_hist[-12:].mean() - cfg.coal_mean_tph) * inv_u_scale)
        s = float(u_hist[-cfg.coal_std_window :].std() * inv_u_scale)

        e_cur = float(self.temp[i] - self.sp[i])
        e_prev = float(self.temp[i - 1] - self.sp[i - 1]) if i > 0 else e_cur
        prev_de = float(e_cur - e_prev)
        prev_du = float(self.coal[i] - self.coal[i - 1]) if i > 0 else 0.0
        is_full_auto = bool(np.all(self.auto[fut_slice] > 0.5))

        item = {
            "th": torch.from_numpy(th),
            "uh": torch.from_numpy(uh),
            "exog_h": torch.from_numpy(ex_hist),
            "state_extra": torch.from_numpy(st_extra),
            "cur_t": torch.tensor(self.temp[i], dtype=torch.float32),
            "cur_sp": torch.tensor(self.sp[i], dtype=torch.float32),
            "cur_u": torch.tensor(self.coal[i], dtype=torch.float32),
            "fut_t": torch.from_numpy(self.temp[fut_slice]),
            "fut_u": torch.from_numpy(self.coal[fut_slice]),
            "fut_sp": torch.from_numpy(self.sp[fut_slice]),
            "m": torch.tensor(m, dtype=torch.float32),
            "s": torch.tensor(s, dtype=torch.float32),
            "prev_err": torch.tensor(e_cur, dtype=torch.float32),
            "prev_de": torch.tensor(prev_de, dtype=torch.float32),
            "prev_du": torch.tensor(prev_du, dtype=torch.float32),
            "is_full_auto": torch.tensor(1.0 if is_full_auto else 0.0, dtype=torch.float32),
            "u_min": torch.tensor(float(self.u_min_arr[i]), dtype=torch.float32),
            "u_max": torch.tensor(float(self.u_max_arr[i]), dtype=torch.float32),
            "ts": torch.tensor(self.times[i].value, dtype=torch.int64),
        }
        if self.exog_clipped is not None and self.exog_clipped.shape[1] >= 13:
            # 未来 15min 真实 C1_O2 相对变化（单位 %）与非反吹有效位，仅供训练期多任务辅助监督使用（推理零依赖）
            c1_fut_delta = np.clip(
                self.exog_clipped[fut_slice, 9] - self.exog_clipped[i, 9], -6.0, 6.0
            ).astype(np.float32)
            c1_fut_valid = (
                1.0 - np.clip(self.exog_clipped[fut_slice, 12], 0.0, 1.0)
            ).astype(np.float32)
            if self.exog_clipped[i, 12] > 0.5:
                c1_fut_valid[:] = 0.0
            item["fut_c1_o2_delta"] = torch.from_numpy(c1_fut_delta)
            item["fut_c1_o2_valid"] = torch.from_numpy(c1_fut_valid)
        return item

    def __getitem__(self, j: int) -> dict[str, torch.Tensor]:
        return self._slice_sample(int(self.origins[j]))


class SPStepDataset(WindowDataset):
    """设定值阶跃（SP-Step）条件工具变量专用数据集：在 `WindowDataset` 基础上
    附带 `dsp`（设定值跳变量）及 4 维条件工具变量 `instruments = ΔSP * [1, q_kf, q_af, q_c5b]`。
    """

    def __init__(
        self,
        temp: np.ndarray,
        coal: np.ndarray,
        times: pd.DatetimeIndex,
        sp_origins: np.ndarray,
        dsp_vals: np.ndarray,
        config: ForecastConfig,
        exog_raw: np.ndarray,
        sp_arr: np.ndarray,
        iv_state_stats: dict[str, tuple[float, float]],
        auto_arr: np.ndarray | None = None,
        u_min_arr: np.ndarray | None = None,
        u_max_arr: np.ndarray | None = None,
    ):
        super().__init__(
            temp=temp,
            coal=coal,
            times=times,
            origins=sp_origins,
            config=config,
            exog_raw=exog_raw,
            sp_arr=sp_arr,
            auto_arr=auto_arr,
            u_min_arr=u_min_arr,
            u_max_arr=u_max_arr,
        )
        self.dsp_vals = np.asarray(dsp_vals, dtype=np.float32)
        self.iv_state_stats = iv_state_stats

    def __getitem__(self, j: int) -> dict[str, torch.Tensor]:
        i = int(self.origins[j])
        item = self._slice_sample(i)
        dsp = float(self.dsp_vals[j])
        if self.exog_clipped is not None:
            kf = float(self.exog_clipped[i, 0])
            af = float(self.exog_clipped[i, 1])
            c5b = float(self.exog_clipped[i, 2])
            mk, sk = self.iv_state_stats["kiln_feed"]
            ma, sa = self.iv_state_stats["alt_fuel"]
            mc, sc = self.iv_state_stats["c5b_valve"]
            q_kf = float(np.clip((kf - mk) / max(sk, 1.0), -2.0, 2.0))
            q_af = float(np.clip((af - ma) / max(sa, 1.0), -2.0, 2.0))
            q_c5b = float(np.clip((c5b - mc) / max(sc, 1.0), -2.0, 2.0))
        else:
            q_kf, q_af, q_c5b = 0.0, 0.0, 0.0
        instruments = np.array([dsp, dsp * q_kf, dsp * q_af, dsp * q_c5b], dtype=np.float32)
        item["instruments"] = torch.from_numpy(instruments)
        item["dsp"] = torch.tensor(dsp, dtype=torch.float32)
        return item


def extract_sp_step_origins(
    temp: np.ndarray,
    sp: np.ndarray,
    auto: np.ndarray,
    valid: np.ndarray,
    times: pd.DatetimeIndex,
    cfg: ForecastConfig,
    min_gap: int = 20,
    strict_quiet_prior: bool = True,
    anchor_before_step: bool = True,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """抽取训练集 / 开发验证集 / 盲测集上纯净且独立的自动模式设定值阶跃事件起点。
    当 `anchor_before_step=True`（V8 默认）时，若 `SP[p]` 发生跳变，
    将样本锚点设为跳变前一拍 `origin = p - 1`，确保完整捕获首拍主动控制煤量脉冲。
    """
    dsp = np.zeros_like(sp, dtype=np.float64)
    dsp[1:] = sp[1:] - sp[:-1]
    bad_prefix = np.r_[0, np.cumsum(~valid)]
    auto_ok = auto > 0.5
    auto_bad_prefix = np.r_[0, np.cumsum(~auto_ok)]

    cand = np.where((np.abs(dsp) >= 2.0) & (np.abs(dsp) <= 40.0) & auto_ok & valid)[0]
    buckets: dict[str, tuple[list[int], list[float]]] = {
        "train": ([], []),
        "dev": ([], []),
        "blind": ([], []),
    }
    last_p = -1000
    n_len = len(temp)
    offset = 1 if anchor_before_step else 0

    for p in cand:
        origin = int(p) - offset
        if origin < cfg.history_steps - 1 or origin + cfg.horizon_steps >= n_len:
            continue
        if p - last_p < min_gap:
            continue
        if (bad_prefix[origin + cfg.horizon_steps + 1] - bad_prefix[origin - cfg.history_steps + 1]) != 0:
            continue
        if (auto_bad_prefix[origin + cfg.horizon_steps + 1] - auto_bad_prefix[max(0, origin - 4)]) != 0:
            continue
        if strict_quiet_prior:
            if np.max(np.abs(sp[p : origin + cfg.horizon_steps + 1] - sp[p])) >= 0.5:
                continue
            if abs(float(temp[p - 1]) - float(temp[max(0, p - 9)])) >= 8.0:
                continue

        t0 = times[origin]
        t1 = times[origin + cfg.horizon_steps]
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

    return {
        k: (np.array(ids, dtype=np.int64), np.array(vals, dtype=np.float32))
        for k, (ids, vals) in buckets.items()
    }


def load_data(
    csv_path: str | Path,
    stride: int,
    use_exogenous: bool = True,
    gain_low: float = 10.0,
    gain_high: float = 20.0,
    tau_low: float = 110.0,
    tau_high: float = 280.0,
    state_logit_scale: float = 1.0,
    u_min_tph: float = 2.0,
    u_max_tph: float = 28.0,
    d_model: int = 96,
    n_heads: int = 4,
    n_layers: int = 3,
    origin_ramp_steps: float = 3.0,
    full_train: bool = False,
    use_gas_features: bool = False,
    gas_feature_mode: str = "all3_dedrifted",
    split_dates: tuple[str, str, str] | None = None,
    prior_gain_c_per_tph: float = 15.0,
    prior_tau_s: float = 200.0,
    prior_delay_steps: int = 2,
) -> dict:
    """读取 5s 源 CSV 数据，重采样至 15s，执行开窑连续窗口过滤、抗断偶阶梯炉因果聚合、
    拟合纯物料/燃料稳态热平衡与 `feed_actual` 控制器参数，并提取切片及 SP 阶跃子集。

    兼容兴业单尾煤秤与鹰鹏双尾煤秤 (`feed_set_1/2`、`c5b_valve_sp`、`ladder_press`、`ladder_t06..t10`)。

    当 `full_train=True` 时（上线生产模式）：
    - 100% 全部开窑数据纳入训练集（不留 Dev/Blind 留出集）；
    - `coal_mean_tph / coal_scale_tph / heat_balance_beta / ctrl_params` 在 100% 全量开窑数据上标定；
    - 额外切出末尾 7 天窗口作为 `recent_sanity_ids`（仅用于训练后样本内健康/平滑度体检，严禁当作留出验证）。
    """
    header_cols = set(pd.read_csv(csv_path, nrows=0).columns)
    is_dual_scale = ("feed_set" not in header_cols) and (
        "feed_set_1" in header_cols and "feed_set_2" in header_cols
    )
    feed_set_cols = ["feed_set_1", "feed_set_2"] if is_dual_scale else ["feed_set"]
    c5b_col = "c5b_valve" if "c5b_valve" in header_cols else "c5b_valve_sp"
    ladder_p_col = "ladder_pressure" if "ladder_pressure" in header_cols else "ladder_press"
    if all(c in header_cols for c in LADDER_HOT_TC_COLS):
        ladder_tc_cols = list(LADDER_HOT_TC_COLS)
    else:
        ladder_tc_cols = sorted(
            c for c in header_cols if c.startswith("ladder_t") and c[8:].isdigit()
        )
        if not ladder_tc_cols:
            raise ValueError("源 CSV 缺少阶梯炉温度列 (ladder_t*)")

    cols = [
        "time",
        "decompose_temp",
        "feed_actual",
        *feed_set_cols,
        "kiln_feed",
        "alt_fuel",
        c5b_col,
        "sat_temp",
        "kiln_current",
        "decompose_press",
        "decompose_temp_sp",
        "wmc_auto_switch",
        ladder_p_col,
        *ladder_tc_cols,
    ]
    for lim_col in ("wmc_low_limit", "wmc_high_limit"):
        if lim_col in header_cols:
            cols.append(lim_col)
    if use_gas_features:
        for gas_col in ("c1_o2", "decomp_o2"):
            if gas_col not in header_cols:
                raise ValueError(f"启用 use_gas_features=True 但源 CSV 缺少列: {gas_col}")
            cols.append(gas_col)
        co_col = "decomp_co" if "decomp_co" in header_cols else ("c1_co" if "c1_co" in header_cols else None)
        if co_col is not None:
            cols.append(co_col)
    else:
        co_col = None
    frame = pd.read_csv(csv_path, usecols=cols, low_memory=False)
    source_rows = len(frame)

    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    if frame["time"].duplicated().any() or not frame["time"].is_monotonic_increasing:
        raise ValueError("时间戳重复或乱序")
    dt = frame["time"].diff().dropna()
    if not (dt == pd.Timedelta(seconds=5)).all():
        raise ValueError("源数据不是严格 5s 间隔")

    frame = frame.iloc[::3].reset_index(drop=True)
    times = pd.DatetimeIndex(frame["time"])
    temp = frame["decompose_temp"].to_numpy(np.float32)
    coal = frame["feed_actual"].to_numpy(np.float32)
    if is_dual_scale:
        feed_set = (
            frame["feed_set_1"].to_numpy(np.float32)
            + frame["feed_set_2"].to_numpy(np.float32)
        ).astype(np.float32)
    else:
        feed_set = frame["feed_set"].to_numpy(np.float32)
    sat = frame["sat_temp"].to_numpy(np.float32)
    sp = np.clip(
        frame["decompose_temp_sp"].ffill().fillna(900.0).to_numpy(np.float32),
        750.0,
        1050.0,
    )
    auto = np.nan_to_num(frame["wmc_auto_switch"].to_numpy(np.float32), nan=0.0)
    limit_scale = 2.0 if is_dual_scale else 1.0
    if "wmc_low_limit" in frame.columns:
        u_min_arr = np.clip(
            frame["wmc_low_limit"].ffill().bfill().fillna(u_min_tph / limit_scale).to_numpy(np.float32) * limit_scale,
            0.0,
            30.0,
        )
    else:
        u_min_arr = np.full_like(coal, float(u_min_tph), dtype=np.float32)
    if "wmc_high_limit" in frame.columns:
        u_max_arr = np.clip(
            frame["wmc_high_limit"].ffill().bfill().fillna(u_max_tph / limit_scale).to_numpy(np.float32) * limit_scale,
            0.5,
            30.0,
        )
    else:
        u_max_arr = np.full_like(coal, float(u_max_tph), dtype=np.float32)
    u_max_arr = np.maximum(u_max_arr, u_min_arr + 0.5).astype(np.float32)

    ladder_p = frame[ladder_p_col].to_numpy(np.float32)
    tc_mat = np.column_stack([frame[c].to_numpy(np.float32) for c in ladder_tc_cols])
    ladder_med, ladder_hot, healthy_count = aggregate_healthy_ladder_temps(tc_mat)
    exog_cols = [
        frame["kiln_feed"].to_numpy(np.float32),
        frame["alt_fuel"].to_numpy(np.float32),
        frame[c5b_col].to_numpy(np.float32),
        sat,
        frame["kiln_current"].to_numpy(np.float32),
        frame["decompose_press"].to_numpy(np.float32),
        ladder_p,
        ladder_med,
        ladder_hot,
    ]
    gas_diag: dict[str, float] = {}
    if use_gas_features:
        c1_raw_arr = frame["c1_o2"].to_numpy(np.float64)
        do2_raw_arr = frame["decomp_o2"].to_numpy(np.float64)
        # 自适应常规氧含量上界：兴业 P50~3% 保持 7.5%/8.0%；鹰鹏 P50~8.7% 自动放宽至 ~15%，防止误判正常工况为反吹
        c1_fin = c1_raw_arr[np.isfinite(c1_raw_arr) & (c1_raw_arr >= 0.0) & (c1_raw_arr < 19.5)]
        c1_med = float(np.median(c1_fin)) if len(c1_fin) > 0 else 3.0
        c1_max_norm = 15.0 if c1_med > 6.0 else 7.5
        do2_fin = do2_raw_arr[np.isfinite(do2_raw_arr) & (do2_raw_arr >= 0.0) & (do2_raw_arr < 19.5)]
        do2_med = float(np.median(do2_fin)) if len(do2_fin) > 0 else 3.0
        do2_max_norm = 12.0 if do2_med > 5.0 else 8.0

        if gas_feature_mode in ("c1_v3", "c1_v3_compact", "c1_v4_lean", "c1_v4_phys"):
            c1_o2_clean, c1_o2_mask = causal_clean_o2_hysteresis(c1_raw_arr, max_normal_o2=c1_max_norm)
            decomp_o2_clean, decomp_o2_purge = causal_clean_o2(do2_raw_arr, max_normal_o2=do2_max_norm)
            mask_col = c1_o2_mask
            c1_purge_frac = float(c1_o2_mask.mean())
        else:
            c1_o2_clean, c1_o2_purge = causal_clean_o2(c1_raw_arr, max_normal_o2=max(8.0, c1_max_norm))
            decomp_o2_clean, decomp_o2_purge = causal_clean_o2(do2_raw_arr, max_normal_o2=do2_max_norm)
            mask_col = decomp_o2_purge
            c1_purge_frac = float(c1_o2_purge.mean())
        if co_col is not None:
            decomp_co_raw = np.clip(
                np.nan_to_num(frame[co_col].to_numpy(np.float32), nan=0.0, posinf=30000.0, neginf=0.0),
                0.0,
                30000.0,
            ).astype(np.float32)
        else:
            decomp_co_raw = np.zeros_like(c1_o2_clean, dtype=np.float32)
        exog_cols.extend([c1_o2_clean, decomp_o2_clean, decomp_co_raw, mask_col])
        gas_diag = {
            "gas_feature_mode": str(gas_feature_mode),
            "c1_o2_purge_frac": round(c1_purge_frac, 5),
            "decomp_o2_purge_frac": round(float(decomp_o2_purge.mean()), 5),
        }
    exog_raw = np.column_stack(exog_cols).astype(np.float32)
    exog_clipped = clip_exogenous_matrix_v8(exog_raw)

    valid = (
        np.isfinite(temp)
        & np.isfinite(coal)
        & np.isfinite(sat)
        & (temp > 800.0)
        & (sat > 800.0)
    )

    cut_ts = pd.Timestamp(split_dates[0]) if split_dates is not None else CUT
    val_end_ts = pd.Timestamp(split_dates[1]) if split_dates is not None else VAL_END
    blind_end_ts = pd.Timestamp(split_dates[2]) if split_dates is not None else BLIND_END

    if full_train:
        train_time_mask = np.ones(len(frame), dtype=bool)
        val_time_mask = np.zeros(len(frame), dtype=bool)
        blind_time_mask = np.zeros(len(frame), dtype=bool)
        ctrl_eval_mask = np.asarray(times >= (times[-1] - pd.Timedelta(days=14)), dtype=bool)
    else:
        train_time_mask = np.asarray(times < cut_ts, dtype=bool)
        val_time_mask = np.asarray((times >= cut_ts) & (times < val_end_ts), dtype=bool)
        blind_time_mask = np.asarray((times >= val_end_ts) & (times < blind_end_ts), dtype=bool)
        ctrl_eval_mask = val_time_mask
    stat_mask = valid & train_time_mask
    if not stat_mask.any():
        stat_mask = valid

    hb_beta = fit_steady_state_heat_balance(
        exog_clipped[stat_mask, 0],
        exog_clipped[stat_mask, 1],
        coal[stat_mask],
    )
    iv_state_stats = {
        "kiln_feed": (
            float(np.mean(exog_clipped[stat_mask, 0])),
            max(float(np.std(exog_clipped[stat_mask, 0])), 1.0),
        ),
        "alt_fuel": (
            float(np.mean(exog_clipped[stat_mask, 1])),
            max(float(np.std(exog_clipped[stat_mask, 1])), 1.0),
        ),
        "c5b_valve": (
            float(np.mean(exog_clipped[stat_mask, 2])),
            max(float(np.std(exog_clipped[stat_mask, 2])), 1.0),
        ),
    }

    times_ns = times.asi8
    ctrl_params = calibrate_controller_scale(
        temp=temp,
        sp=sp,
        feed_set=coal,
        valid_mask=valid & train_time_mask,
        auto_mask=auto > 0.5,
        time_ns=times_ns,
        u_min_arr=u_min_arr,
        u_max_arr=u_max_arr,
    )
    ctrl_val_corr_act = evaluate_controller_fit(
        temp=temp,
        sp=sp,
        feed_set=coal,
        valid_mask=valid & ctrl_eval_mask,
        auto_mask=auto > 0.5,
        params=ctrl_params,
        time_ns=times_ns,
        u_min_arr=u_min_arr,
        u_max_arr=u_max_arr,
    )
    ctrl_val_corr_set = evaluate_controller_fit(
        temp=temp,
        sp=sp,
        feed_set=feed_set,
        valid_mask=valid & ctrl_eval_mask,
        auto_mask=auto > 0.5,
        params=ctrl_params,
        time_ns=times_ns,
        u_min_arr=u_min_arr,
        u_max_arr=u_max_arr,
    )
    ctrl_params["calibrated_on"] = "feed_actual"
    ctrl_params["val_du_corr"] = ctrl_val_corr_act
    ctrl_params["val_du_corr_act"] = ctrl_val_corr_act
    ctrl_params["val_du_corr_set"] = ctrl_val_corr_set
    if full_train:
        ctrl_params["corr_eval_scope"] = "in_sample_recent_14d"

    _gas_ch_map = {
        "c1_only": 3,
        "c1_v3_compact": 4,
        "c1_v4_lean": 5,
        "c1_v3": 6,
        "c1_v4_phys": 7,
        "all3_dedrifted": 7,
    }
    gas_extra_ch = _gas_ch_map.get(gas_feature_mode, 7) if use_gas_features else 0
    cfg = ForecastConfig(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        coal_mean_tph=float(np.nanmean(coal[stat_mask])),
        coal_scale_tph=max(float(np.nanstd(coal[stat_mask])), 1e-3),
        use_exogenous=use_exogenous,
        use_gas_features=use_gas_features,
        gas_feature_mode=(gas_feature_mode if use_gas_features else "none"),
        exog_channels=26 + gas_extra_ch,
        gain_low=gain_low,
        gain_high=gain_high,
        tau_low=tau_low,
        tau_high=tau_high,
        state_logit_scale=state_logit_scale,
        heat_balance_beta=hb_beta,
        origin_ramp_steps=origin_ramp_steps,
        u_min_tph=u_min_tph,
        u_max_tph=u_max_tph,
        prior_gain_c_per_tph=prior_gain_c_per_tph,
        prior_tau_s=prior_tau_s,
        prior_delay_steps=prior_delay_steps,
    )

    bad_prefix = np.r_[0, np.cumsum(~valid)]
    first = cfg.history_steps - 1
    last = len(frame) - cfg.horizon_steps - 1
    origins = np.arange(first, last + 1, stride, dtype=np.int64)
    keep = (
        bad_prefix[origins + cfg.horizon_steps + 1]
        - bad_prefix[origins - cfg.history_steps + 1]
        == 0
    )
    origins = origins[keep]

    t_orig = times[origins]
    t_end = times[origins + cfg.horizon_steps]
    if full_train:
        train = origins
        val = np.empty(0, dtype=np.int64)
        blind = np.empty(0, dtype=np.int64)
        post_blind = np.empty(0, dtype=np.int64)
        recent_sanity = origins[t_orig >= (times[-1] - pd.Timedelta(days=7))]
        if len(recent_sanity) == 0:
            recent_sanity = origins[-min(len(origins), 512):]
        if len(train) == 0:
            raise RuntimeError("全量模式下无足够有效开窑窗口")
    else:
        train = origins[t_end < cut_ts]
        val = origins[(t_orig >= cut_ts + pd.Timedelta(minutes=60)) & (t_end < val_end_ts)]
        blind = origins[(t_orig >= val_end_ts + pd.Timedelta(minutes=60)) & (t_end < blind_end_ts)]
        post_blind = origins[t_orig >= blind_end_ts + pd.Timedelta(minutes=60)]
        recent_sanity = val
        if len(train) == 0 or len(val) == 0:
            raise RuntimeError(f"切分后无足够窗口: train={len(train)}, val={len(val)}")

    sp_strict = extract_sp_step_origins(
        temp, sp, auto, valid, times, cfg, min_gap=20, strict_quiet_prior=True, anchor_before_step=True
    )
    sp_loose = extract_sp_step_origins(
        temp, sp, auto, valid, times, cfg, min_gap=12, strict_quiet_prior=False, anchor_before_step=True
    )

    def _zero_healthy_frac(tmask: np.ndarray) -> float:
        m = valid & tmask
        return float((healthy_count[m] == 0).mean()) if m.any() else 0.0

    split_info = {
        "full_train": bool(full_train),
        "data_start": str(times[0]),
        "data_end": str(times[-1]),
        "source_rows": source_rows,
        "rows_15s": len(frame),
        "valid_fraction": float(valid.mean()),
        "stride_samples": stride,
        "train_origins": len(train),
        "validation_origins": len(val),
        "blind_origins": len(blind),
        "post_blind_origins": len(post_blind),
        "recent_sanity_origins": len(recent_sanity),
        "use_gas_features": bool(use_gas_features),
        "gas_diag": gas_diag,
        "train_sp_strict": len(sp_strict["train"][0]),
        "val_sp_strict": len(sp_strict["dev"][0]),
        "blind_sp_strict": len(sp_strict["blind"][0]),
        "train_sp_loose": len(sp_loose["train"][0]),
        "val_sp_loose": len(sp_loose["dev"][0]),
        "blind_sp_loose": len(sp_loose["blind"][0]),
        "ladder_zero_healthy_frac_train": _zero_healthy_frac(train_time_mask),
        "ladder_zero_healthy_frac_dev": _zero_healthy_frac(val_time_mask),
        "ladder_zero_healthy_frac_blind": _zero_healthy_frac(blind_time_mask),
        "heat_balance_beta": list(hb_beta),
        "ctrl_params": ctrl_params,
        "iv_state_stats": {k: list(v) for k, v in iv_state_stats.items()},
        "train_first_origin": str(times[train[0]]),
        "train_last_origin": str(times[train[-1]]),
        "train_last_target": str(times[train[-1] + cfg.horizon_steps]),
        "validation_first_origin": str(times[val[0]]) if len(val) else None,
        "validation_last_target": str(times[val[-1] + cfg.horizon_steps]) if len(val) else None,
        "blind_first_origin": str(times[blind[0]]) if len(blind) else None,
        "blind_last_target": str(times[blind[-1] + cfg.horizon_steps]) if len(blind) else None,
    }
    return {
        "temp": temp,
        "coal": coal,
        "exog_raw": exog_raw,
        "sp": sp,
        "auto": auto,
        "u_min_arr": u_min_arr,
        "u_max_arr": u_max_arr,
        "times": times,
        "train_ids": train,
        "val_ids": val,
        "blind_ids": blind,
        "post_blind_ids": post_blind,
        "recent_sanity_ids": recent_sanity,
        "tr_sp_strict": sp_strict["train"][0],
        "tr_dsp_strict": sp_strict["train"][1],
        "va_sp_strict": sp_strict["dev"][0],
        "va_dsp_strict": sp_strict["dev"][1],
        "va_sp_loose": sp_loose["dev"][0],
        "va_dsp_loose": sp_loose["dev"][1],
        "bl_sp_strict": sp_strict["blind"][0],
        "bl_dsp_strict": sp_strict["blind"][1],
        "bl_sp_loose": sp_loose["blind"][0],
        "bl_dsp_loose": sp_loose["blind"][1],
        "cfg": cfg,
        "ctrl_params": ctrl_params,
        "iv_state_stats": iv_state_stats,
        "split_info": split_info,
    }


# ===========================================================================
# Section 2: 三标尺正交验证评估器 (SP-Step / Closed-Loop Sim / Full Oracle)
# ===========================================================================

@torch.no_grad()
def _collect_loader_outputs(
    model: ControlOrientedForecaster,
    loader: DataLoader,
    cfg: ForecastConfig,
    device: torch.device,
    with_kpi_batch: bool = False,
) -> tuple[dict[str, np.ndarray], dict]:
    """收集一个 DataLoader 上的模型前向输出（供 Dev / Blind / SP-Step 验证子集共用）。"""
    model.eval()
    keys = [
        "free",
        "hold",
        "forced",
        "disturb",
        "lower_spread",
        "upper_spread",
        "truth",
        "current",
        "current_sp",
        "current_coal",
        "future_coal",
        "sp_future",
        "prev_err",
        "prev_de",
        "prev_du",
        "is_full_auto",
        "u_min",
        "u_max",
        "state_extra",
        "time",
        "k_t",
        "tau_t",
        "dead_time_t",
        "step_response_full",
    ]
    acc: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    extra_vstep = {}
    has_dsp = False
    dsp_list = []
    inst_list = []

    for batch in loader:
        th = batch["th"].to(device)
        uh = batch["uh"].to(device)
        exh = batch["exog_h"].to(device) if cfg.use_exogenous else None
        st_ex = batch["state_extra"].to(device) if cfg.use_exogenous else None
        cur_t = batch["cur_t"].to(device)
        cur_sp = batch["cur_sp"].to(device) if "cur_sp" in batch else None
        cur_u = batch["cur_u"].to(device)
        fut_t = batch["fut_t"].to(device)
        fut_u = batch["fut_u"].to(device)
        m = batch["m"].to(device)
        s = batch["s"].to(device)

        out = model(
            th,
            uh,
            cur_u,
            fut_u,
            m,
            s,
            exog_hist=exh,
            state_extra=st_ex,
            current_temp=cur_t,
            current_sp=cur_sp,
        )
        acc["free"].append(out["temperature_delta_c"].cpu().numpy())
        acc["hold"].append(out["free_delta_c"].cpu().numpy())
        acc["forced"].append(out["forced_delta_c"].cpu().numpy())
        acc["disturb"].append(out["disturb_delta_c"].cpu().numpy())
        acc["lower_spread"].append(out["lower_spread_c"].cpu().numpy())
        acc["upper_spread"].append(out["upper_spread_c"].cpu().numpy())
        acc["truth"].append((fut_t - cur_t[:, None]).cpu().numpy())
        acc["current"].append(cur_t.cpu().numpy())
        acc["current_sp"].append(
            cur_sp.cpu().numpy() if cur_sp is not None else np.full(len(th), 900.0, dtype=np.float32)
        )
        acc["current_coal"].append(cur_u.cpu().numpy())
        acc["future_coal"].append(fut_u.cpu().numpy())
        acc["sp_future"].append(batch["fut_sp"].cpu().numpy())
        acc["prev_err"].append(batch["prev_err"].cpu().numpy())
        acc["prev_de"].append(batch["prev_de"].cpu().numpy())
        acc["prev_du"].append(batch["prev_du"].cpu().numpy())
        acc["is_full_auto"].append(batch["is_full_auto"].cpu().numpy())
        acc["u_min"].append(batch["u_min"].cpu().numpy())
        acc["u_max"].append(batch["u_max"].cpu().numpy())
        acc["state_extra"].append(batch["state_extra"].cpu().numpy())
        acc["time"].append(batch["ts"].cpu().numpy())
        acc["k_t"].append(out["k_t"].cpu().numpy())
        acc["tau_t"].append(out["tau_t"].cpu().numpy())
        if "dead_time_t" in out:
            acc["dead_time_t"].append(out["dead_time_t"].cpu().numpy())
        acc["step_response_full"].append(out["step_response_full"].cpu().numpy())

        if "dsp" in batch:
            has_dsp = True
            dsp_list.append(batch["dsp"].cpu().numpy())
        if "instruments" in batch:
            inst_list.append(batch["instruments"].cpu().numpy())

        if with_kpi_batch and not extra_vstep:
            extra_vstep["virtual_step"] = virtual_step_check(
                model,
                th[:16],
                uh[:16],
                cur_u[:16],
                m[:16],
                s[:16],
                exog_hist=exh[:16] if exh is not None else None,
                state_extra=st_ex[:16] if st_ex is not None else None,
            )

    arr = {k: np.concatenate(v) for k, v in acc.items() if v}
    if has_dsp:
        arr["dsp"] = np.concatenate(dsp_list)
    if inst_list:
        arr["instruments"] = np.concatenate(inst_list)
    return arr, extra_vstep


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """安全皮尔逊相关系数（零方差时返回 0.0）。"""
    if a.size < 4 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


@torch.no_grad()
def evaluate(
    model: ControlOrientedForecaster,
    loader: DataLoader,
    cfg: ForecastConfig,
    device: torch.device,
    loss_fn: torch.nn.Module,
    with_kpi: bool,
    ctrl_params: dict[str, float] | None = None,
    val_sp_strict_loader: DataLoader | None = None,
    val_sp_loose_loader: DataLoader | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """执行 V8 三标尺+分位数全量评估：
    - 标尺 1: 验证/盲测集 SP 阶跃子集（Oracle、无控制 K=0 及无泄漏闭环仿真曲线）；
    - 标尺 2: 接入 `feed_actual` 标定融合控制器的无泄漏 60 步闭环仿真（含 P10/P90 覆盖率与 AUTO 子集）；
    - 标尺 3: 全量 Oracle / Hold / KPI / 实时 `S_phi(s0)` 负荷相关性与防边界坍塌统计。
    """
    del loss_fn
    arr, kpis = _collect_loader_outputs(model, loader, cfg, device, with_kpi_batch=with_kpi)
    x = np.linspace(0, 1, cfg.horizon_steps)
    weights = 0.5 + 1.5 * x ** 2
    weights /= weights.mean()

    truth = arr["truth"]
    cur_mean = float(arr["current"].mean())
    report = base_metrics(truth, arr["free"], arr["current"], weights, ref_mean_temp_c=cur_mean)
    report["evaluation_mode"] = "oracle_future_actual_coal"
    report["hold_current_diagnostic"] = base_metrics(
        truth, arr["hold"], arr["current"], weights, ref_mean_temp_c=cur_mean
    )

    sim_cl_delta, sim_cl_coal = simulate_known_closed_loop_rollout(
        free_delta_c=arr["hold"],
        step_response_full=arr["step_response_full"],
        current_temp=arr["current"],
        current_coal=arr["current_coal"],
        sp_future=arr["sp_future"],
        ctrl_params=ctrl_params,
        dt_s=cfg.dt_seconds,
        prev_error=arr["prev_err"],
        prev_de=arr["prev_de"],
        prev_du=arr["prev_du"],
        u_min=arr["u_min"],
        u_max=arr["u_max"],
    )
    arr["sim_cl_free"] = sim_cl_delta
    arr["sim_cl_coal"] = sim_cl_coal
    arr["sim_cl_q10"] = sim_cl_delta - arr["lower_spread"]
    arr["sim_cl_q90"] = sim_cl_delta + arr["upper_spread"]

    cl_metrics = base_metrics(
        truth, sim_cl_delta, arr["current"], weights, ref_mean_temp_c=cur_mean
    )
    cl_metrics["sim_coal_corr"] = float(
        np.mean(
            [_safe_corr(arr["future_coal"][idx], sim_cl_coal[idx]) for idx in range(len(truth))]
        )
    )
    cl_metrics["max_step_jump_mean_c"] = (
        float(np.abs(np.diff(sim_cl_delta, axis=1)).mean(axis=0).max())
        if sim_cl_delta.shape[1] > 1
        else 0.0
    )
    cl_metrics["coal_delta_global_corr"] = _safe_corr(
        (arr["future_coal"] - arr["current_coal"][:, None]).ravel(),
        (sim_cl_coal - arr["current_coal"][:, None]).ravel(),
    )
    if arr["is_full_auto"].any():
        am = arr["is_full_auto"].astype(bool)
        auto_bm = base_metrics(
            truth[am],
            sim_cl_delta[am],
            arr["current"][am],
            weights,
            ref_mean_temp_c=float(arr["current"][am].mean()),
        )
        auto_kpi = kpi_metrics(
            arr["current"][am, None] + sim_cl_delta[am],
            arr["current"][am, None] + truth[am],
        )
        cl_metrics["auto_only"] = {
            "samples": int(am.sum()),
            "weighted_15min_rmse_c": auto_bm["weighted_15min_rmse_c"],
            "mean_pearson_r": auto_kpi["mean_pearson_r"],
            "body_p2p_ratio": auto_kpi["body_p2p_ratio"],
            "sim_coal_corr": float(
                np.mean(
                    [
                        _safe_corr(arr["future_coal"][idx], sim_cl_coal[idx])
                        for idx in np.where(am)[0]
                    ]
                )
            ),
            "redline_mae_c": auto_kpi["redline_mae_c"],
        }
    cl_metrics["quantile_coverage"] = quantile_coverage_metrics(
        truth, arr["sim_cl_q10"], sim_cl_delta, arr["sim_cl_q90"]
    )
    if with_kpi:
        cl_metrics["kpi"] = kpi_metrics(
            arr["current"][:, None] + sim_cl_delta,
            arr["current"][:, None] + truth,
        )
    if ctrl_params is not None:
        cl_metrics["ctrl_params"] = ctrl_params
    report["closed_loop_sim_validation"] = cl_metrics

    for sp_key, sp_loader in (
        ("sp_step_strict_validation", val_sp_strict_loader),
        ("sp_step_loose_validation", val_sp_loose_loader),
    ):
        if sp_loader is not None and len(sp_loader.dataset) > 0:
            sp_arr, _ = _collect_loader_outputs(
                model, sp_loader, cfg, device, with_kpi_batch=False
            )
            sp_cl_dt, _ = simulate_known_closed_loop_rollout(
                free_delta_c=sp_arr["hold"],
                step_response_full=sp_arr["step_response_full"],
                current_temp=sp_arr["current"],
                current_coal=sp_arr["current_coal"],
                sp_future=sp_arr["sp_future"],
                ctrl_params=ctrl_params,
                dt_s=cfg.dt_seconds,
                prev_error=sp_arr["prev_err"],
                prev_de=sp_arr["prev_de"],
                prev_du=sp_arr["prev_du"],
                u_min=sp_arr["u_min"],
                u_max=sp_arr["u_max"],
            )
            report[sp_key] = evaluate_sp_step_subset(
                truth=sp_arr["truth"],
                pred_oracle=sp_arr["free"],
                pred_free_only=sp_arr["hold"],
                current=sp_arr["current"],
                dsp=sp_arr["dsp"],
                weights=weights,
                pred_cl_sim=sp_cl_dt,
            )

    st = arr["state_extra"]
    corr_dict = {
        "corr_kt_kiln_feed": _safe_corr(arr["k_t"], st[:, 0]),
        "corr_kt_alt_fuel": _safe_corr(arr["k_t"], st[:, 1]),
        "corr_kt_c5b_valve": _safe_corr(arr["k_t"], st[:, 2]),
        "corr_kt_temp_std": _safe_corr(arr["k_t"], st[:, 3]),
        "corr_tau_kiln_feed": _safe_corr(arr["tau_t"], st[:, 0]),
        "corr_tau_alt_fuel": _safe_corr(arr["tau_t"], st[:, 1]),
        "corr_tau_c5b_valve": _safe_corr(arr["tau_t"], st[:, 2]),
    }
    if st.shape[1] >= 5:
        corr_dict["corr_kt_temp_sp_err"] = _safe_corr(arr["k_t"], st[:, 4])
        corr_dict["corr_tau_temp_sp_err"] = _safe_corr(arr["tau_t"], st[:, 4])
    report["k_t_state_correlations"] = corr_dict

    k_vals, t_vals = arr["k_t"], arr["tau_t"]
    report.update(
        {
            "samples": len(truth),
            "evaluation_temperature_mean_c": cur_mean,
            "use_exogenous": bool(cfg.use_exogenous),
            "forced_delta_std_c": float(arr["forced"].std()),
            "disturb_delta_std_c": float(arr["disturb"].std()),
            "k_t_mean": float(k_vals.mean()),
            "k_t_std": float(k_vals.std()),
            "k_t_min": float(k_vals.min()),
            "k_t_max": float(k_vals.max()),
            "k_t_hit_low_frac": float((k_vals <= cfg.gain_low + 0.05).mean()),
            "k_t_hit_high_frac": float((k_vals >= cfg.gain_high - 0.05).mean()),
            "tau_t_mean": float(t_vals.mean()),
            "tau_t_std": float(t_vals.std()),
            "tau_t_min": float(t_vals.min()),
            "tau_t_max": float(t_vals.max()),
            "tau_t_hit_low_frac": float((t_vals <= 111.0).mean()),
            "tau_t_hit_high_frac": float((t_vals >= 279.0).mean()),
            "step_response_5m_mean_c": float(
                arr["step_response_full"][:, min(19, cfg.horizon_steps - 1)].mean()
            ),
            "step_response_5m_std_c": float(
                arr["step_response_full"][:, min(19, cfg.horizon_steps - 1)].std()
            ),
        }
    )
    if with_kpi:
        abs_pred = arr["current"][:, None] + arr["free"]
        abs_true = arr["current"][:, None] + truth
        report["kpi"] = kpi_metrics(abs_pred, abs_true)
        report["virtual_step_check"] = kpis.get("virtual_step", {})
    return report, arr


# ===========================================================================
# Section 3: V8 可微闭环 Step A + 闭环简约型联合 (T, u) GMM-IV 训练流水线
# ===========================================================================

def _save_validation_npz(
    out_dir: Path, arr: dict[str, np.ndarray], filename: str = "validation_predictions.npz"
) -> None:
    """将 Dev/Blind 预测轨迹、分位数带及阶跃响应序列导出为压缩 npz 归档。"""
    np.savez_compressed(
        out_dir / filename,
        free=arr["free"],
        forced=arr["forced"],
        disturb=arr["disturb"],
        hold=arr["hold"],
        sim_cl_free=arr["sim_cl_free"],
        sim_cl_coal=arr["sim_cl_coal"],
        sim_cl_q10=arr["sim_cl_q10"],
        sim_cl_q90=arr["sim_cl_q90"],
        lower_spread=arr["lower_spread"],
        upper_spread=arr["upper_spread"],
        sp_future=arr["sp_future"],
        truth=arr["truth"],
        current=arr["current"],
        current_sp=arr["current_sp"],
        current_coal=arr["current_coal"],
        future_coal=arr["future_coal"],
        is_full_auto=arr["is_full_auto"],
        state_extra=arr["state_extra"],
        time=arr["time"],
        k_t=arr["k_t"],
        tau_t=arr["tau_t"],
        step_response_full=arr["step_response_full"],
    )


def _run_step_a_epochs(
    stage_name: str,
    num_epochs: int,
    model: ControlOrientedForecaster,
    optimizer: torch.optim.Optimizer,
    clip_params: list[torch.nn.Parameter],
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: ForecastConfig,
    device: torch.device,
    loss_fn: V8TrajectoryLoss,
    out_dir: Path,
    history: list[dict],
    min_epochs: int,
    patience: int,
    save_ckpt_name: str,
    save_predictions: bool,
    ctrl_params: dict[str, float] | None,
    val_sp_strict_loader: DataLoader | None,
    val_sp_loose_loader: DataLoader | None,
    use_diff_cl: bool = True,
    cl_coal_weight: float = 1.5,
    cl_coal_corr_weight: float = 1.5,
    cl_ol_aux_weight: float = 0.35,
    quantile_weight: float = 0.35,
) -> tuple[dict | None, float]:
    """V8 Step A 训练循环：冻结 `coal_response`（且 detach），以可微 60 步闭环联合更新主干与分位数头。"""
    if num_epochs <= 0:
        return None, float("inf")

    best_score = float("inf")
    best_report = None
    stale = 0
    started = time.time()
    h_w = loss_fn.horizon_weights.to(device)

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss, sample_count = 0.0, 0
        max_grad_norm = 0.0
        for batch in train_loader:
            th = batch["th"].to(device, non_blocking=True)
            uh = batch["uh"].to(device, non_blocking=True)
            exh = batch["exog_h"].to(device, non_blocking=True) if cfg.use_exogenous else None
            st_ex = batch["state_extra"].to(device, non_blocking=True) if cfg.use_exogenous else None
            cur_t = batch["cur_t"].to(device, non_blocking=True)
            cur_sp = batch["cur_sp"].to(device, non_blocking=True)
            cur_u = batch["cur_u"].to(device, non_blocking=True)
            fut_t = batch["fut_t"].to(device, non_blocking=True)
            fut_u = batch["fut_u"].to(device, non_blocking=True)
            fut_sp = batch["fut_sp"].to(device, non_blocking=True)
            m = batch["m"].to(device, non_blocking=True)
            s = batch["s"].to(device, non_blocking=True)
            prev_err = batch["prev_err"].to(device, non_blocking=True)
            prev_de = batch["prev_de"].to(device, non_blocking=True)
            prev_du = batch["prev_du"].to(device, non_blocking=True)
            is_auto = batch["is_full_auto"].to(device, non_blocking=True) > 0.5

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda" and not use_diff_cl),
            ):
                outv = model(
                    th,
                    uh,
                    cur_u,
                    fut_u,
                    m,
                    s,
                    exog_hist=exh,
                    state_extra=st_ex,
                    detach_forced=True,
                    current_temp=cur_t,
                    current_sp=cur_sp,
                )
            truth = (fut_t - cur_t[:, None]).float()

            if use_diff_cl:
                loss_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
                n_tot = max(len(th), 1)
                if is_auto.any():
                    free_a = outv["free_delta_c"][is_auto].float()
                    sr_a = outv["step_response_full"][is_auto].detach().float()
                    t_cl, u_cl = simulate_known_closed_loop_rollout_torch(
                        free_delta_c=free_a,
                        step_response_full=sr_a,
                        current_temp=cur_t[is_auto],
                        current_coal=cur_u[is_auto],
                        sp_future=fut_sp[is_auto],
                        ctrl_params=ctrl_params,
                        dt_s=cfg.dt_seconds,
                        prev_error=prev_err[is_auto],
                        prev_de=prev_de[is_auto],
                        prev_du=prev_du[is_auto],
                        u_min=batch["u_min"].to(device)[is_auto],
                        u_max=batch["u_max"].to(device)[is_auto],
                    )
                    lp_cl = loss_fn(t_cl, truth[is_auto], cur_t[is_auto].float())
                    u_p_sl = u_cl[:, 1:] if u_cl.shape[1] > 1 else u_cl
                    u_t_sl = fut_u[is_auto, 1:].float() if u_cl.shape[1] > 1 else fut_u[is_auto].float()
                    coal_loss = F.smooth_l1_loss(u_p_sl, u_t_sl, beta=1.0)
                    u_ptp_t = u_t_sl.max(dim=1).values - u_t_sl.min(dim=1).values
                    u_c_p = u_p_sl - u_p_sl.mean(dim=1, keepdim=True)
                    u_c_t = u_t_sl - u_t_sl.mean(dim=1, keepdim=True)
                    r_u = (
                        (u_c_p * u_c_t).sum(dim=1)
                        / (
                            torch.sqrt(u_c_p.square().sum(dim=1) + 1e-3)
                            * torch.sqrt(u_c_t.square().sum(dim=1) + 1e-3)
                        )
                    ).clamp(-1.0, 1.0)
                    w_u_act = torch.sigmoid((u_ptp_t - 2.0) / 1.0)
                    coal_corr_loss = ((1.0 - r_u) * w_u_act).sum() / w_u_act.sum().clamp(min=1.0)
                    ol_k = min(8, truth.shape[1])
                    ol_aux = F.smooth_l1_loss(
                        outv["temperature_delta_c"][is_auto, :ol_k].float(),
                        truth[is_auto, :ol_k],
                        beta=5.0,
                    )
                    loss_a = (
                        lp_cl["total"]
                        + cl_coal_weight * coal_loss
                        + cl_coal_corr_weight * coal_corr_loss
                        + cl_ol_aux_weight * ol_aux
                    )
                    if quantile_weight > 0.0:
                        lo_a = outv["lower_spread_c"][is_auto].float()
                        hi_a = outv["upper_spread_c"][is_auto].float()
                        t_cl_det = t_cl.detach()
                        loss_a = loss_a + quantile_weight * pinball_quantile_loss(
                            t_cl_det - lo_a,
                            t_cl_det,
                            t_cl_det + hi_a,
                            truth[is_auto],
                            weights=h_w,
                            include_q50=False,
                        )
                    loss_acc = loss_acc + loss_a * (float(is_auto.sum().item()) / n_tot)

                if (~is_auto).any():
                    man = ~is_auto
                    pred_m = outv["temperature_delta_c"][man].float()
                    loss_m = loss_fn(pred_m, truth[man], cur_t[man].float())["total"]
                    if quantile_weight > 0.0:
                        pred_m_det = pred_m.detach()
                        loss_m = loss_m + quantile_weight * pinball_quantile_loss(
                            pred_m_det - outv["lower_spread_c"][man].float(),
                            pred_m_det,
                            pred_m_det + outv["upper_spread_c"][man].float(),
                            truth[man],
                            weights=h_w,
                            include_q50=False,
                        )
                    loss_acc = loss_acc + loss_m * (float(man.sum().item()) / n_tot)
                loss = loss_acc
            else:
                pred_ol = outv["temperature_delta_c"].float()
                loss = loss_fn(pred_ol, truth, cur_t.float())["total"]
                if quantile_weight > 0.0:
                    pred_ol_det = pred_ol.detach()
                    loss = loss + quantile_weight * pinball_quantile_loss(
                        pred_ol_det - outv["lower_spread_c"].float(),
                        pred_ol_det,
                        pred_ol_det + outv["upper_spread_c"].float(),
                        truth,
                        weights=h_w,
                        include_q50=False,
                    )

            if not torch.isfinite(loss):
                raise RuntimeError(f"训练阶段 {stage_name}-{epoch} 出现非有限损失值 {loss.item()}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(clip_params, 1.0))
            max_grad_norm = max(max_grad_norm, grad_norm)
            optimizer.step()
            total_loss += float(loss.detach()) * len(th)
            sample_count += len(th)

        rep, arr = evaluate(
            model,
            val_loader,
            cfg,
            device,
            loss_fn,
            with_kpi=True,
            ctrl_params=ctrl_params,
            val_sp_strict_loader=val_sp_strict_loader,
            val_sp_loose_loader=val_sp_loose_loader,
        )
        cl_rmse = float(rep["closed_loop_sim_validation"]["weighted_15min_rmse_c"])
        cl_kpi = rep["closed_loop_sim_validation"].get("kpi") or {}
        cl_r = float(cl_kpi.get("mean_pearson_r") or 0.0)
        cl_body = float(cl_kpi.get("body_p2p_ratio") or 0.0)
        cl_pv = float(cl_kpi.get("peak_valley_mae_c") or 0.0)
        cl_red = float(cl_kpi.get("redline_mae_c") or 0.0)
        cl_coal_r = float(rep["closed_loop_sim_validation"]["sim_coal_corr"])
        cl_h_bias = float(rep["closed_loop_sim_validation"]["max_abs_horizon_mean_bias_c"])

        sel_score = (
            0.70 * cl_rmse
            + 0.15 * cl_pv
            + 0.15 * cl_red
            + 8.0 * max(0.0, 0.78 - cl_body)
            + 6.0 * max(0.0, cl_body - 1.15)
            + 8.0 * max(0.0, 0.50 - cl_r)
            + 4.0 * max(0.0, 0.38 - cl_coal_r)
            + 0.5 * max(0.0, cl_h_bias - 2.5)
        )

        q_cov = rep["closed_loop_sim_validation"]["quantile_coverage"]["p10_p90_coverage"]
        row = {
            "epoch": f"{stage_name}-{epoch}",
            "train_loss": total_loss / max(sample_count, 1),
            "max_grad_norm": max_grad_norm,
            "oracle_w_rmse": rep["weighted_15min_rmse_c"],
            "cl_sim_w_rmse": cl_rmse,
            "cl_sim_pearson_r": cl_r,
            "cl_sim_body_p2p": cl_body,
            "cl_sim_coal_corr": cl_coal_r,
            "cl_sim_pv_mae": cl_pv,
            "cl_sim_redline_mae": cl_red,
            "step0_bias": float(rep["closed_loop_sim_validation"]["step0_mean_bias_c"]),
            "step0_rmse": float(rep["closed_loop_sim_validation"]["step0_rmse_c"]),
            "max_h_bias": cl_h_bias,
            "max_jump": float(rep["closed_loop_sim_validation"]["max_step_jump_mean_c"]),
            "p10_p90_cov": q_cov,
            "sp_cl_curve_rmse": rep.get("sp_step_loose_validation", {}).get("sp_cl_mean_curve_rmse_c"),
            "k_t_mean": rep["k_t_mean"],
            "k_t_std": rep["k_t_std"],
            "tau_t_mean": rep["tau_t_mean"],
            "tau_t_std": rep["tau_t_std"],
            "selection_score": sel_score,
            "elapsed_s": time.time() - started,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        print(stage_name, json.dumps(row, ensure_ascii=False), flush=True)

        if sel_score < best_score:
            best_score = sel_score
            best_report = rep
            stale = 0
            torch.save(
                {"state_dict": model.state_dict(), "epoch": epoch, "stage": stage_name},
                out_dir / save_ckpt_name,
            )
            if save_predictions:
                _save_validation_npz(out_dir, arr)
        else:
            stale += 1
        if epoch >= min_epochs and stale >= patience:
            break

    return best_report, best_score


def _run_step_b_gmm_iv(
    stage_name: str,
    iv_epochs: int,
    model: ControlOrientedForecaster,
    iv_loss_fn: ConditionalGMMIVLoss,
    prior_weight: float,
    iv_lr: float,
    train_sp_loader: DataLoader,
    val_sp_loose_loader: DataLoader,
    cfg: ForecastConfig,
    device: torch.device,
    out_dir: Path,
    history: list[dict],
    save_ckpt_name: str,
    ctrl_params: dict[str, float] | None = None,
    iv_coal_weight: float = 0.5,
) -> float:
    """V8 Step B 训练循环：冻结主干（eval 模式），以闭环简约型联合 (T, 15*u) GMM-IV 无偏辨识 `S_phi(s_0)`。"""
    if iv_epochs <= 0 or len(train_sp_loader.dataset) == 0:
        return float("inf")

    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.coal_response.parameters():
        p.requires_grad_(True)

    opt_iv = torch.optim.AdamW(model.coal_response.parameters(), lr=iv_lr, weight_decay=1e-4)
    x = np.linspace(0, 1, cfg.horizon_steps)
    weights = 0.5 + 1.5 * x ** 2
    weights /= weights.mean()

    best_sp_score = float("inf")
    started = time.time()

    for epoch in range(1, iv_epochs + 1):
        model.eval()
        model.coal_response.train()
        total_iv, n_batches = 0.0, 0
        for batch in train_sp_loader:
            th = batch["th"].to(device)
            uh = batch["uh"].to(device)
            exh = batch["exog_h"].to(device) if cfg.use_exogenous else None
            st_ex = batch["state_extra"].to(device) if cfg.use_exogenous else None
            cur_t = batch["cur_t"].to(device)
            cur_sp = batch["cur_sp"].to(device)
            cur_u = batch["cur_u"].to(device)
            fut_t = batch["fut_t"].to(device)
            fut_u = batch["fut_u"].to(device)
            fut_sp = batch["fut_sp"].to(device)
            m = batch["m"].to(device)
            s = batch["s"].to(device)
            prev_err = batch["prev_err"].to(device)
            prev_de = batch["prev_de"].to(device)
            prev_du = batch["prev_du"].to(device)
            instruments = batch["instruments"].to(device)
            dsp = batch["dsp"].to(device)

            opt_iv.zero_grad(set_to_none=True)
            outv = model(
                th,
                uh,
                cur_u,
                fut_u,
                m,
                s,
                exog_hist=exh,
                state_extra=st_ex,
                detach_forced=False,
                current_temp=cur_t,
                current_sp=cur_sp,
            )
            truth = (fut_t - cur_t[:, None]).float()
            t_cl, u_cl = simulate_known_closed_loop_rollout_torch(
                free_delta_c=outv["free_delta_c"].detach().float(),
                step_response_full=outv["step_response_full"].float(),
                current_temp=cur_t,
                current_coal=cur_u,
                sp_future=fut_sp,
                ctrl_params=ctrl_params,
                dt_s=cfg.dt_seconds,
                prev_error=prev_err,
                prev_de=prev_de,
                prev_du=prev_du,
                u_min=batch["u_min"].to(device),
                u_max=batch["u_max"].to(device),
            )
            iv_t = iv_loss_fn(truth - t_cl, instruments, dsp)
            # 按 1 t/h ≈ 15℃ 折算至温度等价量纲，避免煤量矩在总损失中被温度平方项淹没
            iv_u = iv_loss_fn(15.0 * (fut_u.float() - u_cl), instruments, dsp)
            loss = (
                iv_t["gmm_iv_loss"]
                + iv_coal_weight * iv_u["gmm_iv_loss"]
                + prior_weight * outv["prior_loss"].float()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.coal_response.parameters(), 1.0)
            opt_iv.step()
            total_iv += float(loss.detach())
            n_batches += 1

        sp_arr, _ = _collect_loader_outputs(
            model, val_sp_loose_loader, cfg, device, with_kpi_batch=False
        )
        sp_cl_dt, _ = simulate_known_closed_loop_rollout(
            free_delta_c=sp_arr["hold"],
            step_response_full=sp_arr["step_response_full"],
            current_temp=sp_arr["current"],
            current_coal=sp_arr["current_coal"],
            sp_future=sp_arr["sp_future"],
            ctrl_params=ctrl_params,
            dt_s=cfg.dt_seconds,
            prev_error=sp_arr["prev_err"],
            prev_de=sp_arr["prev_de"],
            prev_du=sp_arr["prev_du"],
            u_min=sp_arr["u_min"],
            u_max=sp_arr["u_max"],
        )
        sp_rep = evaluate_sp_step_subset(
            truth=sp_arr["truth"],
            pred_oracle=sp_arr["free"],
            pred_free_only=sp_arr["hold"],
            current=sp_arr["current"],
            dsp=sp_arr["dsp"],
            weights=weights,
            pred_cl_sim=sp_cl_dt,
        )
        val_res = torch.as_tensor(sp_arr["truth"] - sp_cl_dt, device=device, dtype=torch.float32)
        val_inst = torch.as_tensor(
            sp_arr.get("instruments", sp_arr["dsp"][:, None]), device=device, dtype=torch.float32
        )
        val_dsp = torch.as_tensor(sp_arr["dsp"], device=device, dtype=torch.float32)
        val_iv_rmse = float(iv_loss_fn(val_res, val_inst, val_dsp)["global_moment_rmse"].item())
        sp_score = float(sp_rep["sp_cl_mean_curve_rmse_c"]) + 0.5 * val_iv_rmse

        if sp_score < best_sp_score:
            best_sp_score = sp_score
            torch.save(
                {"state_dict": model.state_dict(), "epoch": epoch, "stage": stage_name},
                out_dir / save_ckpt_name,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == iv_epochs:
            row = {
                "epoch": f"{stage_name}-{epoch}",
                "train_loss": total_iv / max(n_batches, 1),
                "sp_loose_rmse": sp_rep["sp_oracle_weighted_rmse_c"],
                "sp_cl_curve_rmse": sp_rep.get("sp_cl_mean_curve_rmse_c"),
                "sp_val_iv_moment_rmse": val_iv_rmse,
                "k_t_mean": float(sp_arr["k_t"].mean()),
                "k_t_std": float(sp_arr["k_t"].std()),
                "tau_t_mean": float(sp_arr["tau_t"].mean()),
                "tau_t_std": float(sp_arr["tau_t"].std()),
                "k_hit_lo": float((sp_arr["k_t"] <= cfg.gain_low + 0.05).mean()),
                "k_hit_hi": float((sp_arr["k_t"] >= cfg.gain_high - 0.05).mean()),
                "t_hit_lo": float((sp_arr["tau_t"] <= 111.0).mean()),
                "t_hit_hi": float((sp_arr["tau_t"] >= 279.0).mean()),
                "selection_score": sp_score,
                "elapsed_s": time.time() - started,
            }
            history.append(row)
            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
            print(stage_name, json.dumps(row, ensure_ascii=False), flush=True)

    return best_sp_score


def train_one_fold(args: argparse.Namespace, device: torch.device) -> dict:
    """执行 V8 多轮 EM（可微闭环 Step A + 闭环简约型 GMM-IV Step B + Polish）训练流水线。"""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    use_exogenous = not bool(args.no_exogenous)
    enable_gmm_iv = not bool(args.no_gmm_iv)
    use_diff_cl = not bool(args.no_diff_cl)

    data = load_data(
        args.csv,
        args.window_stride,
        use_exogenous=use_exogenous,
        gain_low=args.gain_low,
        gain_high=args.gain_high,
        tau_low=args.tau_low,
        tau_high=args.tau_high,
        state_logit_scale=args.state_logit_scale,
        u_min_tph=args.u_min,
        u_max_tph=args.u_max,
        d_model=args.d_model,
        n_heads=4,
        n_layers=args.n_layers,
        origin_ramp_steps=3.0,
    )
    cfg: ForecastConfig = data["cfg"]
    ctrl_params: dict[str, float] = data["ctrl_params"]

    model = ControlOrientedForecaster(
        cfg, c_temp=C_TEMP_V8, c_coal=C_COAL, c_exog=C_EXOG_V8
    ).to(device)

    ds_kw = dict(
        exog_raw=data["exog_raw"],
        sp_arr=data["sp"],
        auto_arr=data["auto"],
        u_min_arr=data["u_min_arr"],
        u_max_arr=data["u_max_arr"],
    )
    train_ds = WindowDataset(data["temp"], data["coal"], data["times"], data["train_ids"], cfg, **ds_kw)
    val_ds = WindowDataset(data["temp"], data["coal"], data["times"], data["val_ids"], cfg, **ds_kw)
    train_sp_ds = SPStepDataset(
        data["temp"],
        data["coal"],
        data["times"],
        data["tr_sp_strict"],
        data["tr_dsp_strict"],
        cfg,
        iv_state_stats=data["iv_state_stats"],
        **ds_kw,
    )
    val_sp_strict_ds = SPStepDataset(
        data["temp"],
        data["coal"],
        data["times"],
        data["va_sp_strict"],
        data["va_dsp_strict"],
        cfg,
        iv_state_stats=data["iv_state_stats"],
        **ds_kw,
    )
    val_sp_loose_ds = SPStepDataset(
        data["temp"],
        data["coal"],
        data["times"],
        data["va_sp_loose"],
        data["va_dsp_loose"],
        cfg,
        iv_state_stats=data["iv_state_stats"],
        **ds_kw,
    )

    gen = torch.Generator().manual_seed(SEED)
    use_pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=use_pin,
        generator=gen,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=use_pin,
    )
    train_sp_loader = DataLoader(
        train_sp_ds,
        batch_size=min(256, max(16, len(train_sp_ds))),
        shuffle=True,
        num_workers=0,
    )
    val_sp_strict_loader = DataLoader(val_sp_strict_ds, batch_size=128, shuffle=False, num_workers=0)
    val_sp_loose_loader = DataLoader(val_sp_loose_ds, batch_size=128, shuffle=False, num_workers=0)

    loss_fn = V8TrajectoryLoss(
        horizon=cfg.horizon_steps,
        high_threshold_c=930.0,
        low_threshold_c=880.0,
    ).to(device)
    iv_loss_fn = ConditionalGMMIVLoss(horizon=cfg.horizon_steps, n_instruments=4).to(device)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "version": "v8_joint_multivar_diffcl_multi_basis_iv",
        "seed": SEED,
        "training_paradigm": (
            f"Encoder=joint_multivar | StepResp=multi_basis | DiffCL={use_diff_cl} | CL-GMM-IV={enable_gmm_iv}"
        ),
        "ctrl_params": ctrl_params,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
        "channels": {"temp": C_TEMP_V8, "coal": C_COAL, "exog": C_EXOG_V8, "state_extra": 5},
        "split_info": data["split_info"],
        "batch_size": args.batch_size,
        "em_rounds": args.em_rounds,
        "stage1_epochs": args.stage1_epochs,
        "epochs": args.epochs,
        "iv_epochs": args.iv_epochs,
        "iv_lr": args.iv_lr,
        "iv_prior_weight": args.iv_prior_weight,
        "polish_epochs": args.polish_epochs,
        "test_inference": False,
        "blind_test_evaluated": bool(args.eval_blind_test),
        "IOT_access": False,
    }
    (out_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    started = time.time()
    history: list[dict] = []
    em_rounds = max(1, args.em_rounds if enable_gmm_iv else 1)
    best_final_report = None
    best_final_score = float("inf")

    for r_idx in range(1, em_rounds + 1):
        for p in model.parameters():
            p.requires_grad_(True)
        for p in model.coal_response.parameters():
            p.requires_grad_(False)
        backbone_params = [p for p in model.parameters() if p.requires_grad]
        n_ep_a = args.stage1_epochs if r_idx == 1 else max(1, args.epochs)
        lr_a = args.lr if r_idx == 1 else args.lr * 0.5
        opt_a = torch.optim.AdamW(backbone_params, lr=lr_a)
        ckpt_a = f"best_stepA_r{r_idx}.pt"
        rep_a, score_a = _run_step_a_epochs(
            stage_name=f"sA{r_idx}",
            num_epochs=n_ep_a,
            model=model,
            optimizer=opt_a,
            clip_params=backbone_params,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
            loss_fn=loss_fn,
            out_dir=out_dir,
            history=history,
            min_epochs=min(args.min_epochs, n_ep_a),
            patience=args.patience,
            save_ckpt_name=ckpt_a,
            save_predictions=not enable_gmm_iv,
            ctrl_params=ctrl_params,
            val_sp_strict_loader=val_sp_strict_loader,
            val_sp_loose_loader=val_sp_loose_loader,
            use_diff_cl=use_diff_cl,
            cl_coal_weight=args.cl_coal_weight,
            cl_coal_corr_weight=args.cl_coal_corr_weight,
            cl_ol_aux_weight=args.cl_ol_aux_weight,
            quantile_weight=args.quantile_weight,
        )
        if (out_dir / ckpt_a).exists():
            ckpt = torch.load(out_dir / ckpt_a, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
        best_final_report, best_final_score = rep_a, score_a

        if enable_gmm_iv:
            ckpt_b = f"best_stepB_r{r_idx}.pt"
            _run_step_b_gmm_iv(
                stage_name=f"sB{r_idx}",
                iv_epochs=args.iv_epochs,
                model=model,
                iv_loss_fn=iv_loss_fn,
                prior_weight=args.iv_prior_weight,
                iv_lr=args.iv_lr,
                train_sp_loader=train_sp_loader,
                val_sp_loose_loader=val_sp_loose_loader,
                cfg=cfg,
                device=device,
                out_dir=out_dir,
                history=history,
                save_ckpt_name=ckpt_b,
                ctrl_params=ctrl_params,
                iv_coal_weight=args.iv_coal_weight,
            )
            if (out_dir / ckpt_b).exists():
                ckpt = torch.load(out_dir / ckpt_b, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["state_dict"])

    if enable_gmm_iv and args.polish_epochs > 0:
        for p in model.parameters():
            p.requires_grad_(True)
        for p in model.coal_response.parameters():
            p.requires_grad_(False)
        backbone_params = [p for p in model.parameters() if p.requires_grad]
        opt_p = torch.optim.AdamW(backbone_params, lr=args.lr * 0.25)
        ckpt_p = "best_stepA_polish.pt"
        rep_p, score_p = _run_step_a_epochs(
            stage_name="sA_polish",
            num_epochs=args.polish_epochs,
            model=model,
            optimizer=opt_p,
            clip_params=backbone_params,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
            loss_fn=loss_fn,
            out_dir=out_dir,
            history=history,
            min_epochs=args.polish_epochs,
            patience=args.polish_epochs,
            save_ckpt_name=ckpt_p,
            save_predictions=True,
            ctrl_params=ctrl_params,
            val_sp_strict_loader=val_sp_strict_loader,
            val_sp_loose_loader=val_sp_loose_loader,
            use_diff_cl=use_diff_cl,
            cl_coal_weight=args.cl_coal_weight,
            cl_coal_corr_weight=args.cl_coal_corr_weight,
            cl_ol_aux_weight=args.cl_ol_aux_weight,
            quantile_weight=args.quantile_weight,
        )
        if (out_dir / ckpt_p).exists():
            ckpt = torch.load(out_dir / ckpt_p, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
        best_final_report, best_final_score = rep_p, score_p

    torch.save({"state_dict": model.state_dict(), "stage": "final"}, out_dir / "best.pt")
    final_report, final_arr = evaluate(
        model,
        val_loader,
        cfg,
        device,
        loss_fn,
        with_kpi=True,
        ctrl_params=ctrl_params,
        val_sp_strict_loader=val_sp_strict_loader,
        val_sp_loose_loader=val_sp_loose_loader,
    )
    _save_validation_npz(out_dir, final_arr, filename="validation_predictions.npz")
    (out_dir / "validation_metrics.json").write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 锁模一次性零触碰盲测（仅显式传递 --eval-blind-test 时执行）
    if args.eval_blind_test and len(data["blind_ids"]) > 0:
        blind_ds = WindowDataset(
            data["temp"], data["coal"], data["times"], data["blind_ids"], cfg, **ds_kw
        )
        bl_sp_strict_ds = SPStepDataset(
            data["temp"],
            data["coal"],
            data["times"],
            data["bl_sp_strict"],
            data["bl_dsp_strict"],
            cfg,
            iv_state_stats=data["iv_state_stats"],
            **ds_kw,
        )
        bl_sp_loose_ds = SPStepDataset(
            data["temp"],
            data["coal"],
            data["times"],
            data["bl_sp_loose"],
            data["bl_dsp_loose"],
            cfg,
            iv_state_stats=data["iv_state_stats"],
            **ds_kw,
        )
        blind_loader = DataLoader(
            blind_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_pin
        )
        bl_sp_strict_loader = DataLoader(bl_sp_strict_ds, batch_size=128, shuffle=False, num_workers=0)
        bl_sp_loose_loader = DataLoader(bl_sp_loose_ds, batch_size=128, shuffle=False, num_workers=0)
        blind_report, blind_arr = evaluate(
            model,
            blind_loader,
            cfg,
            device,
            loss_fn,
            with_kpi=True,
            ctrl_params=ctrl_params,
            val_sp_strict_loader=bl_sp_strict_loader,
            val_sp_loose_loader=bl_sp_loose_loader,
        )
        _save_validation_npz(out_dir, blind_arr, filename="blind_predictions.npz")
        (out_dir / "blind_metrics.json").write_text(
            json.dumps(blind_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    (out_dir / "status.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "cl_sim_w_rmse": final_report["closed_loop_sim_validation"]["weighted_15min_rmse_c"],
                "sp_cl_curve_rmse_c": final_report.get(
                    "sp_step_loose_validation", {}
                ).get("sp_cl_mean_curve_rmse_c"),
                "best_selection_score": best_final_score,
                "elapsed_seconds": time.time() - started,
                "warning": (
                    "validation_metrics 为 Dev (10-01~10-15)；仅当显式开启 --eval-blind-test 时才输出零触碰 Blind Test；严禁在线下发"
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return final_report


def main() -> None:
    p = argparse.ArgumentParser(
        description="V8 控制导向分解炉温度轨迹预测训练脚本（联合多变量编码 + 可微闭环 + 闭环 GMM-IV + P10/P90 分位数）"
    )
    p.add_argument("--csv", required=True, help="5s 原始工业运行数据 CSV 路径")
    p.add_argument("--output", required=True, help="模型权重与三标尺评估报告输出目录")
    p.add_argument("--device", default="cuda:1", help="训练设备（如 cuda:0 / cpu）")
    p.add_argument("--window-stride", type=int, default=16, help="训练滑动窗口步长（15s 单位）")
    p.add_argument("--batch-size", type=int, default=384, help="训练与验证批次大小")
    p.add_argument("--stage1-epochs", type=int, default=10, help="第 1 轮 Step A 训练轮数")
    p.add_argument("--epochs", type=int, default=6, help="第 2+ 轮 Step A 微调轮数")
    p.add_argument("--polish-epochs", type=int, default=3, help="Step B 之后主干固定 S_phi 联合磨合轮数")
    p.add_argument("--min-epochs", type=int, default=4, help="Step A 早停最小轮数")
    p.add_argument("--patience", type=int, default=3, help="Step A 早停容忍轮数")
    p.add_argument("--workers", type=int, default=4, help="DataLoader 工作进程数")
    p.add_argument("--lr", type=float, default=3e-4, help="主干网络基准学习率")
    p.add_argument("--d-model", type=int, default=96, help="隐层维度（默认 96）")
    p.add_argument("--n-layers", type=int, default=3, help="Encoder 层数（默认 3）")

    # V8 可微闭环 / 消融 / 盲测开关
    p.add_argument("--no-diff-cl", action="store_true", help="消融：关闭可微闭环 Step A，退回开环 detach")
    p.add_argument("--no-exogenous", action="store_true", help="消融：关闭外生热平衡分支")
    p.add_argument("--no-gmm-iv", action="store_true", help="消融：关闭闭环 GMM-IV 辨识（冻结先验 S_0）")
    p.add_argument("--cl-coal-weight", type=float, default=1.0, help="Step A 可微闭环煤量轨迹 SmoothL1 权重")
    p.add_argument("--cl-coal-corr-weight", type=float, default=0.0, help="Step A 可微闭环煤量相关损失权重（V8.3 默认关闭）")
    p.add_argument("--cl-ol-aux-weight", type=float, default=0.0, help="Step A 开环一致性锚定权重（V8.3 默认关闭）")
    p.add_argument("--quantile-weight", type=float, default=0.25, help="Step A 独立分位数带宽 Pinball Loss 权重")
    p.add_argument("--iv-coal-weight", type=float, default=0.5, help="Step B 闭环煤量 IV 矩损失权重")
    p.add_argument("--u-min", type=float, default=2.0, help="物理给煤机下限 (t/h)")
    p.add_argument("--u-max", type=float, default=28.0, help="物理给煤机上限 (t/h)")
    p.add_argument("--eval-blind-test", action="store_true", help="仅锁模后开启：在 Blind Test (10-15~10-30) 运行一次性盲测")

    # EM 与 Step B GMM-IV 参数
    p.add_argument("--em-rounds", type=int, default=2, help="Step A 与 Step B EM 交替辨识轮数")
    p.add_argument("--iv-epochs", type=int, default=25, help="每轮 Step B IV 轮数")
    p.add_argument("--iv-lr", type=float, default=5e-4, help="Step B IV 学习率")
    p.add_argument("--iv-prior-weight", type=float, default=1.5, help="Step B 物理先验正则权重")
    p.add_argument("--gain-low", type=float, default=10.0, help="K_t 下界")
    p.add_argument("--gain-high", type=float, default=20.0, help="K_t 上界")
    p.add_argument("--tau-low", type=float, default=110.0, help="tau_t 下界 (s)")
    p.add_argument("--tau-high", type=float, default=280.0, help="tau_t 上界 (s)")
    p.add_argument("--state-logit-scale", type=float, default=1.0, help="状态网络 logit 缩放系数")

    args = p.parse_args()
    torch.set_num_threads(4)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA 但不可用")
    device = torch.device(args.device)
    report = train_one_fold(args, device)
    print("FINAL", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
