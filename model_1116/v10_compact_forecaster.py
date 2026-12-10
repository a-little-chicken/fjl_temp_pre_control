#!/usr/bin/env python3
"""V10 方案 A：极简双燃料状态自适应物理核 + 轻量因果 TCN + 模态条件光滑基多情景预测器。

第一性原理设计主线：
1. **统一双燃料物理层（`DualFuelKineticsPhysicsLayer`）**：
   - 尾煤（可控 MV）与替代燃料（可测扰动 DV）各采用一套长度 M=120 步（30min）的 1 阶 FOPDT 脉冲核，
     **彻底取消 15min 处 `/r[-1]` 截断放大**，使前端历史剥离、后端在途余热、未来受迫响应三者 100% 同源、零动态裂隙；
   - **燃烧动力学状态自适应煤核（高氧/高温释放快、低氧/低温释放慢）**：
     基于阿伦尼乌斯温度反应速率与氧扩散机理，构造严格单调、零黑盒的 2 参数物理速率律：
       z_T  = tanh((T(t0) - 900) / 40),   z_O2 = tanh((O2_clean(t0) - EMA_30m(O2_clean)) / 1.2)
       speed = clamp(alpha_T * z_T + alpha_O2 * z_O2, -0.45, +0.45)    (alpha_T >= 0, alpha_O2 >= 0)
       tau_u(s0)   = tau_u0   * exp(-speed)
       theta_u(s0) = clamp(theta_u0 * exp(-gamma_theta * speed), min=15s)
     既保证实时输出的阶跃序列 `S_u(s0)` 随工况单调平滑变化、直接赋能 5s MPC 动态矩阵，又严格守住纯滞后 >= 15s（零代数环）；
   - **修复 V9 `d_power` 双减煤量 Bug**：直接在纯热值扰动空间计算 `d_power = d_cal + tau_u * dd_cal/dt`，
     零扰动纯阶跃煤量下严格为 0。
2. **极简 12 维因果去漂移特征 + 修正版 `C1_O2` 抗反吹滤波（`causal_clean_o2_v10`）**：
   - 将反吹门限抬高至压缩空气物理区间（`v > 9.0%` 或单步跃升 `dv > 2.5% 且 v > 7.5%`），
     将开窑误杀率从 13.5%~17.3% 压至 <1%，彻底放行 `4~6%` 替代燃料断料/燃尽陡升脉冲；
   - 以窗首 4 步有效中位数冷启动 `last_good`，消除线上 60min 窗首拍误锁定。
3. **极简架构（~65K 参数，比 V9 缩小 10×）**：
   - 5 层因果深度可分离扩张 TCN (`D=64`, `d=(1,2,4,12,36)`) + 多尺度因果汇聚 + 10 维物理光滑基投影 `Φ [10, 60]`
     （Dev 实测重构真实自由轨迹 `RMSE=1.07℃, R²=0.9997`），从数学空间彻底封死 `30s/60s` 高频锯齿；
   - 模态条件嵌入 `e_m [5, 16]` + 高频燃烧态直连概率路由器 + 推理零开销 `aux_o2_head`。
4. **全样本反事实直训 + 严格固有评分规则（Energy Score）**：
   - 离线直接构造控制器无关的反事实纯热值真值 `y_cal_obs = (T - T0) - inflight_total - forced_coal_fut`，
     100% 自动+手动全样本无污染训练，默认零 60 步旧闭环 BPTT（可选轻量全自动闭环正则做消融对比）。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from control_forecast import (
    EXOG_V8_CLIP_BOUNDS,
    LADDER_HOT_TC_COLS,
    _build_matched_harmonic_bank,
    _causal_ema_1d,
    _causal_fopdt_1d,
    _causal_ols_slope_15s,
    aggregate_healthy_ladder_temps,
    fit_steady_state_heat_balance,
)
from loss_and_metrics import (
    base_metrics,
    calibrate_controller_scale,
    evaluate_controller_fit,
    kpi_metrics,
    pinball_quantile_loss,
    quantile_coverage_metrics,
    simulate_known_closed_loop_rollout,
    simulate_known_closed_loop_rollout_torch,
)

# 与 V9 完全一致的三段隔离日期与随机种子，保证 100% 同口径对比
CUT = pd.Timestamp("2026-10-01 00:00:00")
VAL_END = pd.Timestamp("2026-10-15 00:00:00")
BLIND_END = pd.Timestamp("2026-10-30 00:00:00")
SEED = 20261116


def set_seed(seed: int) -> None:
    """固定随机种子，确保实验可复现。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ===========================================================================
# Section 1: V10 极简全局配置
# ===========================================================================

@dataclass(frozen=True)
class CompactV10Config:
    """V10 方案 A 极简双燃料状态自适应预测器全局只读配置。"""

    # --- 1. 时间网格与窗口 ---
    history_steps: int = 240             # 过去 60min @ 15s = 240 步
    horizon_steps: int = 60              # 未来 15min @ 15s = 60 步
    kernel_steps: int = 120              # 物理脉冲核长度：30min @ 15s = 120 步（覆盖 >99.7% 稳态）
    dt_seconds: float = 15.0             # 离散步长（s）

    # --- 2. 双燃料基准物理参数（尾煤 MV + 替代燃料 DV，采用二阶 Erlang S 型曲线无 15m 截断放大）---
    coal_gain_c_per_tph: float = 15.0    # 尾煤稳态增益 K_u (℃ / (t/h))
    coal_tau_s: float = 200.0            # 尾煤基准时间常数 tau_u0 (s, 二阶 Erlang tau2 = 0.85 * tau_u0)
    coal_dead_s: float = 30.0            # 尾煤基准纯滞后 theta_u0 (s)
    af_gain_c_per_tph: float = 5.5       # 替代燃料短期等效在途增益 K_af ≈ 0.55*|beta_af|*K_u (℃ / (t/h))
    af_gain_scale: float = 0.55          # 替代燃料短期阻尼折算系数（平衡皮带称噪声与断料缺口）
    af_tau_s: float = 260.0              # 替代燃料燃烧主时间常数 tau_af0 (s)
    af_dead_s: float = 180.0             # 替代燃料输送+着火纯滞后 theta_af (s, 3min)
    kernel_order: int = 2                # 物理核阶数：2=二阶 Erlang S 曲线（贴合真实炉膛），1=一阶 FOPDT

    # --- 3. 燃烧动力学状态自适应系数（高氧/高温释放快，低氧/低温释放慢）---
    # 公式:
    #   有 O2 模式 (use_o2_sensor=True) : speed = clamp(alpha_T * tanh((T0-900)/40) + alpha_O2 * tanh((O2_0 - EMA30m)/1.2), -max_log_shift, +max_log_shift)
    #   无 O2 模式 (use_o2_sensor=False): speed = clamp(alpha_T * tanh((T0-900)/40), -max_log_shift, +max_log_shift)
    #   tau_u(s0)   = tau_u0   * exp(-speed)
    #   theta_u(s0) = clamp(theta_u0 * exp(-gamma_theta * speed), min=15.0)
    use_o2_sensor: bool = True           # 是否启用 C1/分解炉出口 O2 传感器通路（无表子公司自动设为 False）
    enable_kinetics_adapt: bool = True   # 是否启用高氧/高温快释放、低氧/低温慢释放的煤核状态自适应
    kinetics_alpha_temp: float = 0.20    # 温度动力学敏感系数 alpha_T >= 0
    kinetics_alpha_o2: float = 0.20      # 氧量动力学敏感系数 alpha_O2 >= 0（无 O2 模式强制归 0）
    kinetics_gamma_dead: float = 0.45    # 纯滞后随燃烧速率的联动指数 gamma_theta >= 0
    kinetics_af_tau_ratio: float = 0.35  # 替代燃料燃烧时间常数 tau_af 随炉温/氧量联动比例（输送纯滞后保持不变）
    kinetics_max_log_shift: float = 0.28 # V10.1 收紧速率对数边界（tau ∈ [151s, 265s]），兼顾预测与低温 MPC 响应力度
    temp_ref_c: float = 900.0            # 温度动力学中心参考点 (℃)
    temp_kinetics_scale_c: float = 40.0  # 温度动力学归一化尺度 (℃)
    o2_kinetics_scale_pct: float = 1.2   # 氧量动力学归一化尺度 (%)
    # --- 3b. C1_O2 短中期爆燃/燃尽单标量正向物理前馈（确保峰值前瞻窗口爆燃升温/燃尽降温 100% 正号）---
    enable_o2_burst_prior: bool = True   # 是否启用 1 标量非负物理爆燃脉冲前馈（无 O2 模式强制关闭）
    o2_burst_gain_min: float = 2.5       # 非负物理前馈增益下限 (℃/%)，防闭环均值回归吞噬短中期爆燃正号
    o2_burst_gain_init: float = 5.0      # 物理前馈初始总增益 (℃/%)
    o2_burst_rise_s: float = 90.0        # 爆燃脉冲上升时间常数 τ_rise (s)，默认 90s（兴业峰值 ~145s；快爆燃厂可配 35s）
    o2_burst_decay_s: float = 360.0      # 爆燃脉冲衰减时间常数 τ_decay (s)，默认 360s（快爆燃厂可配 110s 防 3~5m 拖尾过冲）

    # --- 4. 轻量 TCN 与光滑基多情景结构 ---
    n_scenarios: int = 5                 # 输出多情景数量 K=5
    d_model: int = 64                    # 轻量 TCN 隐层通道数
    modal_dim: int = 16                  # 可学习模态嵌入维度
    n_smooth_basis: int = 10             # 未来轨迹光滑基维度（2 指数热阶跃 + 8 低频谐波）
    n_pos_basis: int = 5                 # 非负光滑风险带宽基维度（严格保证 P10<=P50<=P90）
    dropout: float = 0.10                # 轻量 Dropout
    use_harmonic_prior: bool = True      # 是否叠加零参数纯扰动 17-周期匹配谐波先验
    use_aux_o2_head: bool = True         # 是否启用训练期未来 15m C1_O2 锁相辅助监督（推理零开销）
    # --- 4b. V10.2 全局物理先导输入与多任务辅助头（默认 False，100% 向后兼容旧 V10.1 权重）---
    use_global_precursor_ch: bool = False  # 开启后补齐 decompose_press / ladder_max(健康最高偶) / ladder_max 3m斜率至输入与直连摘要
    use_aux_lmax_head: bool = False        # 训练期全局多任务辅助监督：预测未来 15m 阶梯炉最高健康温 ΔT_lad_max (℃)
    use_aux_dp_head: bool = False          # 训练期全局多任务辅助监督：预测未来 15m 分解炉出口压力 ΔP_fjl (Pa)

    # --- 5. 热平衡与限幅标定常量 ---
    heat_balance_beta: tuple[float, float, float] = (9.0864, 0.02898, -0.6747)
    coal_mean_tph: float = 10.5
    coal_scale_tph: float = 5.0
    u_min_tph: float = 2.0
    u_max_tph: float = 28.0


# ===========================================================================
# Section 2: 修正版严格因果 C1_O2 抗反吹滤波 & 10 维辅助因果特征
# ===========================================================================

def causal_clean_o2_v10(
    series: np.ndarray,
    max_normal_o2: float = 9.0,
    jump_up_thresh: float = 2.5,
    jump_min_level: float = 7.5,
    settle_margin: float = 1.0,
    max_fall_step: float = -0.35,
    max_hold_steps: int = 40,
    reentry_blend_steps: int = 3,
    slope_mask_after_steps: int = 4,
    frozen_window: int = 40,
    frozen_min_std: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """修正版严格因果 C1_O2 抗压缩空气反吹与探头冻结滤波器（15s 步长）。

    相比 V9 旧版 `causal_clean_o2_hysteresis` 的两项关键修复：
    1. 抬高反吹触发门限至物理空气反吹区（`v > 9.0%` 或单步跃升 `dv > 2.5% 且 v > 7.5%`），
       彻底放行 `4~6%` 替代燃料断料/燃尽引起的真实氧量陡升（开窑误杀率从 13.5%~17.3% 压至 <1%）；
    2. `last_good` 以序列首 4 步有效值的中位数初始化，消除线上 60min 滑动窗首拍冷启动假锁定。

    返回: `(clean_o2 [N] float32, invalid_mask [N] float32 ∈ {0.0, 1.0})`。
    """
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    clean = np.empty(n, dtype=np.float32)
    mask = np.zeros(n, dtype=np.float32)
    if n == 0:
        return clean, mask

    # 窗首冷启动锚定：取前 4 步合法值中位数，避免以硬编码 2.5 引发假跳变
    head_valid = [float(v) for v in x[: min(4, n)] if math.isfinite(v) and 0.0 <= v <= max_normal_o2]
    last_good = float(np.median(head_valid)) if head_valid else 2.5
    prev_raw = last_good
    state = 0  # 0=正常, 1=反吹或回落尾翼
    hold = 0
    stable_cnt = 0
    blend_rem = 0
    mask_rem = 0

    for i in range(n):
        v = float(x[i])
        if not math.isfinite(v):
            clean[i] = last_good
            mask[i] = 1.0
            hold += 1
            continue

        dv = v - prev_raw
        oor = (v > max_normal_o2) or (v < -0.1)
        ju = (v - last_good) > jump_up_thresh and v > jump_min_level

        if state == 0:
            if oor or ju:
                state = 1
                hold = 1
                stable_cnt = 0
                clean[i] = last_good
                mask[i] = 1.0
            else:
                cv = min(max(v, 0.0), max_normal_o2)
                if blend_rem > 0:
                    w = 1.0 / float(blend_rem + 1)
                    cv = (1.0 - w) * last_good + w * cv
                    blend_rem -= 1
                clean[i] = cv
                last_good = cv
                if mask_rem > 0:
                    mask[i] = 1.0
                    mask_rem -= 1
        else:
            hold += 1
            near_base = 0.0 <= v <= (last_good + settle_margin)
            slope_settled = (dv >= max_fall_step) and (abs(dv) <= 0.8)
            if abs(dv) < 0.20 and 0.0 <= v <= max_normal_o2:
                stable_cnt += 1
            else:
                stable_cnt = 0
            can_exit = (not oor) and (
                (near_base and slope_settled)
                or (stable_cnt >= 3 and slope_settled)
                or (hold >= max_hold_steps)
            )
            if can_exit:
                state = 0
                hold = 0
                target_v = min(max(v, 0.0), max_normal_o2)
                blend_rem = max(reentry_blend_steps - 1, 0)
                mask_rem = max(slope_mask_after_steps - 1, 0)
                w = 1.0 / float(reentry_blend_steps + 1) if reentry_blend_steps > 0 else 1.0
                cv = (1.0 - w) * last_good + w * target_v
                clean[i] = cv
                last_good = cv
                mask[i] = 1.0
            else:
                clean[i] = last_good
                mask[i] = 1.0
        prev_raw = v

    # 严格因果探头堵塞冻结检测（10min 滚动标准差 < frozen_min_std）
    if n >= frozen_window:
        raw_f = np.where(np.isfinite(x), x, 0.0)
        cs = np.r_[0.0, np.cumsum(raw_f)]
        cs2 = np.r_[0.0, np.cumsum(raw_f * raw_f)]
        end = np.arange(1, n + 1, dtype=np.int64)
        start = np.maximum(0, end - frozen_window)
        cnt = (end - start).astype(np.float64)
        mu = (cs[end] - cs[start]) / cnt
        std = np.sqrt(np.maximum((cs2[end] - cs2[start]) / cnt - mu * mu, 0.0))
        frozen = (end >= frozen_window) & (std < frozen_min_std)
        mask = np.where(frozen, 1.0, mask).astype(np.float32)

    return clean, mask


def _build_fopdt_step_np(
    n_steps: int,
    dt_s: float,
    tau_s: float,
    dead_s: float,
    order: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """构造离散单位阶跃响应 s[m] 与脉冲响应 h[m]（长度 n_steps，无 15m 截断放大）。

    公式:
        order=1: s[m] = 1 - exp(-eff / tau_s)
        order=2: s[m] = 1 - (1 + eff / (0.85*tau_s)) * exp(-eff / (0.85*tau_s))   (二阶 Erlang S 型曲线)
        h[0] = s[0],  h[m] = s[m] - s[m - 1]  (m >= 1)
    """
    t_grid = np.arange(1, int(n_steps) + 1, dtype=np.float64) * float(dt_s)
    eff = np.maximum(0.0, t_grid - float(dead_s))
    if int(order) == 2:
        tau2 = max(0.85 * float(tau_s), 1.0)
        x = eff / tau2
        s = 1.0 - (1.0 + x) * np.exp(-x)
    else:
        s = 1.0 - np.exp(-eff / max(float(tau_s), 1.0))
    h = np.empty_like(s)
    h[0] = s[0]
    if len(s) > 1:
        h[1:] = s[1:] - s[:-1]
    return s.astype(np.float64), h.astype(np.float64)


def build_compact_aux_10ch(
    t_hist: np.ndarray,
    sp_hist: np.ndarray,
    u_hist: np.ndarray,
    raw_exog_win: np.ndarray,
    cfg: CompactV10Config,
    af_imp_kernel: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """构造 V10 极简 10 维去漂移辅助特征 `[L, 10]` 及当前氧量动力学状态 `o2_dev_now` (%)。

    10 维通道（与 DualFuelKineticsPhysicsLayer 生成的 `[d_cal, d_power]` 拼成完整 12 维输入）：
      0: t_rel         = (T(s) - T(t0)) / 50.0
      1: t_err         = (T(s) - SP(s)) / 50.0
      2: o2_def        = (EMA_30m(O2_clean) - O2_clean) / 1.0        (正=氧亏/爆燃，负=富氧/燃尽)
      3: o2_sl2m       = OLS_slope_2m(O2_clean) / 1.0 * valid        (负=爆燃急跌，正=燃尽急升)
      4: hb_imb_lagged = (r_lag - MA_30m(r_lag)) / 5.0               (滞后对齐热平衡瞬态失衡)
      5: lp_dev        = (ladder_press - EMA_30m) / 150.0            (超前炉温 30~60s)
      6: lm_dev        = (ladder_med - EMA_30m) / 80.0               (抗断偶阶梯炉健康中位温)
      7: sat_dev       = (sat_temp - EMA_30m) / 40.0                 (二次风温起伏)
      8: c5b_dev       = (c5b_valve - EMA_30m) / 15.0                (分料阀短期分配变动)
      9: kf_rel        = (kiln_feed - kiln_feed(t0)) / 30.0          (入窑投料量相对变化)

    同时返回 `o2_dev_now = O2_clean(t0) - EMA_30m(O2_clean)(t0)` (%)（正=当前富氧燃烧快，负=当前缺氧燃烧慢）。
    参数 `raw_exog_win`: `[L, 11]` = `[kf, af, c5b, sat, kcur, dp, lp, lmed, lhot, c1_o2_clean, c1_mask]`。
    """
    t = np.asarray(t_hist, dtype=np.float64)
    sp = np.nan_to_num(np.asarray(sp_hist, dtype=np.float64), nan=900.0, posinf=1050.0, neginf=750.0)
    u = np.asarray(u_hist, dtype=np.float64)
    ex = np.asarray(raw_exog_win, dtype=np.float64)
    l_steps = len(t)

    # 物理限幅防极端野值
    kf = np.clip(np.nan_to_num(ex[:, 0], nan=380.0), *EXOG_V8_CLIP_BOUNDS[0])
    af = np.clip(np.nan_to_num(ex[:, 1], nan=0.0), *EXOG_V8_CLIP_BOUNDS[1])
    c5b = np.clip(np.nan_to_num(ex[:, 2], nan=60.0), *EXOG_V8_CLIP_BOUNDS[2])
    sat = np.clip(np.nan_to_num(ex[:, 3], nan=1050.0), *EXOG_V8_CLIP_BOUNDS[3])
    lp = np.clip(np.nan_to_num(ex[:, 6], nan=-400.0), *EXOG_V8_CLIP_BOUNDS[6])
    lmed = np.clip(np.nan_to_num(ex[:, 7], nan=950.0), *EXOG_V8_CLIP_BOUNDS[7])
    c1_o2 = np.clip(np.nan_to_num(ex[:, 9], nan=2.5), 0.0, 21.0)
    c1_valid = 1.0 - np.clip(np.nan_to_num(ex[:, 10], nan=0.0), 0.0, 1.0)

    # 滞后对齐的替代燃料等效入炉量 af_lagged = h_af * af（严格因果左端复制填充）
    if af_imp_kernel is None:
        _, af_imp_kernel = _build_fopdt_step_np(
            cfg.kernel_steps, cfg.dt_seconds, cfg.af_tau_s, cfg.af_dead_s, order=cfg.kernel_order
        )
    k_len = len(af_imp_kernel)
    af_pad = np.pad(af, (k_len - 1, 0), mode="edge")
    af_lagged = np.convolve(af_pad, af_imp_kernel, mode="valid")[:l_steps]

    # 公式: u_eq_lag(s) = β0 + β_kf * kf(s) + β_af * af_lagged(s),  r_lag = u - u_eq_lag
    b0, b_kf, b_af = cfg.heat_balance_beta[:3]
    u_eq_lag = b0 + b_kf * kf + b_af * af_lagged
    r_lag = u - u_eq_lag
    cs_r = np.r_[0.0, np.cumsum(r_lag)]
    end_idx = np.arange(1, l_steps + 1, dtype=np.int64)
    start_idx = np.maximum(0, end_idx - min(120, l_steps))
    r_slow = (cs_r[end_idx] - cs_r[start_idx]) / (end_idx - start_idx)
    hb_imb = np.clip((r_lag - r_slow) / max(cfg.coal_scale_tph, 1.0), -6.0, 6.0)

    span30 = min(120, l_steps)
    if bool(getattr(cfg, "use_o2_sensor", True)):
        o2_ema30 = _causal_ema_1d(c1_o2, span_steps=span30).astype(np.float64)
        o2_def = np.clip((o2_ema30 - c1_o2) / 1.0, -5.0, 5.0)
        o2_dev_now = float(c1_o2[-1] - o2_ema30[-1])  # 正=富氧(快烧), 负=缺氧(慢烧)
        o2_sl2m = np.clip(_causal_ols_slope_15s(c1_o2, win=8) / 1.0, -5.0, 5.0) * c1_valid
        # 零延迟 150s 燃烧在途热势差（严格平移不变，乘 c1_valid 防探头反吹/掉线假脉冲，专抓 +1~+4m 爆燃与燃尽）
        q_comb = -c1_o2
        o2_gap150 = np.clip((q_comb - _causal_fopdt_1d(q_comb, tau_s=150.0, dt_s=cfg.dt_seconds)) / 1.0, -5.0, 5.0) * c1_valid
    else:
        # 无 O2 传感器模式：3 个氧量特征通道与当前氧量偏差严格归零，确保对外部缺失/噪声 O2 100% 不变
        o2_def = np.zeros(l_steps, dtype=np.float64)
        o2_sl2m = np.zeros(l_steps, dtype=np.float64)
        o2_gap150 = np.zeros(l_steps, dtype=np.float64)
        o2_dev_now = 0.0

    lp_dev = np.clip((lp - _causal_ema_1d(lp, span30)) / 150.0, -6.0, 6.0)
    lm_dev = np.clip((lmed - _causal_ema_1d(lmed, span30)) / 80.0, -6.0, 6.0)
    sat_dev = np.clip((sat - _causal_ema_1d(sat, span30)) / 40.0, -6.0, 6.0)
    c5b_dev = np.clip((c5b - _causal_ema_1d(c5b, span30)) / 15.0, -6.0, 6.0)
    kf_rel = np.clip((kf - kf[-1]) / 30.0, -6.0, 6.0)

    t_rel = np.clip((t - t[-1]) / 50.0, -6.0, 6.0)
    t_err = np.clip((t - sp) / 50.0, -6.0, 6.0)

    cols = [t_rel, t_err, o2_def, o2_sl2m, o2_gap150, hb_imb, lp_dev, lm_dev, sat_dev, c5b_dev, kf_rel]
    if bool(getattr(cfg, "use_global_precursor_ch", False)):
        # V10.2 全局物理先导通道（严格因果、零漂移平移不变）：
        #   dp_dev    = (decompose_press - EMA_30m) / 150.0               (炉膛气动波，超前 30~180s)
        #   lmax_dev  = (ladder_max - EMA_30m) / 80.0                     (阶梯炉健康最高偶，如宜春 t10，超前 3~5m)
        #   lmax_sl3m = (ladder_max(s) - ladder_max(s - 12)) / 40.0       (阶梯炉 3min 升温/降温速率)
        # 公式: ladder_max = ladder_med + clip(ladder_hot, 0, 300)
        dp = np.clip(np.nan_to_num(ex[:, 5], nan=-800.0), *EXOG_V8_CLIP_BOUNDS[5])
        lhot = np.clip(np.nan_to_num(ex[:, 8], nan=0.0), *EXOG_V8_CLIP_BOUNDS[8])
        lmax = lmed + lhot
        dp_dev = np.clip((dp - _causal_ema_1d(dp, span30)) / 150.0, -6.0, 6.0)
        lmax_dev = np.clip((lmax - _causal_ema_1d(lmax, span30)) / 80.0, -6.0, 6.0)
        if l_steps > 12:
            lmax_prev3m = np.concatenate([np.full(12, lmax[0], dtype=np.float64), lmax[:-12]])
        else:
            lmax_prev3m = np.full(l_steps, lmax[0], dtype=np.float64)
        lmax_sl3m = np.clip((lmax - lmax_prev3m) / 40.0, -6.0, 6.0)
        cols.extend([dp_dev, lmax_dev, lmax_sl3m])

    aux_feat = np.stack(cols, axis=-1).astype(np.float32)
    return aux_feat, o2_dev_now


# ===========================================================================
# Section 3: 统一双燃料动力学物理层（前后端 100% 同源，高氧高温快、低氧低温慢）
# ===========================================================================

class DualFuelKineticsPhysicsLayer(nn.Module):
    """统一双燃料燃烧动力学物理层（零黑盒，严格保证前端剥离 == 后端在途 + 未来受迫）。

    核心物理律（阿伦尼乌斯温度反应速率 × 气相氧扩散动力学）：
      z_T(s0)   = tanh((T(t0) - 900) / 40)
      z_O2(s0)  = tanh(o2_dev_now / 1.2)              # o2_dev_now = O2(t0) - EMA_30m(O2)
      speed(s0) = clamp(alpha_T * z_T + alpha_O2 * z_O2, -max_shift, +max_shift)
      tau_u(s0)   = tau_u0   * exp(-speed)            # 高氧/高温 -> tau 变小（放热快）；低氧/低温 -> tau 变大（放热慢）
      theta_u(s0) = clamp(theta_u0 * exp(-gamma_theta * speed), min=15.0)
      tau_af(s0)  = tau_af0  * exp(-af_ratio * speed) # 替代燃料燃烧时间常数轻度联动，机械输送滞后 theta_af=180s 保持不变

    离散统一核（长度 M=120 步=30min，无 15m 截断放大）：
      s_c[b, m] = 1 - exp(-max(0, (m + 1) * dt - theta_c[b]) / tau_c[b])
      h_c[b, m] = s_c[b, m] - s_c[b, m - 1]
    """

    def __init__(self, cfg: CompactV10Config):
        super().__init__()
        self.cfg = cfg
        self.dt_s = float(cfg.dt_seconds)
        self.m_len = int(cfg.kernel_steps)
        self.h_len = int(cfg.horizon_steps)

        # 注册时间网格与尾迹索引（常量 buffer）
        t_grid = torch.arange(1, self.m_len + 1, dtype=torch.float32) * self.dt_s  # [M]
        self.register_buffer("t_grid", t_grid)

        # 公式: W_tail[b, k, j] = K_c * (s_c[b, min(k+1+j, M-1)] - s_c[b, j]), k=0..H-1, j=0..M-2
        k_idx = torch.arange(self.h_len, dtype=torch.long)[:, None]        # [H, 1]
        j_idx = torch.arange(self.m_len - 1, dtype=torch.long)[None, :]    # [1, M-1]
        self.register_buffer("tail_fut_idx", (k_idx + 1 + j_idx).clamp(max=self.m_len - 1).contiguous().clone())
        self.register_buffer("tail_cur_idx", j_idx.expand(self.h_len, -1).contiguous().clone())

        # 未来受迫响应下三角 Toeplitz 滞后索引
        t_i = torch.arange(self.h_len, dtype=torch.long)[:, None]
        s_i = torch.arange(self.h_len, dtype=torch.long)[None, :]
        self.register_buffer("fut_lag_idx", (t_i - s_i).clamp(min=0))
        self.register_buffer("fut_causal_mask", (t_i >= s_i).to(torch.float32))

        # 动力学物理参数存为 buffer（可由训练集无偏 SP-Step 辨识校准并随 checkpoint 持久化）
        self.register_buffer("k_u", torch.tensor(float(cfg.coal_gain_c_per_tph), dtype=torch.float32))
        self.register_buffer("tau_u0", torch.tensor(float(cfg.coal_tau_s), dtype=torch.float32))
        self.register_buffer("dead_u0", torch.tensor(float(cfg.coal_dead_s), dtype=torch.float32))
        self.register_buffer("k_af", torch.tensor(float(cfg.af_gain_c_per_tph), dtype=torch.float32))
        self.register_buffer("tau_af0", torch.tensor(float(cfg.af_tau_s), dtype=torch.float32))
        self.register_buffer("dead_af0", torch.tensor(float(cfg.af_dead_s), dtype=torch.float32))
        self.register_buffer(
            "alpha_temp",
            torch.tensor(float(cfg.kinetics_alpha_temp if cfg.enable_kinetics_adapt else 0.0), dtype=torch.float32),
        )
        self.register_buffer(
            "alpha_o2",
            torch.tensor(
                float(cfg.kinetics_alpha_o2 if (cfg.enable_kinetics_adapt and getattr(cfg, "use_o2_sensor", True)) else 0.0),
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "gamma_dead",
            torch.tensor(float(cfg.kinetics_gamma_dead if cfg.enable_kinetics_adapt else 0.0), dtype=torch.float32),
        )
        self.register_buffer(
            "af_tau_ratio",
            torch.tensor(float(cfg.kinetics_af_tau_ratio if cfg.enable_kinetics_adapt else 0.0), dtype=torch.float32),
        )

    def set_kinetics_params(self, alpha_temp: float, alpha_o2: float, gamma_dead: float | None = None) -> None:
        """更新燃烧动力学敏感参数（仅允许非负，严格守住高氧/高温快释放的物理符号）。"""
        self.alpha_temp.fill_(max(0.0, float(alpha_temp)))
        self.alpha_o2.fill_(max(0.0, float(alpha_o2)))
        if gamma_dead is not None:
            self.gamma_dead.fill_(max(0.0, float(gamma_dead)))

    def compute_state_params(
        self,
        cur_temp_c: torch.Tensor,
        o2_dev_now: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """根据当前炉温 T(t0) 与氧量状态 o2_dev_now 计算逐样本物理参数 (tau_u, dead_u, tau_af, dead_af)。"""
        t0 = cur_temp_c.reshape(-1).to(torch.float32)
        o2 = o2_dev_now.reshape(-1).to(torch.float32)
        z_t = torch.tanh((t0 - float(self.cfg.temp_ref_c)) / max(float(self.cfg.temp_kinetics_scale_c), 1.0))
        z_o2 = torch.tanh(o2 / max(float(self.cfg.o2_kinetics_scale_pct), 0.1))

        # 公式: speed = clamp(alpha_T * z_T + alpha_O2 * z_O2, -max_shift, +max_shift)
        max_sh = float(self.cfg.kinetics_max_log_shift)
        speed = (self.alpha_temp * z_t + self.alpha_o2 * z_o2).clamp(-max_sh, max_sh)

        tau_u = self.tau_u0 * torch.exp(-speed)
        # 纯滞后下限严格 >= 15.0s，确保 s_u[:, 0] == 0.0（闭环零代数环）
        dead_u = (self.dead_u0 * torch.exp(-self.gamma_dead * speed)).clamp(min=self.dt_s, max=75.0)
        tau_af = self.tau_af0 * torch.exp(-self.af_tau_ratio * speed)
        dead_af = torch.full_like(dead_u, float(self.dead_af0.item()))
        return {
            "speed_index": speed,
            "tau_u": tau_u,
            "dead_u": dead_u,
            "tau_af": tau_af,
            "dead_af": dead_af,
            "k_u": torch.full_like(tau_u, float(self.k_u.item())),
            "k_af": torch.full_like(tau_af, float(self.k_af.item())),
        }

    def _build_step_and_impulse(
        self,
        tau_s: torch.Tensor,
        dead_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """批量构造长度 M 的离散单位阶跃响应 s [B, M] 与单位脉冲响应 h [B, M]（支持二阶 Erlang S 型曲线）。"""
        # 公式: order=2 -> s[b,m] = 1 - (1 + eff/(0.85*tau)) * exp(-eff/(0.85*tau)),  order=1 -> 1 - exp(-eff/tau)
        eff = torch.clamp(self.t_grid[None, :] - dead_s[:, None], min=0.0)  # [B, M]
        if int(self.cfg.kernel_order) == 2:
            tau2 = (0.85 * tau_s[:, None]).clamp_min(1.0)
            x = eff / tau2
            s = 1.0 - (1.0 + x) * torch.exp(-x)
        else:
            s = 1.0 - torch.exp(-eff / tau_s[:, None].clamp_min(1.0))
        s_prev = F.pad(s[:, :-1], (1, 0), value=0.0)
        h = (s - s_prev).clamp_min(0.0)
        return s, h

    def _causal_batch_conv(self, seq: torch.Tensor, h_imp: torch.Tensor) -> torch.Tensor:
        """按逐样本脉冲核 h_imp [B, M] 对历史序列 seq [B, L] 执行严格因果分组卷积，返回 [B, L]。"""
        bsz, l_steps = seq.shape
        # 左端复制填充 M-1 步（假设窗口前处于稳态）
        x_pad = F.pad(seq.unsqueeze(1), (self.m_len - 1, 0), mode="replicate").view(1, bsz, l_steps + self.m_len - 1)
        w_rev = h_imp.flip(dims=[1]).unsqueeze(1)  # [B, 1, M]
        out = F.conv1d(x_pad, w_rev, groups=bsz)   # [1, B, L]
        return out.view(bsz, l_steps)

    def _compute_inflight(
        self,
        hist_seq: torch.Tensor,
        s_unit: torch.Tensor,
        gain_k: torch.Tensor,
    ) -> torch.Tensor:
        """基于杜哈梅线性叠加精确计算过去 M-1 步已入炉燃料在未来 H 步的未尽在途余热 [B, H] (℃)。

        公式:
            Δx(-j) = x[L-1-j] - x[L-2-j],   j = 0 .. M-2
            ΔT_inflight[b, k] = K * sum_{j=0}^{M-2} (s[b, min(k+1+j, M-1)] - s[b, j]) * Δx[b, -j]
        """
        bsz, l_steps = hist_seq.shape
        tail_len = self.m_len - 1
        du_all = hist_seq[:, 1:] - hist_seq[:, :-1]  # [B, L-1]
        if du_all.shape[1] >= tail_len:
            du_recent = du_all[:, -tail_len:]
        else:
            du_recent = F.pad(du_all, (tail_len - du_all.shape[1], 0), value=0.0)
        du_lag = du_recent.flip(dims=[1])  # [B, M-1], j=0 对应最新增量 x(t0)-x(t0-1)

        s_fut = s_unit[:, self.tail_fut_idx]  # [B, H, M-1]
        s_cur = s_unit[:, self.tail_cur_idx]  # [B, H, M-1]
        w_tail = (s_fut - s_cur).clamp_min(0.0) * gain_k[:, None, None]  # [B, H, M-1]
        return torch.einsum("bhj,bj->bh", w_tail, du_lag)

    def compute_forced_delta(
        self,
        delta_u_fut: torch.Tensor,
        h_imp: torch.Tensor,
        gain_k: torch.Tensor,
    ) -> torch.Tensor:
        """按逐样本脉冲核 h_imp [B, M] 对未来增量 delta_u_fut [B, H] 做严格因果受迫卷积 [B, H] (℃)。"""
        h_h = h_imp[:, : self.h_len] * gain_k[:, None]  # [B, H]
        w_mat = h_h[:, self.fut_lag_idx] * self.fut_causal_mask[None, :, :]  # [B, H, H]
        return torch.bmm(w_mat, delta_u_fut.unsqueeze(-1)).squeeze(-1)

    def forward(
        self,
        temp_hist_raw: torch.Tensor,
        coal_hist_raw: torch.Tensor,
        af_hist_raw: torch.Tensor,
        o2_dev_now: torch.Tensor,
        candidate_future_coal: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """执行统一双燃料状态自适应物理剥离、在途余热与未来受迫响应计算。

        输入张量（均为原始物理单位：℃，t/h，%）：
            temp_hist_raw        : [B, L] 分解炉出口温度历史 (℃)
            coal_hist_raw        : [B, L] 尾煤实际流量历史 (t/h)
            af_hist_raw          : [B, L] 替代燃料流量历史 (t/h)
            o2_dev_now           : [B]    当前 C1_O2 相对 30m 均值偏差 (%)
            candidate_future_coal: 可选 [B, H] 候选未来尾煤序列 (t/h)
        """
        t_raw = temp_hist_raw.to(torch.float32)
        u_raw = coal_hist_raw.to(torch.float32)
        af_raw = af_hist_raw.to(torch.float32)
        cur_t = t_raw[:, -1]
        cur_u = u_raw[:, -1]

        sp = self.compute_state_params(cur_t, o2_dev_now)
        s_u, h_u = self._build_step_and_impulse(sp["tau_u"], sp["dead_u"])       # [B, M]
        s_af, h_af = self._build_step_and_impulse(sp["tau_af"], sp["dead_af"])   # [B, M]

        # 1. 前端双燃料历史剥离（锚定 t0 为 0）
        t_rel = t_raw - t_raw[:, -1:]
        u_rel = u_raw - u_raw[:, -1:]
        af_rel = af_raw - af_raw[:, -1:]
        t_coal_hist = self._causal_batch_conv(u_rel, h_u) * sp["k_u"][:, None]
        t_af_hist = self._causal_batch_conv(af_rel, h_af) * sp["k_af"][:, None]

        # 公式: d_cal(s) = (T(s)-T(t0)) - (T_u(s)-T_u(t0)) - (T_af(s)-T_af(t0))
        raw_d = t_rel - t_coal_hist - t_af_hist
        d_cal_c = raw_d - raw_d[:, -1:]  # [B, L] (℃)，末步严格 = 0

        # 修复后的瞬时纯热值功率：直接在纯扰动空间求逆惯性，零煤量二次扣减 Bug！
        # 公式: d_power(s) = d_cal(s) + tau_u(s0) * (d_cal(s) - d_cal(s - 3)) / (3 * dt_s)
        d_prev3 = F.pad(d_cal_c[:, :-3], (3, 0), mode="replicate")
        dd_dt = (d_cal_c - d_prev3) / (3.0 * self.dt_s)
        d_power_c = d_cal_c + sp["tau_u"][:, None] * dd_dt  # [B, L] (℃)

        # 2. 同源未来 15min 确定性在途余热（尾煤 + 替代燃料）
        inflight_coal_c = self._compute_inflight(u_raw, s_u, sp["k_u"])    # [B, H]
        inflight_af_c = self._compute_inflight(af_raw, s_af, sp["k_af"])   # [B, H]
        inflight_total_c = inflight_coal_c + inflight_af_c                  # [B, H]

        # 3. 实时状态自适应尾煤阶跃响应序列 S_u(s0) [B, H]（直接喂给 5s MPC 动态矩阵）
        step_response_full = s_u[:, : self.h_len] * sp["k_u"][:, None]      # [B, H]
        if candidate_future_coal is not None:
            du_fut = candidate_future_coal.to(torch.float32) - cur_u[:, None]
            forced_delta_c = self.compute_forced_delta(du_fut, h_u, sp["k_u"])
        else:
            forced_delta_c = torch.zeros(t_raw.shape[0], self.h_len, device=t_raw.device, dtype=torch.float32)

        # 近期 15m / 30m 纯热值扰动波动强度（供工况门控与概率路由）
        std_15m = (d_cal_c[:, -60:].std(dim=1) / 30.0).clamp(0.0, 4.0)
        std_30m = (d_cal_c[:, -120:].std(dim=1) / 30.0).clamp(0.0, 4.0)
        regime_amp = torch.stack([std_15m, std_30m], dim=-1)  # [B, 2]

        return {
            "d_cal_c": d_cal_c,
            "d_power_c": d_power_c,
            "regime_amp": regime_amp,
            "inflight_coal_c": inflight_coal_c,
            "inflight_af_c": inflight_af_c,
            "inflight_total_c": inflight_total_c,
            "step_response_full": step_response_full,
            "forced_delta_c": forced_delta_c,
            "h_u": h_u,
            "k_u": sp["k_u"],
            "tau_u": sp["tau_u"],
            "dead_u": sp["dead_u"],
            "tau_af": sp["tau_af"],
            "speed_index": sp["speed_index"],
        }


# ===========================================================================
# Section 4: 轻量因果深度可分离 TCN + 10 维光滑基多情景模型（~65K 参数）
# ===========================================================================

class CausalDepthwiseSeparableTCNBlock(nn.Module):
    """严格因果深度可分离扩张卷积残差块（左复制填充，极低参数量且保留高频热脉冲）。"""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.10):
        super().__init__()
        self.pad_left = 2 * int(dilation)
        self.dw = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation, groups=channels, padding=0)
        self.pw1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(4, channels)
        self.drop = nn.Dropout(dropout)
        self.pw2 = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, D, L] -> [B, D, L]"""
        h = F.pad(x, (self.pad_left, 0), mode="replicate")
        h = self.pw1(self.dw(h))
        h = self.drop(F.gelu(self.norm(h)))
        h = self.pw2(h)
        return x + h


def _build_physics_smooth_basis(horizon_steps: int = 60, dt_seconds: float = 15.0) -> tuple[torch.Tensor, torch.Tensor]:
    """构造 10 维物理+低频光滑轨迹基 `Phi [10, H]` 与 5 维非负光滑带宽基 `Phi_pos [5, H]`。

    公式（每条基函数在 t=0 处严格为 0，数学上 100% 封死 30s/60s 高频锯齿）：
        Phi     = [1-exp(-t/90), 1-exp(-t/240), sin(j*pi*tau), 1-cos(j*pi*tau)]_{j=1..4}
        Phi_pos = [1-exp(-t/90), 1-exp(-t/240), tau, tau^2, sin(pi*tau)] >= 0
    Dev 3,302 窗实测重构真实自由轨迹 RMSE = 1.07℃ (R² = 0.9997)。
    """
    k = torch.arange(1, horizon_steps + 1, dtype=torch.float32)
    t_s = k * float(dt_seconds)
    tau = k / float(horizon_steps)

    e90 = 1.0 - torch.exp(-t_s / 90.0)
    e240 = 1.0 - torch.exp(-t_s / 240.0)
    b_list = [e90, e240]
    for j in (1.0, 2.0, 3.0, 4.0):
        b_list.append(torch.sin(j * math.pi * tau))
        b_list.append(1.0 - torch.cos(j * math.pi * tau))
    phi = torch.stack(b_list, dim=0)  # [10, H]

    phi_pos = torch.stack([e90, e240, tau, tau.square(), torch.sin(math.pi * tau)], dim=0)  # [5, H] >= 0
    return phi, phi_pos


class CompactTCNScenarioForecaster(nn.Module):
    """V10 方案 A 主模型：双燃料状态自适应物理层 + 轻量因果 TCN + 模态条件 10 维光滑基多情景。

    输出字典与 V9 (`RouteCMultiScenarioForecaster`) 100% 接口兼容，可直接接入线上 5s SLSQP MPC 与既有评估体系。
    """

    def __init__(self, cfg: CompactV10Config):
        super().__init__()
        self.cfg = cfg
        self.n_scenarios = int(cfg.n_scenarios)
        self.d_model = int(cfg.d_model)
        self.modal_dim = int(cfg.modal_dim)

        # 1. 统一双燃料燃烧动力学物理层（0 可训练参数，支持 SP-Step 标定）
        self.physics = DualFuelKineticsPhysicsLayer(cfg)

        # 2. 零参数纯扰动 17-周期匹配谐波银行（提供周期相位锚点）
        t_hist = torch.arange(cfg.history_steps, dtype=torch.float32)
        t_centered = t_hist - t_hist.mean()
        self.register_buffer("t_centered", t_centered)
        self.register_buffer("t_var", (t_centered ** 2).sum().clamp_min(1.0))
        a_bank, phi_fut = _build_matched_harmonic_bank(
            history_steps=cfg.history_steps,
            horizon_steps=cfg.horizon_steps,
            dt_seconds=cfg.dt_seconds,
            n_periods=17,
        )
        self.register_buffer("a_bank", a_bank)
        self.register_buffer("phi_fut", phi_fut)
        self.register_buffer("h_norm", torch.linspace(0.0, 1.0, cfg.horizon_steps))

        # 3. 固定光滑基矩阵 Phi [10, H] & 非负风险带宽基 Phi_pos [5, H] & 短中期爆燃脉冲基 psi_burst [H]
        phi, phi_pos = _build_physics_smooth_basis(cfg.horizon_steps, cfg.dt_seconds)
        self.register_buffer("phi_basis", phi)
        self.register_buffer("phi_pos_basis", phi_pos)
        # 公式: psi_burst(k) = (1 - exp(-t_k / τ_rise)) * exp(-t_k / τ_decay)
        #   达峰时刻 t* = τ_rise * ln(1 + τ_decay / τ_rise)（默认 90/360s -> t*=145s；快爆燃 35/110s -> t*=50s）
        t_fut_s = torch.arange(1, cfg.horizon_steps + 1, dtype=torch.float32) * float(cfg.dt_seconds)
        burst_rise_s = max(float(getattr(cfg, "o2_burst_rise_s", 90.0)), 5.0)
        burst_decay_s = max(float(getattr(cfg, "o2_burst_decay_s", 360.0)), 15.0)
        psi_burst = (1.0 - torch.exp(-t_fut_s / burst_rise_s)) * torch.exp(-t_fut_s / burst_decay_s)
        self.register_buffer("psi_o2_burst", psi_burst)  # [H]

        # 单标量非负 C1_O2 短中期爆燃物理前馈增益 k_burst = gain_min + softplus(raw_o2_burst_gain) (℃/%)
        # 无 O2 传感器模式下强制关闭，避免引入无意义的死参数
        if cfg.enable_o2_burst_prior and getattr(cfg, "use_o2_sensor", True):
            delta_init = max(float(cfg.o2_burst_gain_init) - float(cfg.o2_burst_gain_min), 0.2)
            raw_init = math.log(math.expm1(delta_init))
            self.raw_o2_burst_gain = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))
        else:
            self.raw_o2_burst_gain = None

        # 4. 轻量单流因果深度可分离 TCN 编码器（V10.1: 13 维输入; V10.2 全局先导: 16 维输入 -> D=64）
        self.use_global_precursor_ch = bool(getattr(cfg, "use_global_precursor_ch", False))
        in_ch = 16 if self.use_global_precursor_ch else 13
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_ch, self.d_model, kernel_size=3, padding=0),
            nn.GELU(),
        )
        self.tcn_blocks = nn.ModuleList([
            CausalDepthwiseSeparableTCNBlock(self.d_model, dilation=d, dropout=cfg.dropout)
            for d in (1, 2, 4, 12, 36)
        ])
        # 多尺度因果时间汇聚：[末拍 15s, 近 5m 均值, 近 20m 均值, 全 60m 均值] -> D
        self.pool_proj = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )

        # 高频直连摘要维度 c_fast:
        #   V10.1 (7 维): [o2_def_0, o2_sl2m_0, o2_gap150_0, d_power_0, std_15m, std_30m, t_err_0]
        #   V10.2 (10 维): 追加 [dp_dev_0, lmax_dev_0, lmax_sl3m_0]
        fast_dim = 10 if self.use_global_precursor_ch else 7
        cond_dim = self.d_model + fast_dim

        if cfg.use_harmonic_prior:
            self.harm_gate_net = nn.Linear(cond_dim, 2)
            nn.init.zeros_(self.harm_gate_net.weight)
            nn.init.constant_(self.harm_gate_net.bias, -1.0)

        # 5. 模态条件光滑基多情景解码器（K=5 独立模态嵌入，共享非线性条件映射 -> 10 维基系数）
        modal_init = torch.empty(self.n_scenarios, self.modal_dim)
        nn.init.orthogonal_(modal_init)
        self.modal_emb = nn.Parameter(modal_init * 0.5)
        self.scenario_basis_mlp = nn.Sequential(
            nn.Linear(cond_dim + self.modal_dim, self.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(self.d_model, cfg.n_smooth_basis),
        )
        # 6. 高频燃烧态直连情景概率路由器
        self.scenario_prob_head = nn.Sequential(
            nn.Linear(cond_dim, 32),
            nn.GELU(),
            nn.Linear(32, self.n_scenarios),
        )
        # 7. 非负光滑风险带校准头（保证 P10 <= P50 <= P90 零交叉且 C^∞ 光滑）
        self.spread_basis_head = nn.Linear(cond_dim, cfg.n_pos_basis * 2)
        nn.init.zeros_(self.spread_basis_head.weight)
        nn.init.constant_(self.spread_basis_head.bias, -1.5)

        # 8. 训练期未来 15m 物理先导多任务辅助头（推理零额外输入依赖；用于强迫共享隐表征学懂燃烧与炉膛气动波）
        if cfg.use_aux_o2_head and getattr(cfg, "use_o2_sensor", True):
            self.aux_o2_basis_head = nn.Linear(cond_dim, cfg.n_smooth_basis)
        else:
            self.aux_o2_basis_head = None
        if bool(getattr(cfg, "use_aux_lmax_head", False)):
            self.aux_lmax_basis_head = nn.Linear(cond_dim, cfg.n_smooth_basis)
        else:
            self.aux_lmax_basis_head = None
        if bool(getattr(cfg, "use_aux_dp_head", False)):
            self.aux_dp_basis_head = nn.Linear(cond_dim, cfg.n_smooth_basis)
        else:
            self.aux_dp_basis_head = None

    def _compute_harmonic_prior(self, d_cal_c: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """在纯热值扰动空间执行零参数 17-周期匹配谐波外推，并由 cond 门控阻尼。"""
        y = d_cal_c.to(torch.float32)
        y_mean = y.mean(dim=1, keepdim=True)
        slope = ((y - y_mean) * self.t_centered[None, :]).sum(dim=1, keepdim=True) / self.t_var
        y_det = (y - y_mean) - slope * self.t_centered[None, :]
        coeffs = torch.einsum("bl,mcl->bmc", y_det, self.a_bank)
        amp2 = coeffs.square().sum(dim=-1)
        w_spec = F.softmax(amp2 / (amp2.mean(dim=-1, keepdim=True) + 1e-4) * 2.0, dim=-1)
        fut_raw = (w_spec[:, :, None] * torch.einsum("bmc,mch->bmh", coeffs, self.phi_fut)).sum(dim=1)
        g_raw = self.harm_gate_net(cond)
        gate = torch.sigmoid(g_raw[:, 0:1]) * 1.0
        damp = F.softplus(g_raw[:, 1:2]) + 0.15
        return fut_raw * torch.exp(-damp * self.h_norm[None, :]) * gate

    def forward(
        self,
        temp_hist_raw: torch.Tensor,
        coal_hist_raw: torch.Tensor,
        af_hist_raw: torch.Tensor,
        aux_10ch: torch.Tensor,
        o2_dev_now: torch.Tensor,
        candidate_future_coal: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """端到端前向推理，返回与 V9 100% 兼容的物理量纲预测字典（单位：℃，t/h，s）。"""
        bsz = temp_hist_raw.shape[0]
        dtype = temp_hist_raw.dtype

        # Step 1: 双燃料动力学物理层（前后端 100% 同源）
        phys = self.physics(
            temp_hist_raw=temp_hist_raw,
            coal_hist_raw=coal_hist_raw,
            af_hist_raw=af_hist_raw,
            o2_dev_now=o2_dev_now,
            candidate_future_coal=candidate_future_coal,
        )
        d_cal_norm = (phys["d_cal_c"] / 30.0).clamp(-6.0, 6.0).to(dtype)
        d_pow_norm = (phys["d_power_c"] / 45.0).clamp(-6.0, 6.0).to(dtype)

        # Step 2: 拼接 12 维紧凑输入 [B, L, 12] -> 轻量 5 层因果 TCN
        x12 = torch.cat([d_cal_norm.unsqueeze(-1), d_pow_norm.unsqueeze(-1), aux_10ch.to(dtype)], dim=-1)
        h = self.in_proj(F.pad(x12.transpose(1, 2), (2, 0), mode="replicate"))  # [B, D, L]
        for blk in self.tcn_blocks:
            h = blk(h)

        # 多尺度因果池化：[当前拍, 近5m(20步), 近20m(80步), 全60m(240步)]
        h_last = h[:, :, -1]
        h_5m = h[:, :, -20:].mean(dim=2)
        h_20m = h[:, :, -80:].mean(dim=2)
        h_60m = h.mean(dim=2)
        z = self.pool_proj(torch.cat([h_last, h_5m, h_20m, h_60m], dim=-1))  # [B, D]

        # 高频燃烧与扰动摘要直连（跳过池化延迟）
        c_fast_list = [
            aux_10ch[:, -1, 2].to(dtype),
            aux_10ch[:, -1, 3].to(dtype),
            aux_10ch[:, -1, 4].to(dtype),
            d_pow_norm[:, -1],
            phys["regime_amp"][:, 0].to(dtype),
            phys["regime_amp"][:, 1].to(dtype),
            aux_10ch[:, -1, 1].to(dtype),
        ]
        if self.use_global_precursor_ch:
            c_fast_list.extend([
                aux_10ch[:, -1, 11].to(dtype),
                aux_10ch[:, -1, 12].to(dtype),
                aux_10ch[:, -1, 13].to(dtype),
            ])
        c_fast = torch.stack(c_fast_list, dim=-1)  # [B, 7 or 10]
        cond = torch.cat([z, c_fast], dim=-1)  # [B, D + fast_dim]

        # Step 3: 模态条件光滑基多情景解码 [B, K, H]
        cond_k = cond.unsqueeze(1).expand(bsz, self.n_scenarios, -1)           # [B, K, D+6]
        emb_k = self.modal_emb.unsqueeze(0).expand(bsz, -1, -1).to(dtype)      # [B, K, M_dim]
        basis_coeffs = self.scenario_basis_mlp(torch.cat([cond_k, emb_k], dim=-1)) * 25.0  # [B, K, 10]
        cal_scenarios = torch.matmul(basis_coeffs, self.phi_basis.to(dtype))   # [B, K, H] (℃)
        if self.cfg.use_harmonic_prior:
            d_prior = self._compute_harmonic_prior(phys["d_cal_c"], cond).to(dtype)
            cal_scenarios = cal_scenarios + d_prior[:, None, :]

        # V10.1 单标量非负 C1_O2 短中期爆燃/燃尽物理前馈（探头掉线时 o2_gap150_0==0 自动无感归零）
        # 公式: ΔT_o2_burst(k) = (gain_min + softplus(raw)) * o2_gap150(t0) * (1 - exp(-t_k/90)) * exp(-t_k/360)
        if self.raw_o2_burst_gain is not None:
            k_burst = (float(self.cfg.o2_burst_gain_min) + F.softplus(self.raw_o2_burst_gain)).clamp(0.0, 20.0).to(dtype)
            o2_gap_now = aux_10ch[:, -1, 4].to(dtype)  # [B] (%)
            o2_burst_delta = (k_burst * o2_gap_now)[:, None] * self.psi_o2_burst.to(dtype)[None, :]  # [B, H]
            cal_scenarios = cal_scenarios + o2_burst_delta[:, None, :]

        # 确定性叠加双燃料在途余热 -> 完整自由演进情景 ΔT_free^(m) [B, K, H]
        inflight_tot = phys["inflight_total_c"].to(dtype)
        free_scenarios = cal_scenarios + inflight_tot[:, None, :]

        # Step 4: 条件概率分布与期望轨迹
        scen_logits = self.scenario_prob_head(cond)          # [B, K]
        scen_probs = F.softmax(scen_logits, dim=-1)          # [B, K]
        cal_mean = (scen_probs[:, :, None] * cal_scenarios).sum(dim=1)
        free_mean = (scen_probs[:, :, None] * free_scenarios).sum(dim=1)

        # Step 5: 非负光滑风险带（融合情景离散度 + 校准残差，保证零交叉与 C^∞ 光滑）
        sp_raw = F.softplus(self.spread_basis_head(cond)) * 10.0  # [B, 2 * n_pos_basis]
        n_pb = self.cfg.n_pos_basis
        lo_res = torch.matmul(sp_raw[:, :n_pb], self.phi_pos_basis.to(dtype))
        hi_res = torch.matmul(sp_raw[:, n_pb:], self.phi_pos_basis.to(dtype))
        scen_hi = (free_scenarios.max(dim=1).values - free_mean).clamp_min(0.0)
        scen_lo = (free_mean - free_scenarios.min(dim=1).values).clamp_min(0.0)
        lower_spread = 0.5 * scen_lo.detach() + lo_res
        upper_spread = 0.5 * scen_hi.detach() + hi_res

        forced_delta = phys["forced_delta_c"].to(dtype)
        temp_delta = free_mean + forced_delta

        out = {
            "cal_scenarios_c": cal_scenarios,          # [B, K, H] 纯热值扰动情景（扣除在途余热）
            "cal_mean_c": cal_mean,                    # [B, H]    纯热值扰动期望
            "free_scenarios_c": free_scenarios,        # [B, K, H] 完整自由演进情景（含双燃料在途）
            "scenario_logits": scen_logits,            # [B, K]
            "scenario_probs": scen_probs,              # [B, K]
            "disturb_delta_c": free_mean,              # V9 兼容键
            "free_delta_c": free_mean,                 # [B, H]
            "forced_delta_c": forced_delta,            # [B, H]
            "inflight_coal_c": phys["inflight_coal_c"].to(dtype),
            "inflight_af_c": phys["inflight_af_c"].to(dtype),
            "inflight_total_c": inflight_tot,
            "temperature_delta_c": temp_delta,         # [B, H]
            "lower_spread_c": lower_spread,            # [B, H]
            "upper_spread_c": upper_spread,            # [B, H]
            "pred_q10_delta_c": temp_delta - lower_spread,
            "pred_q50_delta_c": temp_delta,
            "pred_q90_delta_c": temp_delta + upper_spread,
            "step_response_full": phys["step_response_full"].to(dtype),
            "k_t": phys["k_u"].to(dtype),
            "tau_t": phys["tau_u"].to(dtype),
            "dead_time_t": phys["dead_u"].to(dtype),
            "tau_af_t": phys["tau_af"].to(dtype),
            "speed_index": phys["speed_index"].to(dtype),
        }
        if self.aux_o2_basis_head is not None:
            o2_coeffs = self.aux_o2_basis_head(cond)  # [B, 10]
            out["aux_fut_o2_delta"] = torch.matmul(o2_coeffs, self.phi_basis.to(dtype))  # [B, H] (%)
        if self.aux_lmax_basis_head is not None:
            # 未来 15m 阶梯炉最高健康温相对变化 ΔT_lad_max(t+1..H) [B, H] (℃)
            lmax_coeffs = self.aux_lmax_basis_head(cond) * 40.0  # [B, 10]
            out["aux_fut_lmax_delta"] = torch.matmul(lmax_coeffs, self.phi_basis.to(dtype))
        if self.aux_dp_basis_head is not None:
            # 未来 15m 分解炉出口压力相对变化 ΔP_fjl(t+1..H) [B, H] (Pa)
            dp_coeffs = self.aux_dp_basis_head(cond) * 80.0  # [B, 10]
            out["aux_fut_dp_delta"] = torch.matmul(dp_coeffs, self.phi_basis.to(dtype))
        return out


# ===========================================================================
# Section 5: 严格固有评分规则 —— 轨迹 Energy Score 损失
# ===========================================================================

class TrajectoryEnergyScoreLoss(nn.Module):
    """多维轨迹 Energy Score 严格固有评分损失（Gneiting & Raftery 2007）。

    公式（带远期递增权重 w_k = (0.5 + 1.5*(k/(H-1))^2) / mean）：
        ||v||_W = sqrt(mean_k(w_k * v_k^2) + eps)
        ES(P, y) = sum_m pi_m * ||y_hat^(m) - y||_W
                   - 0.5 * beta_rep * sum_m sum_j pi_m * pi_j * ||y_hat^(m) - y_hat^(j)||_W
    当 beta_rep = 1.0 时严格为固有评分规则，唯一全局最优解即为真实条件分布 p(y | x)。
    """

    def __init__(self, horizon_steps: int = 60, beta_rep: float = 1.0, eps: float = 1e-4):
        super().__init__()
        x = torch.linspace(0.0, 1.0, int(horizon_steps))
        w = 0.5 + 1.5 * x.square()
        self.register_buffer("horizon_weights", w / w.mean())
        self.beta_rep = float(beta_rep)
        self.eps = float(eps)

    def forward(
        self,
        scenarios: torch.Tensor,
        probs: torch.Tensor,
        target: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """scenarios: [B, K, H], probs: [B, K], target: [B, H], sample_weights: 可选 [B] -> scalar loss dict."""
        w = self.horizon_weights.to(device=scenarios.device, dtype=torch.float32)  # [H]
        sc = scenarios.float()
        pr = probs.float()
        tg = target.float()

        # 项 1：期望准确度 E_P[||Y_hat - y||_W] [B]
        diff_y = sc - tg[:, None, :]  # [B, K, H]
        dist_y = torch.sqrt((diff_y.square() * w[None, None, :]).mean(dim=2) + self.eps)  # [B, K]
        acc_per = (pr * dist_y).sum(dim=1)  # [B]

        # 项 2：情景间期望距离 0.5 * E_{P,P}[||Y_hat - Y_hat'||_W] [B]（自动按真实条件不确定性撑开）
        diff_pair = sc[:, :, None, :] - sc[:, None, :, :]  # [B, K, K, H]
        dist_pair = torch.sqrt((diff_pair.square() * w[None, None, None, :]).mean(dim=3) + self.eps)  # [B, K, K]
        # 对角线 m==j 处减去 sqrt(eps) 避免常数偏移
        eye = torch.eye(sc.shape[1], device=sc.device, dtype=torch.float32)[None, :, :]
        dist_pair = (dist_pair - eye * math.sqrt(self.eps)).clamp_min(0.0)
        pair_w = pr[:, :, None] * pr[:, None, :]  # [B, K, K]
        div_per = 0.5 * (pair_w * dist_pair).sum(dim=(1, 2))  # [B]

        if sample_weights is not None:
            sw = sample_weights.to(device=sc.device, dtype=torch.float32).reshape(-1).clamp_min(0.0)
            sw_norm = sw / sw.mean().clamp_min(1e-6)
            acc_term = (acc_per * sw_norm).mean()
            div_term = (div_per * sw_norm).mean()
        else:
            acc_term = acc_per.mean()
            div_term = div_per.mean()

        es = acc_term - self.beta_rep * div_term
        return {"energy_score": es, "acc_term": acc_term, "div_term": div_term}


# ===========================================================================
# Section 6: 无偏 SP-Step 燃烧动力学参数核查/校准 + 数据集加载
# ===========================================================================

class V10CompactDataset(Dataset):
    """V10 极简滑动窗口数据集（返回原始物理历史序列 + 10 维因果去漂移特征 + 未来真值与控制器初值）。"""

    def __init__(
        self,
        temp: np.ndarray,
        coal: np.ndarray,
        af: np.ndarray,
        sp_arr: np.ndarray,
        exog_11: np.ndarray,
        auto_arr: np.ndarray,
        u_min_arr: np.ndarray,
        u_max_arr: np.ndarray,
        times: pd.DatetimeIndex,
        origins: np.ndarray,
        cfg: CompactV10Config,
    ):
        self.temp = np.asarray(temp, dtype=np.float32)
        self.coal = np.asarray(coal, dtype=np.float32)
        self.af = np.asarray(af, dtype=np.float32)
        self.sp = np.asarray(sp_arr, dtype=np.float32)
        self.exog_11 = np.asarray(exog_11, dtype=np.float32)
        self.auto = np.asarray(auto_arr, dtype=np.float32)
        self.u_min = np.asarray(u_min_arr, dtype=np.float32)
        self.u_max = np.asarray(u_max_arr, dtype=np.float32)
        self.times = times
        self.origins = np.asarray(origins, dtype=np.int64)
        self.cfg = cfg
        _, self._af_imp = _build_fopdt_step_np(
            cfg.kernel_steps, cfg.dt_seconds, cfg.af_tau_s, cfg.af_dead_s, order=cfg.kernel_order
        )

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, j: int) -> dict[str, torch.Tensor]:
        i = int(self.origins[j])
        cfg = self.cfg
        s_idx = i - cfg.history_steps + 1
        e_idx = i + 1
        fut_sl = slice(i + 1, i + cfg.horizon_steps + 1)

        t_h = self.temp[s_idx:e_idx]
        u_h = self.coal[s_idx:e_idx]
        af_h = self.af[s_idx:e_idx]
        sp_h = self.sp[s_idx:e_idx]
        ex_h = self.exog_11[s_idx:e_idx]

        aux_10, o2_dev_now = build_compact_aux_10ch(t_h, sp_h, u_h, ex_h, cfg, af_imp_kernel=self._af_imp)

        e_cur = float(self.temp[i] - self.sp[i])
        e_prev = float(self.temp[i - 1] - self.sp[i - 1]) if i > 0 else e_cur
        prev_de = float(e_cur - e_prev)
        prev_du = float(self.coal[i] - self.coal[i - 1]) if i > 0 else 0.0
        is_full_auto = bool(np.all(self.auto[fut_sl] > 0.5))

        # 未来 15m 真实 C1_O2 相对变化（仅用于训练期辅助锁相监督，推理零依赖）
        fut_o2_d = np.clip(self.exog_11[fut_sl, 9] - self.exog_11[i, 9], -6.0, 6.0).astype(np.float32)
        fut_o2_v = (1.0 - np.clip(self.exog_11[fut_sl, 10], 0.0, 1.0)).astype(np.float32)
        if self.exog_11[i, 10] > 0.5:
            fut_o2_v[:] = 0.0

        # V10.2 全局物理先导未来 15m 辅助监督目标（阶梯炉最高健康温 ΔT_lad_max 与分解炉出口压 ΔP_fjl，推理零额外输入依赖）
        # 公式: lmax = ladder_med + clip(ladder_hot, 0, 300)
        lmax_cur = float(self.exog_11[i, 7] + np.clip(self.exog_11[i, 8], 0.0, 300.0))
        lmax_fut = self.exog_11[fut_sl, 7] + np.clip(self.exog_11[fut_sl, 8], 0.0, 300.0)
        lmax_ok = np.isfinite(lmax_fut) & (lmax_fut > 400.0) & (lmax_fut < 1350.0)
        if not (math.isfinite(lmax_cur) and 400.0 < lmax_cur < 1350.0):
            lmax_ok[:] = False
        fut_lmax_d = np.clip(np.nan_to_num(lmax_fut - lmax_cur, nan=0.0), -250.0, 250.0).astype(np.float32)
        fut_lmax_v = lmax_ok.astype(np.float32)

        dp_cur = float(self.exog_11[i, 5])
        dp_fut = self.exog_11[fut_sl, 5]
        dp_ok = np.isfinite(dp_fut) & (dp_fut > -4000.0) & (dp_fut < 1000.0)
        if not (math.isfinite(dp_cur) and -4000.0 < dp_cur < 1000.0):
            dp_ok[:] = False
        fut_dp_d = np.clip(np.nan_to_num(dp_fut - dp_cur, nan=0.0), -600.0, 600.0).astype(np.float32)
        fut_dp_v = dp_ok.astype(np.float32)

        return {
            "t_hist": torch.from_numpy(t_h.copy()),
            "u_hist": torch.from_numpy(u_h.copy()),
            "af_hist": torch.from_numpy(af_h.copy()),
            "aux_10": torch.from_numpy(aux_10),
            "o2_dev_now": torch.tensor(o2_dev_now, dtype=torch.float32),
            "cur_t": torch.tensor(float(self.temp[i]), dtype=torch.float32),
            "cur_u": torch.tensor(float(self.coal[i]), dtype=torch.float32),
            "cur_sp": torch.tensor(float(self.sp[i]), dtype=torch.float32),
            "fut_t": torch.from_numpy(self.temp[fut_sl].copy()),
            "fut_u": torch.from_numpy(self.coal[fut_sl].copy()),
            "fut_sp": torch.from_numpy(self.sp[fut_sl].copy()),
            "prev_err": torch.tensor(e_cur, dtype=torch.float32),
            "prev_de": torch.tensor(prev_de, dtype=torch.float32),
            "prev_du": torch.tensor(prev_du, dtype=torch.float32),
            "is_full_auto": torch.tensor(1.0 if is_full_auto else 0.0, dtype=torch.float32),
            "u_min": torch.tensor(float(self.u_min[i]), dtype=torch.float32),
            "u_max": torch.tensor(float(self.u_max[i]), dtype=torch.float32),
            "fut_c1_o2_delta": torch.from_numpy(fut_o2_d),
            "fut_c1_o2_valid": torch.from_numpy(fut_o2_v),
            "fut_lmax_delta": torch.from_numpy(fut_lmax_d),
            "fut_lmax_valid": torch.from_numpy(fut_lmax_v),
            "fut_dp_delta": torch.from_numpy(fut_dp_d),
            "fut_dp_valid": torch.from_numpy(fut_dp_v),
            "ts": torch.tensor(self.times[i].value, dtype=torch.int64),
        }


def resolve_time_splits(
    times: pd.DatetimeIndex,
    origins: np.ndarray,
    horizon_steps: int,
    split_mode: str = "fixed",
    train_end: str | None = None,
    val_end: str | None = None,
    blind_end: str | None = None,
    dev_days: float = 14.0,
    blind_days: float = 15.0,
    post_blind_days: float = 20.0,
    split_ratios: tuple[float, float, float, float] = (0.70, 0.10, 0.10, 0.10),
    buffer_gap_minutes: float = 60.0,
    full_train: bool = False,
) -> dict[str, Any]:
    """统一解析多子公司可配置防泄漏时序切分边界（严格时间序 + 相邻边界 >= buffer_gap 隔离带）。

    支持 3 种模式 + 全量锁模模式：
      1. `full_train=True`  : 合并全量窗口训练，近 `dev_days` 天仅作收敛自检切片；
      2. `split_mode="fixed"`     : 按显式指定日期（未传时兼容兴业基准 2026-10-01/10-15/10-30）切分；
      3. `split_mode="auto_days"` : 从数据实际末尾倒推 `post_blind_days / blind_days / dev_days` 自动切分；
      4. `split_mode="auto_ratio"`: 按有效开窑完整 75m 窗口序位按比例（默认 70/10/10/10%）切分，
                                    天然避开整段停窑大修空窗，推荐新子公司首选。

    防泄漏硬约束（公式）:
      Train     : t_end < cut_ts
      Dev       : t_orig >= cut_ts + Δ_gap  且  t_end < val_end_ts
      Blind     : t_orig >= val_end_ts + Δ_gap  且  t_end < blind_end_ts
      PostBlind : t_orig >= blind_end_ts + Δ_gap
      (Δ_gap 默认 60min，保证验证/盲测窗口的历史 60min 输入 0% 跨越前一段终点)
    """
    if len(origins) == 0:
        raise ValueError(f"有效开窑完整 75min 窗口数为 0（数据范围 {times[0]} ~ {times[-1]}），请检查开窑筛选条件与时间轴！")

    t_orig = times[origins]
    t_end = times[origins + horizon_steps]
    gap = pd.Timedelta(minutes=float(buffer_gap_minutes))

    if full_train:
        recent_cut = times[-1] - pd.Timedelta(days=float(dev_days))
        val_ids = origins[t_orig >= recent_cut]
        if len(val_ids) == 0:
            # 若最后 dev_days 天刚好停窑，取末尾 10% 有效窗口作收敛自检
            val_ids = origins[max(0, int(len(origins) * 0.90)) :]
            recent_cut = times[val_ids[0]]
        return {
            "split_mode": "full_train",
            "cut_ts": times[-1] + pd.Timedelta(seconds=1),
            "val_end_ts": times[-1] + pd.Timedelta(seconds=1),
            "blind_end_ts": times[-1] + pd.Timedelta(seconds=1),
            "recent_cut_ts": recent_cut,
            "buffer_gap_minutes": float(buffer_gap_minutes),
            "train_ids": origins,
            "val_ids": val_ids,
            "blind_ids": np.array([], dtype=np.int64),
            "post_blind_ids": np.array([], dtype=np.int64),
        }

    mode = str(split_mode).strip().lower()
    if mode == "fixed":
        cut_ts = pd.Timestamp(train_end) if train_end else CUT
        val_end_ts = pd.Timestamp(val_end) if val_end else (cut_ts + pd.Timedelta(days=float(dev_days)) if train_end else VAL_END)
        blind_end_ts = pd.Timestamp(blind_end) if blind_end else (val_end_ts + pd.Timedelta(days=float(blind_days)) if (train_end or val_end) else BLIND_END)
    elif mode == "auto_days":
        t_last = times[-1]
        blind_end_ts = t_last - pd.Timedelta(days=float(post_blind_days)) if post_blind_days > 0 else (t_last + pd.Timedelta(seconds=1))
        val_end_ts = blind_end_ts - pd.Timedelta(days=float(blind_days))
        cut_ts = val_end_ts - pd.Timedelta(days=float(dev_days))
    elif mode == "auto_ratio":
        r_tr, r_dev, r_bl, r_pb = (float(x) for x in split_ratios)
        r_sum = r_tr + r_dev + r_bl + r_pb
        if r_tr <= 0.0 or r_dev <= 0.0 or abs(r_sum - 1.0) > 1e-3:
            raise ValueError(f"非法 split_ratios={split_ratios}，须满足 train>0, dev>0 且总和为 1.0")
        n_tot = len(origins)
        i_tr = min(max(1, int(round(n_tot * r_tr))), n_tot - 2)
        i_dev = min(max(i_tr + 1, int(round(n_tot * (r_tr + r_dev)))), n_tot - 1)
        cut_ts = times[origins[i_tr] + horizon_steps]
        val_end_ts = times[origins[i_dev] + horizon_steps]
        if r_pb > 1e-6:
            i_bl = min(max(i_dev + 1, int(round(n_tot * (r_tr + r_dev + r_bl)))), n_tot - 1)
            blind_end_ts = times[origins[i_bl] + horizon_steps]
        else:
            blind_end_ts = times[-1] + pd.Timedelta(seconds=1)
    else:
        raise ValueError(f"不支持的 split_mode={split_mode!r}，可选: fixed / auto_days / auto_ratio")

    if not (cut_ts < val_end_ts <= blind_end_ts):
        raise ValueError(f"切分时间边界必须严格递增: cut={cut_ts}, val_end={val_end_ts}, blind_end={blind_end_ts}")

    train_ids = origins[t_end < cut_ts]
    val_ids = origins[(t_orig >= cut_ts + gap) & (t_end < val_end_ts)]
    blind_ids = origins[(t_orig >= val_end_ts + gap) & (t_end < blind_end_ts)]
    post_blind_ids = origins[t_orig >= blind_end_ts + gap]

    if len(train_ids) == 0 or len(val_ids) == 0:
        raise ValueError(
            f"切分后训练集或验证集为空 (train={len(train_ids)}, dev={len(val_ids)})！"
            f"数据范围=[{times[0]} ~ {times[-1]}]，当前切分边界=[cut={cut_ts}, val_end={val_end_ts}, blind_end={blind_end_ts}]。"
            f"新子公司请使用 --split-mode auto_ratio（推荐）或 auto_days，或显式传入 --train-end/--val-end/--blind-end。"
        )

    return {
        "split_mode": mode,
        "cut_ts": cut_ts,
        "val_end_ts": val_end_ts,
        "blind_end_ts": blind_end_ts,
        "recent_cut_ts": cut_ts,
        "buffer_gap_minutes": float(buffer_gap_minutes),
        "train_ids": train_ids,
        "val_ids": val_ids,
        "blind_ids": blind_ids,
        "post_blind_ids": post_blind_ids,
    }


def load_v10_data(
    csv_path: str | Path,
    stride: int = 16,
    o2_mode: str = "auto",
    enable_kinetics_adapt: bool = True,
    kinetics_alpha_temp: float = 0.22,
    kinetics_alpha_o2: float = 0.22,
    kinetics_gamma_dead: float = 0.45,
    o2_burst_rise_s: float = 90.0,
    o2_burst_decay_s: float = 360.0,
    use_aux_o2_head: bool = True,
    use_global_precursor_ch: bool = False,
    use_aux_lmax_head: bool = False,
    use_aux_dp_head: bool = False,
    coal_gain_c_per_tph: float = 15.0,
    coal_tau_s: float = 200.0,
    coal_dead_s: float = 30.0,
    af_gain_scale: float = 0.55,
    af_gain_override: float | None = None,
    af_tau_s: float = 260.0,
    af_dead_s: float = 180.0,
    kernel_order: int = 2,
    full_train: bool = False,
    split_mode: str = "fixed",
    train_end: str | None = None,
    val_end: str | None = None,
    blind_end: str | None = None,
    dev_days: float = 14.0,
    blind_days: float = 15.0,
    post_blind_days: float = 20.0,
    split_ratios: tuple[float, float, float, float] = (0.70, 0.10, 0.10, 0.10),
    buffer_gap_minutes: float = 60.0,
) -> dict[str, Any]:
    """加载源 5s CSV（支持有 O2 传感器与无 O2 传感器双模式，15s 时间轴、可配置切分与控制器标定）。"""
    header_cols = set(pd.read_csv(csv_path, nrows=0).columns)
    c5b_col = "c5b_valve" if "c5b_valve" in header_cols else "c5b_valve_sp"
    ladder_p_col = "ladder_pressure" if "ladder_pressure" in header_cols else "ladder_press"
    # 支持 c1_o2（首选）或 decomp_o2（备用），均缺失时自动按无 O2 传感器处理，不再报错崩溃
    o2_col: str | None = "c1_o2" if "c1_o2" in header_cols else ("decomp_o2" if "decomp_o2" in header_cols else None)
    ladder_tc_cols = (
        list(LADDER_HOT_TC_COLS)
        if all(c in header_cols for c in LADDER_HOT_TC_COLS)
        else sorted(c for c in header_cols if c.startswith("ladder_t") and c[8:].isdigit())
    )
    cols = [
        "time", "decompose_temp", "feed_actual", "feed_set",
        "kiln_feed", "alt_fuel", c5b_col, "sat_temp", "kiln_current",
        "decompose_press", "decompose_temp_sp", "wmc_auto_switch",
        ladder_p_col, *ladder_tc_cols,
    ]
    if o2_col is not None:
        cols.append(o2_col)
    for lim_col in ("wmc_low_limit", "wmc_high_limit"):
        if lim_col in header_cols:
            cols.append(lim_col)

    frame = pd.read_csv(csv_path, usecols=cols, low_memory=False)
    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    if frame["time"].duplicated().any() or not frame["time"].is_monotonic_increasing:
        raise ValueError("时间戳重复或乱序")
    frame = frame.iloc[::3].reset_index(drop=True)  # 保持与 V9 100% 同切片索引以公平同台对比

    times = pd.DatetimeIndex(frame["time"])
    temp = frame["decompose_temp"].to_numpy(np.float32)
    coal = frame["feed_actual"].to_numpy(np.float32)
    sat = frame["sat_temp"].to_numpy(np.float32)
    af = np.clip(np.nan_to_num(frame["alt_fuel"].to_numpy(np.float32), nan=0.0), 0.0, 40.0)
    sp = np.clip(frame["decompose_temp_sp"].ffill().fillna(900.0).to_numpy(np.float32), 750.0, 1050.0)
    auto = np.nan_to_num(frame["wmc_auto_switch"].to_numpy(np.float32), nan=0.0)
    u_min_arr = (
        np.clip(frame["wmc_low_limit"].ffill().bfill().fillna(2.0).to_numpy(np.float32), 0.0, 30.0)
        if "wmc_low_limit" in frame.columns
        else np.full_like(coal, 2.0)
    )
    u_max_arr = (
        np.clip(frame["wmc_high_limit"].ffill().bfill().fillna(28.0).to_numpy(np.float32), 0.5, 30.0)
        if "wmc_high_limit" in frame.columns
        else np.full_like(coal, 28.0)
    )
    u_max_arr = np.maximum(u_max_arr, u_min_arr + 0.5).astype(np.float32)

    tc_mat = np.column_stack([frame[c].to_numpy(np.float32) for c in ladder_tc_cols])
    ladder_med, ladder_hot, _ = aggregate_healthy_ladder_temps(tc_mat)

    if o2_col is not None:
        c1_raw = frame[o2_col].to_numpy(np.float64)
        c1_fin = c1_raw[np.isfinite(c1_raw) & (c1_raw >= 0.0) & (c1_raw < 19.5)]
        c1_med = float(np.median(c1_fin)) if len(c1_fin) > 0 else 3.0
        c1_max_norm = 15.0 if c1_med > 6.0 else 9.0
        c1_clean, c1_mask = causal_clean_o2_v10(c1_raw, max_normal_o2=c1_max_norm)
    else:
        c1_raw = np.full(len(frame), np.nan, dtype=np.float64)
        c1_clean = np.full(len(frame), 2.5, dtype=np.float32)
        c1_mask = np.ones(len(frame), dtype=np.float32)

    exog_11 = np.column_stack([
        frame["kiln_feed"].to_numpy(np.float32),
        af,
        frame[c5b_col].to_numpy(np.float32),
        sat,
        frame["kiln_current"].to_numpy(np.float32),
        frame["decompose_press"].to_numpy(np.float32),
        frame[ladder_p_col].to_numpy(np.float32),
        ladder_med,
        ladder_hot,
        c1_clean,
        c1_mask,
    ]).astype(np.float32)

    valid = np.isfinite(temp) & np.isfinite(coal) & np.isfinite(sat) & (temp > 800.0) & (sat > 800.0)
    hist_steps, hor_steps = 240, 60
    bad_prefix = np.r_[0, np.cumsum(~valid)]
    first = hist_steps - 1
    last = len(frame) - hor_steps - 1
    origins = np.arange(first, last + 1, stride, dtype=np.int64)
    keep = (bad_prefix[origins + hor_steps + 1] - bad_prefix[origins - hist_steps + 1]) == 0
    origins = origins[keep]

    sp_info = resolve_time_splits(
        times=times,
        origins=origins,
        horizon_steps=hor_steps,
        split_mode=split_mode,
        train_end=train_end,
        val_end=val_end,
        blind_end=blind_end,
        dev_days=dev_days,
        blind_days=blind_days,
        post_blind_days=post_blind_days,
        split_ratios=split_ratios,
        buffer_gap_minutes=buffer_gap_minutes,
        full_train=full_train,
    )
    cut_ts = sp_info["cut_ts"]
    val_end_ts = sp_info["val_end_ts"]
    blind_end_ts = sp_info["blind_end_ts"]
    if full_train:
        train_mask = valid.copy()
        val_mask = valid & np.asarray(times >= sp_info["recent_cut_ts"], dtype=bool)
        blind_mask = val_mask
    else:
        train_mask = valid & np.asarray(times < cut_ts, dtype=bool)
        val_mask = valid & np.asarray((times >= cut_ts) & (times < val_end_ts), dtype=bool)
        blind_mask = valid & np.asarray((times >= val_end_ts) & (times < blind_end_ts), dtype=bool)

    hb_beta = fit_steady_state_heat_balance(exog_11[train_mask, 0], af[train_mask], coal[train_mask])
    # 公式: K_af = |β_2| * K_u * af_gain_scale（由该厂实测/辨识尾煤增益 K_u 与热平衡替代率 |β_2| 能量守恒推导）
    # 若显式指定 af_gain_override 则直接采用；若无替代燃料（af_gain_scale <= 0）则自动置 0.0 关闭替代燃料物理核
    k_u_nom = max(float(coal_gain_c_per_tph), 1.0)
    if af_gain_override is not None:
        af_gain = max(0.0, float(af_gain_override))
    elif float(af_gain_scale) <= 0.0:
        af_gain = 0.0
    else:
        af_gain = float(np.clip(abs(hb_beta[2]) * k_u_nom * float(af_gain_scale), 1.5, 0.9 * k_u_nom))

    times_ns = times.asi8
    ctrl_params = calibrate_controller_scale(
        temp=temp, sp=sp, feed_set=coal, valid_mask=train_mask, auto_mask=auto > 0.5,
        time_ns=times_ns, u_min_arr=u_min_arr, u_max_arr=u_max_arr,
    )
    ctrl_params["val_du_corr"] = evaluate_controller_fit(
        temp=temp, sp=sp, feed_set=coal, valid_mask=val_mask, auto_mask=auto > 0.5,
        params=ctrl_params, time_ns=times_ns, u_min_arr=u_min_arr, u_max_arr=u_max_arr,
    )

    # 解析有/无 O2 传感器模式：auto 按 Train 开窑段有效率与掩码率自动判定，on/off 显式锁定
    o2_mode_norm = str(o2_mode).strip().lower()
    if o2_mode_norm not in ("auto", "on", "off"):
        raise ValueError(f"不支持的 o2_mode={o2_mode!r}，可选: auto / on / off")
    train_o2_finite_frac = float(np.isfinite(c1_raw[train_mask]).mean()) if train_mask.any() else 0.0
    train_o2_mask_frac = float(c1_mask[train_mask].mean()) if train_mask.any() else 1.0
    if o2_mode_norm == "off":
        use_o2_sensor = False
    elif o2_mode_norm == "on":
        if train_o2_finite_frac < 0.10:
            raise ValueError(
                f"显式指定 --o2-mode on，但训练集开窑段 O2 有效率仅 {train_o2_finite_frac*100:.1f}% "
                f"(o2_col={o2_col})！无 O2 传感器子公司请使用 --o2-mode off 或 auto。"
            )
        use_o2_sensor = True
    else:
        use_o2_sensor = (o2_col is not None) and (train_o2_finite_frac >= 0.50) and (train_o2_mask_frac < 0.40)

    eff_alpha_o2 = float(kinetics_alpha_o2) if use_o2_sensor else 0.0
    eff_enable_o2_burst = bool(use_o2_sensor)
    eff_use_aux_o2 = bool(use_aux_o2_head) and bool(use_o2_sensor)

    cfg = CompactV10Config(
        history_steps=hist_steps,
        horizon_steps=hor_steps,
        coal_gain_c_per_tph=k_u_nom,
        coal_tau_s=max(float(coal_tau_s), 30.0),
        coal_dead_s=max(float(coal_dead_s), 15.0),
        af_gain_c_per_tph=af_gain,
        af_gain_scale=float(af_gain_scale),
        af_tau_s=max(float(af_tau_s), 30.0),
        af_dead_s=max(float(af_dead_s), 15.0),
        kernel_order=int(kernel_order),
        use_o2_sensor=bool(use_o2_sensor),
        enable_kinetics_adapt=enable_kinetics_adapt,
        kinetics_alpha_temp=kinetics_alpha_temp,
        kinetics_alpha_o2=eff_alpha_o2,
        kinetics_gamma_dead=kinetics_gamma_dead,
        enable_o2_burst_prior=eff_enable_o2_burst,
        o2_burst_rise_s=max(float(o2_burst_rise_s), 5.0),
        o2_burst_decay_s=max(float(o2_burst_decay_s), 15.0),
        use_aux_o2_head=eff_use_aux_o2,
        use_global_precursor_ch=bool(use_global_precursor_ch),
        use_aux_lmax_head=bool(use_aux_lmax_head),
        use_aux_dp_head=bool(use_aux_dp_head),
        heat_balance_beta=hb_beta,
        coal_mean_tph=float(np.nanmean(coal[train_mask])),
        coal_scale_tph=max(float(np.nanstd(coal[train_mask])), 1e-3),
    )

    train_ids = sp_info["train_ids"]
    val_ids = sp_info["val_ids"]
    blind_ids = sp_info["blind_ids"]
    post_blind_ids = sp_info["post_blind_ids"]

    return {
        "temp": temp, "coal": coal, "af": af, "sp": sp, "exog_11": exog_11,
        "auto": auto, "u_min_arr": u_min_arr, "u_max_arr": u_max_arr, "times": times,
        "train_ids": train_ids, "val_ids": val_ids, "blind_ids": blind_ids, "post_blind_ids": post_blind_ids,
        "cfg": cfg, "ctrl_params": ctrl_params,
        "data_start": str(times[0]),
        "data_end": str(times[-1]),
        "full_train": bool(full_train),
        "split_config": {
            "split_mode": sp_info["split_mode"],
            "train_end": str(cut_ts),
            "val_end": str(val_end_ts),
            "blind_end": str(blind_end_ts),
            "buffer_gap_minutes": sp_info["buffer_gap_minutes"],
        },
        "c1_mask_diag": {
            "o2_mode_requested": o2_mode_norm,
            "use_o2_sensor": bool(use_o2_sensor),
            "o2_source_col": o2_col or "none",
            "train_o2_finite_frac": round(train_o2_finite_frac, 5),
            "train_kiln_on_mask_frac": round(train_o2_mask_frac, 5),
            "dev_kiln_on_mask_frac": round(float(c1_mask[val_mask].mean()), 5) if val_mask.any() else 0.0,
            "blind_kiln_on_mask_frac": round(float(c1_mask[blind_mask].mean()), 5) if blind_mask.any() else 0.0,
        },
    }


# ===========================================================================
# Section 7: 三项物理虚拟阶跃自检（煤动力学自适应 + 替代燃料断料 + C1_O2 爆燃/燃尽）
# ===========================================================================

@torch.no_grad()
def virtual_physics_audit(
    model: CompactTCNScenarioForecaster,
    device: torch.device,
) -> dict[str, Any]:
    """执行上线硬准入三项物理自检：
    1. 尾煤虚拟阶跃 + 燃烧动力学单调性检验（高氧/高温释放快 vs 常态 vs 低氧/低温释放慢，叠加误差 == 0）；
    2. 替代燃料断料检验（18 -> 0 t/h 持续 2min/5min，必须给出明确负向降温预警）；
    3. C1_O2 爆燃骤降（2.5 -> 0.5%）与燃尽陡升（2.5 -> 4.5%）单变量方向检验。
    """
    was_train = model.training
    model.eval()
    cfg = model.cfg
    L = cfg.history_steps
    _, af_imp = _build_fopdt_step_np(
        cfg.kernel_steps, cfg.dt_seconds, cfg.af_tau_s, cfg.af_dead_s, order=cfg.kernel_order
    )

    def _make_base(t0: float = 900.0, o2_tail_offset: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_h = np.full(L, t0, dtype=np.float32)
        sp_h = np.full(L, 900.0, dtype=np.float32)
        u_h = np.full(L, 12.5, dtype=np.float32)
        af_h = np.full(L, 18.0, dtype=np.float32)
        ex = np.zeros((L, 11), dtype=np.float32)
        ex[:, 0] = 400.0   # kiln_feed
        ex[:, 1] = 18.0    # alt_fuel
        ex[:, 2] = 60.0    # c5b
        ex[:, 3] = 1100.0  # sat_temp
        ex[:, 4] = 850.0   # kiln_current
        ex[:, 5] = -1100.0 # decompose_press
        ex[:, 6] = -400.0  # ladder_press
        ex[:, 7] = 1000.0  # ladder_med
        ex[:, 8] = 100.0   # ladder_hot
        ex[:, 9] = 2.5     # c1_o2_clean
        ex[:, 10] = 0.0    # mask
        if abs(o2_tail_offset) > 1e-6:
            ex[-4:, 9] = np.clip(2.5 + o2_tail_offset, 0.2, 7.0)
        return t_h, sp_h, u_h, af_h, ex

    def _infer(t_h, sp_h, u_h, af_h, ex, fut_u=None):
        aux_10, o2_dev = build_compact_aux_10ch(t_h, sp_h, u_h, ex, cfg, af_imp_kernel=af_imp)
        fc = np.full(cfg.horizon_steps, float(u_h[-1]), dtype=np.float32) if fut_u is None else fut_u
        out = model(
            temp_hist_raw=torch.from_numpy(t_h[None]).to(device),
            coal_hist_raw=torch.from_numpy(u_h[None]).to(device),
            af_hist_raw=torch.from_numpy(af_h[None]).to(device),
            aux_10ch=torch.from_numpy(aux_10[None]).to(device),
            o2_dev_now=torch.tensor([o2_dev], dtype=torch.float32, device=device),
            candidate_future_coal=torch.from_numpy(fc[None]).to(device),
        )
        return {k: v[0].cpu().numpy() for k, v in out.items()}

    # 1) 煤阶跃 + 高氧/高温 vs 常态 vs 低氧/低温 动力学速度对比
    t0, sp0, u0, af0, ex0 = _make_base(900.0, 0.0)
    r_base = _infer(t0, sp0, u0, af0, ex0)
    r_p1 = _infer(t0, sp0, u0, af0, ex0, fut_u=np.full(cfg.horizon_steps, 13.5, dtype=np.float32))
    r_p2 = _infer(t0, sp0, u0, af0, ex0, fut_u=np.full(cfg.horizon_steps, 14.5, dtype=np.float32))
    dt_p1 = r_p1["temperature_delta_c"] - r_base["temperature_delta_c"]
    dt_p2 = r_p2["temperature_delta_c"] - r_base["temperature_delta_c"]
    sup_err = float(np.max(np.abs(dt_p2 - 2.0 * dt_p1)))

    r_fast = _infer(*_make_base(940.0, +1.5))   # 高温 940℃ + 富氧 +1.5%
    r_slow = _infer(*_make_base(860.0, -1.5))   # 低温 860℃ + 缺氧 -1.5%
    sr_fast = r_fast["step_response_full"]
    sr_norm = r_base["step_response_full"]
    sr_slow = r_slow["step_response_full"]

    coal_check = {
        "dead_15s_zero": bool(abs(float(sr_norm[0])) < 1e-6),
        "monotone_ok": bool(np.all(np.diff(sr_norm) >= -1e-6)),
        "superposition_max_err_c": round(sup_err, 6),
        "tau_fast_s": round(float(r_fast["tau_t"]), 1),
        "tau_norm_s": round(float(r_base["tau_t"]), 1),
        "tau_slow_s": round(float(r_slow["tau_t"]), 1),
        "dead_fast_s": round(float(r_fast["dead_time_t"]), 1),
        "dead_norm_s": round(float(r_base["dead_time_t"]), 1),
        "dead_slow_s": round(float(r_slow["dead_time_t"]), 1),
        "sr_3m_fast_norm_slow": [round(float(sr_fast[11]), 2), round(float(sr_norm[11]), 2), round(float(sr_slow[11]), 2)],
        "sr_5m_fast_norm_slow": [round(float(sr_fast[19]), 2), round(float(sr_norm[19]), 2), round(float(sr_slow[19]), 2)],
        "kinetics_order_ok": bool(
            (sr_fast[11] > sr_norm[11] > sr_slow[11]) if cfg.enable_kinetics_adapt else True
        ),
    }

    # 2) 替代燃料断料检验（18 -> 0 t/h 持续 2min / 5min；无替代燃料厂自动切换零泄露不变性核验）
    af_check: dict[str, Any] = {}
    if float(cfg.af_gain_c_per_tph) <= 1e-6:
        af_check["mode"] = "no_alt_fuel"
        af_check["pass_altfuel_drop_sign"] = True
    else:
        for label, n_drop in [("stop_2m", 8), ("stop_5m", 20)]:
            af_d = af0.copy()
            af_d[-n_drop:] = 0.0
            ex_d = ex0.copy()
            ex_d[:, 1] = af_d
            r_d = _infer(t0, sp0, u0, af_d, ex_d)
            df = r_d["free_delta_c"] - r_base["free_delta_c"]
            af_check[label] = {
                "d_3m": round(float(df[11]), 2),
                "d_5m": round(float(df[19]), 2),
                "d_10m": round(float(df[39]), 2),
                "d_15m": round(float(df[59]), 2),
            }
        # 阈值按该厂标定替代燃料增益同比缩放（兴业 K_af≈5.58 对应 -15/-30℃）
        af_scale = min(1.0, max(0.35, float(cfg.af_gain_c_per_tph) / 5.5))
        af_check["mode"] = "with_alt_fuel"
        af_check["pass_altfuel_drop_sign"] = bool(
            af_check["stop_2m"]["d_10m"] < -15.0 * af_scale and af_check["stop_5m"]["d_10m"] < -30.0 * af_scale
        )

    # 3) C1_O2 检验：有 O2 模式验证爆燃升温/燃尽降温方向；无 O2 模式验证严格零泄露不变性
    o2_check: dict[str, Any] = {}
    max_o2_diff = 0.0
    for label, n_st, target in [("plunge_1m", 4, 0.5), ("plunge_2m", 8, 0.5), ("surge_2m", 8, 4.5)]:
        ex_o = ex0.copy()
        ex_o[-n_st:, 9] = np.linspace(2.5, target, n_st)
        r_o = _infer(t0, sp0, u0, af0, ex_o)
        df = r_o["free_delta_c"] - r_base["free_delta_c"]
        max_o2_diff = max(max_o2_diff, float(np.max(np.abs(df))))
        o2_check[label] = {
            "d_1m": round(float(df[3]), 2),
            "d_3m": round(float(df[11]), 2),
            "d_5m": round(float(df[19]), 2),
            "d_10m": round(float(df[39]), 2),
            "d_15m": round(float(df[59]), 2),
            "prob_shift_l1": round(float(np.abs(r_o["scenario_probs"] - r_base["scenario_probs"]).sum()), 4),
        }
    if bool(getattr(cfg, "use_o2_sensor", True)):
        b_rise = max(float(getattr(cfg, "o2_burst_rise_s", 90.0)), 5.0)
        b_decay = max(float(getattr(cfg, "o2_burst_decay_s", 360.0)), 15.0)
        b_peak_s = b_rise * math.log(1.0 + b_decay / b_rise)
        check_key = "d_1m" if b_decay <= 180.0 else "d_3m"
        o2_check["mode"] = "with_o2_sensor"
        o2_check["o2_burst_peak_s"] = round(float(b_peak_s), 1)
        o2_check["sign_check_horizon"] = check_key
        o2_check["pass_short_term_sign"] = bool(
            o2_check["plunge_1m"][check_key] > 0.0 and o2_check["surge_2m"][check_key] < 0.0
        )
        if model.raw_o2_burst_gain is not None:
            o2_check["learned_o2_burst_gain_c_per_pct"] = round(
                float((float(cfg.o2_burst_gain_min) + F.softplus(model.raw_o2_burst_gain)).clamp(0.0, 20.0).item()), 3
            )
    else:
        o2_check["mode"] = "no_o2_sensor"
        o2_check["max_o2_perturbation_diff_c"] = round(max_o2_diff, 6)
        o2_check["o2_invariance_ok"] = bool(max_o2_diff < 1e-5)
        o2_check["pass_short_term_sign"] = bool(max_o2_diff < 1e-5)

    if was_train:
        model.train()
    return {"coal_kinetics_check": coal_check, "altfuel_stop_check": af_check, "o2_step_check": o2_check}


# ===========================================================================
# Section 8: 同口径全量评估（反事实自由轨迹 + 旧闭环仿真 + 多情景指标）
# ===========================================================================

@torch.no_grad()
def evaluate_v10_split(
    model: CompactTCNScenarioForecaster,
    loader: DataLoader,
    device: torch.device,
    ctrl_params: dict[str, float],
    save_arrays: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    """在指定切片上一次性计算全部核心控制指标（100% 对齐 V9 标尺，并重点报告 MPC 真实输入 free_w_rmse）。"""
    model.eval()
    cfg = model.cfg
    x = np.linspace(0.0, 1.0, cfg.horizon_steps)
    weights = 0.5 + 1.5 * x ** 2
    weights /= weights.mean()
    es_fn = TrajectoryEnergyScoreLoss(cfg.horizon_steps).to(device)

    buf: dict[str, list[np.ndarray]] = {
        k: [] for k in (
            "free_mean", "forced", "truth", "current", "current_coal", "future_coal",
            "sp_future", "lower_spread", "upper_spread", "step_response_full",
            "prev_err", "prev_de", "prev_du", "is_full_auto", "u_min", "u_max",
            "tau_t", "dead_t", "speed_idx",
        )
    }
    es_list, best5_sq, map_sq, pmean_sq = [], [], [], []
    map_p2p_l, true_p2p_l, div_l, d2_free_l, d2_u_l, ent_l = [], [], [], [], [], []
    lmax_5m_sq_sum, lmax_5m_cnt = 0.0, 0.0
    dp_5m_sq_sum, dp_5m_cnt = 0.0, 0.0
    nan_count = 0

    for batch in loader:
        t_h = batch["t_hist"].to(device)
        u_h = batch["u_hist"].to(device)
        af_h = batch["af_hist"].to(device)
        aux = batch["aux_10"].to(device)
        o2_d = batch["o2_dev_now"].to(device)
        ct = batch["cur_t"].to(device)
        cc = batch["cur_u"].to(device)
        fc = batch["fut_u"].to(device)
        spf = batch["fut_sp"].to(device)
        y_true = (batch["fut_t"].to(device) - ct[:, None]).float()
        u_min_b = batch["u_min"].to(device)
        u_max_b = batch["u_max"].to(device)
        prev_err = batch["prev_err"].to(device)
        prev_de = batch["prev_de"].to(device)
        prev_du = batch["prev_du"].to(device)

        out = model(t_h, u_h, af_h, aux, o2_d, candidate_future_coal=fc)
        for key in ("free_scenarios_c", "scenario_probs", "step_response_full", "free_delta_c"):
            nan_count += int((~torch.isfinite(out[key])).sum().item())

        if "aux_fut_lmax_delta" in out and "fut_lmax_delta" in batch:
            lm_t = batch["fut_lmax_delta"].to(device)[:, 19]
            lm_v = batch["fut_lmax_valid"].to(device)[:, 19]
            lm_p = out["aux_fut_lmax_delta"][:, 19]
            lmax_5m_sq_sum += float(((lm_p - lm_t).square() * lm_v).sum().item())
            lmax_5m_cnt += float(lm_v.sum().item())
        if "aux_fut_dp_delta" in out and "fut_dp_delta" in batch:
            dp_t = batch["fut_dp_delta"].to(device)[:, 19]
            dp_v = batch["fut_dp_valid"].to(device)[:, 19]
            dp_p = out["aux_fut_dp_delta"][:, 19]
            dp_5m_sq_sum += float(((dp_p - dp_t).square() * dp_v).sum().item())
            dp_5m_cnt += float(dp_v.sum().item())

        # 纯反事实自由轨迹真值 y_free_obs = y_true - forced_delta_c
        y_free_obs = y_true - out["forced_delta_c"]
        es_b = es_fn(out["free_scenarios_c"], out["scenario_probs"], y_free_obs)["energy_score"]
        es_list.append(float(es_b.item()) * len(ct))

        # 展平 K=5 跑旧控制器闭环仿真（仅用于与 V9 同标尺横向对比）
        bsz, k_num, h_len = out["free_scenarios_c"].shape
        sim_t_all, sim_u_all = simulate_known_closed_loop_rollout_torch(
            out["free_scenarios_c"].reshape(bsz * k_num, h_len),
            out["step_response_full"].repeat_interleave(k_num, dim=0),
            ct.repeat_interleave(k_num),
            cc.repeat_interleave(k_num),
            spf.repeat_interleave(k_num, dim=0),
            ctrl_params=ctrl_params,
            dt_s=cfg.dt_seconds,
            prev_error=prev_err.repeat_interleave(k_num),
            prev_de=prev_de.repeat_interleave(k_num),
            prev_du=prev_du.repeat_interleave(k_num),
            u_min=u_min_b.repeat_interleave(k_num),
            u_max=u_max_b.repeat_interleave(k_num),
        )
        sim_t_k = sim_t_all.view(bsz, k_num, h_len)
        sim_u_k = sim_u_all.view(bsz, k_num, h_len)
        probs = out["scenario_probs"]
        sim_mean = (probs[:, :, None] * sim_t_k).sum(dim=1)
        sim_u_mean = (probs[:, :, None] * sim_u_k).sum(dim=1)
        sim_map = sim_t_k[torch.arange(bsz, device=device), probs.argmax(dim=1)]

        mse_k = (sim_t_k - y_true[:, None, :]).square().mean(dim=2)
        best5_sq.append(mse_k.min(dim=1).values.cpu().numpy())
        map_sq.append((sim_map - y_true).square().mean(dim=1).cpu().numpy())
        pmean_sq.append((sim_mean - y_true).square().mean(dim=1).cpu().numpy())
        map_p2p_l.append((sim_map.max(dim=1).values - sim_map.min(dim=1).values).cpu().numpy())
        true_p2p_l.append((y_true.max(dim=1).values - y_true.min(dim=1).values).cpu().numpy())
        div_l.append(sim_t_k.std(dim=1).mean(dim=1).cpu().numpy())

        fm = out["free_delta_c"]
        d2_free_l.append((fm[:, 2:] - 2.0 * fm[:, 1:-1] + fm[:, :-2]).abs().mean(dim=1).cpu().numpy())
        d2_u_l.append((sim_u_mean[:, 2:] - 2.0 * sim_u_mean[:, 1:-1] + sim_u_mean[:, :-2]).abs().mean(dim=1).cpu().numpy())
        ent_l.append((-(probs * probs.clamp_min(1e-8).log()).sum(dim=1)).cpu().numpy())

        buf["free_mean"].append(fm.cpu().numpy())
        buf["forced"].append(out["forced_delta_c"].cpu().numpy())
        buf["truth"].append(y_true.cpu().numpy())
        buf["current"].append(ct.cpu().numpy())
        buf["current_coal"].append(cc.cpu().numpy())
        buf["future_coal"].append(fc.cpu().numpy())
        buf["sp_future"].append(spf.cpu().numpy())
        buf["lower_spread"].append(out["lower_spread_c"].cpu().numpy())
        buf["upper_spread"].append(out["upper_spread_c"].cpu().numpy())
        buf["step_response_full"].append(out["step_response_full"].cpu().numpy())
        buf["prev_err"].append(prev_err.cpu().numpy())
        buf["prev_de"].append(prev_de.cpu().numpy())
        buf["prev_du"].append(prev_du.cpu().numpy())
        buf["is_full_auto"].append(batch["is_full_auto"].numpy())
        buf["u_min"].append(u_min_b.cpu().numpy())
        buf["u_max"].append(u_max_b.cpu().numpy())
        buf["tau_t"].append(out["tau_t"].cpu().numpy())
        buf["dead_t"].append(out["dead_time_t"].cpu().numpy())
        buf["speed_idx"].append(out["speed_index"].cpu().numpy())

    arr = {k: np.concatenate(v) for k, v in buf.items()}
    truth = arr["truth"]
    cur = arr["current"]
    cur_mean = float(cur.mean())

    # 1) 核心指标：反事实自由轨迹（MPC 真实输入误差）= Oracle(free + forced vs truth)
    oracle_pred = arr["free_mean"] + arr["forced"]
    oracle_m = base_metrics(truth, oracle_pred, cur, weights, ref_mean_temp_c=cur_mean)

    # 2) 与 V9 同标尺旧控制器闭环滚推评估
    sim_cl_delta, sim_cl_coal = simulate_known_closed_loop_rollout(
        free_delta_c=arr["free_mean"],
        step_response_full=arr["step_response_full"],
        current_temp=cur,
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
    cl_m = base_metrics(truth, sim_cl_delta, cur, weights, ref_mean_temp_c=cur_mean)
    cl_kpi = kpi_metrics(cur[:, None] + sim_cl_delta, cur[:, None] + truth)
    q_cov_free = quantile_coverage_metrics(
        truth - arr["forced"],
        arr["free_mean"] - arr["lower_spread"],
        arr["free_mean"],
        arr["free_mean"] + arr["upper_spread"],
    )
    q_cov_cl = quantile_coverage_metrics(
        truth,
        sim_cl_delta - arr["lower_spread"],
        sim_cl_delta,
        sim_cl_delta + arr["upper_spread"],
    )

    am = arr["is_full_auto"] > 0.5
    auto_w_rmse = (
        base_metrics(truth[am], sim_cl_delta[am], cur[am], weights, ref_mean_temp_c=float(cur[am].mean()))["weighted_15min_rmse_c"]
        if am.any()
        else float("nan")
    )
    auto_free_w_rmse = (
        base_metrics(truth[am], oracle_pred[am], cur[am], weights, ref_mean_temp_c=float(cur[am].mean()))["weighted_15min_rmse_c"]
        if am.any()
        else float("nan")
    )
    auto_r = (
        kpi_metrics(cur[am, None] + sim_cl_delta[am], cur[am, None] + truth[am])["mean_pearson_r"]
        if am.any()
        else float("nan")
    )

    # V10.2 底部 (<880℃) 与峰值 (>920℃) 专项诊断指标（+5min = 第 20 步, 索引 19）
    t_true_5m = cur + truth[:, 19]
    t_cl_5m = cur + sim_cl_delta[:, 19]
    t_p10_5m = t_cl_5m - arr["lower_spread"][:, 19]
    m_bot = t_true_5m < 880.0
    m_pre_bot = (cur >= 880.0) & (t_true_5m < 880.0)
    m_peak = t_true_5m > 920.0
    bot_bias_5m = float(np.mean(t_cl_5m[m_bot] - t_true_5m[m_bot])) if m_bot.any() else float("nan")
    bot_rmse_5m = float(np.sqrt(np.mean((t_cl_5m[m_bot] - t_true_5m[m_bot]) ** 2))) if m_bot.any() else float("nan")
    bot_mean_rec = float(np.mean(t_cl_5m[m_pre_bot] < 880.0)) if m_pre_bot.any() else float("nan")
    bot_p10_rec = float(np.mean(t_p10_5m[m_pre_bot] < 880.0)) if m_pre_bot.any() else float("nan")
    peak_rmse_5m = float(np.sqrt(np.mean((t_cl_5m[m_peak] - t_true_5m[m_peak]) ** 2))) if m_peak.any() else float("nan")

    metrics = {
        "samples": int(len(truth)),
        "free_energy_score": round(float(sum(es_list) / max(len(truth), 1)), 4),
        "free_w_rmse": round(float(oracle_m["weighted_15min_rmse_c"]), 4),
        "free_auto_w_rmse": round(float(auto_free_w_rmse), 4),
        "free_rmse_3m": round(float(oracle_m["rmse_3m_c"]), 4),
        "free_rmse_5m": round(float(oracle_m["rmse_5m_c"]), 4),
        "free_rmse_10m": round(float(oracle_m["rmse_10m_c"]), 4),
        "free_rmse_15m": round(float(oracle_m["rmse_15m_c"]), 4),
        "free_p10_p90_cov": round(float(q_cov_free["p10_p90_coverage"]), 4),
        "cl_w_rmse": round(float(cl_m["weighted_15min_rmse_c"]), 4),
        "cl_skill_vs_mr": round(float(cl_m["skill_score_vs_mr"]), 4),
        "cl_auto_w_rmse": round(float(auto_w_rmse), 4),
        "cl_rmse_3m": round(float(cl_m["rmse_3m_c"]), 4),
        "cl_rmse_5m": round(float(cl_m["rmse_5m_c"]), 4),
        "cl_rmse_10m": round(float(cl_m["rmse_10m_c"]), 4),
        "cl_rmse_15m": round(float(cl_m["rmse_15m_c"]), 4),
        "cl_r": round(float(cl_kpi["mean_pearson_r"]), 4),
        "cl_auto_r": round(float(auto_r), 4),
        "cl_turn_2steps": round(float(cl_kpi["turn_within_2steps_fraction"] or 0.0), 4),
        "cl_body_p2p": round(float(cl_kpi["body_p2p_ratio"]), 4),
        "cl_p10_p90_cov": round(float(q_cov_cl["p10_p90_coverage"]), 4),
        "bot880_5m_bias_c": round(bot_bias_5m, 3) if math.isfinite(bot_bias_5m) else None,
        "bot880_5m_rmse_c": round(bot_rmse_5m, 3) if math.isfinite(bot_rmse_5m) else None,
        "bot880_5m_mean_recall": round(bot_mean_rec, 4) if math.isfinite(bot_mean_rec) else None,
        "bot880_5m_p10_recall": round(bot_p10_rec, 4) if math.isfinite(bot_p10_rec) else None,
        "peak920_5m_rmse_c": round(peak_rmse_5m, 3) if math.isfinite(peak_rmse_5m) else None,
        "aux_lmax_5m_rmse_c": round(math.sqrt(lmax_5m_sq_sum / lmax_5m_cnt), 2) if lmax_5m_cnt > 0 else None,
        "aux_dp_5m_rmse_pa": round(math.sqrt(dp_5m_sq_sum / dp_5m_cnt), 2) if dp_5m_cnt > 0 else None,
        "best_of_5_rmse_c": round(float(np.sqrt(np.mean(np.concatenate(best5_sq)))), 4),
        "map_scenario_rmse_c": round(float(np.sqrt(np.mean(np.concatenate(map_sq)))), 4),
        "prob_mean_rmse_c": round(float(np.sqrt(np.mean(np.concatenate(pmean_sq)))), 4),
        "map_p2p_ratio": round(float(np.mean(np.concatenate(map_p2p_l)) / max(np.mean(np.concatenate(true_p2p_l)), 1e-6)), 4),
        "scenario_diversity_std_c": round(float(np.mean(np.concatenate(div_l))), 4),
        "mean_abs_d2_free_c": round(float(np.mean(np.concatenate(d2_free_l))), 4),
        "mean_abs_d2_sim_u_tph": round(float(np.mean(np.concatenate(d2_u_l))), 5),
        "scenario_prob_entropy": round(float(np.mean(np.concatenate(ent_l))), 4),
        "tau_t_mean_s": round(float(arr["tau_t"].mean()), 2),
        "tau_t_std_s": round(float(arr["tau_t"].std()), 2),
        "dead_t_mean_s": round(float(arr["dead_t"].mean()), 2),
        "dead_t_std_s": round(float(arr["dead_t"].std()), 2),
        "nan_count": int(nan_count),
    }
    if save_arrays:
        arr["sim_cl_free"] = sim_cl_delta
        arr["sim_cl_coal"] = sim_cl_coal
        return metrics, arr
    return metrics, None


# ===========================================================================
# Section 9: 端到端训练与三段样本外评估流水线
# ===========================================================================

def train_v10_plan_a(args: argparse.Namespace) -> dict[str, Any]:
    """训练 V10 方案 A（全样本反事实 Energy Score + 未来 C1_O2 锁相辅助监督，可选轻量全自动闭环对齐）。"""
    set_seed(SEED)
    device = torch.device(args.device)
    full_train = bool(getattr(args, "full_train", False))
    ratios_raw = str(getattr(args, "split_ratios", "0.70,0.10,0.10,0.10"))
    split_ratios = tuple(float(x.strip()) for x in ratios_raw.split(","))
    if len(split_ratios) != 4:
        raise ValueError(f"--split-ratios 必须为 4 段逗号分隔小数 (train,dev,blind,post_blind)，实得: {ratios_raw}")
    data = load_v10_data(
        csv_path=args.csv,
        stride=args.window_stride,
        o2_mode=str(getattr(args, "o2_mode", "auto")),
        enable_kinetics_adapt=not bool(args.disable_kinetics),
        kinetics_alpha_temp=float(args.alpha_temp),
        kinetics_alpha_o2=float(args.alpha_o2),
        kinetics_gamma_dead=float(args.gamma_dead),
        o2_burst_rise_s=float(getattr(args, "o2_burst_rise_s", 90.0)),
        o2_burst_decay_s=float(getattr(args, "o2_burst_decay_s", 360.0)),
        use_aux_o2_head=float(args.aux_o2_weight) > 0.0,
        use_global_precursor_ch=bool(getattr(args, "use_global_precursors", False)),
        use_aux_lmax_head=float(getattr(args, "aux_lmax_weight", 0.0)) > 0.0,
        use_aux_dp_head=float(getattr(args, "aux_dp_weight", 0.0)) > 0.0,
        coal_gain_c_per_tph=float(getattr(args, "coal_gain", 15.0)),
        coal_tau_s=float(getattr(args, "coal_tau", 200.0)),
        coal_dead_s=float(getattr(args, "coal_dead", 30.0)),
        af_gain_scale=float(args.af_gain_scale),
        af_gain_override=getattr(args, "af_gain", None),
        af_tau_s=float(getattr(args, "af_tau", 260.0)),
        af_dead_s=float(getattr(args, "af_dead", 180.0)),
        kernel_order=int(args.kernel_order),
        full_train=full_train,
        split_mode=str(getattr(args, "split_mode", "fixed")),
        train_end=getattr(args, "train_end", None),
        val_end=getattr(args, "val_end", None),
        blind_end=getattr(args, "blind_end", None),
        dev_days=float(getattr(args, "dev_days", 14.0)),
        blind_days=float(getattr(args, "blind_days", 15.0)),
        post_blind_days=float(getattr(args, "post_blind_days", 20.0)),
        split_ratios=split_ratios,
        buffer_gap_minutes=float(getattr(args, "buffer_gap_minutes", 60.0)),
    )
    cfg = data["cfg"]
    ctrl_params = data["ctrl_params"]

    ds_kw = dict(
        temp=data["temp"], coal=data["coal"], af=data["af"], sp_arr=data["sp"],
        exog_11=data["exog_11"], auto_arr=data["auto"], u_min_arr=data["u_min_arr"],
        u_max_arr=data["u_max_arr"], times=data["times"], cfg=cfg,
    )
    use_pin = device.type == "cuda"
    train_loader = DataLoader(
        V10CompactDataset(origins=data["train_ids"], **ds_kw),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=use_pin,
    )
    val_loader = DataLoader(
        V10CompactDataset(origins=data["val_ids"], **ds_kw),
        batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_pin,
    )

    model = CompactTCNScenarioForecaster(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    es_loss_fn = TrajectoryEnergyScoreLoss(cfg.horizon_steps, beta_rep=float(args.es_beta)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "model_class": "CompactTCNScenarioForecaster",
        "plan": "V10_1_Full" if full_train else "V10_PlanA",
        "full_train": full_train,
        "data_start": data["data_start"],
        "data_end": data["data_end"],
        "split_config": data["split_config"],
        "trainable_params": int(n_params),
        "seed": SEED,
        "config": asdict(cfg),
        "ctrl_params": ctrl_params,
        "c1_mask_diag": data["c1_mask_diag"],
        "splits": {
            "train": int(len(data["train_ids"])),
            "dev": int(len(data["val_ids"])),
            "blind": int(len(data["blind_ids"])),
            "post_blind_nov": int(len(data["post_blind_ids"])),
        },
        "train_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"V10_PlanA_Init params={n_params:,} | use_o2={cfg.use_o2_sensor} | kinetics={cfg.enable_kinetics_adapt} "
        f"(aT={cfg.kinetics_alpha_temp}, aO2={cfg.kinetics_alpha_o2}) | af_gain={cfg.af_gain_c_per_tph:.2f} | c1_mask={data['c1_mask_diag']}",
        flush=True,
    )

    best_score = float("inf")
    history: list[dict[str, Any]] = []
    started = time.time()
    cl_reg_w = float(args.cl_reg_weight)
    aux_o2_w = float(args.aux_o2_weight) if cfg.use_o2_sensor else 0.0
    aux_lmax_w = float(getattr(args, "aux_lmax_weight", 0.0))
    aux_dp_w = float(getattr(args, "aux_dp_weight", 0.0))
    bot_thresh_c = float(getattr(args, "bottom_thresh_c", 885.0))
    bot_sample_boost = max(0.0, float(getattr(args, "bottom_sample_boost", 0.0)))
    bot_asym_w = max(0.0, float(getattr(args, "bottom_asym_weight", 0.0)))
    p10_bot_boost = max(0.0, float(getattr(args, "p10_bottom_boost", 0.0)))

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss, tot_es, tot_o2, tot_q, tot_cl, tot_aux_g, tot_bot = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        n_seen = 0
        cur_lr = float(opt.param_groups[0]["lr"])

        for batch in train_loader:
            t_h = batch["t_hist"].to(device, non_blocking=True)
            u_h = batch["u_hist"].to(device, non_blocking=True)
            af_h = batch["af_hist"].to(device, non_blocking=True)
            aux = batch["aux_10"].to(device, non_blocking=True)
            o2_d = batch["o2_dev_now"].to(device, non_blocking=True)
            ct = batch["cur_t"].to(device, non_blocking=True)
            cc = batch["cur_u"].to(device, non_blocking=True)
            fc = batch["fut_u"].to(device, non_blocking=True)
            spf = batch["fut_sp"].to(device, non_blocking=True)
            fut_t_abs = batch["fut_t"].to(device, non_blocking=True).float()
            y_true = fut_t_abs - ct[:, None]
            is_auto = batch["is_full_auto"].to(device, non_blocking=True) > 0.5

            out = model(t_h, u_h, af_h, aux, o2_d, candidate_future_coal=fc)

            # 1) 核心目标：100% 全样本反事实自由轨迹 Energy Score（可选轻度低温底部窗口加权）
            # 公式: w_samp = 1 + boost * I(min_k T_true_abs(k) < T_bot)
            y_free_obs = y_true - out["forced_delta_c"].detach()
            if bot_sample_boost > 0.0:
                min_fut_t = fut_t_abs.min(dim=1).values
                sw_all = 1.0 + bot_sample_boost * (min_fut_t < bot_thresh_c).float()
            else:
                sw_all = None
            es_dict = es_loss_fn(out["free_scenarios_c"], out["scenario_probs"], y_free_obs, sample_weights=sw_all)
            l_es = es_dict["energy_score"]

            # 2) 非交叉光滑风险带校准（detach 主期望轨；可选低温下穿区额外强化 P10 下包络防盲目乐观）
            fm_d = out["free_delta_c"].detach()
            q10_free = fm_d - out["lower_spread_c"]
            l_q = pinball_quantile_loss(
                q10_free, fm_d, fm_d + out["upper_spread_c"], y_free_obs,
                weights=es_loss_fn.horizon_weights, include_q50=False,
            )
            if p10_bot_boost > 0.0:
                # 仅强化真实进入低温区时 P10 仍高估（y_free_obs < q10_free）的下尾漏报，不干扰中位数与 P90
                bot_gate = torch.sigmoid((bot_thresh_c - fut_t_abs) / 4.0)  # [B, H]
                err_q10 = y_free_obs - q10_free
                pinball_10 = torch.maximum(0.10 * err_q10, (0.10 - 1.0) * err_q10)
                w_h = es_loss_fn.horizon_weights[None, :]
                l_q = l_q + p10_bot_boost * (pinball_10 * bot_gate * w_h).sum() / (bot_gate * w_h).sum().clamp_min(1.0)

            # 3) 未来 15min 物理先导全局多任务辅助监督（100% 全局样本，波峰+波谷共同受益，推理零额外输入依赖）
            if aux_o2_w > 0.0 and "aux_fut_o2_delta" in out:
                f_o2_d = batch["fut_c1_o2_delta"].to(device, non_blocking=True)
                f_o2_v = batch["fut_c1_o2_valid"].to(device, non_blocking=True)
                o2_err = F.smooth_l1_loss(out["aux_fut_o2_delta"], f_o2_d, reduction="none", beta=0.5)
                l_o2 = (o2_err * f_o2_v).sum() / f_o2_v.sum().clamp_min(1.0)
            else:
                l_o2 = torch.tensor(0.0, device=device)

            l_aux_g = torch.tensor(0.0, device=device)
            if aux_lmax_w > 0.0 and "aux_fut_lmax_delta" in out:
                f_lm_d = batch["fut_lmax_delta"].to(device, non_blocking=True)
                f_lm_v = batch["fut_lmax_valid"].to(device, non_blocking=True)
                # 归一化至 ℃/10 量纲，使 SmoothL1 量级与主 Loss 匹配
                lm_err = F.smooth_l1_loss(out["aux_fut_lmax_delta"] / 10.0, f_lm_d / 10.0, reduction="none", beta=2.0)
                l_aux_g = l_aux_g + aux_lmax_w * (lm_err * f_lm_v).sum() / f_lm_v.sum().clamp_min(1.0)
            if aux_dp_w > 0.0 and "aux_fut_dp_delta" in out:
                f_dp_d = batch["fut_dp_delta"].to(device, non_blocking=True)
                f_dp_v = batch["fut_dp_valid"].to(device, non_blocking=True)
                dp_err = F.smooth_l1_loss(out["aux_fut_dp_delta"] / 25.0, f_dp_d / 25.0, reduction="none", beta=2.0)
                l_aux_g = l_aux_g + aux_dp_w * (dp_err * f_dp_v).sum() / f_dp_v.sum().clamp_min(1.0)

            # 3b) 底部非对称过估计单边罚项（仅罚真实跌入低温区且预测偏高：max(0, T_hat - T_true)）
            # 公式: L_bot = sum(σ((T_bot - T_true)/4) * w_h * SmoothL1(max(0, pred - truth))) / sum(σ * w_h)
            if bot_asym_w > 0.0:
                bot_gate = torch.sigmoid((bot_thresh_c - fut_t_abs) / 4.0)  # [B, H]
                w_h = es_loss_fn.horizon_weights[None, :]
                over_free = (out["free_delta_c"] - y_free_obs).clamp_min(0.0)
                l_bot = (F.smooth_l1_loss(over_free, torch.zeros_like(over_free), reduction="none", beta=12.0) * bot_gate * w_h).sum() / (bot_gate * w_h).sum().clamp_min(1.0)
            else:
                l_bot = torch.tensor(0.0, device=device)

            # 4) 可选全自动多情景闭环 Energy Score 对齐（严格仅在 is_auto 样本上计算，彻底免疫手动样本污染）
            if cl_reg_w > 0.0 and is_auto.any():
                sc_a = out["free_scenarios_c"][is_auto]  # [Ba, K, H]
                ba, k_num, h_len = sc_a.shape
                sim_t_all, sim_u_all = simulate_known_closed_loop_rollout_torch(
                    sc_a.reshape(ba * k_num, h_len),
                    out["step_response_full"][is_auto].detach().repeat_interleave(k_num, dim=0),
                    ct[is_auto].repeat_interleave(k_num),
                    cc[is_auto].repeat_interleave(k_num),
                    spf[is_auto].repeat_interleave(k_num, dim=0),
                    ctrl_params=ctrl_params, dt_s=cfg.dt_seconds,
                    prev_error=batch["prev_err"].to(device, non_blocking=True)[is_auto].repeat_interleave(k_num),
                    prev_de=batch["prev_de"].to(device, non_blocking=True)[is_auto].repeat_interleave(k_num),
                    prev_du=batch["prev_du"].to(device, non_blocking=True)[is_auto].repeat_interleave(k_num),
                    u_min=batch["u_min"].to(device, non_blocking=True)[is_auto].repeat_interleave(k_num),
                    u_max=batch["u_max"].to(device, non_blocking=True)[is_auto].repeat_interleave(k_num),
                )
                sim_t_k = sim_t_all.view(ba, k_num, h_len)
                sim_u_k = sim_u_all.view(ba, k_num, h_len)
                pr_a = out["scenario_probs"][is_auto]
                sw_a = sw_all[is_auto] if sw_all is not None else None
                l_cl_es = es_loss_fn(sim_t_k, pr_a, y_true[is_auto], sample_weights=sw_a)["energy_score"]
                sim_t_mean = (pr_a[:, :, None] * sim_t_k).sum(dim=1)
                w_h = es_loss_fn.horizon_weights[None, :]
                l_cl_mean = (F.smooth_l1_loss(sim_t_mean, y_true[is_auto], reduction="none", beta=8.0) * w_h).mean()
                sim_u_mean = (pr_a[:, :, None] * sim_u_k).sum(dim=1)
                l_cl_u = F.smooth_l1_loss(sim_u_mean, fc[is_auto], beta=1.0)
                l_cl = l_cl_es + 0.35 * l_cl_mean + 0.5 * l_cl_u
                if bot_asym_w > 0.0:
                    bg_a = torch.sigmoid((bot_thresh_c - fut_t_abs[is_auto]) / 4.0)
                    over_cl = (sim_t_mean - y_true[is_auto]).clamp_min(0.0)
                    l_bot = 0.5 * l_bot + 0.5 * (
                        (F.smooth_l1_loss(over_cl, torch.zeros_like(over_cl), reduction="none", beta=12.0) * bg_a * w_h).sum()
                        / (bg_a * w_h).sum().clamp_min(1.0)
                    )
            else:
                l_cl = torch.tensor(0.0, device=device)

            free_w = max(0.25, 1.0 - 0.5 * cl_reg_w)
            loss = free_w * l_es + cl_reg_w * l_cl + 0.25 * l_q + aux_o2_w * l_o2 + l_aux_g + bot_asym_w * l_bot
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            bsz = len(ct)
            tot_loss += float(loss.item()) * bsz
            tot_es += float(l_es.item()) * bsz
            tot_o2 += float(l_o2.item()) * bsz
            tot_q += float(l_q.item()) * bsz
            tot_cl += float(l_cl.item()) * bsz
            tot_aux_g += float(l_aux_g.item()) * bsz
            tot_bot += float(l_bot.item()) * bsz
            n_seen += bsz

        sched.step()
        dev_m, _ = evaluate_v10_split(model, val_loader, device, ctrl_params)
        denom = max(n_seen, 1)
        row = {
            "epoch": epoch,
            "lr": round(cur_lr, 6),
            "train_loss": round(tot_loss / denom, 4),
            "train_es": round(tot_es / denom, 4),
            "train_o2": round(tot_o2 / denom, 4),
            "train_aux_g": round(tot_aux_g / denom, 4),
            "train_bot": round(tot_bot / denom, 4),
            "dev_free_es": dev_m["free_energy_score"],
            "dev_free_w_rmse": dev_m["free_w_rmse"],
            "dev_cl_w_rmse": dev_m["cl_w_rmse"],
            "dev_cl_auto": dev_m["cl_auto_w_rmse"],
            "dev_cl_r": dev_m["cl_r"],
            "dev_bot880_bias": dev_m["bot880_5m_bias_c"],
            "dev_bot880_p10_rec": dev_m["bot880_5m_p10_recall"],
            "dev_peak920_rmse": dev_m["peak920_5m_rmse_c"],
            "dev_entropy": dev_m["scenario_prob_entropy"],
            "dev_d2_free": dev_m["mean_abs_d2_free_c"],
            "elapsed_s": round(time.time() - started, 1),
        }
        history.append(row)
        print("V10_PlanA", json.dumps(row, ensure_ascii=False), flush=True)

        # 早停准则：full_train 模式跑满预定余弦退火轮数直接锁模末轮；标准切分模式按验证集指标早停
        if full_train:
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "config": asdict(cfg)}, out_dir / "best.pt")
        else:
            sel_score = (
                float(dev_m["free_energy_score"])
                if cl_reg_w <= 0.0
                else (0.4 * float(dev_m["free_energy_score"]) + 0.6 * float(dev_m["cl_auto_w_rmse"]))
            )
            if sel_score < best_score:
                best_score = sel_score
                torch.save({"state_dict": model.state_dict(), "epoch": epoch, "config": asdict(cfg)}, out_dir / "best.pt")

    # 保存训练曲线
    if history:
        with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)

    # 加载最佳权重执行全三段评估 + 三项物理虚拟阶跃体检
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    phys_audit = virtual_physics_audit(model, device)
    print("V10_PhysicsAudit", json.dumps(phys_audit, ensure_ascii=False), flush=True)

    summary: dict[str, Any] = {
        "checkpoint": str(out_dir / "best.pt"),
        "best_epoch": int(ckpt["epoch"]),
        "trainable_params": int(n_params),
        "use_o2_sensor": bool(cfg.use_o2_sensor),
        "enable_kinetics_adapt": bool(cfg.enable_kinetics_adapt),
        "cl_reg_weight": float(cl_reg_w),
        "c1_mask_diag": data["c1_mask_diag"],
        "physics_audit": phys_audit,
        "splits": {},
    }
    for sp_name, id_key in [("dev", "val_ids"), ("blind", "blind_ids"), ("post_blind_nov", "post_blind_ids")]:
        ids = data[id_key]
        if len(ids) == 0:
            continue
        loader = DataLoader(
            V10CompactDataset(origins=ids, **ds_kw),
            batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_pin,
        )
        m, arr = evaluate_v10_split(model, loader, device, ctrl_params, save_arrays=(sp_name == "dev"))
        summary["splits"][sp_name] = m
        print(f"V10_Eval [{sp_name}]", json.dumps(m, ensure_ascii=False), flush=True)
        if sp_name == "dev" and arr is not None:
            np.savez_compressed(out_dir / "dev_predictions.npz", **arr)

    (out_dir / "all_splits_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="V10 方案 A：极简双燃料状态自适应 TCN + 光滑基多情景预测器")
    p.add_argument("--csv", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--window-stride", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--o2-mode", default="auto", choices=["auto", "on", "off"],
                   help="O2 传感器模式：auto=按训练集开窑有效率>=50%%且掩码率<40%%自动切换；on=强制有O2；off=强制无O2传感器模式")
    p.add_argument("--disable-kinetics", action="store_true", help="关闭高氧/高温煤核动力学自适应（对照组）")
    p.add_argument("--alpha-temp", type=float, default=0.20, help="温度动力学敏感系数 alpha_T >= 0")
    p.add_argument("--alpha-o2", type=float, default=0.20, help="氧量动力学敏感系数 alpha_O2 >= 0")
    p.add_argument("--gamma-dead", type=float, default=0.45, help="纯滞后动力学联动系数 gamma_theta >= 0")
    p.add_argument("--o2-burst-rise-s", type=float, default=90.0, help="C1_O2 爆燃脉冲上升时间常数 τ_rise (s)，默认 90s（快爆燃厂可配 35s）")
    p.add_argument("--o2-burst-decay-s", type=float, default=360.0, help="C1_O2 爆燃脉冲衰减时间常数 τ_decay (s)，默认 360s（快爆燃厂可配 110s）")
    p.add_argument("--aux-o2-weight", type=float, default=0.15, help="未来 15m C1_O2 锁相辅助损失权重")
    p.add_argument("--use-global-precursors", action="store_true",
                   help="V10.2 开启全局物理先导通道（补齐 decompose_press、阶梯炉最高健康温 ladder_max 及其 3m 斜率）")
    p.add_argument("--aux-lmax-weight", type=float, default=0.0,
                   help="V10.2 全局多任务辅助 Loss：未来 15m 阶梯炉最高健康温 ΔT_lad_max 监督权重（推荐 0.35）")
    p.add_argument("--aux-dp-weight", type=float, default=0.0,
                   help="V10.2 全局多任务辅助 Loss：未来 15m 分解炉出口压力 ΔP_fjl 监督权重（推荐 0.20）")
    p.add_argument("--bottom-thresh-c", type=float, default=885.0, help="V10.2 低温底部关注阈值 (℃)，默认 885℃")
    p.add_argument("--bottom-sample-boost", type=float, default=0.0,
                   help="V10.2 低温底部窗口 Energy Score 额外加权倍率（如 1.2，0 为关闭）")
    p.add_argument("--bottom-asym-weight", type=float, default=0.0,
                   help="V10.2 低温底部非对称过估计单边罚项权重（如 0.25，0 为关闭）")
    p.add_argument("--p10-bottom-boost", type=float, default=0.0,
                   help="V10.2 低温底部 P10 下包络 Pinball 额外权重（如 1.5，0 为关闭）")
    p.add_argument("--cl-reg-weight", type=float, default=0.0, help="可选全自动多情景闭环 EnergyScore 权重（默认 0.0）")
    p.add_argument("--es-beta", type=float, default=1.0, help="Energy Score 多样性排斥系数（1.0 为严格固有评分规则）")
    p.add_argument("--coal-gain", type=float, default=15.0, help="尾煤稳态增益 K_u (℃/(t/h))，由现场辨识或热平衡初估确定")
    p.add_argument("--coal-tau", type=float, default=200.0, help="尾煤名义主时间常数 τ_u0 (s)")
    p.add_argument("--coal-dead", type=float, default=30.0, help="尾煤名义纯滞后 θ_u0 (s，>=15s)")
    p.add_argument("--af-gain-scale", type=float, default=0.55, help="替代燃料短期在途增益折算系数（K_af=|β2|*K_u*scale；无替代燃料设 0）")
    p.add_argument("--af-gain", type=float, default=None, help="可选：显式覆盖替代燃料在途增益 K_af (℃/(t/h))")
    p.add_argument("--af-tau", type=float, default=260.0, help="替代燃料名义主时间常数 τ_af0 (s)")
    p.add_argument("--af-dead", type=float, default=180.0, help="替代燃料名义纯滞后 θ_af0 (s，直喷厂约 45~90s，阶梯炉约 120~240s)")
    p.add_argument("--kernel-order", type=int, default=2, choices=[1, 2], help="双燃料物理核阶数：2=二阶Erlang, 1=一阶FOPDT")
    p.add_argument("--full-train", action="store_true", help="全量投产训练模式：合并全部历史与近期数据训练并锁模末轮")
    p.add_argument("--split-mode", default="fixed", choices=["fixed", "auto_days", "auto_ratio"],
                   help="时序切分模式：fixed=显式日期(默认兼容兴业基准)；auto_days=从末尾倒推天数；auto_ratio=按有效开窑窗口比例(新厂推荐)")
    p.add_argument("--train-end", default=None, help="fixed 模式训练集截止时间 (YYYY-MM-DD[ HH:MM:SS])")
    p.add_argument("--val-end", default=None, help="fixed 模式验证集 Dev 截止时间")
    p.add_argument("--blind-end", default=None, help="fixed 模式盲测集 Blind 截止时间")
    p.add_argument("--dev-days", type=float, default=14.0, help="auto_days/full_train 模式验证/自检窗口天数")
    p.add_argument("--blind-days", type=float, default=15.0, help="auto_days 模式盲测集天数")
    p.add_argument("--post-blind-days", type=float, default=20.0, help="auto_days 模式近期漂移考卷天数（设 0 可关闭）")
    p.add_argument("--split-ratios", default="0.70,0.10,0.10,0.10", help="auto_ratio 模式 4 段有效窗口占比 (train,dev,blind,post_blind)")
    p.add_argument("--buffer-gap-minutes", type=float, default=60.0, help="相邻切分边界防泄漏隔离带分钟数（默认 >=60min）")
    args = p.parse_args()
    train_v10_plan_a(args)


if __name__ == "__main__":
    main()
