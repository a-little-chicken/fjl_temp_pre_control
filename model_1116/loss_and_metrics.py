#!/usr/bin/env python3
"""控制导向轨迹预测（V8）：复合损失函数、闭环简约型 GMM-IV 无偏辨识与可微闭环仿真模块。

代码结构说明：
- Section 1: V8 对称无冲突轨迹损失 (`V8TrajectoryLoss`) 与三分位数弹球损失 (`pinball_quantile_loss`)
- Section 2: 基础预测误差与基线增益 (`base_metrics`)、分位数覆盖率 (`quantile_coverage_metrics`) 与 SP 阶跃评估 (`evaluate_sp_step_subset`)
- Section 3: 控制准入 KPI (`kpi_metrics`)、一对一拐点相位匹配 (`match_turns_one_to_one`) 与线性阶跃自检 (`virtual_step_check`)
- Section 4: 条件广义矩工具变量损失 (`ConditionalGMMIVLoss`)、现场控制器 (`0.5*PID + 0.5*DMC`) 标定与零原位可微 60 步闭环滚推算子
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_DMC_GAIN_CACHE: dict[float, np.ndarray] = {}


# ===========================================================================
# Section 1: V8 对称无冲突轨迹损失与分位数弹球损失
# ===========================================================================

def pinball_quantile_loss(
    pred_q10: torch.Tensor,
    pred_q50: torch.Tensor,
    pred_q90: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor | None = None,
    include_q50: bool = True,
) -> torch.Tensor:
    """计算 (q10, q50, q90) 分位数标准弹球损失（Pinball Loss），约束温度风险带经验覆盖率。
    当 `include_q50=False` 时仅优化上下界 `(q10, q90)` 风险带宽，不干扰主预测轨迹 `q50`。

    计算公式：
        e = y - y_hat_q
        L_q(y, y_hat_q) = max(q * e, (q - 1) * e),   q ∈ {0.10, (0.50), 0.90}
        L_pinball = mean_q mean(w * L_q)
    """
    pairs: tuple[tuple[float, torch.Tensor], ...] = (
        ((0.10, pred_q10), (0.50, pred_q50), (0.90, pred_q90))
        if include_q50
        else ((0.10, pred_q10), (0.90, pred_q90))
    )
    total = torch.tensor(0.0, device=target.device, dtype=target.dtype)
    for q, pred in pairs:
        err = target - pred
        pb = torch.maximum(q * err, (q - 1.0) * err)
        if weights is not None:
            w = weights.to(device=target.device, dtype=target.dtype)
            if w.ndim == 1:
                w = w[None, :]
            pb = pb * w
        total = total + pb.mean()
    return total / float(len(pairs))


class V8TrajectoryLoss(nn.Module):
    """V8 精简对称无冲突轨迹损失函数（7 项协同约束）：
    1. `far_huber`    : 远期二次递增权重 Smooth L1（beta=4.0℃）；
    2. `sym_redline`  : 双向对称有界 Smooth L1 工艺红线越界惩罚（真实越界 ∪ 预测误报同权受罚）；
    3. `corr`         : Sigmoid 平滑门控去均值皮尔逊相关损失；
    4. `trend`        : 四尺度一阶差分斜率匹配（15s, 1m, 3m, 6m）+ 有界速率势垒 + 死区二阶折角势垒；
    5. `amp_spec`     : 三元平衡幅频匹配（相位锚定跨度 + 主体 P2P + 低频 FFT）+ 平静期过冲抑制；
    6. `win_bias` / `horizon_bias`: 单窗口时间均值零偏 + 逐预测步批均值零偏保护；
    7. `origin_loss`  : 起点 0~1 min 连续衔接平滑锚定。
    """

    def __init__(
        self,
        horizon: int = 60,
        high_threshold_c: float = 930.0,
        low_threshold_c: float = 880.0,
        event_weight: float = 0.60,
        corr_weight: float = 6.0,
        trend_weight: float = 0.45,
        amp_weight: float = 1.00,
        win_bias_weight: float = 0.45,
        horizon_bias_weight: float = 2.5,
        origin_weight: float = 1.0,
        huber_delta_c: float = 8.0,
        max_step_c: float = 6.0,
    ):
        super().__init__()
        self.high = high_threshold_c
        self.low = low_threshold_c
        self.event_weight = event_weight
        self.corr_weight = corr_weight
        self.trend_weight = trend_weight
        self.amp_weight = amp_weight
        self.win_bias_weight = win_bias_weight
        self.horizon_bias_weight = horizon_bias_weight
        self.origin_weight = origin_weight
        self.huber_delta = huber_delta_c
        self.max_step_c = max_step_c

        # 公式: w_k = (0.5 + 1.5 * (k / (H - 1))^2) / mean(w), 远期权重约为起点 4 倍
        x = torch.linspace(0.0, 1.0, horizon)
        weights = 0.5 + 1.5 * x.square()
        self.register_buffer("horizon_weights", weights / weights.mean())

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        current_temperature: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """计算 V8 复合轨迹损失各分项与总损失。"""
        if prediction.shape != target.shape or prediction.ndim != 2:
            raise ValueError("prediction/target 必须同形 [batch, horizon]")
        if prediction.shape[1] != self.horizon_weights.numel():
            raise ValueError("horizon 与 V8TrajectoryLoss 配置不一致")
        if current_temperature.ndim == 1:
            current_temperature = current_temperature[:, None]

        abs_pred = current_temperature + prediction
        abs_true = current_temperature + target
        b, h = prediction.shape

        # (1) 远期加权 Huber: far_huber = mean(SmoothL1(pred, target; beta=4.0) * w_k)
        w = self.horizon_weights.to(prediction.dtype)[None, :]
        point = F.smooth_l1_loss(prediction, target, reduction="none", beta=self.huber_delta)
        far_huber = (point * w).mean()

        # (2) 双向对称有界工艺红线越界惩罚:
        # 公式: red_mask = (T_true >= 930 | T_true <= 880) | (T_pred >= 930 | T_pred <= 880)
        #       sym_redline = sum(point * red_mask * w) / max(sum(red_mask), 0.10 * B * H)
        true_red = (abs_true >= self.high) | (abs_true <= self.low)
        pred_red = (abs_pred >= self.high) | (abs_pred <= self.low)
        red_mask = (true_red | pred_red).to(point.dtype)
        sym_denom = red_mask.sum().clamp(min=0.10 * float(b * h))
        sym_redline = (point * red_mask * w).sum() / sym_denom

        # (3) 平滑 Sigmoid 门控去均值皮尔逊相关损失:
        # 公式: r_i = sum(pred_c * targ_c) / (||pred_c|| * ||targ_c||),  w_wave = sigmoid((p2p_t - 8)/3)
        p2p_t = abs_true.max(dim=1).values - abs_true.min(dim=1).values
        body_p2p_t = (
            abs_true[:, 3:].max(dim=1).values - abs_true[:, 3:].min(dim=1).values
            if h > 4
            else p2p_t
        )
        pred_c = prediction - prediction.mean(dim=1, keepdim=True)
        targ_c = target - target.mean(dim=1, keepdim=True)
        cov = (pred_c * targ_c).sum(dim=1)
        std_p = torch.sqrt(pred_c.square().sum(dim=1) + 1e-3)
        std_t = torch.sqrt(targ_c.square().sum(dim=1) + 1e-3)
        pearson_r = (cov / (std_p * std_t)).clamp(-1.0, 1.0)
        w_wave = torch.sigmoid((p2p_t - 8.0) / 3.0).to(prediction.dtype)
        corr_loss = ((1.0 - pearson_r) * w_wave).sum() / w_wave.sum().clamp(min=1.0)

        # (4) 四尺度一阶差分斜率匹配 + 单步速率势垒 + 死区二阶折角势垒:
        # 公式: dp1 = pred[t] - pred[t-1], d2p = dp1[t] - dp1[t-1]
        #       kink_excess = max(|d2p| - 3.5, 0)  -> 平稳正弦波零惩罚，单步锯齿尖刺重罚
        pred_pad = F.pad(prediction, (1, 0), value=0.0)
        targ_pad = F.pad(target, (1, 0), value=0.0)
        dp1 = pred_pad[:, 1:] - pred_pad[:, :-1]
        roc_excess = F.relu(dp1.abs() - self.max_step_c)
        roc_barrier = F.smooth_l1_loss(
            roc_excess, torch.zeros_like(roc_excess), reduction="mean", beta=2.0
        )
        if h > 1:
            d2p = dp1[:, 1:] - dp1[:, :-1]
            kink_excess = F.relu(d2p.abs() - 3.5)
            kink_barrier = F.smooth_l1_loss(
                kink_excess, torch.zeros_like(kink_excess), reduction="mean", beta=1.0
            )
        else:
            kink_barrier = torch.tensor(0.0, device=prediction.device, dtype=prediction.dtype)
        ms_trend = torch.tensor(0.0, device=prediction.device, dtype=prediction.dtype)
        for stride, w_s in ((1, 0.20), (4, 0.30), (12, 0.25), (24, 0.25)):
            if h >= stride:
                dp_s = pred_pad[:, stride:] - pred_pad[:, :-stride]
                dy_s = targ_pad[:, stride:] - targ_pad[:, :-stride]
                ms_trend = ms_trend + w_s * F.smooth_l1_loss(
                    dp_s, dy_s, reduction="mean", beta=max(1.0, 0.5 * stride)
                )
        trend = ms_trend + 4.0 * roc_barrier + 6.0 * kink_barrier

        # (5) 三元平衡幅频匹配 + 有界平静期假峰抑制:
        # 公式: aligned = sum(softmax(target/5)*x) - sum(softmax(-target/5)*x)
        #       fft_amp_err = (2/H) * mean(|rfft(pred_c)[1:7]| - |rfft(targ_c)[1:7]|)
        w_pk = F.softmax(target / 5.0, dim=1).detach()
        w_vv = F.softmax(-target / 5.0, dim=1).detach()
        aligned_t = (w_pk * target).sum(dim=1) - (w_vv * target).sum(dim=1)
        aligned_p = (w_pk * prediction).sum(dim=1) - (w_vv * prediction).sum(dim=1)

        max_k = min(7, h // 2 + 1)
        if max_k > 1:
            fft_p = torch.fft.rfft(pred_c.float(), dim=1)[:, 1:max_k].abs()
            fft_t = torch.fft.rfft(targ_c.float(), dim=1)[:, 1:max_k].abs()
            fft_amp_err = ((fft_p - fft_t).abs().mean(dim=1) * (2.0 / max(h, 1))).to(
                prediction.dtype
            )
        else:
            fft_amp_err = torch.zeros_like(aligned_t)

        body_p2p_p = (
            abs_pred[:, 3:].max(dim=1).values - abs_pred[:, 3:].min(dim=1).values
            if h > 4
            else abs_pred.max(dim=1).values - abs_pred.min(dim=1).values
        )
        phase_gate = pearson_r.detach().clamp(min=0.0, max=1.0)
        amp_per_win = (
            0.40 * F.smooth_l1_loss(aligned_p, aligned_t, reduction="none", beta=3.0)
            + 0.45 * F.smooth_l1_loss(body_p2p_p, body_p2p_t, reduction="none", beta=3.0)
            + 0.15 * phase_gate * fft_amp_err
        )
        w_active = torch.sigmoid((p2p_t - 12.0) / 3.0).to(prediction.dtype)
        w_calm = 1.0 - w_active
        calm_excess = F.relu(body_p2p_p - p2p_t - 2.5)
        calm_overshoot = F.smooth_l1_loss(
            calm_excess, torch.zeros_like(calm_excess), reduction="none", beta=2.0
        )
        calm_suppress = (calm_overshoot * w_calm).sum() / w_calm.sum().clamp(min=1.0)
        amp_spec = (amp_per_win * w_active).sum() / w_active.sum().clamp(min=1.0) + 0.20 * calm_suppress

        # (6) 单窗口均值零偏 + 逐预测步批均值零偏保护 + 起点 0~1 min 连续衔接锚定
        win_bias = F.smooth_l1_loss(
            prediction.mean(dim=1), target.mean(dim=1), reduction="mean", beta=3.0
        )
        horizon_bias = F.smooth_l1_loss(
            (prediction - target).mean(dim=0),
            torch.zeros(h, device=prediction.device, dtype=prediction.dtype),
            reduction="mean",
            beta=1.0,
        )
        origin_k = min(4, h)
        origin_loss = F.smooth_l1_loss(
            prediction[:, :origin_k], target[:, :origin_k], reduction="mean", beta=1.5
        )

        total = (
            far_huber
            + self.event_weight * sym_redline
            + self.corr_weight * corr_loss
            + self.trend_weight * trend
            + self.amp_weight * amp_spec
            + self.win_bias_weight * win_bias
            + self.horizon_bias_weight * horizon_bias
            + self.origin_weight * origin_loss
        )
        return {
            "total": total,
            "far_huber": far_huber,
            "sym_redline": sym_redline,
            "corr": corr_loss,
            "trend": trend,
            "kink_barrier": kink_barrier,
            "amp_spec": amp_spec,
            "win_bias": win_bias,
            "horizon_bias": horizon_bias,
            "origin_loss": origin_loss,
            "mean_pearson_r": pearson_r.mean(),
            "amp_active_fraction": w_active.mean(),
        }


# ===========================================================================
# Section 2: 基础预测误差、分位数覆盖率与 SP 阶跃子集评估
# ===========================================================================

def base_metrics(
    target: np.ndarray,
    prediction: np.ndarray,
    current: np.ndarray,
    weights: np.ndarray,
    ref_mean_temp_c: float | None = None,
) -> dict[str, float]:
    """计算加权 15min RMSE、超越静态均值回归 (MR) 基线的 Skill Score、分时距误差与偏差指标。

    计算公式：
        MR_pred(t) = (mu_ref - T(0)) * (1 - exp(-dt*(t+1) / 300))
        Skill_vs_MR = 1 - MSE_w(pred) / MSE_w(MR_pred)
    """
    err = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    h = tgt.shape[1]

    weighted_mse = float(np.mean((err ** 2) * w[None, :]))
    weighted_rmse = float(np.sqrt(weighted_mse))
    step_rmse = np.sqrt(np.mean(err ** 2, axis=0))
    horizon_bias = err.mean(axis=0)

    ref_mu = float(np.mean(current)) if ref_mean_temp_c is None else float(ref_mean_temp_c)
    t_sec = (np.arange(h, dtype=np.float64) + 1.0) * 15.0
    mr_curve = (ref_mu - np.asarray(current, dtype=np.float64))[:, None] * (
        1.0 - np.exp(-t_sec[None, :] / 300.0)
    )
    mr_weighted_mse = float(np.mean(((mr_curve - tgt) ** 2) * w[None, :]))
    mr_weighted_rmse = float(np.sqrt(mr_weighted_mse))
    skill_vs_mr = float(1.0 - weighted_mse / max(mr_weighted_mse, 1e-8))

    sig_end = np.abs(tgt[:, -1]) > 3.0
    end_dir_acc = (
        float((np.sign(prediction[:, -1][sig_end]) == np.sign(tgt[:, -1][sig_end])).mean())
        if sig_end.any()
        else 1.0
    )

    out = {
        "weighted_15min_rmse_c": weighted_rmse,
        "mr_baseline_weighted_rmse_c": mr_weighted_rmse,
        "skill_score_vs_mr": skill_vs_mr,
        "endpoint_rmse_c": float(step_rmse[-1]),
        "endpoint_direction_accuracy": end_dir_acc,
        "all_point_p90_abs_error_c": float(np.quantile(np.abs(err), 0.9)),
        "max_abs_horizon_mean_bias_c": float(np.abs(horizon_bias).max()),
        "step0_mean_bias_c": float(horizon_bias[0]),
        "step0_rmse_c": float(step_rmse[0]),
        "per_window_mean_mae_c": float(np.abs(err.mean(1)).mean()),
        "mean_abs_error_c": float(np.abs(err).mean()),
    }
    for label, idx in (("3m", 11), ("5m", 19), ("10m", 39), ("15m", h - 1)):
        if idx < h:
            out[f"rmse_{label}_c"] = float(step_rmse[idx])
    return out


def quantile_coverage_metrics(
    target: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
) -> dict[str, float]:
    """评估 P10/P50/P90 温度风险带经验覆盖率、单边越界率、平均带宽度、零交叉率与弹球损失。"""
    y = np.asarray(target, dtype=np.float64)
    l10 = np.asarray(q10, dtype=np.float64)
    m50 = np.asarray(q50, dtype=np.float64)
    h90 = np.asarray(q90, dtype=np.float64)
    if y.shape != l10.shape or y.shape != m50.shape or y.shape != h90.shape:
        raise ValueError("target/q10/q50/q90 形状必须完全一致")

    covered = (y >= l10) & (y <= h90)
    below = y < l10
    above = y > h90
    crossing = (l10 > m50 + 1e-5) | (m50 > h90 + 1e-5)
    pb_total = 0.0
    for q, p in ((0.10, l10), (0.50, m50), (0.90, h90)):
        e = y - p
        pb_total += float(np.maximum(q * e, (q - 1.0) * e).mean())
    return {
        "p10_p90_coverage": float(covered.mean()),
        "p10_below_rate": float(below.mean()),
        "p90_above_rate": float(above.mean()),
        "mean_interval_width_c": float((h90 - l10).mean()),
        "crossing_rate": float(crossing.mean()),
        "pinball_loss_c": float(pb_total / 3.0),
    }


def evaluate_sp_step_subset(
    truth: np.ndarray,
    pred_oracle: np.ndarray,
    pred_free_only: np.ndarray,
    current: np.ndarray,
    dsp: np.ndarray,
    weights: np.ndarray,
    pred_cl_sim: np.ndarray | None = None,
) -> dict[str, float | int]:
    """在独立验证/盲测的设定值阶跃 (SP-Step) 事件子集上评价物理模型、无控制基准 (K=0) 与闭环仿真曲线。"""
    truth = np.asarray(truth, dtype=np.float64)
    pred_oracle = np.asarray(pred_oracle, dtype=np.float64)
    pred_free_only = np.asarray(pred_free_only, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    dsp = np.asarray(dsp, dtype=np.float64)
    if truth.shape[0] == 0:
        return {"sp_count": 0}

    m_oracle = base_metrics(truth, pred_oracle, current, weights, ref_mean_temp_c=float(current.mean()))
    m_free = base_metrics(truth, pred_free_only, current, weights, ref_mean_temp_c=float(current.mean()))

    # 公式: 归一化符号对齐平均阶跃曲线 curve(t) = mean_i(sign(ΔSP_i) * ΔT_i(t))
    sgn = np.sign(dsp)[:, None]
    true_curve = (truth * sgn).mean(axis=0)
    oracle_curve = (pred_oracle * sgn).mean(axis=0)
    free_curve = (pred_free_only * sgn).mean(axis=0)

    out: dict[str, float | int] = {
        "sp_count": int(truth.shape[0]),
        "sp_oracle_weighted_rmse_c": m_oracle["weighted_15min_rmse_c"],
        "sp_free_only_weighted_rmse_c": m_free["weighted_15min_rmse_c"],
        "sp_oracle_endpoint_rmse_c": m_oracle["endpoint_rmse_c"],
        "sp_free_only_endpoint_rmse_c": m_free["endpoint_rmse_c"],
        "sp_oracle_direction_accuracy": m_oracle["endpoint_direction_accuracy"],
        "sp_mean_curve_rmse_c": float(np.sqrt(np.mean((oracle_curve - true_curve) ** 2))),
        "sp_free_mean_curve_rmse_c": float(np.sqrt(np.mean((free_curve - true_curve) ** 2))),
        "sp_true_mean_curve_end_c": float(true_curve[-1]),
        "sp_oracle_mean_curve_end_c": float(oracle_curve[-1]),
        "sp_free_mean_curve_end_c": float(free_curve[-1]),
    }
    if pred_cl_sim is not None:
        cl_arr = np.asarray(pred_cl_sim, dtype=np.float64)
        m_cl = base_metrics(truth, cl_arr, current, weights, ref_mean_temp_c=float(current.mean()))
        cl_curve = (cl_arr * sgn).mean(axis=0)
        out["sp_cl_weighted_rmse_c"] = m_cl["weighted_15min_rmse_c"]
        out["sp_cl_endpoint_rmse_c"] = m_cl["endpoint_rmse_c"]
        out["sp_cl_mean_curve_rmse_c"] = float(np.sqrt(np.mean((cl_curve - true_curve) ** 2)))
        out["sp_cl_mean_curve_end_c"] = float(cl_curve[-1])
    return out


# ===========================================================================
# Section 3: 控制准入 KPI 评价体系与实时阶跃响应自检
# ===========================================================================

def find_turns(signs: np.ndarray, min_gap: int = 4) -> np.ndarray:
    """从一阶差分符号序列中提取满足最小间隔 `min_gap` 的局部拐点索引。"""
    idx = []
    last = -(10 ** 9)
    for i in range(1, len(signs)):
        if signs[i] != signs[i - 1] and signs[i] != 0 and signs[i - 1] != 0:
            if i - last >= min_gap:
                idx.append(i)
                last = i
    return np.array(idx, dtype=int)


def match_turns_one_to_one(
    pred_signs: np.ndarray,
    true_signs: np.ndarray,
    min_gap: int = 4,
    max_tol_steps: int = 8,
) -> tuple[list[int], int, int]:
    """同极性一对一不放回拐点匹配，返回 `(匹配时差列表, 真实拐点数, 预测拐点数)`。"""
    ta = find_turns(pred_signs, min_gap=min_gap)
    tb = find_turns(true_signs, min_gap=min_gap)
    if tb.size == 0 or ta.size == 0:
        return [], int(tb.size), int(ta.size)
    pol_a = pred_signs[ta - 1]
    pol_b = true_signs[tb - 1]
    candidates = []
    for bi, (t_true, pb) in enumerate(zip(tb, pol_b)):
        for ai, (t_pred, pa) in enumerate(zip(ta, pol_a)):
            if pa == pb:
                dist = abs(int(t_pred) - int(t_true))
                if dist <= max_tol_steps:
                    candidates.append((dist, bi, ai))
    candidates.sort(key=lambda x: x[0])
    used_b, used_a = set(), set()
    errs = []
    for dist, bi, ai in candidates:
        if bi not in used_b and ai not in used_a:
            used_b.add(bi)
            used_a.add(ai)
            errs.append(dist)
    return errs, int(tb.size), int(ta.size)


def kpi_metrics(
    pred_abs: np.ndarray,
    true_abs: np.ndarray,
    high_c: float = 930.0,
    low_c: float = 880.0,
    max_turn_tol_steps: int = 8,
) -> dict:
    """计算工业现场级控制准入 KPI（极值 MAE、红线 MAE、一对一拐点相位、主体振幅还原比、去均值相关系数）。"""
    if isinstance(pred_abs, torch.Tensor):
        pred_abs = pred_abs.detach().cpu().numpy()
    if isinstance(true_abs, torch.Tensor):
        true_abs = true_abs.detach().cpu().numpy()
    pred_abs = np.asarray(pred_abs, dtype=np.float64)
    true_abs = np.asarray(true_abs, dtype=np.float64)
    out: dict = {}

    pk_p, pk_t = pred_abs.max(axis=1), true_abs.max(axis=1)
    vv_p, vv_t = pred_abs.min(axis=1), true_abs.min(axis=1)
    out["peak_valley_mae_c"] = float(
        np.concatenate([np.abs(pk_p - pk_t), np.abs(vv_p - vv_t)]).mean()
    )
    hi = np.where(true_abs >= high_c)
    lo = np.where(true_abs <= low_c)
    both_t = np.concatenate([true_abs[hi], true_abs[lo]])
    both_p = np.concatenate([pred_abs[hi], pred_abs[lo]])
    out["redline_mae_c"] = float(np.abs(both_p - both_t).mean()) if both_t.size else None
    out["redline_points"] = int(both_t.size)

    try:
        from scipy.signal import savgol_filter

        w_len = min(5, pred_abs.shape[1] - 1)
        if w_len % 2 == 0:
            w_len -= 1
        if w_len >= 3:
            sp = savgol_filter(np.diff(pred_abs, axis=1), w_len, min(2, w_len - 1), axis=1)
            st = savgol_filter(np.diff(true_abs, axis=1), w_len, min(2, w_len - 1), axis=1)
        else:
            sp, st = np.diff(pred_abs, axis=1), np.diff(true_abs, axis=1)
    except Exception:
        sp, st = np.diff(pred_abs, axis=1), np.diff(true_abs, axis=1)

    sp = np.where(np.abs(sp) > 1e-2, np.sign(sp), 0)
    st = np.where(np.abs(st) > 1e-2, np.sign(st), 0)
    tp_tt, tp_pp = 0, 0
    errs = []
    for a, b in zip(sp, st):
        e_win, nb, na = match_turns_one_to_one(a, b, min_gap=4, max_tol_steps=max_turn_tol_steps)
        tp_tt += nb
        tp_pp += na
        errs.extend(e_win)
    out["turn_time_mae_steps"] = float(np.mean(errs)) if errs else None
    out["turn_within_2steps_fraction"] = float(np.mean(np.asarray(errs) <= 2)) if errs else None
    out["true_window_turns"] = int(tp_tt)
    out["pred_window_turns"] = int(tp_pp)
    out["turn_miss_fraction"] = 1.0 - min(1.0, (len(errs) / max(tp_tt, 1))) if tp_tt else None

    p2p_t = np.ptp(true_abs, axis=1)
    p2p_p = np.ptp(pred_abs, axis=1)
    out["p2p_ratio"] = float(p2p_p.mean() / p2p_t.mean()) if p2p_t.mean() > 1e-6 else None
    out["mean_truth_p2p_c"] = float(p2p_t.mean())
    out["mean_pred_p2p_c"] = float(p2p_p.mean())
    if pred_abs.shape[1] > 4:
        p2p_t_body = np.ptp(true_abs[:, 3:], axis=1)
        p2p_p_body = np.ptp(pred_abs[:, 3:], axis=1)
        out["body_p2p_ratio"] = float(p2p_p_body.mean() / max(p2p_t_body.mean(), 1e-6))

    pred_c = pred_abs - pred_abs.mean(axis=1, keepdims=True)
    true_c = true_abs - true_abs.mean(axis=1, keepdims=True)
    denom = np.sqrt((pred_c ** 2).sum(axis=1) * (true_c ** 2).sum(axis=1)) + 1e-6
    r_all = (pred_c * true_c).sum(axis=1) / denom
    active_mask = p2p_t > 6.0
    out["mean_pearson_r"] = (
        float(r_all[active_mask].mean()) if active_mask.any() else float(r_all.mean())
    )
    out["positive_corr_fraction"] = (
        float((r_all[active_mask] > 0.0).mean())
        if active_mask.any()
        else float((r_all > 0.0).mean())
    )

    h = pred_abs.shape[1]
    anc = [idx for idx in (11, 23, 39, h - 1) if 0 < idx < h]
    dy_anc = true_abs[:, anc] - true_abs[:, 0:1]
    dp_anc = pred_abs[:, anc] - pred_abs[:, 0:1]
    sig = np.abs(dy_anc) > 3.0
    out["direction_accuracy_multi_horizon"] = (
        float((np.sign(dy_anc[sig]) == np.sign(dp_anc[sig])).mean()) if sig.any() else 1.0
    )
    return out


def virtual_step_check(
    model: nn.Module,
    temp_hist: torch.Tensor,
    coal_hist: torch.Tensor,
    current_coal: torch.Tensor,
    coal_recent_mean: torch.Tensor,
    coal_recent_std: torch.Tensor,
    step_tph: float = 2.0,
    exog_hist: torch.Tensor | None = None,
    state_extra: torch.Tensor | None = None,
) -> dict:
    """KPI-4 虚拟阶跃响应、严格线性叠加一致性 (`2*f(0.5*du) == f(du)`) 与单调性自检。"""
    model.eval()
    with torch.no_grad():
        ctx = model.encode_context(temp_hist, coal_hist, exog_hist)
        cur = current_coal.reshape(-1, 1)
        up = cur.expand(-1, model.cfg.horizon_steps) + step_tph
        up_half = cur.expand(-1, model.cfg.horizon_steps) + 0.5 * step_tph
        dn = cur.expand(-1, model.cfg.horizon_steps) - step_tph
        extra_kw = {"state_extra": state_extra} if state_extra is not None else {}
        base_out = model.coal_response(
            ctx,
            cur,
            cur.expand(-1, model.cfg.horizon_steps),
            coal_recent_mean,
            coal_recent_std,
            **extra_kw,
        )
        f_up = model.coal_response(
            ctx, cur, up, coal_recent_mean, coal_recent_std, **extra_kw
        )["forced_delta_c"]
        f_up_half = model.coal_response(
            ctx, cur, up_half, coal_recent_mean, coal_recent_std, **extra_kw
        )["forced_delta_c"]
        f_dn = model.coal_response(
            ctx, cur, dn, coal_recent_mean, coal_recent_std, **extra_kw
        )["forced_delta_c"]
        k_t = base_out["k_t"]
        tau_t = base_out["tau_t"]
        dead_t = base_out.get("dead_time_t", torch.full_like(tau_t, 22.5))
        step_seq_full = base_out["step_response_full"]

    base_force = base_out["forced_delta_c"]
    du, dd = f_up - base_force, f_dn - base_force
    du_half = f_up_half - base_force
    # 公式: 严格线性一致检验 error_lin = max |2 * ΔT_forced(0.5*Δu) - ΔT_forced(Δu)|
    superposition_err = float((2.0 * du_half - du).abs().max())
    mid_idx = min(20, step_seq_full.shape[1] - 1)
    return {
        "step_up_endpoint_mean_c": float(du[:, -1].mean()),
        "step_down_endpoint_mean_c": float(dd[:, -1].mean()),
        "sign_correct": bool(du[:, -1].mean() > 0 and dd[:, -1].mean() < 0),
        "monotone_fraction_up": float((du[:, 1:] >= -0.05).float().mean()),
        "monotone_fraction_down": float((dd[:, 1:] <= 0.05).float().mean()),
        "superposition_max_err_c": superposition_err,
        "k_t_mean": float(k_t.mean()),
        "k_t_std": float(k_t.std()) if k_t.numel() > 1 else 0.0,
        "tau_t_mean": float(tau_t.mean()),
        "tau_t_std": float(tau_t.std()) if tau_t.numel() > 1 else 0.0,
        "dead_t_mean": float(dead_t.mean()),
        "dead_t_std": float(dead_t.std()) if dead_t.numel() > 1 else 0.0,
        "step_response_mid_mean_c": float(step_seq_full[:, mid_idx].mean()),
        "step_response_mid_std_c": (
            float(step_seq_full[:, mid_idx].std()) if step_seq_full.shape[0] > 1 else 0.0
        ),
    }


# ===========================================================================
# Section 4: 闭环简约型 GMM-IV 无偏辨识与可微/NumPy 60 步闭环仿真
# ===========================================================================

class ConditionalGMMIVLoss(nn.Module):
    """基于设定值阶跃 (ΔSP) 的条件广义矩工具变量损失（GMM-IV）：
    利用与未来随机扰动统计正交的工具变量 z_i = ΔSP_i * [1, q_kf, q_af, q_c5b]，
    构造正交矩条件：
        M_{j,t} = sum_i (z_{i,j} * r_{i,t}) / (sum_i |ΔSP_i| + eps)
    在 V8 闭环简约型辨识中，对 (T_obs - T_cl) 与 15.0*(u_obs - u_cl) 联合最小化矩范数。
    """

    def __init__(self, horizon: int = 60, n_instruments: int = 4):
        super().__init__()
        self.horizon = horizon
        self.n_instruments = n_instruments
        x = torch.linspace(0.0, 1.0, horizon)
        w_t = 0.4 + 1.6 * x.square()
        self.register_buffer("w_t", w_t / w_t.mean())
        iv_w = torch.ones(n_instruments, dtype=torch.float32)
        iv_w[0] = 2.0  # 主全局 ΔSP 矩加倍锚定总响应均值
        self.register_buffer("iv_weights", iv_w)

    def forward(
        self,
        residual: torch.Tensor,
        instruments: torch.Tensor,
        dsp: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """计算条件 GMM-IV 矩损失 `gmm_iv_loss` 与主矩均方根误差 `global_moment_rmse`。"""
        if residual.ndim != 2 or instruments.ndim != 2:
            raise ValueError("residual 应为 [B, H]，instruments 应为 [B, D_iv]")
        _, h = residual.shape
        d_iv = instruments.shape[1]
        denom = dsp.abs().sum().clamp(min=1e-3)
        moments = torch.matmul(instruments.float().transpose(0, 1), residual.float()) / denom

        w = self.w_t[:h].to(moments.device, dtype=moments.dtype)
        if h > self.w_t.numel():
            w = torch.ones(h, device=moments.device, dtype=moments.dtype)
        iw = (
            self.iv_weights[:d_iv].to(moments.device, dtype=moments.dtype)
            if d_iv <= self.iv_weights.numel()
            else torch.ones(d_iv, device=moments.device, dtype=moments.dtype)
        )

        weighted_sq = iw[:, None] * w[None, :] * moments.square()
        gmm_loss = weighted_sq.mean()
        global_moment_rmse = torch.sqrt((w * moments[0].square()).mean().clamp(min=1e-12))
        return {
            "gmm_iv_loss": gmm_loss,
            "global_moment_rmse": global_moment_rmse,
        }


def build_dmc_first_move_gain(
    k: float = 20.0,
    tau_s: float = 300.0,
    dead_s: float = 40.0,
    dt_s: float = 15.0,
    pred_p: int = 20,
    ctrl_m: int = 4,
    lam: float = 500.0,
) -> np.ndarray:
    """根据 AGENTS.md 中的 DMC 过程模型 (K=20, T=300, tau=40) 构造动态矩阵控制首步增益向量 k_dmc [P]。

    计算公式：
        a_i = K * (1 - exp(-max(0, i*dt - dead_s) / tau_s))
        k_dmc = ((A^T A + lam * I)^{-1} A^T)[0]
    """
    idx = np.arange(1, pred_p + 1, dtype=np.float64)
    a = k * (1.0 - np.exp(-np.maximum(0.0, idx * dt_s - dead_s) / max(tau_s, 1e-6)))
    dyn_mat = np.zeros((pred_p, ctrl_m), dtype=np.float64)
    for j in range(ctrl_m):
        for i in range(j, pred_p):
            dyn_mat[i, j] = a[i - j]
    gain_mat = np.linalg.solve(dyn_mat.T @ dyn_mat + lam * np.eye(ctrl_m), dyn_mat.T)
    return gain_mat[0].astype(np.float64)


def calibrate_controller_scale(
    temp: np.ndarray,
    sp: np.ndarray,
    feed_set: np.ndarray,
    valid_mask: np.ndarray,
    auto_mask: np.ndarray,
    dt_s: float = 15.0,
    time_ns: np.ndarray | None = None,
) -> dict[str, float]:
    """仅在训练集有效自动步上标定已知现场控制器 (`0.5*PID + 0.5*DMC`) 的工程量纲与执行平滑系数。
    强制负反馈物理约束 (`c_de0 <= -0.02`, `c_e <= -0.002`, `0 <= c_u <= 0.70`)，杜绝反符号拟合。

    控制律公式：
        Δu(t) = c_de0*Δe(t) + c_de1*Δe(t-1) + c_e*e(t) + c_u*Δu(t-1) + w_dmc*Δu_dmc(t)
    """
    temp = np.asarray(temp, dtype=np.float64)
    sp = np.asarray(sp, dtype=np.float64)
    feed_set = np.asarray(feed_set, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    auto_mask = np.asarray(auto_mask, dtype=bool)

    e = temp - sp
    du = np.diff(feed_set)
    de = np.diff(e)
    if time_ns is not None:
        dt_ok = np.diff(np.asarray(time_ns, dtype=np.int64)) == 15_000_000_000
    else:
        dt_ok = np.ones(len(du), dtype=bool)

    ok_step = valid_mask & auto_mask & np.isfinite(e) & np.isfinite(feed_set)
    step_ok = ok_step[1:] & ok_step[:-1] & dt_ok
    m = (
        step_ok[2:]
        & step_ok[1:-1]
        & step_ok[:-2]
        & (feed_set[2:-1] > 1.0)
        & (feed_set[2:-1] < 28.0)
        & (np.abs(du[2:]) < 5.0)
        & (np.abs(de[2:]) < 25.0)
    )
    # 控制律公式（PID + DMC 权重各 0.5 同构标定）：
    #     Δu(t) = c_de0*Δe(t) + c_de1*Δe(t-1) + β_e*e(t) + c_u*Δu(t-1)
    #     其中稳态误差总反馈系数 β_e 严格按 0.5:0.5 拆分为 PID 积分项 c_e = 0.5*β_e
    #     与 DMC 预测项 w_dmc = -0.5*β_e / sum(k_dmc)，确保标定与 60 步闭环滚推 100% 同构。
    k_dmc = build_dmc_first_move_gain(dt_s=dt_s)
    g_dmc_sum = max(float(np.sum(k_dmc)), 1e-4)

    if int(m.sum()) < 50:
        beta_e_default = -0.006
        return {
            "c_de0": -0.11,
            "c_de1": 0.05,
            "c_e": 0.5 * beta_e_default,
            "c_u": 0.45,
            "w_dmc": (-0.5 * beta_e_default) / g_dmc_sum,
            "ctrl_scale": 0.11,
            "train_du_corr": 0.0,
            "train_du_rmse": 0.0,
            "calibrated_samples": int(m.sum()),
        }

    x_mat = np.column_stack([de[2:][m], de[1:-1][m], e[3:][m], du[1:-1][m]])
    y_vec = du[2:][m]
    beta = np.linalg.solve(x_mat.T @ x_mat + 1e-2 * np.eye(4), x_mat.T @ y_vec)

    c_de0 = float(min(-0.02, beta[0]))
    c_de1 = float(np.clip(beta[1], -0.5, 0.5))
    beta_e = float(min(-0.004, beta[2]))
    c_e = float(0.5 * beta_e)
    w_dmc = float((-0.5 * beta_e) / g_dmc_sum)
    c_u = float(np.clip(beta[3], 0.0, 0.70))

    # 一步同构预测：c_e * e + w_dmc * (-g_dmc_sum * e) == beta_e * e
    eff_ce = c_e - w_dmc * g_dmc_sum
    y_hat = c_de0 * x_mat[:, 0] + c_de1 * x_mat[:, 1] + eff_ce * x_mat[:, 2] + c_u * x_mat[:, 3]
    corr = (
        float(np.corrcoef(y_vec, y_hat)[0, 1])
        if np.std(y_hat) > 1e-8 and np.std(y_vec) > 1e-8
        else 0.0
    )
    rmse = float(np.sqrt(np.mean((y_hat - y_vec) ** 2)))
    return {
        "c_de0": c_de0,
        "c_de1": c_de1,
        "c_e": c_e,
        "c_u": c_u,
        "w_dmc": w_dmc,
        "ctrl_scale": abs(c_de0),
        "train_du_corr": corr,
        "train_du_rmse": rmse,
        "calibrated_samples": int(m.sum()),
    }


def evaluate_controller_fit(
    temp: np.ndarray,
    sp: np.ndarray,
    feed_set: np.ndarray,
    valid_mask: np.ndarray,
    auto_mask: np.ndarray,
    params: dict[str, float],
    time_ns: np.ndarray | None = None,
    dt_s: float = 15.0,
) -> float:
    """在指定集合上验证一步控制器动作预测与真实控制输出的相关系数 `corr(Δu_true, Δu_hat)`（含 DMC 同构项）。"""
    e = np.asarray(temp, dtype=np.float64) - np.asarray(sp, dtype=np.float64)
    du = np.diff(np.asarray(feed_set, dtype=np.float64))
    de = np.diff(e)
    dt_ok = (
        np.diff(np.asarray(time_ns, dtype=np.int64)) == 15_000_000_000
        if time_ns is not None
        else np.ones(len(du), dtype=bool)
    )
    ok_step = valid_mask & auto_mask & np.isfinite(e) & np.isfinite(feed_set)
    step_ok = ok_step[1:] & ok_step[:-1] & dt_ok
    m = (
        step_ok[2:]
        & step_ok[1:-1]
        & step_ok[:-2]
        & (feed_set[2:-1] > 1.0)
        & (feed_set[2:-1] < 28.0)
        & (np.abs(du[2:]) < 5.0)
        & (np.abs(de[2:]) < 25.0)
    )
    if int(m.sum()) < 20:
        return 0.0
    g_dmc_sum = float(np.sum(build_dmc_first_move_gain(dt_s=dt_s)))
    eff_ce = float(params["c_e"]) - float(params.get("w_dmc", 0.0)) * g_dmc_sum
    y_hat = (
        params["c_de0"] * de[2:][m]
        + params["c_de1"] * de[1:-1][m]
        + eff_ce * e[3:][m]
        + params["c_u"] * du[1:-1][m]
    )
    y_true = du[2:][m]
    if np.std(y_hat) < 1e-8 or np.std(y_true) < 1e-8:
        return 0.0
    return float(np.corrcoef(y_true, y_hat)[0, 1])


def _resolve_ctrl_coeffs(
    ctrl_params: dict[str, float] | None,
    dt_s: float,
) -> tuple[float, float, float, float, float, np.ndarray]:
    """解析控制器标定参数并缓存 DMC 增益向量。"""
    params = ctrl_params or {
        "c_de0": -0.11,
        "c_de1": 0.05,
        "c_e": -0.003,
        "c_u": 0.45,
        "w_dmc": 0.05,
    }
    dt_key = round(float(dt_s), 6)
    if dt_key not in _DMC_GAIN_CACHE:
        _DMC_GAIN_CACHE[dt_key] = build_dmc_first_move_gain(dt_s=dt_s)
    return (
        float(params["c_de0"]),
        float(params["c_de1"]),
        float(params["c_e"]),
        float(params["c_u"]),
        float(params.get("w_dmc", 0.05)),
        _DMC_GAIN_CACHE[dt_key],
    )


def simulate_known_closed_loop_rollout(
    free_delta_c: np.ndarray,
    step_response_full: np.ndarray,
    current_temp: np.ndarray,
    current_coal: np.ndarray,
    sp_future: np.ndarray,
    ctrl_params: dict[str, float] | None = None,
    dt_s: float = 15.0,
    prev_error: np.ndarray | None = None,
    prev_de: np.ndarray | None = None,
    prev_du: np.ndarray | None = None,
    u_min: float = 2.0,
    u_max: float = 28.0,
) -> tuple[np.ndarray, np.ndarray]:
    """在完全不读取未来真实煤量的前提下，联立模型自由轨迹、状态自适应阶跃序列与标定融合控制器，
    执行 60 步（15 min）无未来煤量泄漏闭环前向滚推（默认现场给煤机限幅 [2.0, 28.0] t/h）。

    计算公式（步 t = 0..H-1）：
        T_sim(t) = T(0) + free(t) + sum_{j<t} Δu(j) * S(t - j)
        e(t) = T_sim(t) - SP(t),  Δe(t) = e(t) - e(t-1)
        Δu_cmd(t) = clip(c_de0*Δe(t) + c_de1*Δe(t-1) + c_e*e(t) + c_u*Δu(t-1) + w_dmc*Δu_dmc(t), -2, 2)
        u_sim(t) = clip(u_sim(t-1) + Δu_cmd(t), u_min, u_max)
    返回 `(sim_temp_delta_c, sim_coal)`。
    """
    free = np.asarray(free_delta_c, dtype=np.float64)
    sr = np.asarray(step_response_full, dtype=np.float64)
    cur_t = np.asarray(current_temp, dtype=np.float64).reshape(-1)
    cur_u = np.asarray(current_coal, dtype=np.float64).reshape(-1)
    sp = np.asarray(sp_future, dtype=np.float64)
    n, h = free.shape

    c_de0, c_de1, c_e, c_u, w_dmc, k_dmc = _resolve_ctrl_coeffs(ctrl_params, dt_s)
    pred_p = int(k_dmc.shape[0])

    sim_forced = np.zeros((n, h), dtype=np.float64)
    sim_coal = np.zeros((n, h), dtype=np.float64)
    u_sim = cur_u.copy()
    e_prev = (
        np.asarray(prev_error, dtype=np.float64).reshape(-1).copy()
        if prev_error is not None
        else (cur_t - sp[:, 0])
    )
    de_prev = (
        np.asarray(prev_de, dtype=np.float64).reshape(-1).copy()
        if prev_de is not None
        else np.zeros(n, dtype=np.float64)
    )
    du_prev = (
        np.asarray(prev_du, dtype=np.float64).reshape(-1).copy()
        if prev_du is not None
        else np.zeros(n, dtype=np.float64)
    )

    for t in range(h):
        t_sim = cur_t + free[:, t] + sim_forced[:, t]
        e_t = t_sim - sp[:, t]
        de_t = e_t - e_prev

        end_idx = min(h, t + pred_p)
        win_len = end_idx - t
        free_win = cur_t[:, None] + free[:, t:end_idx] + sim_forced[:, t:end_idx]
        sp_win = sp[:, t:end_idx]
        if win_len < pred_p:
            pad_f = np.repeat(free_win[:, -1:], pred_p - win_len, axis=1)
            pad_s = np.repeat(sp_win[:, -1:], pred_p - win_len, axis=1)
            free_win = np.concatenate([free_win, pad_f], axis=1)
            sp_win = np.concatenate([sp_win, pad_s], axis=1)
        du_dmc = -((free_win - sp_win) @ k_dmc)

        du_cmd = c_de0 * de_t + c_de1 * de_prev + c_e * e_t + c_u * du_prev + w_dmc * du_dmc
        du_cmd = np.clip(du_cmd, -2.0, 2.0)
        u_new = np.clip(u_sim + du_cmd, u_min, u_max)
        actual_du = u_new - u_sim

        sim_coal[:, t] = u_new
        sim_forced[:, t:] += actual_du[:, None] * sr[:, : h - t]

        u_sim = u_new
        e_prev = e_t
        de_prev = de_t
        du_prev = actual_du

    sim_temp_delta = free + sim_forced
    return sim_temp_delta.astype(np.float32), sim_coal.astype(np.float32)


def simulate_known_closed_loop_rollout_torch(
    free_delta_c: torch.Tensor,
    step_response_full: torch.Tensor,
    current_temp: torch.Tensor,
    current_coal: torch.Tensor,
    sp_future: torch.Tensor,
    ctrl_params: dict[str, float] | None = None,
    dt_s: float = 15.0,
    prev_error: torch.Tensor | None = None,
    prev_de: torch.Tensor | None = None,
    prev_du: torch.Tensor | None = None,
    u_min: float = 2.0,
    u_max: float = 28.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """V8 PyTorch 零原位可微 60 步闭环前向滚推算子：
    - 全程禁用混合精度并强制使用 `float32`，防止 60 步递推累积数值误差；
    - 采用非原位切片滑动缓存 `buf = buf[:, 1:] + actual_du[:, None] * sr[:, 1:rem]`，
      彻底杜绝 Autograd inplace 修改冲突，支持同时向 `free_delta_c`（Step A）与
      `step_response_full`（Step B 闭环简约型 IV）反向传播精确解析梯度；
    - 与 NumPy 版 `simulate_known_closed_loop_rollout` 在数学上严格 1:1 等价。
    """
    dev = free_delta_c.device
    c_de0, c_de1, c_e, c_u, w_dmc, k_dmc_np = _resolve_ctrl_coeffs(ctrl_params, dt_s)
    pred_p = int(k_dmc_np.shape[0])

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        free = free_delta_c.float()
        sr = step_response_full.float()
        cur_t = current_temp.float().reshape(-1)
        cur_u = current_coal.float().reshape(-1)
        sp = sp_future.float()
        b, h = free.shape

        k_dmc = torch.as_tensor(k_dmc_np, device=dev, dtype=torch.float32)
        buf = torch.zeros(b, h, device=dev, dtype=torch.float32)
        u_sim = cur_u
        e_prev = (
            prev_error.float().reshape(-1)
            if prev_error is not None
            else (cur_t - sp[:, 0])
        )
        de_prev = (
            prev_de.float().reshape(-1)
            if prev_de is not None
            else torch.zeros(b, device=dev, dtype=torch.float32)
        )
        du_prev = (
            prev_du.float().reshape(-1)
            if prev_du is not None
            else torch.zeros(b, device=dev, dtype=torch.float32)
        )

        sim_temp_steps: list[torch.Tensor] = []
        sim_coal_steps: list[torch.Tensor] = []
        for t in range(h):
            rem = h - t
            f_t = buf[:, 0]
            t_sim = cur_t + free[:, t] + f_t
            e_t = t_sim - sp[:, t]
            de_t = e_t - e_prev

            win_len = min(pred_p, rem)
            free_win = cur_t[:, None] + free[:, t : t + win_len] + buf[:, :win_len]
            sp_win = sp[:, t : t + win_len]
            if win_len < pred_p:
                pad_f = free_win[:, -1:].expand(-1, pred_p - win_len)
                pad_s = sp_win[:, -1:].expand(-1, pred_p - win_len)
                free_win = torch.cat([free_win, pad_f], dim=1)
                sp_win = torch.cat([sp_win, pad_s], dim=1)
            du_dmc = -torch.matmul(free_win - sp_win, k_dmc)

            du_cmd = (
                c_de0 * de_t + c_de1 * de_prev + c_e * e_t + c_u * du_prev + w_dmc * du_dmc
            ).clamp(-2.0, 2.0)
            u_new = (u_sim + du_cmd).clamp(u_min, u_max)
            actual_du = u_new - u_sim

            sim_coal_steps.append(u_new)
            sim_temp_steps.append(free[:, t] + f_t + actual_du * sr[:, 0])
            if rem > 1:
                buf = buf[:, 1:] + actual_du[:, None] * sr[:, 1:rem]

            u_sim = u_new
            e_prev = e_t
            de_prev = de_t
            du_prev = actual_du

        return torch.stack(sim_temp_steps, dim=1), torch.stack(sim_coal_steps, dim=1)
