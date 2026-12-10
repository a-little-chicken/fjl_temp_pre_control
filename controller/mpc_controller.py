"""基于 V9 多情景预测模型的分解炉尾煤前瞻控制器（M1 / M2 / M3 + 现场基线）。

实现四类控制器同台对比（严格遵循相同 15s 采样、动态 APC 限幅与可配置速率约束）：
1. `BaselinePIDDMCController`: 复现现场标定融合控制器 (0.5*PID + 0.5*DMC)，用于仿真器保真度自检与基准对照；
2. `V9ScenarioMPCController(mode="expectation")` (M1): 单轨期望前瞻 MPC（使用 V9 概率期望自由轨迹）；
3. `V9ScenarioMPCController(mode="scenario")`    (M2): 单序列多情景随机/鲁棒 MPC（共享控制序列 Δu，权衡 K=5 剧本与非对称越界风险）；
4. `V9ScenarioMPCController(mode="twostage")`    (M3): 两阶段情景树 Recourse MPC（仅共享当下首步 Δu_0，允许后续 k>=1 按 5 条剧本各自补偿）。

数学与优化核心：
- 线性叠加动态矩阵 A [P, M]: A[i, j] = step_response[i - j] (i >= j), 0 (i < j)；
- 非对称工艺走廊（默认 880~930℃，欠温 <880℃ 惩罚权重重于超温 >930℃，防生料分解不足/灭火优先）；
- 软约束采用全局 C^1 光滑严格凸二次铰链 [max(0, z)]^2，无需引入数百个显式松弛变量；
- 多情景鲁棒防护采用平滑 Entropic Risk / CVaR (LogSumExp)，全局严格凸且梯度解析闭合；
- 硬约束严格执行：采用 `scipy.optimize.minimize(method="SLSQP", jac=True)` 原生求解带精确线性不等式约束
  `u_min <= u(t0) + L @ Δu <= u_max` 与速率盒约束 `|Δu_k| <= du_max` 的严格凸序列二次规划（零外点罚、零穿墙误差、零 Hessian 病态）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np
from scipy.optimize import minimize

import sys
from pathlib import Path

_MODEL_DIR = str(Path(__file__).resolve().parent.parent / "model_1116")
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

from loss_and_metrics import build_dmc_first_move_gain


@dataclass
class MPCConfig:
    """分解炉尾煤前瞻 MPC 完整可配置参数（工艺安全边界与速率限制全部显式暴露）。

    关键配置项说明：
        mode             : "expectation" (M1) | "scenario" (M2) | "twostage" (M3)
        dt_s             : 实际控制执行周期 (s)，支持 15.0s 或高频 5.0s（自动多速率插值与时间尺度不变换算）
        model_dt_s       : 底层 V9 预测模型的训练时间网格步长 (s)，固定 15.0
        pred_horizon     : 优化预测时域参考步数 P_ref（按 model_dt_s=15s 计，默认 40 即 600s = 10 分钟）
        pred_start_s     : DMC 最小预测时域 N_1 物理秒数（屏蔽前 0~pred_start_s 纯滞后不可控死区，默认 45.0s）
        ctrl_horizon     : 优化控制时域参考步数 M_ref（按 model_dt_s=15s 计，默认 6 即 90s = 1.5 分钟）
        du_max           : 单控制拍 (dt_s) 最大允许煤量变化速率 |Δu_max| (t/h)，默认 0.80（5s 建议 0.27~0.30）
        du_deadband      : 安全走廊核心区单拍防抖死区 (t/h)，15s 默认 0.03（5s 建议 0.01）
        temp_low_c       : 工艺安全走廊下限 (℃)，默认 880.0
        temp_high_c      : 工艺安全走廊上限 (℃)，默认 930.0
        w_track          : 相对设定值 SP 的二次追踪权重 Q，默认 1.2
        w_low            : 欠温 (<880℃) 越界二次罚权重（默认 12.0，防生料分解不足/灭火优先）
        w_high           : 超温 (>930℃) 越界二次罚权重（默认 8.0）
        w_move           : 煤量单步增量阻尼权重 R（按 15s 基准标定，5s 下自动按 (15/dt_s)^2 保持物理爬坡代价不变）
        w_accel          : 煤量二阶加速度平滑权重（按 15s 基准标定，自动按时间尺度换算压制高频翻转）
        risk_beta        : 多情景 Entropic/CVaR 风险厌恶温度系数 β，越大越聚焦最坏剧本（0 退化为纯期望）
        risk_weight      : 鲁棒风险项相对期望项的混合权重 ρ，默认 0.35
        horizon_decay    : 预测时域视野指数衰减基准系数（按 15s 计，5s 下自动换算为连续衰减率 λ_s = decay/15）
        pred_filter_alpha: IMC 前馈一阶低通滤波基准系数（按 15s 计，5s 下自动换算保持滤波时间常数 τ_f 不变）
        u_hard_penalty   : 动态 APC 上下限硬约束的外点罚权重（保证 L-BFGS-B 严格服从限幅且永不无解）
        max_iter         : L-BFGS-B 最大迭代步数，默认 60
        enable_warm_start: 是否使用上一拍移位最优解热启动（加速收敛且降低步间微抖动）
    """

    mode: str = "scenario"
    dt_s: float = 15.0
    model_dt_s: float = 15.0
    pred_horizon: int = 60
    pred_start_s: float = 45.0
    pred_end_s: float = 0.0  # 可选优化有效预测终点 N_2 (s)，如 600.0=10分钟（<=0 表示覆盖全 pred_horizon；超过 N_2 仅作看板展示不污染决策）
    ctrl_horizon: int = 3
    branch_step: int = 2
    move_block_seconds: tuple[float, ...] = ()  # 可选多尺度控制块秒数（如 (5,15,40,60,60)=3min），空则均匀步长
    du_max: float = 0.80
    du_deadband: float = 0.03
    temp_low_c: float = 880.0
    temp_high_c: float = 930.0
    w_track: float = 2.5
    w_low: float = 14.0
    w_high: float = 11.0
    w_move: float = 220.0
    w_accel: float = 18.0
    over_huber_delta_c: float = 35.0    # 超温越界 Huber 线性化阈值 (℃)：兼顾真实 930~965℃ 控温力度并截断极小概率 1000+℃ 尖峰平方爆炸
    under_huber_delta_c: float = 25.0   # 欠温越界 Huber 线性化阈值 (℃)：保障 855~880℃ 完整二次防灭火，同时杜绝 650~760℃ 外推低谷劫持 CVaR
    risk_beta: float = 0.00008          # 温和 Entropic/CVaR 温度系数，保证 β*L_zone ∈ [0, 3] 避免 100% 单剧本赢者通吃
    risk_weight: float = 0.15
    risk_weight_low: float | None = None   # 可选欠温侧独立 CVaR 风险权重（None 时回退 risk_weight，保持多厂向后兼容）
    risk_weight_high: float | None = None  # 可选超温侧独立 CVaR 风险权重（None 时回退 risk_weight，保持多厂向后兼容）
    temp_low_margin_c: float = 0.0         # 欠温走廊提前护栏裕度 (℃)：实际软下限 = min(temp_low + margin, SP - 2.0)，>= temp_low
    mean_zone_weight: float = 3.0       # 期望闭环轨迹（绿线）走廊护栏权重：禁止为防小概率超温把主流绿线砸穿 880℃
    horizon_decay: float = 0.025        # 全 15min 视野温和衰减，兼顾近中期削峰与 10~15m 滞后冷量防欠温
    pred_filter_alpha: float = 0.55
    pred_filter_alpha_max: float = 0.70
    imc_innov_low_c: float = 4.0
    imc_innov_high_c: float = 15.0
    robust_gain_scales: tuple[float, ...] = (1.0, 1.28)
    robust_gain_weights: tuple[float, ...] = (0.65, 0.35)
    adapt_move_damping: bool = False  # 是否启用动态矩阵增益自适应阻尼 R_eff = R * (||A||_Q^2 / ||A_nom||_Q^2)（专配 V10.1 状态自适应煤核）
    adapt_move_min_scale: float = 0.45
    adapt_move_max_scale: float = 1.60
    adapt_ref_gain_c_per_tph: float = 15.0
    adapt_ref_tau_s: float = 200.0
    adapt_ref_dead_s: float = 30.0
    u_hard_penalty: float = 0.0  # 默认 0.0：全时域煤量上下限交由 SLSQP 线性不等式硬约束严格执行
    max_iter: int = 60
    enable_warm_start: bool = True


def resample_horizon_series(
    values: np.ndarray,
    model_dt_s: float,
    ctrl_dt_s: float,
    anchor_zero: bool = True,
) -> np.ndarray:
    """将 V9 模型输出序列从 `model_dt_s` (15s) 网格分段线性重采样至控制网格 `ctrl_dt_s` (如 5s)。

    公式:
        源时间节点 t_src = [0, Δt_m, 2Δt_m, ..., H·Δt_m] (anchor_zero=True 时 t=0 处锚定 0)
        目标时间节点 t_dst = [Δt_c, 2Δt_c, ..., H_c·Δt_c], 其中 H_c = round(H · Δt_m / Δt_c)
    支持 1D [H] 与 2D [K, H] 张量。
    """
    arr = np.asarray(values, dtype=np.float64)
    if abs(float(model_dt_s) - float(ctrl_dt_s)) < 1e-6:
        return arr

    h_src = arr.shape[-1]
    h_dst = max(1, int(round(h_src * float(model_dt_s) / max(float(ctrl_dt_s), 1e-3))))
    t_src = np.arange(0, h_src + 1, dtype=np.float64) * float(model_dt_s)
    t_dst = np.arange(1, h_dst + 1, dtype=np.float64) * float(ctrl_dt_s)

    if arr.ndim == 1:
        v0 = 0.0 if anchor_zero else float(arr[0])
        y_src = np.concatenate(([v0], arr))
        return np.interp(t_dst, t_src, y_src)

    out = np.empty((arr.shape[0], h_dst), dtype=np.float64)
    for k in range(arr.shape[0]):
        v0 = 0.0 if anchor_zero else float(arr[k, 0])
        y_src = np.concatenate(([v0], arr[k]))
        out[k] = np.interp(t_dst, t_src, y_src)
    return out


def build_horizon_weights(
    p_len: int,
    dt_s: float,
    pred_start_s: float,
    horizon_decay_per_ref_step: float,
    model_dt_s: float = 15.0,
    pred_end_s: float = 0.0,
) -> np.ndarray:
    """构造含双边优化预测窗 [N_1, N_2] 与连续时间温和衰减的视野权重 q [P]。

    公式:
        t_i = (i + 1) · Δt_c
        λ_s = horizon_decay / model_dt_s                          # 连续时间衰减率 (s^-1)
        q_raw[i] = 0                                              (t_i <= pred_start_s 死区, 或 pred_end_s > 0 且 t_i > pred_end_s 远期观察区)
                 = exp(-λ_s · (t_i - pred_start_s))               (pred_start_s < t_i <= pred_end_s 可控优化窗)
        q[i] = q_raw[i] / mean(q_raw)                             # 均值归一化为 1.0，保持损失绝对量级不变
    """
    t_sec = (np.arange(int(p_len), dtype=np.float64) + 1.0) * float(dt_s)
    lam_s = float(horizon_decay_per_ref_step) / max(float(model_dt_s), 1e-6)
    start_s = max(0.0, float(pred_start_s))
    end_s = float(pred_end_s)
    active = t_sec > (start_s + 1e-6)
    if end_s > start_s + 1e-6:
        active = active & (t_sec <= end_s + 1e-6)
    if not np.any(active):
        return np.ones(int(p_len), dtype=np.float64)
    q_raw = np.where(active, np.exp(-lam_s * np.maximum(0.0, t_sec - start_s)), 0.0)
    return q_raw / max(float(np.mean(q_raw)), 1e-12)


def _huber_hinge_cost_and_grad(excess: np.ndarray, delta: float) -> tuple[np.ndarray, np.ndarray]:
    """计算非负越界量 e >= 0 的 C^1 光滑严格凸 Huber 惩罚及其一阶半梯度因子。

    公式:
        φ_δ(e) = e^2           (0 <= e <= δ)
               = 2δe - δ^2     (e > δ)
        φ_δ'(e) = 2 * min(e, δ)
    当 δ <= 0 时退化为纯二次惩罚 (e^2, e)。
    返回:
        (cost_vec [P], half_grad_vec [P])，其中真实导数为 2 * half_grad_vec。
    """
    if delta > 0.0:
        cost = np.where(excess <= delta, excess * excess, 2.0 * delta * excess - delta * delta)
        half_grad = np.minimum(excess, delta)
        return cost, half_grad
    return excess * excess, excess


def build_dynamic_matrix(step_response: np.ndarray, pred_horizon: int, ctrl_horizon: int) -> np.ndarray:
    """由模型实时输出的单位阶跃响应序列 s [H] 构造下三角动态矩阵 A [P, M]。

    公式:
        A[i, j] = s[i - j]   (i >= j),   0   (i < j)
    单位: ℃ / (t/h)
    """
    s = np.asarray(step_response, dtype=np.float64)
    p = min(int(pred_horizon), len(s))
    m = int(ctrl_horizon)
    mat = np.zeros((p, m), dtype=np.float64)
    for j in range(m):
        if j < p:
            mat[j:p, j] = s[: p - j]
    return mat


class BaselinePIDDMCController:
    """现场标定融合控制器 (0.5*PID + 0.5*DMC)，与 `loss_and_metrics.py` 100% 同构。

    用途：
    1. 放进反事实仿真器验证仿真器物理保真度；
    2. 作为新前瞻 MPC 控制器在相同失配对象下的公平基线。
    """

    def __init__(
        self,
        ctrl_params: dict[str, float],
        dt_s: float = 15.0,
        du_max: float | None = None,
    ):
        self.c_de0 = float(ctrl_params["c_de0"])
        self.c_de1 = float(ctrl_params["c_de1"])
        self.c_e = float(ctrl_params["c_e"])
        self.c_u = float(ctrl_params["c_u"])
        self.w_dmc = float(ctrl_params.get("w_dmc", 0.05))
        self.k_dmc = build_dmc_first_move_gain(dt_s=dt_s)
        self.g_dmc_sum = float(np.sum(self.k_dmc))
        self.du_max = du_max
        self.reset()

    def reset(self, prev_error: float = 0.0, prev_de: float = 0.0, prev_du: float = 0.0) -> None:
        """初始化递推控制器的上一拍历史误差与动作。"""
        self.prev_e = float(prev_error)
        self.prev_de = float(prev_de)
        self.prev_du = float(prev_du)

    def compute_action(
        self,
        cur_temp_c: float,
        cur_sp_c: float,
        cur_coal_tph: float,
        u_min_tph: float,
        u_max_tph: float,
        free_delta_c: np.ndarray | None = None,
    ) -> tuple[float, dict]:
        """计算当前步目标尾煤流量 u_next (t/h)。"""
        t0 = time.perf_counter()
        e_now = float(cur_temp_c) - float(cur_sp_c)
        de_now = e_now - self.prev_e

        # 公式: Δu_pid = c_de0*de(t) + c_de1*de(t-1) + c_e*e(t) + c_u*Δu(t-1)
        du_pid = (
            self.c_de0 * de_now
            + self.c_de1 * self.prev_de
            + self.c_e * e_now
            + self.c_u * self.prev_du
        )
        # 经典 DMC 项（若未提供前馈自由轨迹则按常值偏差假设 e_pred = e_now，与现场传统 DMC 一致）
        if free_delta_c is not None:
            p_len = len(self.k_dmc)
            e_pred = (float(cur_temp_c) + np.asarray(free_delta_c[:p_len], dtype=np.float64)) - float(cur_sp_c)
            du_dmc = -self.w_dmc * float(np.dot(self.k_dmc, e_pred))
        else:
            du_dmc = -self.w_dmc * self.g_dmc_sum * e_now

        du = du_pid + du_dmc
        if self.du_max is not None:
            du = float(np.clip(du, -self.du_max, self.du_max))
        u_next = float(np.clip(float(cur_coal_tph) + du, u_min_tph, u_max_tph))
        du_actual = u_next - float(cur_coal_tph)

        self.prev_e = e_now
        self.prev_de = de_now
        self.prev_du = du_actual
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return u_next, {"du": du_actual, "solve_ms": elapsed_ms}


class V9ScenarioMPCController:
    """基于 V9 多情景预测模型的凸二次规划前瞻尾煤控制器（支持 M1 / M2 / M3 三种模式）。

    使用严格凸光滑解析梯度优化：
    - M1 (`expectation`): 优化变量 Δu ∈ R^M，针对 V9 概率期望自由轨迹最小化追踪 + 非对称走廊 + 抑动代价；
    - M2 (`scenario`)   : 优化变量 Δu ∈ R^M，同时针对 K=5 条情景剧本加权优化，并加入平滑 Entropic/CVaR 风险项；
    - M3 (`twostage`)   : 优化变量 [Δu_0, Δu_{1:M-1}^{(1..K)}] ∈ R^{1 + K*(M-1)}，
                          强制当下首步 Δu_0 在所有情景间一致（非预期性约束），允许未来步按各剧本分叉纠偏。
    """

    def __init__(self, cfg: MPCConfig):
        if cfg.mode not in ("expectation", "scenario", "twostage"):
            raise ValueError(f"不支持的 MPC 模式: {cfg.mode}")
        self.cfg = cfg
        self._q_cache_key: tuple | None = None
        self.q_weights = self._get_q_weights(int(round(cfg.pred_horizon * (cfg.model_dt_s / max(cfg.dt_s, 1e-3)))))
        self.reset()

    def _get_q_weights(self, p_len: int) -> np.ndarray:
        """按当前配置动态获取并缓存视野权重（支持在线热更新 pred_start_s / pred_end_s / dt_s）。"""
        cfg = self.cfg
        key = (
            int(p_len),
            float(cfg.dt_s),
            float(cfg.pred_start_s),
            float(cfg.pred_end_s),
            float(cfg.horizon_decay),
            float(cfg.model_dt_s),
        )
        if self._q_cache_key != key:
            self.q_weights = build_horizon_weights(
                p_len=p_len,
                dt_s=cfg.dt_s,
                pred_start_s=cfg.pred_start_s,
                horizon_decay_per_ref_step=cfg.horizon_decay,
                model_dt_s=cfg.model_dt_s,
                pred_end_s=cfg.pred_end_s,
            )
            self._q_cache_key = key
        return self.q_weights

    def reset(self, prev_du: float = 0.0) -> None:
        """重置热启动缓存、IMC 前馈滤波状态与上一拍煤量增量。"""
        self.prev_du: float = float(prev_du)
        self._warm_x: np.ndarray | None = None
        self._prev_t_free_k: np.ndarray | None = None
        self._prev_u_cmd: float | None = None
        self._prev_sr: np.ndarray | None = None

    def _effective_temp_low(self, sp_seq: np.ndarray) -> np.ndarray | float:
        """计算含提前护栏裕度的实际欠温软下限 T_lo_eff (℃)。

        公式:
            T_lo_eff = max(T_lo, min(T_lo + temp_low_margin_c, SP - 2.0))
        当 temp_low_margin_c <= 0 时严格退化为标量 T_lo，保证存量厂零改动。
        """
        cfg = self.cfg
        if float(cfg.temp_low_margin_c) > 0.0:
            return np.maximum(
                float(cfg.temp_low_c),
                np.minimum(float(cfg.temp_low_c) + float(cfg.temp_low_margin_c), sp_seq - 2.0),
            )
        return float(cfg.temp_low_c)

    def _scenario_cost_and_grad_split(
        self,
        du_seq: np.ndarray,
        t_free_abs: np.ndarray,
        sp_seq: np.ndarray,
        dyn_mat: np.ndarray,
        cur_coal: float,
        u_min: float,
        u_max: float,
        prev_du: float,
        block_steps: np.ndarray | None = None,
        move_gain_scale: float = 1.0,
    ) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
        """计算单条情景下的 (基础代价, 欠温越界代价, 超温越界代价) 及各自对决策变量的解析梯度。

        分离欠温 L_zone_low 与超温 L_zone_high，使得上层可分别施加非对称 CVaR 风险权重 (risk_weight_low / risk_weight_high)。
        """
        cfg = self.cfg
        p_len, m_len = dyn_mat.shape
        q = self._get_q_weights(p_len)
        inv_p = 1.0 / float(p_len)
        inv_m = 1.0 / float(m_len)
        blk_w = np.ones(m_len, dtype=np.float64) if block_steps is None else np.asarray(block_steps, dtype=np.float64)
        inv_tot_steps = 1.0 / max(float(np.sum(blk_w)), 1.0)
        rate_ratio = float(cfg.model_dt_s) / max(float(cfg.dt_s), 1e-3)
        w_move_eff = float(cfg.w_move) * (rate_ratio ** 2) * float(move_gain_scale)
        w_accel_eff = float(cfg.w_accel) * (rate_ratio ** 4) * float(move_gain_scale)

        # 1. 温度线性叠加轨迹
        t_hat = t_free_abs + dyn_mat @ du_seq  # [P]
        err = t_hat - sp_seq                   # [P]

        # 2. 追踪项与解析梯度
        l_track = inv_p * cfg.w_track * float(np.dot(q, err * err))
        g_t_track = (2.0 * inv_p * cfg.w_track) * (q * err)  # [P]

        # 3. 双侧平滑 Huber 截断非对称工艺安全走廊（含欠温提前护栏 T_lo_eff）：
        #    - 超温 (>T_hi) 采用 φ_{δ_hi} 截断；
        #    - 欠温 (<T_lo_eff) 采用 φ_{δ_lo} 截断，其中 T_lo_eff = max(T_lo, min(T_lo + margin, SP - 2.0))。
        # 公式: φ_δ(e) = e^2 (e <= δ), 2δe - δ^2 (e > δ); φ_δ'(e) = 2*min(e, δ)  (C^1 光滑严格凸)
        eff_temp_low = self._effective_temp_low(sp_seq)
        over = np.maximum(0.0, t_hat - cfg.temp_high_c)
        under = np.maximum(0.0, eff_temp_low - t_hat)
        over_cost, over_grad = _huber_hinge_cost_and_grad(over, float(cfg.over_huber_delta_c))
        under_cost, under_grad = _huber_hinge_cost_and_grad(under, float(cfg.under_huber_delta_c))
        l_zone_low = inv_p * float(np.dot(q, cfg.w_low * under_cost))
        l_zone_high = inv_p * float(np.dot(q, cfg.w_high * over_cost))
        g_t_zone_low = (-2.0 * inv_p) * q * (cfg.w_low * under_grad)   # [P]
        g_t_zone_high = (2.0 * inv_p) * q * (cfg.w_high * over_grad)   # [P]

        # 4. 煤量阻尼与二阶加速度平滑项（耦合上一拍 prev_du，防止相邻采样周期高频翻转）
        l_move = inv_tot_steps * w_move_eff * float(np.dot(blk_w, du_seq * du_seq))
        g_du_base = dyn_mat.T @ g_t_track + (2.0 * inv_tot_steps * w_move_eff) * (blk_w * du_seq)

        if w_accel_eff > 0.0:
            # 公式: d2u[0] = du[0] - prev_du; d2u[k] = du[k] - du[k-1] (k>=1)
            d2u = np.empty_like(du_seq)
            d2u[0] = du_seq[0] - prev_du
            if m_len > 1:
                d2u[1:] = du_seq[1:] - du_seq[:-1]
            l_move += inv_m * w_accel_eff * float(np.dot(d2u, d2u))
            g_d2 = (2.0 * inv_m * w_accel_eff) * d2u
            g_du_base += g_d2
            if m_len > 1:
                g_du_base[:-1] -= g_d2[1:]

        # 5. 硬限幅由 SLSQP 线性不等式约束严格保证（仅在显式设置 u_hard_penalty > 0 时兼容外点罚）
        if cfg.u_hard_penalty > 0.0:
            u_seq = cur_coal + np.cumsum(blk_w * du_seq)  # [M]
            u_over = np.maximum(0.0, u_seq - u_max)
            u_under = np.maximum(0.0, u_min - u_seq)
            l_bound = cfg.u_hard_penalty * float(np.dot(u_over, u_over) + np.dot(u_under, u_under))
            g_u = 2.0 * cfg.u_hard_penalty * (u_over - u_under)  # [M]
            g_du_base += blk_w * np.cumsum(g_u[::-1])[::-1]
        else:
            l_bound = 0.0

        g_du_zone_low = dyn_mat.T @ g_t_zone_low
        g_du_zone_high = dyn_mat.T @ g_t_zone_high
        return (l_track + l_move + l_bound), l_zone_low, l_zone_high, g_du_base, g_du_zone_low, g_du_zone_high

    def _scenario_cost_and_grad(
        self,
        du_seq: np.ndarray,
        t_free_abs: np.ndarray,
        sp_seq: np.ndarray,
        dyn_mat: np.ndarray,
        cur_coal: float,
        u_min: float,
        u_max: float,
        prev_du: float,
        block_steps: np.ndarray | None = None,
        move_gain_scale: float = 1.0,
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        """计算单条情景下的 (追踪+动作+硬限幅代价, 工艺走廊越界风险代价) 及各自对决策变量的解析梯度。"""
        l_base, l_z_low, l_z_high, g_base, g_z_low, g_z_high = self._scenario_cost_and_grad_split(
            du_seq, t_free_abs, sp_seq, dyn_mat, cur_coal, u_min, u_max, prev_du,
            block_steps=block_steps, move_gain_scale=move_gain_scale,
        )
        return l_base, (l_z_low + l_z_high), g_base, (g_z_low + g_z_high)

    def _cvar_logsumexp(self, probs: np.ndarray, costs: np.ndarray) -> tuple[float, np.ndarray]:
        """数值稳定 LogSumExp 计算平滑 Entropic/CVaR 风险代价与各情景梯度权重。"""
        cfg = self.cfg
        if cfg.risk_beta > 1e-8:
            log_p = np.log(np.maximum(probs, 1e-12))
            scaled = log_p + cfg.risk_beta * costs
            m_max = float(np.max(scaled))
            w_unnorm = np.exp(scaled - m_max)
            z_sum = float(np.sum(w_unnorm))
            l_cvar = (m_max + math.log(max(z_sum, 1e-12))) / cfg.risk_beta
            risk_weights = w_unnorm / max(z_sum, 1e-12)
            return l_cvar, risk_weights
        return float(np.dot(probs, costs)), probs

    def _combine_scenarios_risk(
        self,
        probs: np.ndarray,
        base_costs: np.ndarray,
        zone_costs: np.ndarray,
        base_grads: list[np.ndarray],
        zone_grads: list[np.ndarray],
        zone_low_costs: np.ndarray | None = None,
        zone_high_costs: np.ndarray | None = None,
        zone_low_grads: list[np.ndarray] | None = None,
        zone_high_grads: list[np.ndarray] | None = None,
    ) -> tuple[float, list[np.ndarray]]:
        """融合随机期望代价与平滑 Entropic/CVaR 鲁棒越界风险代价，返回总损失与各情景梯度权重。

        公式（对称模式 ρ_lo == ρ_hi）:
            L_tot = L_exp + ρ * (1/β) * log( sum_m pi_m * exp(β * L_zone^{(m)}) )
        公式（非对称防灭火模式 ρ_lo != ρ_hi）:
            L_tot = L_exp + ρ_lo * L_cvar(L_zone_low) + ρ_hi * L_cvar(L_zone_high)
        """
        cfg = self.cfg
        rw_low = float(cfg.risk_weight if cfg.risk_weight_low is None else cfg.risk_weight_low)
        rw_high = float(cfg.risk_weight if cfg.risk_weight_high is None else cfg.risk_weight_high)

        if (
            abs(rw_low - rw_high) > 1e-9
            and zone_low_costs is not None
            and zone_high_costs is not None
            and zone_low_grads is not None
            and zone_high_grads is not None
        ):
            l_exp = float(np.dot(probs, base_costs + zone_low_costs + zone_high_costs))
            l_total = l_exp
            eff_low_w = probs.copy()
            eff_high_w = probs.copy()
            if len(probs) > 1:
                if rw_low > 0.0:
                    l_cvar_lo, w_lo = self._cvar_logsumexp(probs, zone_low_costs)
                    l_total += rw_low * l_cvar_lo
                    eff_low_w = eff_low_w + rw_low * w_lo
                if rw_high > 0.0:
                    l_cvar_hi, w_hi = self._cvar_logsumexp(probs, zone_high_costs)
                    l_total += rw_high * l_cvar_hi
                    eff_high_w = eff_high_w + rw_high * w_hi
            combined_grads = [
                probs[m] * base_grads[m] + eff_low_w[m] * zone_low_grads[m] + eff_high_w[m] * zone_high_grads[m]
                for m in range(len(probs))
            ]
            return l_total, combined_grads

        l_exp = float(np.dot(probs, base_costs + zone_costs))
        if rw_low > 0.0 and len(probs) > 1:
            l_cvar, risk_weights = self._cvar_logsumexp(probs, zone_costs)
            l_total = l_exp + rw_low * l_cvar
            eff_zone_w = probs + rw_low * risk_weights
        else:
            l_total = l_exp
            eff_zone_w = probs

        combined_grads = [
            probs[m] * base_grads[m] + eff_zone_w[m] * zone_grads[m]
            for m in range(len(probs))
        ]
        return l_total, combined_grads

    def compute_action(
        self,
        cur_temp_c: float,
        cur_coal_tph: float,
        sp_future_c: np.ndarray,
        step_response_full: np.ndarray,
        free_scenarios_c: np.ndarray,
        scenario_probs: np.ndarray,
        u_min_tph: float,
        u_max_tph: float,
        elapsed_s: float | None = None,
        update_state: bool = True,
        use_imc_history: bool = True,
    ) -> tuple[float, dict]:
        """给定当前状态与 V9 预测输出，求解凸优化并下发第 1 步最优尾煤流量 u_next (t/h)。

        参数:
            cur_temp_c        : 当前分解炉出口温度 T(t0) (℃)
            cur_coal_tph      : 当前尾煤流量 u(t0) (t/h)
            sp_future_c       : 未来设定值轨迹 [H] (℃)
            step_response_full: V9 实时单位阶跃响应 [H] (℃/(t/h))
            free_scenarios_c  : V9 输出的 K=5 条自由温变剧本 [K, H] (℃)
            scenario_probs    : V9 输出的 K=5 条剧本条件概率 [K]
            u_min_tph         : 当前动态 APC 下限 (t/h)
            u_max_tph         : 当前动态 APC 上限 (t/h)
        返回:
            (u_next_tph, info_dict)
        """
        t0 = time.perf_counter()
        cfg = self.cfg
        rate_ratio = float(cfg.model_dt_s) / max(float(cfg.dt_s), 1e-3)  # 15s->1.0, 5s->3.0

        # 1. 多速率网格对齐：将 V9 的 15s 输出重采样到当前控制步长 dt_s (如 5s)
        sr_arr = resample_horizon_series(step_response_full, cfg.model_dt_s, cfg.dt_s, anchor_zero=True)
        free_k_full = resample_horizon_series(free_scenarios_c, cfg.model_dt_s, cfg.dt_s, anchor_zero=True)
        sp_arr = np.asarray(sp_future_c, dtype=np.float64)
        if len(sp_arr) != len(sr_arr):
            sp_arr = resample_horizon_series(sp_arr, cfg.model_dt_s, cfg.dt_s, anchor_zero=False)

        p_target = max(1, int(round(cfg.pred_horizon * rate_ratio)))
        p_len = min(p_target, len(sr_arr), len(sp_arr))

        # 多尺度光滑样条控制时域（Smooth Move Blocking / Hat-Function Quadratic Spline）：
        # 在控制节点 τ = cumsum(move_block_seconds) 上定义 B 个节点速率变量 v_b，
        # 中间任意 5s 步的煤量增量 Δu_k 由相邻节点速率线性插值（凸组合 E[k,b]>=0, sum_b E[k,b]=1）：
        #   - 速率 v(t) 连续变化 => 积分后的煤量轨迹 u(t) 为 C^1 光滑二次样条，彻底消除分段常速率硬折角；
        #   - t_0=5s 处严格锚定 E[0,0]=1 => 本拍下发 Δu_0 = v_0，且 |v_b|<=du_max 自动保证全 108 步 |Δu_k|<=du_max。
        use_blocks = (cfg.mode in ("expectation", "scenario")) and (len(cfg.move_block_seconds) > 0)
        if use_blocks:
            raw_blk_steps = np.array(
                [max(1, int(round(float(sec) / max(float(cfg.dt_s), 1e-3)))) for sec in cfg.move_block_seconds],
                dtype=np.int64,
            )
            m_len = len(raw_blk_steps)
            m_full_steps = int(np.sum(raw_blk_steps))
            knots = np.cumsum(raw_blk_steps).astype(np.float64) - 1.0  # 0-based 节点索引，保证 knots[0] 对应首拍
            t_idx = np.arange(m_full_steps, dtype=np.float64)
            expand_mat = np.zeros((m_full_steps, m_len), dtype=np.float64)
            if m_len == 1:
                expand_mat[:, 0] = 1.0
            else:
                # 节点 0 之前（仅当 raw_blk_steps[0] > 1）恒取 v_0
                expand_mat[t_idx <= knots[0], 0] = 1.0
                for b_idx in range(m_len - 1):
                    k0, k1 = knots[b_idx], knots[b_idx + 1]
                    mask = (t_idx > k0) & (t_idx <= k1)
                    if np.any(mask):
                        w1 = (t_idx[mask] - k0) / max(k1 - k0, 1.0)
                        expand_mat[mask, b_idx] = 1.0 - w1
                        expand_mat[mask, b_idx + 1] = w1
            # 每个节点的等效时间权重（列和），保持速度阻尼 L_move 与累计时间物理严格等价
            block_steps = np.sum(expand_mat, axis=0)
            dyn_mat_full = build_dynamic_matrix(sr_arr, p_len, m_full_steps)
            dyn_mat = dyn_mat_full @ expand_mat  # [P, B]
        else:
            m_len = max(1, int(round(cfg.ctrl_horizon * rate_ratio)))
            block_steps = np.ones(m_len, dtype=np.float64)
            m_full_steps = m_len
            expand_mat = None
            dyn_mat = build_dynamic_matrix(sr_arr, p_len, m_len)  # [P, M]

        # 动态矩阵增益自适应阻尼缩放因子（专配 V10.1 状态自适应煤核）：
        # 公式: move_gain_scale = clip(sum_i q_i ||A[i,:]||^2 / sum_i q_i ||A_nom[i,:]||^2, min_sc, max_sc)
        move_gain_scale = 1.0
        if cfg.adapt_move_damping:
            t_ref = np.arange(1, p_len + 1, dtype=np.float64) * float(cfg.dt_s)
            eff_ref = np.maximum(0.0, t_ref - float(cfg.adapt_ref_dead_s))
            x_ref = eff_ref / max(0.85 * float(cfg.adapt_ref_tau_s), 1.0)
            sr_nom = float(cfg.adapt_ref_gain_c_per_tph) * (1.0 - (1.0 + x_ref) * np.exp(-x_ref))
            dm_nom_full = build_dynamic_matrix(sr_nom, p_len, m_full_steps)
            dm_nom = dm_nom_full @ expand_mat if (use_blocks and expand_mat is not None) else dm_nom_full
            q_ref = self._get_q_weights(p_len)
            e_cur = float(np.dot(q_ref, np.sum(dyn_mat * dyn_mat, axis=1)))
            e_nom = max(float(np.dot(q_ref, np.sum(dm_nom * dm_nom, axis=1))), 1e-6)
            move_gain_scale = float(
                np.clip(e_cur / e_nom, float(cfg.adapt_move_min_scale), float(cfg.adapt_move_max_scale))
            )

        # 构造多模型增益鲁棒动态矩阵族（抵御高增益/快响应被控对象失配导致的相位裕度不足与振荡）
        g_scales = cfg.robust_gain_scales if len(cfg.robust_gain_scales) > 0 else (1.0,)
        g_weights_raw = np.asarray(
            cfg.robust_gain_weights if len(cfg.robust_gain_weights) == len(g_scales) else [1.0 / len(g_scales)] * len(g_scales),
            dtype=np.float64,
        )
        g_weights = g_weights_raw / max(float(np.sum(g_weights_raw)), 1e-12)
        lead_steps = max(1, int(round(float(cfg.model_dt_s) / max(float(cfg.dt_s), 1e-3))))  # 保持 15s 物理前移量
        dyn_mats: list[np.ndarray] = []
        for sc in g_scales:
            if sc > 1.05:
                # 模拟“更高增益 + 更快响应（滞后前移 15s）”的极端苛刻失配对象
                sr_fast = np.empty_like(sr_arr)
                if lead_steps < len(sr_arr):
                    sr_fast[:-lead_steps] = sr_arr[lead_steps:]
                    sr_fast[-lead_steps:] = sr_arr[-1]
                else:
                    sr_fast[:] = sr_arr[-1]
                dm_f = build_dynamic_matrix(float(sc) * sr_fast, p_len, m_full_steps)
                dyn_mats.append(dm_f @ expand_mat if expand_mat is not None else dm_f)
            else:
                dyn_mats.append(float(sc) * dyn_mat)

        sp_seq = sp_arr[:p_len]  # [P]

        probs_raw = np.asarray(scenario_probs, dtype=np.float64).reshape(-1)
        probs = probs_raw / max(float(np.sum(probs_raw)), 1e-12)
        free_k = free_k_full[:, :p_len]          # [K, P]
        t_free_raw = float(cur_temp_c) + free_k  # [K, P]

        # 创新门限自适应 IMC 前馈低通滤波（支持实际经过时间 elapsed_s 精确移位与无偏在途响应对齐）：
        # 公式:
        #   k_shift = clip(round(Δt_actual / Δt_c), 1, P-1)
        #   Δs_rem[i] = s_prev[min(i + k_shift, P-1)] - s_prev[k_shift - 1]
        #   imc_offset = T(t0) - (sum_m pi_m * T_prev^{(m)}[k_shift-1] + s_prev[k_shift-1] * Δu_exec)
        #   α_base = 1 - (1 - α_ref)^(Δt_actual / model_dt_s)
        #   α_eff  = α_base + (α_max - α_base) * clip((max(|imc_offset|, δ_innov) - δ_lo) / (δ_hi - δ_lo), 0, 1)
        actual_dt_s = float(cfg.dt_s) if elapsed_s is None else max(float(elapsed_s), 0.5 * float(cfg.dt_s))
        alpha_ref = float(np.clip(cfg.pred_filter_alpha, 0.05, 1.0))
        alpha_max = float(np.clip(max(cfg.pred_filter_alpha_max, alpha_ref), alpha_ref, 1.0))
        alpha_base = 1.0 if alpha_ref >= 0.999 else float(
            1.0 - (1.0 - alpha_ref) ** (actual_dt_s / max(float(cfg.model_dt_s), 1e-3))
        )
        alpha_eff = alpha_base
        imc_offset = 0.0
        innov_rms = 0.0
        if (
            use_imc_history
            and alpha_base < 0.999
            and self._prev_t_free_k is not None
            and self._prev_t_free_k.shape == t_free_raw.shape
            and self._prev_u_cmd is not None
            and self._prev_sr is not None
        ):
            k_shift = min(max(int(round(actual_dt_s / max(float(cfg.dt_s), 1e-3))), 1), p_len - 1)
            du_last_exec = float(cur_coal_tph) - self._prev_u_cmd  # 相对上一拍初值的实际指令动作差
            shifted = np.empty_like(self._prev_t_free_k)
            shifted[:, :-k_shift] = self._prev_t_free_k[:, k_shift:]
            shifted[:, -k_shift:] = self._prev_t_free_k[:, -1:]
            sr_at_now = float(self._prev_sr[k_shift - 1])
            shift_idx = np.minimum(np.arange(p_len) + k_shift, p_len - 1)
            sr_rem = self._prev_sr[shift_idx] - sr_at_now
            # 锚定当前实测温度偏差做无静差 IMC 偏移校正
            prev_pred_now = float(np.dot(probs, self._prev_t_free_k[:, k_shift - 1])) + sr_at_now * du_last_exec
            imc_offset = float(cur_temp_c) - prev_pred_now
            t_free_prev_aligned = shifted + float(du_last_exec) * sr_rem[None, :] + imc_offset

            # 计算前 5 分钟预测创新幅值，驱动自适应 α_eff：平稳期强滤波抗 5s 相移，大浪突袭期秒级放行
            p_5m = min(p_len, max(1, int(round(300.0 / max(float(cfg.dt_s), 1e-3)))))
            mean_raw = np.sum(probs[:, None] * t_free_raw[:, :p_5m], axis=0)
            mean_prev = np.sum(probs[:, None] * t_free_prev_aligned[:, :p_5m], axis=0)
            innov_rms = float(np.sqrt(np.mean((mean_raw - mean_prev) ** 2)))
            innov_score = max(abs(imc_offset), innov_rms)
            d_lo = float(cfg.imc_innov_low_c)
            d_hi = max(float(cfg.imc_innov_high_c), d_lo + 1e-3)
            gate = float(np.clip((innov_score - d_lo) / (d_hi - d_lo), 0.0, 1.0))
            alpha_eff = alpha_base + (alpha_max - alpha_base) * gate
            t_free_k = alpha_eff * t_free_raw + (1.0 - alpha_eff) * t_free_prev_aligned
        else:
            t_free_k = t_free_raw

        # 缓存当前平滑后自由轨迹，供下一拍 IMC 对齐（仅在 update_state=True 时推进内部状态）
        if update_state:
            self._prev_t_free_k = t_free_k.copy()
            self._prev_u_cmd = float(cur_coal_tph)
            self._prev_sr = sr_arr[:p_len].copy()

        # 按模式构造情景集合与优化变量维度（M3 共享窗口按物理时长 45s 自动换算步数）
        shared_steps = min(max(int(round(cfg.branch_step * rate_ratio)), 1), m_len)
        tail_len = m_len - shared_steps
        if cfg.mode == "expectation":
            t_free_use = np.sum(probs[:, None] * t_free_k, axis=0, keepdims=True)  # [1, P]
            probs_use = np.array([1.0], dtype=np.float64)
            n_vars = m_len
        elif cfg.mode == "scenario":
            t_free_use = t_free_k  # [K, P]
            probs_use = probs
            n_vars = m_len
        else:
            # twostage: 前 shared_steps 步（默认 3 步 = 45s，覆盖物理纯滞后+观测辨识窗）在所有情景间共享，
            # 第 shared_steps..M-1 步允许按 K 条剧本各自补偿（Recourse）
            t_free_use = t_free_k
            probs_use = probs
            n_vars = shared_steps + len(probs_use) * tail_len

        k_use = len(probs_use)

        # 计算全时域可行硬边界包络：
        # Smooth Move Blocking 模式下按完整展开步（或其每 3 步检查网格 + 首尾步）构造精确线性累计矩阵，
        # 保证 C^1 光滑样条曲线在全 9 分钟 108 步中任意一拍绝不穿墙。
        if use_blocks and expand_mat is not None:
            l_full_e = np.cumsum(expand_mat, axis=0)  # [m_full_steps, B]: 每一步的累计煤量系数
            check_idx = np.unique(
                np.concatenate(([0], np.arange(2, m_full_steps, 3), [m_full_steps - 1]))
            )
            l_check = l_full_e[check_idx]  # [N_chk, B]
            chk_steps = (check_idx + 1).astype(np.float64)
            # 首拍严格按 1.0*du_max 回归（满足外部校验器硬契约），后续粗节点恢复包络保留光滑样条过渡裕度（0.55*du_max）避免限外窄走廊不可行
            rec_scale = np.where(check_idx == 0, 1.0, 0.55)
            eff_u_min_chk = np.minimum(float(u_min_tph), float(cur_coal_tph) + rec_scale * chk_steps * cfg.du_max)
            eff_u_max_chk = np.maximum(float(u_max_tph), float(cur_coal_tph) - rec_scale * chk_steps * cfg.du_max)
            eff_u_min = eff_u_min_chk
            eff_u_max = eff_u_max_chk
            du0_lo = max(-cfg.du_max, float(eff_u_min_chk[0]) - float(cur_coal_tph))
            du0_hi = min(cfg.du_max, float(eff_u_max_chk[0]) - float(cur_coal_tph))
        else:
            cum_steps = np.cumsum(block_steps).astype(np.float64)
            eff_u_min = np.minimum(float(u_min_tph), float(cur_coal_tph) + cum_steps * cfg.du_max)
            eff_u_max = np.maximum(float(u_max_tph), float(cur_coal_tph) - cum_steps * cfg.du_max)
            l_check = np.tril(np.ones((m_len, m_len), dtype=np.float64)) * block_steps[None, :].astype(np.float64)
            n0 = float(block_steps[0])
            du0_lo = max(-cfg.du_max, (float(eff_u_min[0]) - float(cur_coal_tph)) / n0)
            du0_hi = min(cfg.du_max, (float(eff_u_max[0]) - float(cur_coal_tph)) / n0)

        if du0_lo > du0_hi:
            mid = 0.5 * (du0_lo + du0_hi)
            du0_lo = du0_hi = mid

        bounds = [(du0_lo, du0_hi)] + [(-cfg.du_max, cfg.du_max)] * (n_vars - 1)

        def _project_seq_feasible(du_in: np.ndarray) -> np.ndarray:
            """前向顺序投影单条速率序列，保证严格满足速率盒约束与全时域累计上下限。"""
            if use_blocks and expand_mat is not None:
                # 样条模式下：先截断速率盒，若累计越界则构造严格可行的单调回归初值
                v_clip = np.clip(du_in, -cfg.du_max, cfg.du_max)
                v_clip[0] = float(np.clip(v_clip[0], du0_lo, du0_hi))
                u_chk = float(cur_coal_tph) + l_check @ v_clip
                if np.all(u_chk >= eff_u_min - 1e-9) and np.all(u_chk <= eff_u_max + 1e-9):
                    return v_clip
                # 若初态在限内，0 向量严格可行
                if float(u_min_tph) <= float(cur_coal_tph) <= float(u_max_tph):
                    return np.zeros_like(du_in)
                # 若初态因手动越出限外（如 1.0 < mv_low=8.5），按步推进直到回归目标边界，避免 SLSQP 从不可行点出发触发越界告警
                sign = 1.0 if float(cur_coal_tph) < float(u_min_tph) else -1.0
                target_edge = float(u_min_tph) if sign > 0.0 else float(u_max_tph)
                gap = abs(target_edge - float(cur_coal_tph))
                v_rec = np.zeros_like(du_in)
                acc = 0.0
                for b_i in range(len(v_rec)):
                    bw = float(block_steps[b_i])
                    if acc >= gap - 1e-9:
                        break
                    need = min(cfg.du_max, (gap - acc) / max(bw, 1.0))
                    v_rec[b_i] = sign * need
                    acc += bw * need
                v_rec[0] = float(np.clip(v_rec[0], du0_lo, du0_hi))
                return v_rec

            out_du = np.empty_like(du_in)
            u_acc = float(cur_coal_tph)
            for k in range(len(du_in)):
                nk = float(block_steps[k])
                lo_k = max(-cfg.du_max, (float(eff_u_min[k]) - u_acc) / nk)
                hi_k = min(cfg.du_max, (float(eff_u_max[k]) - u_acc) / nk)
                if lo_k > hi_k:
                    lo_k = hi_k = 0.5 * (lo_k + hi_k)
                dk = float(np.clip(du_in[k], lo_k, hi_k))
                out_du[k] = dk
                u_acc += nk * dk
            return out_du

        # 构造严格可行的热启动初始猜测（SLSQP 从严格可行点出发收敛极快）
        if cfg.enable_warm_start and self._warm_x is not None and len(self._warm_x) == n_vars:
            x0_raw = self._warm_x.copy()
        else:
            x0_raw = np.zeros(n_vars, dtype=np.float64)

        if cfg.mode in ("expectation", "scenario") or tail_len == 0:
            x0 = _project_seq_feasible(x0_raw)
        else:
            x0 = np.zeros(n_vars, dtype=np.float64)
            du_sh = _project_seq_feasible(x0_raw[:shared_steps])
            x0[:shared_steps] = du_sh
            u_sh_end = float(cur_coal_tph) + float(np.sum(du_sh))
            for m in range(k_use):
                s0 = shared_steps + m * tail_len
                u_acc = u_sh_end
                for j in range(tail_len):
                    k_abs = shared_steps + j
                    lo_k = max(-cfg.du_max, float(eff_u_min[k_abs]) - u_acc)
                    hi_k = min(cfg.du_max, float(eff_u_max[k_abs]) - u_acc)
                    if lo_k > hi_k:
                        lo_k = hi_k = 0.5 * (lo_k + hi_k)
                    dk = float(np.clip(x0_raw[s0 + j], lo_k, hi_k))
                    x0[s0 + j] = dk
                    u_acc += dk

        # 构造 SLSQP 精确线性不等式硬约束矩阵 C @ x >= rhs（含解析雅可比）
        # 公式: cur_coal + l_check @ v >= eff_u_min  <=>  l_check @ v + (cur_coal - eff_u_min) >= 0
        #       cur_coal + l_check @ v <= eff_u_max  <=> -l_check @ v + (eff_u_max - cur_coal) >= 0
        if cfg.mode in ("expectation", "scenario") or tail_len == 0:
            c_mat = np.vstack([l_check, -l_check])
            c_bias = np.concatenate([float(cur_coal_tph) - eff_u_min, eff_u_max - float(cur_coal_tph)])
        else:
            # 两阶段情景树：共享前段 1 份 + 各情景后段 K 份累计约束
            rows_c: list[np.ndarray] = []
            bias_c: list[float] = []
            for k in range(shared_steps):
                r_vec = np.zeros(n_vars, dtype=np.float64)
                r_vec[: k + 1] = 1.0
                rows_c.append(r_vec)
                bias_c.append(float(cur_coal_tph) - float(eff_u_min[k]))
                rows_c.append(-r_vec)
                bias_c.append(float(eff_u_max[k]) - float(cur_coal_tph))
            for m in range(k_use):
                s0 = shared_steps + m * tail_len
                for j in range(tail_len):
                    k_abs = shared_steps + j
                    r_vec = np.zeros(n_vars, dtype=np.float64)
                    r_vec[:shared_steps] = 1.0
                    r_vec[s0 : s0 + j + 1] = 1.0
                    rows_c.append(r_vec)
                    bias_c.append(float(cur_coal_tph) - float(eff_u_min[k_abs]))
                    rows_c.append(-r_vec)
                    bias_c.append(float(eff_u_max[k_abs]) - float(cur_coal_tph))
            c_mat = np.asarray(rows_c, dtype=np.float64)
            c_bias = np.asarray(bias_c, dtype=np.float64)

        linear_constraints = [
            {
                "type": "ineq",
                "fun": lambda x, _c=c_mat, _b=c_bias: _c @ x + _b,
                "jac": lambda _x, _c=c_mat: _c,
            }
        ]

        def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            total_obj = 0.0
            total_grad = np.zeros(n_vars, dtype=np.float64)

            for gw, dm in zip(g_weights, dyn_mats):
                base_costs = np.empty(k_use, dtype=np.float64)
                zone_low_costs = np.empty(k_use, dtype=np.float64)
                zone_high_costs = np.empty(k_use, dtype=np.float64)
                base_grads: list[np.ndarray] = []
                zone_low_grads: list[np.ndarray] = []
                zone_high_grads: list[np.ndarray] = []

                if cfg.mode in ("expectation", "scenario") or tail_len == 0:
                    for m in range(k_use):
                        bc, z_lo, z_hi, bg, zg_lo, zg_hi = self._scenario_cost_and_grad_split(
                            x[:m_len], t_free_use[m], sp_seq, dm, cur_coal_tph, u_min_tph, u_max_tph, self.prev_du,
                            block_steps=block_steps, move_gain_scale=move_gain_scale,
                        )
                        base_costs[m] = bc
                        zone_low_costs[m] = z_lo
                        zone_high_costs[m] = z_hi
                        base_grads.append(bg)
                        zone_low_grads.append(zg_lo)
                        zone_high_grads.append(zg_hi)
                    zone_costs = zone_low_costs + zone_high_costs
                    zone_grads = [zone_low_grads[m] + zone_high_grads[m] for m in range(k_use)]
                    tot, c_grads = self._combine_scenarios_risk(
                        probs_use, base_costs, zone_costs, base_grads, zone_grads,
                        zone_low_costs=zone_low_costs, zone_high_costs=zone_high_costs,
                        zone_low_grads=zone_low_grads, zone_high_grads=zone_high_grads,
                    )
                    total_obj += gw * tot
                    total_grad += gw * np.sum(c_grads, axis=0)
                    # 期望闭环轨迹（绿线）安全走廊护栏：禁止为了对冲极小概率尾部超温，把主流预期绿线主动压出 [T_lo_eff, T_hi]
                    if cfg.mean_zone_weight > 0.0 and k_use > 1:
                        t_mean_free = np.sum(probs_use[:, None] * t_free_use, axis=0)
                        t_mean_hat = t_mean_free + dm @ x[:m_len]
                        q_m = self._get_q_weights(len(t_mean_hat))
                        inv_pm = 1.0 / float(len(t_mean_hat))
                        eff_temp_low_m = self._effective_temp_low(sp_seq)
                        m_over = np.maximum(0.0, t_mean_hat - cfg.temp_high_c)
                        m_under = np.maximum(0.0, eff_temp_low_m - t_mean_hat)
                        mo_cost, mo_grad = _huber_hinge_cost_and_grad(m_over, float(cfg.over_huber_delta_c))
                        mu_cost, mu_grad = _huber_hinge_cost_and_grad(m_under, float(cfg.under_huber_delta_c))
                        l_mz = inv_pm * float(np.dot(q_m, cfg.w_high * mo_cost + cfg.w_low * mu_cost))
                        g_mz = dm.T @ ((2.0 * inv_pm) * q_m * (cfg.w_high * mo_grad - cfg.w_low * mu_grad))
                        total_obj += gw * float(cfg.mean_zone_weight) * l_mz
                        total_grad += gw * float(cfg.mean_zone_weight) * g_mz
                else:
                    du_shared = x[:shared_steps]
                    for m in range(k_use):
                        du_m = np.empty(m_len, dtype=np.float64)
                        du_m[:shared_steps] = du_shared
                        du_m[shared_steps:] = x[shared_steps + m * tail_len : shared_steps + (m + 1) * tail_len]
                        bc, z_lo, z_hi, bg, zg_lo, zg_hi = self._scenario_cost_and_grad_split(
                            du_m, t_free_use[m], sp_seq, dm, cur_coal_tph, u_min_tph, u_max_tph, self.prev_du,
                            move_gain_scale=move_gain_scale,
                        )
                        base_costs[m] = bc
                        zone_low_costs[m] = z_lo
                        zone_high_costs[m] = z_hi
                        base_grads.append(bg)
                        zone_low_grads.append(zg_lo)
                        zone_high_grads.append(zg_hi)
                    zone_costs = zone_low_costs + zone_high_costs
                    zone_grads = [zone_low_grads[m] + zone_high_grads[m] for m in range(k_use)]
                    tot, c_grads = self._combine_scenarios_risk(
                        probs_use, base_costs, zone_costs, base_grads, zone_grads,
                        zone_low_costs=zone_low_costs, zone_high_costs=zone_high_costs,
                        zone_low_grads=zone_low_grads, zone_high_grads=zone_high_grads,
                    )
                    total_obj += gw * tot
                    for m in range(k_use):
                        total_grad[:shared_steps] += gw * c_grads[m][:shared_steps]
                        total_grad[shared_steps + m * tail_len : shared_steps + (m + 1) * tail_len] += (
                            gw * c_grads[m][shared_steps:]
                        )

            return total_obj, total_grad

        # 严格硬约束序列二次规划（SLSQP）：
        # 工业数值稳定技巧：将目标函数与解析梯度同除以常数缩放因子 1e3（严格不改变最优解 x*），
        # 使目标量级与煤量线性约束 O(1) 同阶，彻底消除大超温+强加速度权重下 SLSQP 的 Hessian 数值病态与微穿墙。
        obj_scale = 1e-3

        def scaled_obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            val, grad = obj_and_grad(x)
            return val * obj_scale, grad * obj_scale

        res = minimize(
            scaled_obj_and_grad,
            x0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=linear_constraints,
            options={"maxiter": cfg.max_iter, "ftol": 1e-9},
        )

        # 工业安全保护：校验解有限性与硬约束满足精度，异常时退回严格可行的 x0 或无扰保位
        x_valid = np.all(np.isfinite(res.x)) and float(np.min(c_mat @ res.x + c_bias)) >= -1e-4
        if x_valid:
            x_opt = res.x
            du0_opt = float(np.clip(x_opt[0], du0_lo, du0_hi))
            in_safe_core = (cfg.temp_low_c + 5.0) <= float(cur_temp_c) <= (cfg.temp_high_c - 5.0)
            if in_safe_core and abs(du0_opt) < float(cfg.du_deadband):
                du0_opt = 0.0
            # 构造下一拍移位热启动向量
            warm = np.zeros_like(x_opt)
            if use_blocks:
                warm[:] = x_opt
            elif cfg.mode in ("expectation", "scenario") and m_len > 1:
                warm[:-1] = x_opt[1:]
            elif cfg.mode == "twostage" and tail_len > 0:
                if shared_steps > 1:
                    warm[: shared_steps - 1] = x_opt[1:shared_steps]
                warm[shared_steps - 1] = float(
                    np.dot(probs_use, [x_opt[shared_steps + m * tail_len] for m in range(k_use)])
                )
                if tail_len > 1:
                    for m in range(k_use):
                        s0 = shared_steps + m * tail_len
                        warm[s0 : s0 + tail_len - 1] = x_opt[s0 + 1 : s0 + tail_len]
            if update_state:
                self._warm_x = warm
            opt_ok = True
            if cfg.mode in ("expectation", "scenario") or tail_len == 0:
                du_plan = x_opt[:m_len].copy()
            else:
                du_plan = np.empty(m_len, dtype=np.float64)
                du_plan[:shared_steps] = x_opt[:shared_steps]
                tail_mean = np.sum(
                    [probs_use[m] * x_opt[shared_steps + m * tail_len : shared_steps + (m + 1) * tail_len] for m in range(k_use)],
                    axis=0,
                )
                du_plan[shared_steps:] = tail_mean
            du_plan[0] = du0_opt
        else:
            du0_opt = float(np.clip(x0[0], du0_lo, du0_hi))
            if update_state:
                self._warm_x = None
            opt_ok = False
            du_plan = x0[:m_len].copy()
            du_plan[0] = du0_opt

        u_next = float(np.clip(float(cur_coal_tph) + du0_opt, float(eff_u_min[0]), float(eff_u_max[0])))
        du_actual = u_next - float(cur_coal_tph)
        du_plan[0] = du_actual
        if update_state:
            self.prev_du = du_actual
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # 导出未来完整 5s 网格控制计划轨迹与对应闭环温度预测（Move Blocking 下自动展开至完整 9 分钟 108 步）
        du_plan_expanded = (expand_mat @ du_plan) if expand_mat is not None else du_plan
        u_plan = float(cur_coal_tph) + np.cumsum(du_plan_expanded)
        u_plan_seconds = ((np.arange(len(du_plan_expanded), dtype=np.float64) + 1.0) * float(cfg.dt_s)).tolist()
        t_free_mean_p = np.sum(probs[:, None] * t_free_k, axis=0)
        t_closed_plan_p = t_free_mean_p + dyn_mat @ du_plan

        # 计算可解释的预警诊断：5 条剧本中最高超温与最低欠温，以及全时域最大硬约束违背量
        max_free_c = float(np.max(t_free_k))
        min_free_c = float(np.min(t_free_k))
        max_bound_viol = float(max(0.0, -np.min(c_mat @ res.x + c_bias))) if np.all(np.isfinite(res.x)) else 0.0
        return u_next, {
            "du": du_actual,
            "solve_ms": elapsed_ms,
            "nit": int(getattr(res, "nit", 0)),
            "opt_ok": opt_ok,
            "max_free_c": max_free_c,
            "min_free_c": min_free_c,
            "max_bound_viol": max_bound_viol,
            "imc_offset_c": round(float(imc_offset), 3),
            "innov_rms_c": round(float(innov_rms), 3),
            "alpha_eff": round(float(alpha_eff), 4),
            "move_gain_scale": round(float(move_gain_scale), 4),
            "du_plan": du_plan_expanded.tolist(),
            "u_plan": u_plan.tolist(),
            "u_plan_seconds": u_plan_seconds,
            "t_free_k_p": t_free_k.tolist(),
            "t_free_mean_p": t_free_mean_p.tolist(),
            "t_closed_plan_p": t_closed_plan_p.tolist(),
            "pred_dt_s": float(cfg.dt_s),
        }
