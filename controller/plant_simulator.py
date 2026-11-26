"""分解炉尾煤控制高保真反事实闭环仿真器（Counterfactual Closed-Loop Plant Simulator）。

第一性原理物理基础：
1. 在任意真实历史运行段，分解炉出口温度满足能量守恒线性叠加（已于 V9 实测剥离验证）：
       T_true(t) = T_disturb_true(t) + (G_plant * u_true)(t)
2. 当新控制器下发与历史不同的尾煤轨迹 u_sim(t) 时，定义控制偏差 δu(t) = u_sim(t) - u_true(t)，
   则分解炉反事实闭环温度严格满足：
       T_sim(t) = T_true(t) + (G_plant * δu)(t) + η_meas(t)
   其中 G_plant(s) = K_p / (τ_p * s + 1) * exp(-θ_p * s)（并可选叠加给煤机一阶执行滞后 τ_act）。
3. 优势：
   - 无需假设外部替代燃料热值扰动模型，100% 保留现场真实破碎机故障引发的非平稳大幅热浪；
   - 支持系统性构造 Plant-Model Mismatch（K_p / τ_p / θ_p 失配矩阵），严酷检验控制器鲁棒稳定性；
   - 将标定好的现场旧控制器 (0.5*PID + 0.5*DMC) 接入本仿真器时，输出曲线应高度贴合真实历史，作为仿真保真度自检。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class PlantSpec:
    """反事实被控对象物理参数规格（支持标称与多组失配压力测试）。

    参数单位：
        name          : 工况/失配标签
        gain_c_per_tph: 尾煤→分解炉出口温度稳态增益 K_p (℃/(t/h))，标称 15.0
        tau_s         : 主惯性时间常数 τ_p (s)，标称 200.0
        dead_time_s   : 纯传输/燃烧滞后 θ_p (s)，标称 30.0（支持非整数倍 15s 线性插值）
        actuator_tau_s: 给煤机一阶执行滞后 τ_act (s)，默认 0.0（压力测试可设 15~30s）
        meas_noise_std: 温度测量白噪声标准差 σ_meas (℃)，默认 0.0
        dt_s          : 离散控制采样周期 Δt (s)，固定 15.0
    """

    name: str = "nominal"
    gain_c_per_tph: float = 15.0
    tau_s: float = 200.0
    dead_time_s: float = 30.0
    actuator_tau_s: float = 0.0
    meas_noise_std: float = 0.0
    dt_s: float = 15.0


def default_mismatch_suite() -> list[PlantSpec]:
    """返回标准 7 组被控对象压力测试套件（1 组标称 + 6 组关键物理失配）。"""
    return [
        PlantSpec(name="nominal_K15_T200_D30", gain_c_per_tph=15.0, tau_s=200.0, dead_time_s=30.0),
        PlantSpec(name="high_gain_K19.5_T200_D30", gain_c_per_tph=19.5, tau_s=200.0, dead_time_s=30.0),
        PlantSpec(name="low_gain_K11.5_T200_D30", gain_c_per_tph=11.5, tau_s=200.0, dead_time_s=30.0),
        PlantSpec(name="long_delay_K15_T200_D60", gain_c_per_tph=15.0, tau_s=200.0, dead_time_s=60.0),
        PlantSpec(name="slow_inertia_K15_T300_D45", gain_c_per_tph=15.0, tau_s=300.0, dead_time_s=45.0),
        PlantSpec(name="fast_harsh_K18_T140_D15", gain_c_per_tph=18.0, tau_s=140.0, dead_time_s=15.0),
        PlantSpec(
            name="actuator_lag_noise_K17_T220_D45",
            gain_c_per_tph=17.0,
            tau_s=220.0,
            dead_time_s=45.0,
            actuator_tau_s=15.0,
            meas_noise_std=1.5,
        ),
    ]


class CounterfactualCalcinerPlant:
    """增量式 FOPDT 反事实分解炉仿真对象（15s 步进）。

    内部严格维护：
    - 给煤机执行偏差一阶状态 `du_act_state` (t/h)
    - 纯滞后队列 `du_delay_buf` (t/h)，支持任意实数滞后 θ_p 的线性插值
    - 炉体热惯性温偏状态 `delta_temp_c` (℃)
    """

    def __init__(self, spec: PlantSpec, seed: int = 42):
        self.spec = spec
        self.rng = np.random.default_rng(seed)

        # 公式: α_p = 1 - exp(-Δt / τ_p)
        self.alpha_p = 1.0 - math.exp(-spec.dt_s / max(spec.tau_s, 1e-3))
        if spec.actuator_tau_s > 1e-6:
            self.alpha_act = 1.0 - math.exp(-spec.dt_s / spec.actuator_tau_s)
        else:
            self.alpha_act = 1.0

        # 支持非整数步纯滞后: d_exact = θ_p / Δt = d_floor + frac
        d_exact = max(0.0, float(spec.dead_time_s) / max(spec.dt_s, 1e-3))
        self.d_floor = int(math.floor(d_exact))
        self.d_frac = float(d_exact - self.d_floor)
        self.buf_len = self.d_floor + 2
        self.reset()

    def reset(self) -> None:
        """重置仿真对象内部偏差状态为零（对应接管瞬间 t = t_start）。"""
        self.du_act_state: float = 0.0
        self.du_delay_buf: np.ndarray = np.zeros(self.buf_len, dtype=np.float64)
        self.delta_temp_c: float = 0.0

    def step(
        self,
        u_cmd_tph: float,
        u_true_tph: float,
        t_true_next_c: float,
        u_min_tph: float,
        u_max_tph: float,
    ) -> tuple[float, float, float]:
        """推进一个 15s 物理步长，返回下一时刻反事实闭环温度与实际生效煤量。

        参数:
            u_cmd_tph     : 控制器在 t 步下发的目标尾煤流量 (t/h)
            u_true_tph    : 历史数据在 t 步的真实尾煤流量 (t/h)
            t_true_next_c : 历史数据在 t+1 步的真实分解炉出口温度 (℃)
            u_min_tph     : t 步现场 APC 煤量下限 (t/h)
            u_max_tph     : t 步现场 APC 煤量上限 (t/h)
        返回:
            (t_sim_next_c, u_actual_tph, delta_temp_c)
        """
        # 1. 物理执行器硬限幅（即便控制器异常，现场给煤机也不会越界）
        u_clamped = float(np.clip(u_cmd_tph, u_min_tph, u_max_tph))
        du_cmd = u_clamped - float(u_true_tph)

        # 2. 可选给煤机一阶执行惯性：du_act(t) = (1 - α_act)*du_act(t-1) + α_act*du_cmd(t)
        self.du_act_state = (1.0 - self.alpha_act) * self.du_act_state + self.alpha_act * du_cmd
        u_actual_tph = float(u_true_tph) + self.du_act_state

        # 3. 推入纯滞后缓冲区并按线性插值取出滞后 θ_p 后的煤量偏差
        # buf[0] 为当前步，buf[d] 为延迟 d 步的历史偏差
        self.du_delay_buf[1:] = self.du_delay_buf[:-1]
        self.du_delay_buf[0] = self.du_act_state
        du_delayed = (
            (1.0 - self.d_frac) * self.du_delay_buf[self.d_floor]
            + self.d_frac * self.du_delay_buf[self.d_floor + 1]
        )

        # 4. 炉体一阶热惯性更新：
        # 公式: δT(t+1) = (1 - α_p) * δT(t) + α_p * K_p * δu(t - θ_p)
        self.delta_temp_c = (1.0 - self.alpha_p) * self.delta_temp_c + self.alpha_p * (
            self.spec.gain_c_per_tph * du_delayed
        )

        # 5. 能量守恒反事实合成温度 + 可选测量噪声
        noise = float(self.rng.normal(0.0, self.spec.meas_noise_std)) if self.spec.meas_noise_std > 0.0 else 0.0
        t_sim_next_c = float(t_true_next_c) + self.delta_temp_c + noise
        return t_sim_next_c, u_actual_tph, self.delta_temp_c


@dataclass
class ClosedLoopKPI:
    """工业闭环温度控制核心 KPI 汇总（面向水泥厂工艺与执行器健康评估）。"""

    controller_name: str
    plant_name: str
    steps: int
    hours: float
    # 温度平稳性指标
    temp_mean_c: float
    temp_std_c: float
    sp_rmse_c: float
    sp_mae_c: float
    temp_p95_c: float
    temp_p05_c: float
    temp_max_c: float
    temp_min_c: float
    # 工艺安全走廊（880~930℃）指标
    in_zone_pct: float
    over_high_pct: float
    under_low_pct: float
    over_high_iae_c: float
    under_low_iae_c: float
    # 执行器健康指标
    coal_mean_tph: float
    coal_std_tph: float
    coal_abs_du_mean: float
    coal_abs_du_max: float
    coal_d2u_mean: float
    coal_reversals_per_hour: float
    coal_sat_low_pct: float
    coal_sat_high_pct: float
    # 在线算力指标
    solve_ms_p50: float
    solve_ms_p99: float

    def to_dict(self) -> dict:
        """导出为可 JSON 序列化的字典。"""
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def compute_closed_loop_kpi(
    controller_name: str,
    plant_name: str,
    temp_c: np.ndarray,
    sp_c: np.ndarray,
    coal_tph: np.ndarray,
    u_min_tph: np.ndarray,
    u_max_tph: np.ndarray,
    solve_ms: np.ndarray | None = None,
    temp_low_c: float = 880.0,
    temp_high_c: float = 930.0,
    dt_s: float = 15.0,
) -> ClosedLoopKPI:
    """计算一段闭环运行轨迹的完整工艺控制 KPI 与执行器健康指标。"""
    t = np.asarray(temp_c, dtype=np.float64)
    sp = np.asarray(sp_c, dtype=np.float64)
    u = np.asarray(coal_tph, dtype=np.float64)
    u_lo = np.asarray(u_min_tph, dtype=np.float64)
    u_hi = np.asarray(u_max_tph, dtype=np.float64)

    n = len(t)
    hours = float(n * dt_s / 3600.0)
    err = t - sp

    over = np.maximum(0.0, t - temp_high_c)
    under = np.maximum(0.0, temp_low_c - t)
    in_zone = (t >= temp_low_c) & (t <= temp_high_c)

    du = np.diff(u)
    d2u = np.diff(du) if len(du) > 1 else np.zeros(1, dtype=np.float64)
    # 统计显著方向翻转次数（过滤 <0.02 t/h 浮点微抖动）
    sig_du = np.where(np.abs(du) > 0.02, np.sign(du), 0.0)
    nz = sig_du[sig_du != 0.0]
    reversals = int(np.sum(nz[1:] * nz[:-1] < 0)) if len(nz) > 1 else 0

    sat_low = u <= (u_lo + 0.05)
    sat_high = u >= (u_hi - 0.05)

    if solve_ms is not None and len(solve_ms) > 0:
        ms = np.asarray(solve_ms, dtype=np.float64)
        p50_ms = float(np.percentile(ms, 50))
        p99_ms = float(np.percentile(ms, 99))
    else:
        p50_ms, p99_ms = 0.0, 0.0

    return ClosedLoopKPI(
        controller_name=controller_name,
        plant_name=plant_name,
        steps=n,
        hours=hours,
        temp_mean_c=float(np.mean(t)),
        temp_std_c=float(np.std(t)),
        sp_rmse_c=float(np.sqrt(np.mean(err ** 2))),
        sp_mae_c=float(np.mean(np.abs(err))),
        temp_p95_c=float(np.percentile(t, 95)),
        temp_p05_c=float(np.percentile(t, 5)),
        temp_max_c=float(np.max(t)),
        temp_min_c=float(np.min(t)),
        in_zone_pct=float(100.0 * np.mean(in_zone)),
        over_high_pct=float(100.0 * np.mean(t > temp_high_c)),
        under_low_pct=float(100.0 * np.mean(t < temp_low_c)),
        over_high_iae_c=float(np.mean(over)),
        under_low_iae_c=float(np.mean(under)),
        coal_mean_tph=float(np.mean(u)),
        coal_std_tph=float(np.std(u)),
        coal_abs_du_mean=float(np.mean(np.abs(du))) if len(du) else 0.0,
        coal_abs_du_max=float(np.max(np.abs(du))) if len(du) else 0.0,
        coal_d2u_mean=float(np.mean(np.abs(d2u))),
        coal_reversals_per_hour=float(reversals / max(hours, 1e-6)),
        coal_sat_low_pct=float(100.0 * np.mean(sat_low)),
        coal_sat_high_pct=float(100.0 * np.mean(sat_high)),
        solve_ms_p50=p50_ms,
        solve_ms_p99=p99_ms,
    )
