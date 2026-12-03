"""分解炉尾煤前瞻控制器与反事实仿真器单元测试套件。

覆盖验证：
1. 仿真器反事实恒等性（u_cmd == u_true => T_sim == T_true）、FOPDT 滞后与稳态增益精度；
2. M1 / M2 / M3 解析梯度与数值中心差分精确一致性（< 1e-4）；
3. 控制方向物理正确性、非对称欠温优先（防灭火）权重验证；
4. 多情景风险对冲优势（均值为 SP 但含欠温/超温极端剧本时，M2/M3 能提前动作而 M1 不动）；
5. 动态 APC 上下限与单步速率 |Δu_max| 硬约束（任意极端工况下严格满足）；
6. M1 / M2 / M3 单步求解耗时验证（满足 15s 工业实时周期）。
"""

from __future__ import annotations

import numpy as np
import pytest

from controller.mpc_controller import (
    BaselinePIDDMCController,
    MPCConfig,
    V9ScenarioMPCController,
    build_dynamic_matrix,
    build_horizon_weights,
    resample_horizon_series,
)
from controller.plant_simulator import (
    CounterfactualCalcinerPlant,
    PlantSpec,
    compute_closed_loop_kpi,
)


def _mock_step_response(h: int = 60, k: float = 15.0, tau: float = 200.0, dead: float = 30.0, dt: float = 15.0) -> np.ndarray:
    """生成标准 FOPDT 单位阶跃响应序列 [H]。"""
    t = np.arange(1, h + 1, dtype=np.float64) * dt
    return k * (1.0 - np.exp(-np.maximum(0.0, t - dead) / tau))


def test_plant_identity_and_fopdt_step_response():
    """验证仿真器反事实恒等性与 +1 t/h 阶跃滞后/稳态收敛精度。"""
    spec = PlantSpec(name="nom", gain_c_per_tph=15.0, tau_s=200.0, dead_time_s=30.0, dt_s=15.0)
    plant = CounterfactualCalcinerPlant(spec)

    # 1. 反事实恒等性: u_cmd == u_true 时温度零偏差
    for i in range(20):
        t_sim, u_act, dt_c = plant.step(
            u_cmd_tph=10.0, u_true_tph=10.0, t_true_next_c=900.0 + i * 0.5, u_min_tph=2.0, u_max_tph=28.0
        )
        assert abs(t_sim - (900.0 + i * 0.5)) < 1e-12
        assert abs(u_act - 10.0) < 1e-12
        assert abs(dt_c) < 1e-12

    # 2. +1 t/h 阶跃响应: 前 2 步纯滞后为 0，120 步 (30min) 后收敛至 15.0℃
    plant.reset()
    deltas = []
    for _ in range(120):
        _, _, dt_c = plant.step(u_cmd_tph=11.0, u_true_tph=10.0, t_true_next_c=900.0, u_min_tph=2.0, u_max_tph=28.0)
        deltas.append(dt_c)
    assert abs(deltas[0]) < 1e-12
    assert abs(deltas[1]) < 1e-12
    assert deltas[2] > 0.5
    assert abs(deltas[-1] - 15.0) < 0.05


def test_analytic_gradient_matches_finite_difference():
    """用中心数值差分校验单情景成本及风险聚合解析梯度的精确性。"""
    cfg = MPCConfig(mode="scenario", pred_horizon=30, ctrl_horizon=5, w_low=16.0, w_high=8.0, risk_weight=0.4)
    ctrl = V9ScenarioMPCController(cfg)
    sr = _mock_step_response(60)
    dyn = build_dynamic_matrix(sr, 30, 5)
    sp = np.full(30, 900.0)
    t_free = 900.0 + np.linspace(-35.0, 45.0, 30)  # 同时穿越 880 与 930 边界
    x = np.array([0.25, -0.15, 0.30, -0.20, 0.10], dtype=np.float64)

    # u_max=10.35 避开 u_seq[4]==u_max 的 ReLU 零点（二阶导跳跃），严格校验连续点解析梯度
    bc, zc, bg, zg = ctrl._scenario_cost_and_grad(x, t_free, sp, dyn, cur_coal=10.0, u_min=2.0, u_max=10.35, prev_du=0.05)
    eps = 1e-6
    num_bg = np.zeros_like(x)
    num_zg = np.zeros_like(x)
    for j in range(len(x)):
        xp = x.copy()
        xm = x.copy()
        xp[j] += eps
        xm[j] -= eps
        b_p, z_p, _, _ = ctrl._scenario_cost_and_grad(xp, t_free, sp, dyn, cur_coal=10.0, u_min=2.0, u_max=10.35, prev_du=0.05)
        b_m, z_m, _, _ = ctrl._scenario_cost_and_grad(xm, t_free, sp, dyn, cur_coal=10.0, u_min=2.0, u_max=10.35, prev_du=0.05)
        num_bg[j] = (b_p - b_m) / (2.0 * eps)
        num_zg[j] = (z_p - z_m) / (2.0 * eps)

    assert np.max(np.abs(bg - num_bg)) < 1e-4
    assert np.max(np.abs(zg - num_zg)) < 1e-4


@pytest.mark.parametrize("mode", ["expectation", "scenario", "twostage"])
def test_mpc_direction_and_asymmetric_under_temp_priority(mode: str):
    """验证三种模式方向正确，且非对称权重 (w_low=16 > w_high=8) 下欠温防灭火加煤力度严格大于对称超温减煤。"""
    # 使用不打满 du_max 的阶跃，清晰检验非对称权重 w_low > w_high 的动作差异
    cfg = MPCConfig(mode=mode, du_max=5.0, w_low=16.0, w_high=8.0, w_move=350.0, w_accel=40.0)
    ctrl = V9ScenarioMPCController(cfg)
    sr = _mock_step_response(60)
    sp = np.full(60, 905.0)  # 905℃ 位于 [880, 930] 正中，距上下红线均为 25℃
    probs = np.full(5, 0.2)

    # 1. 对称超温阶跃: +40℃ (到 945℃，显著越界 930 红线)
    ctrl.reset()
    free_hi = np.full((5, 60), 40.0)
    u_hi, info_hi = ctrl.compute_action(905.0, 12.0, sp, sr, free_hi, probs, u_min_tph=2.0, u_max_tph=24.0)
    du_hi = u_hi - 12.0

    # 2. 对称欠温阶跃: -40℃ (到 865℃，显著跌穿 880 下限)
    ctrl.reset()
    free_lo = np.full((5, 60), -40.0)
    u_lo, info_lo = ctrl.compute_action(905.0, 12.0, sp, sr, free_lo, probs, u_min_tph=2.0, u_max_tph=24.0)
    du_lo = u_lo - 12.0

    assert du_hi < -0.2, f"{mode} 超温必须减煤"
    assert du_lo > 0.2, f"{mode} 欠温必须加煤"
    assert abs(du_lo) > abs(du_hi) + 0.05, f"{mode} 欠温防灭火权重更重，加煤幅度应严格大于对称超温减煤"
    assert info_hi["opt_ok"] and info_lo["opt_ok"]


def test_multiscenario_hedges_hidden_undertemp_risk_unlike_expectation():
    """核心优势校验：当 5 剧本均值刚好等于 SP=905℃，但含 40% 严重欠温 (830℃) 风险时，M2/M3 显著提前加煤而 M1 不动。"""
    sr = _mock_step_response(60)
    sp = np.full(60, 905.0)
    probs = np.array([0.40, 0.15, 0.15, 0.15, 0.15], dtype=np.float64)
    # 剧本 0: 暴跌 -75℃ (到 830℃，严重欠温灭火风险)；剧本 1~4: 上涨 +50℃ (到 955℃)
    # 概率加权期望: 0.4*(-75) + 0.6*(+50) = 0.0℃ (刚好停在 905℃ SP!)
    ramp = np.linspace(0.3, 1.0, 60)
    free_sc = np.vstack([
        -75.0 * ramp,
        50.0 * ramp,
        50.0 * ramp,
        50.0 * ramp,
        50.0 * ramp,
    ])

    m1 = V9ScenarioMPCController(MPCConfig(mode="expectation", du_max=1.0, w_low=18.0, w_high=8.0))
    m2 = V9ScenarioMPCController(MPCConfig(mode="scenario", du_max=1.0, w_low=18.0, w_high=8.0, risk_weight=0.5))
    m3 = V9ScenarioMPCController(MPCConfig(mode="twostage", du_max=1.0, w_low=18.0, w_high=8.0, risk_weight=0.5, branch_step=3))

    u1, _ = m1.compute_action(905.0, 10.0, sp, sr, free_sc, probs, 2.0, 24.0)
    u2, _ = m2.compute_action(905.0, 10.0, sp, sr, free_sc, probs, 2.0, 24.0)
    u3, _ = m3.compute_action(905.0, 10.0, sp, sr, free_sc, probs, 2.0, 24.0)

    assert abs(u1 - 10.0) < 1e-3, "期望均值恒等于 SP，M1 看不见欠温风险几乎不动"
    assert (u2 - 10.0) > 0.07, f"M2 应识别到 40% 严重欠温风险并提前加煤, got {u2 - 10.0:.4f}"
    assert (u3 - 10.0) > 0.05, f"M3 两阶段情景树也应提前加煤对冲欠温风险, got {u3 - 10.0:.4f}"


def test_imc_filter_and_deadband_suppress_chatter():
    """验证 IMC 一阶滤波与死区抑制能显著压低相邻拍预测微跳变引起的煤量抖动。"""
    sr = _mock_step_response(60)
    sp = np.full(60, 900.0)
    probs = np.full(5, 0.2)
    free_base = np.zeros((5, 60))
    free_noisy = np.full((5, 60), 3.0)  # +3℃ 微小预测毛刺（位于安全区内部）

    c_raw = V9ScenarioMPCController(MPCConfig(mode="scenario", pred_filter_alpha=1.0, du_deadband=0.0, w_accel=0.0))
    c_imc = V9ScenarioMPCController(MPCConfig(mode="scenario", pred_filter_alpha=0.5, du_deadband=0.03, w_accel=100.0))

    c_raw.compute_action(900.0, 10.0, sp, sr, free_base, probs, 2.0, 24.0)
    c_imc.compute_action(900.0, 10.0, sp, sr, free_base, probs, 2.0, 24.0)

    u_raw, _ = c_raw.compute_action(900.0, 10.0, sp, sr, free_noisy, probs, 2.0, 24.0)
    u_imc, _ = c_imc.compute_action(900.0, 10.0, sp, sr, free_noisy, probs, 2.0, 24.0)
    assert abs(u_imc - 10.0) < abs(u_raw - 10.0), "IMC 滤波+死区应严格压低安全区内微小预测毛刺引发的煤量动作"


@pytest.mark.parametrize("mode", ["expectation", "scenario", "twostage"])
@pytest.mark.parametrize("du_max", [0.25, 0.5, 1.0])
def test_dynamic_apc_limits_and_configurable_du_max_hard_bounds(mode: str, du_max: float):
    """验证任意配置的 du_max 与动态 APC 上下限均被严格遵守，且求解耗时远小于 15s 周期。"""
    cfg = MPCConfig(mode=mode, du_max=du_max)
    ctrl = V9ScenarioMPCController(cfg)
    sr = _mock_step_response(60)
    sp = np.full(60, 900.0)
    probs = np.array([0.2, 0.2, 0.2, 0.2, 0.2])

    # 极端超温且当前煤量靠近动态下限 4.1 (u_min=4.0)
    free_hot = np.tile(np.linspace(10.0, 120.0, 60), (5, 1))
    u_next, info = ctrl.compute_action(940.0, 4.1, sp, sr, free_hot, probs, u_min_tph=4.0, u_max_tph=18.0)
    assert 4.0 - 1e-9 <= u_next <= 18.0 + 1e-9
    assert abs(u_next - 4.1) <= du_max + 1e-9
    assert info["solve_ms"] < 50.0, f"{mode} 单步求解耗时过高: {info['solve_ms']:.2f}ms"

    # 极端欠温，应被 du_max 精确截断
    ctrl.reset()
    free_cold = np.tile(np.linspace(-10.0, -120.0, 60), (5, 1))
    u_next2, info2 = ctrl.compute_action(850.0, 10.0, sp, sr, free_cold, probs, u_min_tph=2.0, u_max_tph=22.0)
    assert 2.0 - 1e-9 <= u_next2 <= 22.0 + 1e-9
    assert abs(u_next2 - 10.0) <= du_max + 1e-9
    assert info2["solve_ms"] < 50.0


def test_baseline_controller_and_kpi_summary():
    """验证现场基线 PID+DMC 控制器与闭环 KPI 计算器可正常协同工作。"""
    ctrl_params = {"c_de0": -0.21, "c_de1": 0.147, "c_e": -0.002, "c_u": 0.468, "w_dmc": 0.05}
    base = BaselinePIDDMCController(ctrl_params)
    u1, info = base.compute_action(920.0, 900.0, 10.0, 2.0, 24.0)
    assert u1 < 10.0 and info["solve_ms"] < 5.0

    kpi = compute_closed_loop_kpi(
        "test", "nominal",
        temp_c=np.array([900.0, 935.0, 875.0, 905.0]),
        sp_c=np.full(4, 900.0),
        coal_tph=np.array([10.0, 9.5, 10.2, 10.0]),
        u_min_tph=np.full(4, 2.0),
        u_max_tph=np.full(4, 24.0),
    )
    assert abs(kpi.in_zone_pct - 50.0) < 1e-6
    assert abs(kpi.over_high_pct - 25.0) < 1e-6
    assert abs(kpi.under_low_pct - 25.0) < 1e-6


def test_dead_time_mask_prevents_cvar_pollution():
    """验证 DMC 最小预测时域 pred_start_s=45s 严格将前 45s 置 0，彻底消除死区尖峰对 CVaR 选剧本的污染。"""
    q15 = build_horizon_weights(p_len=40, dt_s=15.0, pred_start_s=45.0, horizon_decay_per_ref_step=0.025)
    assert np.all(q15[:3] == 0.0) and q15[3] > 1.0 and abs(np.mean(q15) - 1.0) < 1e-9

    q5 = build_horizon_weights(p_len=120, dt_s=5.0, pred_start_s=45.0, horizon_decay_per_ref_step=0.025)
    assert np.all(q5[:9] == 0.0) and q5[9] > 1.0 and abs(np.mean(q5) - 1.0) < 1e-9

    # 构造仅在前 45s 有极端超温 (+40℃) 的剧本，未来 >45s 完全回归 SP=900℃：
    # 屏蔽死区后，控制器不应因根本救不了的前 45s 尖峰而盲目大降煤
    sr = _mock_step_response(60)
    sp = np.full(60, 900.0)
    probs = np.full(5, 0.2)
    free_spike = np.zeros((5, 60))
    free_spike[:, :3] = 40.0  # 仅前 45s 瞬时尖峰

    ctrl_masked = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=15.0, pred_start_s=45.0, du_deadband=0.0))
    u_masked, _ = ctrl_masked.compute_action(900.0, 10.0, sp, sr, free_spike, probs, 2.0, 24.0)
    assert abs(u_masked - 10.0) < 1e-6, f"死区屏蔽后不可控前 45s 尖峰不应引发无效动作, got du={u_masked - 10.0:.4f}"


def test_multirate_5s_control_scale_consistency_and_speed():
    """验证 5s 高频多速率 MPC：时间尺度不变性、硬限幅严格满足与纯 CPU 毫秒级求解。"""
    sr15 = _mock_step_response(60, dt=15.0)
    sp15 = np.full(60, 900.0)
    probs = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    free_hot = np.tile(np.linspace(5.0, 45.0, 60), (5, 1))

    # 重采样检查：15s (60 步) -> 5s (180 步)，每第 3 步严格等于原 15s 值
    sr5 = resample_horizon_series(sr15, model_dt_s=15.0, ctrl_dt_s=5.0, anchor_zero=True)
    assert len(sr5) == 180
    assert np.max(np.abs(sr5[2::3] - sr15)) < 1e-9

    # 同物理工况下对比 15s (du_max=0.90) vs 5s (du_max=0.30)，5s 动作方向一致、单拍幅度约 1/3 且耗时极低
    c15 = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=15.0, pred_start_s=45.0, du_max=0.90, du_deadband=0.0))
    c5 = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=5.0, pred_start_s=45.0, du_max=0.30, du_deadband=0.0))

    u15, info15 = c15.compute_action(900.0, 12.0, sp15, sr15, free_hot, probs, 2.0, 24.0)
    u5, info5 = c5.compute_action(900.0, 12.0, sp15, sr15, free_hot, probs, 2.0, 24.0)
    du15 = u15 - 12.0
    du5 = u5 - 12.0

    assert du15 < -0.05 and du5 < -0.02
    assert abs(du5) <= 0.30 + 1e-9
    # 时间尺度不变性校验：5s 单拍变化率 du5/5s 与 15s 单拍变化率 du15/15s 处于同一合理物理量级
    rate_ratio = abs(du5 / 5.0) / max(abs(du15 / 15.0), 1e-6)
    assert 0.5 <= rate_ratio <= 2.0, f"5s 与 15s 物理控煤速率失衡: du5={du5:.4f}, du15={du15:.4f}, ratio={rate_ratio:.2f}"
    assert info5["opt_ok"] and info5["solve_ms"] < 50.0, f"5s 求解耗时过高: {info5['solve_ms']:.2f}ms"


def test_slsqp_strict_hard_bounds_zero_violation_and_recovery():
    """验证 SLSQP 全时域硬约束零穿墙 (<1e-6)，且当前煤量因手动越出限幅时能满速无错拉回走廊。"""
    sr15 = _mock_step_response(60, dt=15.0)
    sp15 = np.full(60, 900.0)
    probs = np.array([0.3, 0.25, 0.2, 0.15, 0.1])
    free_hot = np.tile(np.linspace(15.0, 85.0, 60), (5, 1))

    # 1. 撞下限工况 (cur_u=4.35, u_min=4.00)：全时域 18 步 (5s) 最大硬约束违背量必须 < 1e-6，且首步直压满速
    c5 = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=5.0, pred_start_s=45.0, du_max=0.27, du_deadband=0.0))
    u5, info5 = c5.compute_action(935.0, 4.35, sp15, sr15, free_hot, probs, u_min_tph=4.0, u_max_tph=18.0)
    assert info5["opt_ok"]
    assert info5["max_bound_viol"] < 1e-6, f"全时域硬约束穿墙: {info5['max_bound_viol']}"
    assert (4.35 - u5) > 0.20, f"撞墙工况 SLSQP 应果断降煤，不应被病态梯度拖慢, got du={u5 - 4.35:.4f}"
    assert info5["solve_ms"] < 20.0

    # 2. 异常初态恢复：当前煤量 19.2 已因手动越出新上限 18.0，必须满速 (-0.27) 拉回且绝不无解
    c5.reset()
    u_rec, info_rec = c5.compute_action(900.0, 19.2, sp15, sr15, np.zeros((5, 60)), probs, u_min_tph=4.0, u_max_tph=18.0)
    assert info_rec["opt_ok"]
    assert abs(u_rec - (19.2 - 0.27)) < 1e-6, f"越界初态应以满速 du_max 拉回走廊, got u={u_rec:.4f}"


def test_5s_w_accel_r4_scaling_adaptive_imc_and_readonly_preview():
    """验证 5s 模式三项升级：w_accel 的 r^4 加速度量纲、自适应创新门限 IMC 与只读预览零副作用。"""
    sr15 = _mock_step_response(60, dt=15.0)
    sp15 = np.full(60, 900.0)
    probs = np.array([0.2, 0.2, 0.2, 0.2, 0.2])

    # 1. 验证 r^4 加速度量纲不变性：同样物理加速度 u'' 下，5s 的 L_accel 应严格等于 15s 的 L_accel
    # 15s: du_15 = [0.09, 0.18, ...], d2u_15 = 0.09; 5s (r=3): d2u_5 = 0.09 / 9 = 0.01
    c15 = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=15.0, w_track=0.0, w_move=0.0, w_accel=50.0, w_low=0.0, w_high=0.0))
    c5 = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=5.0, w_track=0.0, w_move=0.0, w_accel=50.0, w_low=0.0, w_high=0.0))
    du15 = np.arange(1, 7, dtype=np.float64) * 0.09
    du5 = np.arange(1, 19, dtype=np.float64) * 0.01
    a15 = np.zeros((40, 6))
    a5 = np.zeros((120, 18))
    b15, _, _, _ = c15._scenario_cost_and_grad(du15, np.full(40, 900.0), np.full(40, 900.0), a15, 10.0, 2.0, 24.0, prev_du=0.0)
    b5, _, _, _ = c5._scenario_cost_and_grad(du5, np.full(120, 900.0), np.full(120, 900.0), a5, 10.0, 2.0, 24.0, prev_du=0.0)
    assert abs(b5 - b15) < 1e-9, f"5s 与 15s 二阶加速度代价量纲失配: b5={b5:.6f}, b15={b15:.6f}"

    # 2. 验证自适应创新门限 IMC：平稳期保持 alpha≈0.234，突袭大浪 (>15℃ 创新) 抬升至 0.70
    ctrl = V9ScenarioMPCController(
        MPCConfig(
            mode="scenario",
            dt_s=5.0,
            pred_filter_alpha=0.55,
            pred_filter_alpha_max=0.70,
            imc_innov_low_c=4.0,
            imc_innov_high_c=15.0,
            du_max=0.30,
        )
    )
    free_calm = np.zeros((5, 60))
    u1, info1 = ctrl.compute_action(900.0, 10.0, sp15, sr15, free_calm, probs, 2.0, 24.0)
    assert len(info1["u_plan"]) == 9 and len(info1["u_plan_seconds"]) == 9
    assert abs(info1["u_plan"][0] - u1) < 1e-9

    # 平稳下一拍 (创新 < 4℃) -> alpha_eff 保持基准 ~0.234
    _, info_calm = ctrl.compute_action(900.5, u1, sp15, sr15, free_calm, probs, 2.0, 24.0)
    assert 0.22 <= info_calm["alpha_eff"] <= 0.25, f"平稳工况应保持强滤波, got alpha={info_calm['alpha_eff']}"

    # 3. 验证 update_state=False 只读预览绝不修改控制器内部状态
    prev_free_snap = ctrl._prev_t_free_k.copy()
    prev_u_snap = ctrl._prev_u_cmd
    prev_du_snap = ctrl.prev_du
    free_shock = np.full((5, 60), 30.0)
    _, info_preview = ctrl.compute_action(902.0, u1, sp15, sr15, free_shock, probs, 2.0, 24.0, update_state=False)
    assert info_preview["alpha_eff"] >= 0.69, f"大热浪突袭创新应抬升至 alpha_max, got {info_preview['alpha_eff']}"
    assert np.allclose(ctrl._prev_t_free_k, prev_free_snap)
    assert ctrl._prev_u_cmd == prev_u_snap and ctrl.prev_du == prev_du_snap


def test_rare_extreme_spike_scenario_cannot_hijack_mainstream_control():
    """验证 Huber 超温截断 + 温和 CVaR + 期望绿线护栏：极小概率 (17%) 冲顶 995℃ 剧本不得劫持 83% 平稳偏冷工况狂降煤量。"""
    sr15 = _mock_step_response(60, dt=15.0)
    sp15 = np.full(60, 892.0)
    t = np.linspace(0.0, 1.0, 60)
    probs = np.array([0.219, 0.051, 0.070, 0.611, 0.049])
    free = np.vstack([
        -35.0 * t,
        115.0 * np.exp(-((t - 0.72) / 0.20) ** 2),
        100.0 * np.exp(-((t - 0.52) / 0.18) ** 2),
        -5.0 * t,
        110.0 * np.exp(-((t - 0.92) / 0.18) ** 2),
    ])

    ctrl = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=5.0, du_max=0.30))
    u1, info = ctrl.compute_action(882.0, 12.43, sp15, sr15, free, probs, 10.0, 13.0)
    assert info["opt_ok"]
    assert u1 >= 12.43, f"83% 偏冷工况下不得因 5% 远期冲顶幻觉峰反向减煤, got u1={u1:.4f}"
    assert info["u_plan"][-1] >= 12.43, f"计划终值不得反向砸煤, got end={info['u_plan'][-1]:.4f}"
    assert min(info["t_closed_plan_p"]) >= 880.0, f"全 15m 闭环预期绿线不应砸穿 880℃ 欠温线, got min={min(info['t_closed_plan_p']):.2f}℃"


def test_move_blocking_9min_hard_bounds_and_full_cycle_plan():
    """验证多尺度 Move Blocking（7 块覆盖未来 9 分钟=108 步×5s）：全时域硬约束零穿墙且可完整规划周期波。"""
    sr15 = _mock_step_response(60, dt=15.0)
    sp15 = np.full(60, 892.0)
    t = np.linspace(0.0, 1.0, 60)
    probs = np.array([0.204, 0.060, 0.091, 0.601, 0.044])
    free = np.vstack([
        51.0 * np.exp(-((t - 0.38) / 0.22) ** 2) - 33.0 * np.maximum(0.0, (t - 0.55) / 0.45),
        93.0 * np.exp(-((t - 0.72) / 0.20) ** 2),
        94.0 * np.exp(-((t - 0.50) / 0.20) ** 2),
        6.0 * np.sin(np.pi * t),
        93.0 * np.exp(-((t - 0.95) / 0.20) ** 2),
    ])
    blocks = (5.0, 10.0, 30.0, 75.0, 120.0, 150.0, 150.0)
    ctrl = V9ScenarioMPCController(
        MPCConfig(mode="scenario", dt_s=5.0, pred_horizon=60, move_block_seconds=blocks, du_max=0.30, temp_low_c=880.0, temp_high_c=910.0)
    )
    u1, info = ctrl.compute_action(882.0, 12.40, sp15, sr15, free, probs, 10.0, 13.0)
    u_plan = np.asarray(info["u_plan"], dtype=np.float64)
    du_plan = np.asarray(info["du_plan"], dtype=np.float64)

    assert info["opt_ok"]
    assert len(u_plan) == 108 and abs(info["u_plan_seconds"][-1] - 540.0) < 1e-6
    assert abs(u_plan[0] - u1) < 1e-9
    assert np.min(u_plan) >= 10.0 - 1e-6 and np.max(u_plan) <= 13.0 + 1e-6
    assert np.max(np.abs(du_plan)) <= 0.30 + 1e-6
    assert min(info["t_closed_plan_p"]) >= 880.0 and max(info["t_closed_plan_p"]) <= 910.0
    assert info["solve_ms"] < 40.0


def test_dual_sided_huber_truncation_and_smooth_cvar():
    """验证双侧 Huber 截断解析梯度精度、消除极端低温剧本 CVaR 100% 劫持及手动超界平滑恢复。"""
    sr15 = _mock_step_response(60, dt=15.0)
    sp15 = np.full(60, 892.0)
    t = np.linspace(0.0, 1.0, 60)
    blocks = (5.0, 10.0, 30.0, 75.0, 120.0, 150.0, 150.0)

    # 1. 解析梯度与数值中心差分在双侧 Huber 截断外 (over>35℃, under>25℃) 严格一致
    cfg_g = MPCConfig(
        mode="scenario", pred_horizon=30, ctrl_horizon=5,
        over_huber_delta_c=35.0, under_huber_delta_c=25.0, w_low=14.0, w_high=11.0,
    )
    ctrl_g = V9ScenarioMPCController(cfg_g)
    dyn_g = build_dynamic_matrix(sr15, 30, 5)
    t_free_g = np.concatenate([np.full(15, 810.0), np.full(15, 995.0)])  # 欠温 70℃(>25) + 超温 65℃(>35)
    x_g = np.array([0.1, -0.2, 0.15, -0.1, 0.05], dtype=np.float64)
    _, _, _, zg = ctrl_g._scenario_cost_and_grad(x_g, t_free_g, np.full(30, 892.0), dyn_g, 10.0, 2.0, 24.0, 0.0)
    eps = 1e-6
    num_zg = np.zeros_like(x_g)
    for j in range(len(x_g)):
        xp, xm = x_g.copy(), x_g.copy()
        xp[j] += eps
        xm[j] -= eps
        _, zp, _, _ = ctrl_g._scenario_cost_and_grad(xp, t_free_g, np.full(30, 892.0), dyn_g, 10.0, 2.0, 24.0, 0.0)
        _, zm, _, _ = ctrl_g._scenario_cost_and_grad(xm, t_free_g, np.full(30, 892.0), dyn_g, 10.0, 2.0, 24.0, 0.0)
        num_zg[j] = (zp - zm) / (2.0 * eps)
    assert np.max(np.abs(zg - num_zg)) < 1e-4

    # 2. 对比截断前 (under_huber=0, w_low=18, w_high=6, risk_beta=0.002) vs 截断后 (双侧 Huber + 温和 CVaR)：
    #    当实测高温 (978℃) 且含跌至 750℃ 的极端低谷剧本时，截断后不再被无界二次项与 100% CVaR 劫持狂加煤
    probs = np.array([0.40, 0.10, 0.20, 0.20, 0.10], dtype=np.float64)
    plunge = np.clip(t / 0.35, 0.0, 1.0)
    free_mixed = np.vstack([
        -228.0 * plunge,                     # 极端外推跌至 750℃
        -75.0 * plunge,                      # 温和回落至 903℃
        -155.0 * plunge,                     # 跌至 823℃
        -165.0 * plunge,                     # 跌至 813℃
        -55.0 * plunge,                      # 维持 923℃
    ])
    c_old = V9ScenarioMPCController(
        MPCConfig(
            mode="scenario", dt_s=5.0, pred_horizon=60, move_block_seconds=blocks, du_max=0.50,
            w_low=18.0, w_high=6.0, over_huber_delta_c=20.0, under_huber_delta_c=0.0, risk_beta=0.002,
        )
    )
    c_new = V9ScenarioMPCController(
        MPCConfig(mode="scenario", dt_s=5.0, pred_horizon=60, move_block_seconds=blocks, du_max=0.50)
    )
    u_old, _ = c_old.compute_action(978.0, 9.60, sp15, sr15, free_mixed, probs, u_min_tph=9.5, u_max_tph=12.5)
    u_new, info_new = c_new.compute_action(978.0, 9.60, sp15, sr15, free_mixed, probs, u_min_tph=9.5, u_max_tph=12.5)
    assert info_new["opt_ok"]
    assert (u_old - 9.60) > 0.20, f"对照组无欠温截断应被 750℃ 剧本劫持狂加煤, got du={u_old - 9.60:.4f}"
    assert (u_new - 9.60) < (u_old - 9.60) - 0.15, f"双侧 Huber 截断应显著压制高温误加煤, old={u_old:.4f}, new={u_new:.4f}"

    # 3. 手动超界初态 (1.0 < mv_low=8.5, 窄走廊 [8.5, 11.5]) 在 9m 样条模式下必须严格可行、零穿墙按 du_max 拉回
    c_new.reset()
    u_rec, info_rec = c_new.compute_action(
        1022.0, 1.0, sp15, sr15, np.zeros((5, 60)), probs, u_min_tph=8.5, u_max_tph=11.5
    )
    assert info_rec["opt_ok"]
    assert abs(u_rec - 1.5) < 1e-6, f"限外初态仍需服从硬边界契约按 du_max 拉回, got u={u_rec:.4f}"
    assert info_rec["max_bound_viol"] < 1e-5

    # 4. 验证双边优化窗 [N1=45s, N2=600s]：10~15m 远期纯尾巴尖峰不污染眼前决策，同时完整导出 15m 轨迹
    q_win = build_horizon_weights(p_len=180, dt_s=5.0, pred_start_s=45.0, horizon_decay_per_ref_step=0.03, pred_end_s=600.0)
    assert np.all(q_win[:9] == 0.0) and np.all(q_win[120:] == 0.0) and q_win[9] > 0.0 and q_win[119] > 0.0
    free_late_only = np.zeros((5, 60))
    free_late_only[:, 40:] = 90.0  # 仅 +10m~+15m 出现尖峰，前 10m 完全平稳
    c_win = V9ScenarioMPCController(
        MPCConfig(
            mode="scenario", dt_s=5.0, pred_horizon=60, pred_start_s=45.0, pred_end_s=600.0,
            move_block_seconds=(5.0, 15.0, 40.0, 60.0, 60.0), du_deadband=0.0,
        )
    )
    u_win, info_win = c_win.compute_action(900.0, 10.0, np.full(60, 900.0), sr15, free_late_only, probs, 2.0, 24.0)
    assert abs(u_win - 10.0) < 1e-6, f"超过 N2=10m 的远期尖峰不应触发眼前误动作, got du={u_win - 10.0:.4f}"
    assert len(info_win["u_plan"]) == 36 and abs(info_win["u_plan_seconds"][-1] - 180.0) < 1e-6
    assert len(info_win["t_closed_plan_p"]) == 180


def test_v10_1_adaptive_move_damping_compensates_slow_and_fast_kinetics():
    """验证 V10.1 动态矩阵增益归一化阻尼（adapt_move_damping=True）：
    1. 低温慢燃烧（tau=265s）导致动态矩阵 A 缩小时，move_gain_scale < 1.0，自动放宽 R 避免加煤保守；
    2. 高温快燃烧（tau=150s）导致动态矩阵 A 放大时，move_gain_scale > 1.0，自动增强 R 抑制超调；
    3. 默认 adapt_move_damping=False 时 move_gain_scale 恒等于 1.0，100% 兼容 V9 旧配置。
    """
    t = np.arange(1, 61, dtype=np.float64) * 15.0

    def _erlang2_sr(k: float, tau: float, dead: float) -> np.ndarray:
        x = np.maximum(0.0, t - dead) / (0.85 * tau)
        return k * (1.0 - (1.0 + x) * np.exp(-x))

    sr_slow = _erlang2_sr(15.0, 265.0, 35.0)
    sr_nom = _erlang2_sr(15.0, 200.0, 30.0)
    sr_fast = _erlang2_sr(15.0, 150.0, 25.0)

    sp = np.full(60, 900.0)
    probs = np.full(5, 0.2)
    free_cold = np.full((5, 60), -15.0)  # 欠温工况（885->870℃），未触及 du_max 饱和，清晰检验慢核不保守

    # 1. 默认关闭自适应阻尼：move_gain_scale 恒等于 1.0
    c_off = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=5.0, du_max=1.50, du_deadband=0.0, adapt_move_damping=False))
    u_off_slow, info_off_slow = c_off.compute_action(885.0, 12.0, sp, sr_slow, free_cold, probs, 2.0, 24.0)
    assert abs(info_off_slow["move_gain_scale"] - 1.0) < 1e-6

    # 2. 启用自适应阻尼：慢核 scale < 1 且加煤更果断；快核 scale > 1 且阻尼更强防过冲
    c_on_slow = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=5.0, du_max=1.50, du_deadband=0.0, adapt_move_damping=True))
    c_on_nom = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=5.0, du_max=1.50, du_deadband=0.0, adapt_move_damping=True))
    c_on_fast = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=5.0, du_max=1.50, du_deadband=0.0, adapt_move_damping=True))

    u_on_slow, info_on_slow = c_on_slow.compute_action(885.0, 12.0, sp, sr_slow, free_cold, probs, 2.0, 24.0)
    _, info_on_nom = c_on_nom.compute_action(885.0, 12.0, sp, sr_nom, free_cold, probs, 2.0, 24.0)
    u_on_fast, info_on_fast = c_on_fast.compute_action(885.0, 12.0, sp, sr_fast, free_cold, probs, 2.0, 24.0)
    c_off_fast = V9ScenarioMPCController(MPCConfig(mode="scenario", dt_s=5.0, du_max=1.50, du_deadband=0.0, adapt_move_damping=False))
    u_off_fast, _ = c_off_fast.compute_action(885.0, 12.0, sp, sr_fast, free_cold, probs, 2.0, 24.0)

    assert 0.45 <= info_on_slow["move_gain_scale"] < 0.75, f"慢核应缩小 R 比例, got {info_on_slow['move_gain_scale']}"
    assert abs(info_on_nom["move_gain_scale"] - 1.0) < 0.05, f"名义核比例应约等于 1.0, got {info_on_nom['move_gain_scale']}"
    assert 1.20 < info_on_fast["move_gain_scale"] <= 1.60, f"快核应增大 R 比例, got {info_on_fast['move_gain_scale']}"
    assert (u_on_slow - 12.0) > (u_off_slow - 12.0) + 0.02, (
        f"开启自适应阻尼后，低温慢燃烧加煤应比固定 R 更果断: on={u_on_slow-12.0:.4f}, off={u_off_slow-12.0:.4f}"
    )
    assert (u_on_fast - 12.0) < (u_off_fast - 12.0) - 0.01, (
        f"开启自适应阻尼后，高温快燃烧阻尼增强以防过冲: on={u_on_fast-12.0:.4f}, off={u_off_fast-12.0:.4f}"
    )
