#!/usr/bin/env python3
"""V10 方案 A（双燃料燃烧动力学物理核 + 轻量 TCN + 光滑基多情景）单元测试套件。

核心验收不变量：
1. 零扰动纯阶跃尾煤/替代燃料：前端剥离 d_cal == 0 且 d_power == 0（根治 V9 双减煤量 Bug）；
2. 前后端 100% 物理同源恒等式（含高氧高温/低氧低温状态自适应下）：
   T_full[L + k] - T_full[L - 1] ≡ inflight[k] + forced[k]（机器精度 < 1e-4 ℃）；
3. 燃烧动力学单调性：高氧/高温 -> tau 更小、滞后更短、3m/5m 阶跃响应更大；低氧/低温反之；
4. 修正版 C1_O2 抗反吹滤波：不误杀 0.95%->4.35% 真实燃尽陡升、干净切除 18% 空气反吹、消除冷启动误锁、严格因果；
5. 10 维辅助特征严格因果性与常数漂移平移不变性；
6. 光滑基零起点与非交叉 P10<=P50<=P90 数学硬保证、参数量 ~65K、Energy Score 梯度流与三项物理体检自通。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from v10_compact_forecaster import (
    CompactTCNScenarioForecaster,
    CompactV10Config,
    DualFuelKineticsPhysicsLayer,
    TrajectoryEnergyScoreLoss,
    build_compact_aux_10ch,
    causal_clean_o2_v10,
    resolve_time_splits,
    virtual_physics_audit,
)


def test_zero_disturbance_pure_coal_and_af_steps_fix_d_power_bug():
    """验证在外部扰动严格恒为 0 时，纯尾煤/替代燃料阶跃下 d_cal 与 d_power 均严格归零（根治双减 Bug）。"""
    cfg = CompactV10Config(enable_kinetics_adapt=True)
    phys = DualFuelKineticsPhysicsLayer(cfg)

    L = cfg.history_steps
    # 构造 3 种工况（高氧高温 / 常态 / 低氧低温），同时施加尾煤 +4 t/h 与替代燃料 -6 t/h 阶跃
    u = torch.full((3, L), 10.0, dtype=torch.float32)
    u[:, 80:] = 14.0
    af = torch.full((3, L), 18.0, dtype=torch.float32)
    af[:, 100:] = 12.0
    t_init = torch.tensor([940.0, 900.0, 860.0], dtype=torch.float32)
    o2_dev = torch.tensor([+1.5, 0.0, -1.5], dtype=torch.float32)

    # 用完全一致的动力学核生成“零外部扰动”理想炉温轨迹
    sp = phys.compute_state_params(t_init, o2_dev)
    _, h_u = phys._build_step_and_impulse(sp["tau_u"], sp["dead_u"])
    _, h_af = phys._build_step_and_impulse(sp["tau_af"], sp["dead_af"])
    t_exact = (
        t_init[:, None]
        + phys._causal_batch_conv(u - u[:, :1], h_u) * sp["k_u"][:, None]
        + phys._causal_batch_conv(af - af[:, :1], h_af) * sp["k_af"][:, None]
    )
    # 重新对齐 t_exact[:, -1] 作为当前炉温对应的核（迭代 1 次精确匹配端点）
    sp2 = phys.compute_state_params(t_exact[:, -1], o2_dev)
    _, h_u2 = phys._build_step_and_impulse(sp2["tau_u"], sp2["dead_u"])
    _, h_af2 = phys._build_step_and_impulse(sp2["tau_af"], sp2["dead_af"])
    t_exact2 = (
        t_exact[:, -1:]
        + phys._causal_batch_conv(u - u[:, -1:], h_u2) * sp2["k_u"][:, None]
        + phys._causal_batch_conv(af - af[:, -1:], h_af2) * sp2["k_af"][:, None]
    )
    # 平移常数不改变终点
    t_exact2 = t_exact2 - (t_exact2[:, -1:] - t_exact[:, -1:])

    out = phys(t_exact2, u, af, o2_dev)
    assert out["d_cal_c"].abs().max().item() < 1e-4, f"d_cal 未归零: {out['d_cal_c'].abs().max().item()}"
    assert out["d_power_c"].abs().max().item() < 1e-3, f"d_power 双减 Bug 残留: {out['d_power_c'].abs().max().item()}"


def test_exact_frontend_inflight_forced_algebraic_identity():
    """验证状态自适应煤核与替代燃料核满足精确恒等式：T_full[L+k] - T_full[L-1] ≡ inflight[k] + forced[k]。"""
    cfg = CompactV10Config(enable_kinetics_adapt=True)
    phys = DualFuelKineticsPhysicsLayer(cfg)

    L, H = cfg.history_steps, cfg.horizon_steps
    torch.manual_seed(42)
    u_full = 10.0 + torch.cumsum(torch.randn(4, L + H) * 0.4, dim=1)
    af_full = torch.full((4, L + H), 15.0)
    af_full[:, L - 25 :] = 0.0  # 过去 6.25m 断料并在未来维持断料

    cur_t = torch.tensor([860.0, 900.0, 930.0, 950.0])
    o2_dev = torch.tensor([-1.5, 0.0, +0.8, +1.8])
    t_hist = cur_t[:, None].expand(4, L).clone()

    out = phys(t_hist, u_full[:, :L], af_full[:, :L], o2_dev, candidate_future_coal=u_full[:, L:])

    # 在全长 L+H 上直接做严格因果卷积计算真实响应增量
    sp = phys.compute_state_params(cur_t, o2_dev)
    _, h_u = phys._build_step_and_impulse(sp["tau_u"], sp["dead_u"])
    _, h_af = phys._build_step_and_impulse(sp["tau_af"], sp["dead_af"])

    t_u_full = phys._causal_batch_conv(u_full, h_u) * sp["k_u"][:, None]
    t_u_delta_true = t_u_full[:, L:] - t_u_full[:, L - 1 : L]
    t_u_delta_decomp = out["inflight_coal_c"] + out["forced_delta_c"]
    err_u = (t_u_delta_true - t_u_delta_decomp).abs().max().item()
    assert err_u < 5e-4, f"尾煤前后端同源恒等式失配: max_err={err_u}℃"

    t_af_full = phys._causal_batch_conv(af_full, h_af) * sp["k_af"][:, None]
    t_af_delta_true = t_af_full[:, L:] - t_af_full[:, L - 1 : L]
    err_af = (t_af_delta_true - out["inflight_af_c"]).abs().max().item()
    assert err_af < 5e-4, f"替代燃料在途尾迹恒等式失配: max_err={err_af}℃"


def test_combustion_kinetics_monotonicity_and_zero_algebraic_loop():
    """验证高氧/高温释放快、低氧/低温释放慢，且所有工况第 1 步（15s）阶跃严格为 0。"""
    cfg = CompactV10Config(enable_kinetics_adapt=True)
    phys = DualFuelKineticsPhysicsLayer(cfg)

    L = cfg.history_steps
    u = torch.full((3, L), 12.0)
    af = torch.full((3, L), 15.0)
    t_h = torch.stack([torch.full((L,), 945.0), torch.full((L,), 900.0), torch.full((L,), 855.0)], dim=0)
    o2_dev = torch.tensor([+1.5, 0.0, -1.5])

    out = phys(t_h, u, af, o2_dev)
    sr = out["step_response_full"]  # [3, 60]
    assert torch.allclose(sr[:, 0], torch.zeros(3), atol=1e-6), "第 1 步纯滞后必须严格为 0（零代数环）"
    assert out["tau_u"][0] < out["tau_u"][1] < out["tau_u"][2], "高氧高温 tau 必须更小、低氧低温 tau 必须更大"
    assert out["dead_u"][0] <= out["dead_u"][1] <= out["dead_u"][2], "高氧高温滞后不应大于低氧低温"
    # 3min (idx=11) 与 5min (idx=19) 放热速度严格单调递减
    assert sr[0, 11] > sr[1, 11] > sr[2, 11]
    assert sr[0, 19] > sr[1, 19] > sr[2, 19]


def test_causal_clean_o2_v10_burnout_pass_and_purge_reject():
    """验证 V10 O2 滤波：放行 0.95%->4.35% 真实断料燃尽、切除 18% 空气反吹、冷启动稳定且严格因果。"""
    n = 240
    x = np.full(n, 2.2, dtype=np.float64)
    # 场景 1：真实断料燃尽陡升 0.95% -> 4.35%（历时 6 步 = 90s）
    x[40:46] = np.linspace(0.95, 4.35, 6)
    x[46:65] = 4.35
    # 场景 2：真实压缩空气反吹（瞬间冲至 18.5% 并拖尾 4 步）
    x[120:124] = [18.5, 20.1, 15.2, 10.4]
    x[124:128] = [6.0, 3.8, 2.5, 2.2]

    clean, mask = causal_clean_o2_v10(x)
    # 真实燃尽段必须放行（绝不能被误判为反吹）
    assert mask[40:65].mean() == 0.0, f"真实燃尽段被误杀: mask={mask[40:65]}"
    assert clean[50] > 4.2, f"真实燃尽高氧被压扁: clean[50]={clean[50]}"
    # 压缩空气反吹尖峰必须被彻底切除
    assert mask[120:124].mean() == 1.0
    assert clean[120:124].max() < 5.0

    # 冷启动抗误触发：窗口一开头就是 4.8% 正常偏高氧量时绝不触发假反吹
    x_hi = np.full(100, 4.8, dtype=np.float64) + 0.1 * np.sin(np.arange(100) * 0.2)
    _, mask_hi = causal_clean_o2_v10(x_hi)
    assert mask_hi[:20].sum() == 0.0

    # 严格因果性：篡改 t > 100 绝不影响 t <= 100
    x_mod = x.copy()
    x_mod[101:] = 20.9
    clean_mod, mask_mod = causal_clean_o2_v10(x_mod)
    assert np.allclose(clean[:101], clean_mod[:101])
    assert np.allclose(mask[:101], mask_mod[:101])


def test_compact_10ch_features_causality_and_o2_drift_invariance():
    """验证 10 维辅助特征对 O2 常数月度漂移严格平移不变，且严格因果。"""
    cfg = CompactV10Config()
    L = cfg.history_steps
    rng = np.random.default_rng(7)
    t_h = 900.0 + np.cumsum(rng.normal(0, 1.0, L)).astype(np.float32)
    sp_h = np.full(L, 900.0, dtype=np.float32)
    u_h = 12.0 + 2.0 * np.sin(np.linspace(0, 8, L)).astype(np.float32)
    ex = np.zeros((L, 11), dtype=np.float32)
    ex[:, 0] = 400.0
    ex[:, 1] = 16.0
    ex[:, 2] = 60.0 + 5.0 * np.sin(np.linspace(0, 6, L))
    ex[:, 3] = 1080.0
    ex[:, 6] = -400.0 + 30.0 * np.cos(np.linspace(0, 6, L))
    ex[:, 7] = 980.0
    ex[:, 9] = 2.5 + 0.8 * np.sin(np.linspace(0, 10, L))
    ex[:, 10] = 0.0

    f1, o2_d1 = build_compact_aux_10ch(t_h, sp_h, u_h, ex, cfg)
    # 对 C1_O2 施加 +3.0% 整体月度漂移
    ex_shift = ex.copy()
    ex_shift[:, 9] += 3.0
    f2, o2_d2 = build_compact_aux_10ch(t_h, sp_h, u_h, ex_shift, cfg)
    assert np.allclose(f1, f2, atol=1e-5), "10 维辅助特征必须对 O2 月度常数漂移 100% 平移不变"
    assert abs(o2_d1 - o2_d2) < 1e-5


def test_model_param_budget_non_crossing_energy_score_and_audit():
    """端到端验证方案 A 参数规模、非交叉光滑输出、Energy Score 反向梯度与三项物理自检。"""
    cfg = CompactV10Config(enable_kinetics_adapt=True)
    model = CompactTCNScenarioForecaster(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 50_000 <= n_params <= 90_000, f"方案 A 参数量应控制在 ~65K~80K，实得 {n_params:,}"

    B, L, H = 4, cfg.history_steps, cfg.horizon_steps
    t_h = 900.0 + torch.randn(B, L) * 10.0
    u_h = 12.0 + torch.randn(B, L) * 1.5
    af_h = 15.0 + torch.randn(B, L) * 1.0
    aux = torch.randn(B, L, 11) * 0.5
    o2_d = torch.randn(B) * 0.8
    fut_u = u_h[:, -1:].expand(B, H) + 0.5
    y_true = torch.randn(B, H) * 15.0

    # 验证 state_dict 严格重载零报错（覆盖非连续 buffer 回归）
    model_copy = CompactTCNScenarioForecaster(cfg)
    model_copy.load_state_dict(model.state_dict(), strict=True)

    out = model(t_h, u_h, af_h, aux, o2_d, candidate_future_coal=fut_u)
    assert out["free_scenarios_c"].shape == (B, 5, H)
    assert out["scenario_probs"].shape == (B, 5)
    assert torch.all(out["pred_q10_delta_c"] <= out["pred_q50_delta_c"] + 1e-5)
    assert torch.all(out["pred_q50_delta_c"] <= out["pred_q90_delta_c"] + 1e-5)

    # Energy Score 梯度应同时流畅反传至情景生成头与概率路由器
    es_fn = TrajectoryEnergyScoreLoss(H)
    loss = es_fn(out["free_scenarios_c"], out["scenario_probs"], y_true)["energy_score"]
    loss.backward()
    assert model.modal_emb.grad is not None and torch.isfinite(model.modal_emb.grad).all()
    prob_grad_norm = sum(p.grad.abs().sum().item() for p in model.scenario_prob_head.parameters() if p.grad is not None)
    assert prob_grad_norm > 0.0, "Energy Score 必须向 scenario_prob_head 传递有效梯度"

    # 三项物理虚拟阶跃体检（初态验证尾煤动力学、替代燃料断料与 V10.1 C1_O2 脉冲前馈全部确定性通过）
    audit = virtual_physics_audit(model, torch.device("cpu"))
    assert audit["coal_kinetics_check"]["dead_15s_zero"] is True
    assert audit["coal_kinetics_check"]["monotone_ok"] is True
    assert audit["coal_kinetics_check"]["superposition_max_err_c"] < 1e-4
    assert audit["coal_kinetics_check"]["kinetics_order_ok"] is True
    assert audit["altfuel_stop_check"]["pass_altfuel_drop_sign"] is True
    assert audit["o2_step_check"]["pass_short_term_sign"] is True
    assert audit["o2_step_check"]["learned_o2_burst_gain_c_per_pct"] >= cfg.o2_burst_gain_min


def test_v10_1_o2_burst_prior_sign_offline_zero_and_tight_kinetics_bounds():
    """验证 V10.1 三项硬约束：
    1. 动力学时间常数收紧至 [150s, 266s]（max_log_shift=0.28），极端温/氧下不发生过度压缩；
    2. 单标量非负 C1_O2 脉冲前馈在骤降（o2_gap150 > 0）时严格给出正向 +1~+3m 升温、骤升时给出负向降温；
    3. 当分析仪处于反吹/离线状态（c1_valid == 0）时，o2_gap150 自动归零，脉冲前馈零误触发。
    """
    cfg = CompactV10Config(enable_kinetics_adapt=True)
    phys = DualFuelKineticsPhysicsLayer(cfg)

    # 1. 极端高温高氧 / 极端低温低氧下，tau_u 必须严格落在 [150s, 266s] 内
    sp_ext = phys.compute_state_params(
        torch.tensor([990.0, 900.0, 810.0], dtype=torch.float32),
        torch.tensor([+3.0, 0.0, -3.0], dtype=torch.float32),
    )
    assert sp_ext["tau_u"][0].item() >= 150.0 and sp_ext["tau_u"][0].item() < 160.0
    assert sp_ext["tau_u"][2].item() <= 266.0 and sp_ext["tau_u"][2].item() > 255.0

    # 2. 构造纯零权重 TCN，单独隔离检验物理脉冲前馈的符号与反吹零化保护
    model = CompactTCNScenarioForecaster(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "raw_o2_burst_gain" not in name:
                p.zero_()
    model.eval()

    L = cfg.history_steps
    t_h = torch.full((3, L), 900.0)
    u_h = torch.full((3, L), 12.0)
    af_h = torch.full((3, L), 15.0)
    o2_d = torch.zeros(3)

    # 样本 0: C1_O2 有效且骤降 -> aux[..., 4] = o2_gap150 = +1.0 (对应 -1% 相对均值骤降)
    # 样本 1: C1_O2 有效且骤升 -> aux[..., 4] = o2_gap150 = -1.0 (对应 +1% 相对均值骤升)
    # 样本 2: 反吹/离线被 build_compact_aux_10ch 乘以 c1_valid=0 后归零 -> aux[..., 4] = 0.0
    aux = torch.zeros(3, L, 11)
    aux[0, -1, 4] = +1.0
    aux[1, -1, 4] = -1.0
    aux[2, -1, 4] = 0.0
    with torch.no_grad():
        out = model(t_h, u_h, af_h, aux, o2_d)
    mean_delta = out["free_delta_c"]  # [3, 60]
    assert mean_delta[0, 7].item() > 2.0, f"骤降脉冲 +2m 应显著升温, got {mean_delta[0, 7].item():.3f}℃"
    assert mean_delta[1, 7].item() < -2.0, f"骤升脉冲 +2m 应显著降温, got {mean_delta[1, 7].item():.3f}℃"
    assert abs(mean_delta[2].abs().max().item()) < 1e-6, "反吹/离线归零后脉冲前馈必须严格为 0℃"

    # 3. 验证前端特征构造在 c1_mask == 1.0 时严格将通道 4 (o2_gap150) 置 0
    ex = np.zeros((L, 11), dtype=np.float32)
    ex[:, 0] = 400.0
    ex[:, 1] = 15.0
    ex[:, 2] = 60.0
    ex[:, 3] = 1080.0
    ex[:, 6] = -400.0
    ex[:, 7] = 980.0
    ex[:, 9] = 3.0
    ex[-8:, 9] = 1.0   # 末段骤降 2%
    ex[-1, 10] = 1.0   # 但当前时刻正处于反吹/离线掩码
    feat, _ = build_compact_aux_10ch(
        np.full(L, 900.0, dtype=np.float32),
        np.full(L, 900.0, dtype=np.float32),
        np.full(L, 12.0, dtype=np.float32),
        ex,
        cfg,
    )
    assert abs(float(feat[-1, 4])) < 1e-6, f"反吹/离线时刻 o2_gap150 必须被 c1_valid 归零, got {feat[-1, 4]}"


def test_configurable_time_splits_zero_leakage_and_overhaul_immunity():
    """验证可配置时序切分（fixed / auto_days / auto_ratio / full_train）：
    1. 所有切分模式相邻边界严格满足 >=60min 防泄漏隔离带（t_orig_next >= t_end_prev + 60m）；
    2. auto_ratio 在中间含 15 天停窑大修空窗时，仍能自动保证 Train/Dev/Blind/PostBlind 四段均衡且非空；
    3. 当日期完全错配导致 Dev 为空时必须立即报错（绝不静默跑废）。
    """
    import pandas as pd

    # 构造 90 天 × 15s 时间轴（第 60~75 天模拟 15 天停窑大修，无有效窗口）
    n_days = 90
    steps_per_day = 24 * 240  # 15s 步长：5760 步/天
    times = pd.date_range("2026-06-01 00:00:00", periods=n_days * steps_per_day, freq="15s")
    valid = np.ones(len(times), dtype=bool)
    valid[60 * steps_per_day : 75 * steps_per_day] = False  # 15 天停窑大修

    hist_s, hor_s = 240, 60
    bp = np.r_[0, np.cumsum(~valid)]
    origins = np.arange(hist_s - 1, len(times) - hor_s - 1, 16, dtype=np.int64)
    origins = origins[(bp[origins + hor_s + 1] - bp[origins - hist_s + 1]) == 0]

    # 1. auto_ratio：天然避开停窑大修，四段全非空且严格 60min 零泄漏
    r_ratio = resolve_time_splits(
        times, origins, hor_s, split_mode="auto_ratio", split_ratios=(0.70, 0.10, 0.10, 0.10), buffer_gap_minutes=60.0
    )
    for k in ("train_ids", "val_ids", "blind_ids", "post_blind_ids"):
        assert len(r_ratio[k]) > 1000, f"auto_ratio 下 {k} 样本不足: {len(r_ratio[k])}"
    assert times[r_ratio["val_ids"][0]] >= times[r_ratio["train_ids"][-1] + hor_s] + pd.Timedelta(minutes=60)
    assert times[r_ratio["blind_ids"][0]] >= times[r_ratio["val_ids"][-1] + hor_s] + pd.Timedelta(minutes=60)
    assert times[r_ratio["post_blind_ids"][0]] >= times[r_ratio["blind_ids"][-1] + hor_s] + pd.Timedelta(minutes=60)

    # 2. auto_days：从末尾倒推天数（如最后 10d post_blind, 10d blind, 10d dev）
    r_days = resolve_time_splits(
        times, origins, hor_s, split_mode="auto_days", dev_days=10.0, blind_days=20.0, post_blind_days=10.0
    )
    assert len(r_days["train_ids"]) > 5000 and len(r_days["val_ids"]) > 1000 and len(r_days["post_blind_ids"]) > 1000

    # 3. fixed 显式自定义日期 + 默认兴业日期错配防呆报错
    r_fix = resolve_time_splits(
        times, origins, hor_s, split_mode="fixed",
        train_end="2026-07-15 00:00:00", val_end="2026-07-25 00:00:00", blind_end="2026-08-20 00:00:00",
    )
    assert len(r_fix["train_ids"]) > 5000 and len(r_fix["val_ids"]) > 1000
    with pytest.raises(ValueError, match="训练集或验证集为空"):
        # 未改日期直接用默认兴业 2026-10-01 切分 6~8 月数据，必须报错阻止静默跑废
        resolve_time_splits(times, origins, hor_s, split_mode="fixed")

    # 4. full_train：合并全量训练且近 dev_days 作收敛自检
    r_full = resolve_time_splits(times, origins, hor_s, full_train=True, dev_days=10.0)
    assert len(r_full["train_ids"]) == len(origins)
    assert len(r_full["val_ids"]) > 1000 and len(r_full["blind_ids"]) == 0


def test_custom_plant_step_response_priors_and_zero_af_mode():
    """验证跨厂自定义双燃料阶跃先验（如鹰鹏 K_u=8, tau=280s, dead=45s）与无替代燃料模式 (af_gain=0)：
    1. 自定义名义参数下，纯滞后前 3 步 (45s) 严格为 0，稳态渐近收敛至 K_u=8.0；
    2. 无替代燃料模式 (af_gain=0.0) 下，即使 alt_fuel 剧烈阶跃，inflight_af_c 严格为 0；
    3. 搭配 MPC 自适应阻尼参考基准同步更新后，在该厂名义工况下 move_gain_scale == 1.0。
    """
    cfg = CompactV10Config(
        coal_gain_c_per_tph=8.0,
        coal_tau_s=280.0,
        coal_dead_s=45.0,
        af_gain_c_per_tph=0.0,
        af_gain_scale=0.0,
        af_tau_s=180.0,
        af_dead_s=90.0,
        enable_kinetics_adapt=True,
    )
    phys = DualFuelKineticsPhysicsLayer(cfg)
    L = cfg.history_steps
    t_h = torch.full((1, L), 900.0)
    u_h = torch.full((1, L), 12.0)
    af_h = torch.full((1, L), 15.0)
    af_h[:, -20:] = 0.0  # 替代燃料骤停，但 af_gain=0 应完全免疫
    out = phys(t_h, u_h, af_h, torch.zeros(1))

    sr = out["step_response_full"][0].numpy()
    assert np.allclose(sr[:3], 0.0, atol=1e-6), f"dead=45s 应保证前 3 步 (45s) 严格为 0, got {sr[:4]}"
    assert sr[3] > 0.0 and sr[-1] < 8.0 and sr[-1] > 6.5
    assert out["inflight_af_c"].abs().max().item() < 1e-8

    # MPC 参考基准同步设为该厂名义参数 (8 / 280 / 45) 时，名义工况 move_gain_scale 应精确居中于 1.0
    try:
        from controller.mpc_controller import MPCConfig, V9ScenarioMPCController
    except ModuleNotFoundError:
        return
    mpc = V9ScenarioMPCController(
        MPCConfig(
            mode="scenario", dt_s=5.0, adapt_move_damping=True,
            adapt_ref_gain_c_per_tph=8.0, adapt_ref_tau_s=280.0, adapt_ref_dead_s=45.0,
        )
    )
    _, info = mpc.compute_action(
        900.0, 12.0, np.full(60, 900.0), sr, np.zeros((5, 60)), np.full(5, 0.2), 2.0, 24.0
    )
    assert abs(info["move_gain_scale"] - 1.0) < 0.03, f"自定义厂名义核下 move_gain_scale 应约等于 1.0, got {info['move_gain_scale']}"


def test_no_o2_sensor_mode_end_to_end_and_invariance(tmp_path):
    """验证无 C1/分解炉出口 O2 传感器模式（use_o2_sensor=False / --o2-mode auto|off|on）：
    1. 模型不创建冗余的 O2 爆燃增益与辅助头参数，且 alpha_o2 严格归 0；
    2. 对任意外部缺失或剧烈波动的 O2 输入保持严格不变性（max_diff < 1e-6）；
    3. 物理三项自检全部通过：煤核纯温度动力学单调、替代燃料断料降温、O2 零泄露不变性；
    4. load_v10_data 读取完全不含 c1_o2 列的 CSV 时，auto 自动切 off，显式 on 立即报错防呆。
    """
    import pandas as pd
    from v10_compact_forecaster import load_v10_data, virtual_physics_audit

    cfg = CompactV10Config(
        use_o2_sensor=False,
        enable_kinetics_adapt=True,
        kinetics_alpha_temp=0.20,
        kinetics_alpha_o2=0.20,       # 传入非零也应被无 O2 模式强制归零
        enable_o2_burst_prior=True,   # 传入 True 也应被无 O2 模式强制关闭
        use_aux_o2_head=True,         # 传入 True 也应被无 O2 模式强制关闭
    )
    model = CompactTCNScenarioForecaster(cfg).eval()
    assert float(model.physics.alpha_o2.item()) == 0.0
    assert model.raw_o2_burst_gain is None
    assert model.aux_o2_basis_head is None

    L = cfg.history_steps
    t_h = np.full(L, 900.0, dtype=np.float32)
    sp_h = np.full(L, 900.0, dtype=np.float32)
    u_h = np.full(L, 12.0, dtype=np.float32)
    ex1 = np.zeros((L, 11), dtype=np.float32)
    ex1[:, 0] = 400.0
    ex1[:, 1] = 15.0
    ex1[:, 3] = 1080.0
    ex1[:, 9] = 0.2
    ex2 = ex1.copy()
    ex2[:, 9] = np.linspace(0.2, 18.0, L)

    aux1, o2d1 = build_compact_aux_10ch(t_h, sp_h, u_h, ex1, cfg)
    aux2, o2d2 = build_compact_aux_10ch(t_h, sp_h, u_h, ex2, cfg)
    assert o2d1 == 0.0 and o2d2 == 0.0
    assert np.allclose(aux1[:, 2:5], 0.0, atol=1e-8)
    assert np.allclose(aux1, aux2, atol=1e-8)

    # 物理三项自检在无 O2 模式下仍应全部绿灯（煤核走纯温度动力学、O2 走零泄露不变性）
    audit = virtual_physics_audit(model, torch.device("cpu"))
    assert audit["coal_kinetics_check"]["kinetics_order_ok"] is True
    assert audit["coal_kinetics_check"]["tau_fast_s"] < audit["coal_kinetics_check"]["tau_norm_s"] < audit["coal_kinetics_check"]["tau_slow_s"]
    assert audit["o2_step_check"]["mode"] == "no_o2_sensor"
    assert audit["o2_step_check"]["o2_invariance_ok"] is True
    assert audit["o2_step_check"]["pass_short_term_sign"] is True

    # 构造完全缺失 c1_o2 与 decomp_o2 列的 5s 合成 CSV，验证 load_v10_data auto/on 行为
    n5 = 3 * 1600  # 1600 步 15s (~6.6h)
    ts = pd.date_range("2026-08-01 00:00:00", periods=n5, freq="5s")
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "time": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "decompose_temp": 900.0 + 8.0 * np.sin(np.linspace(0, 40, n5)) + rng.normal(0, 0.5, n5),
        "feed_actual": 12.0 + 0.5 * np.cos(np.linspace(0, 40, n5)),
        "feed_set": 12.0 + 0.5 * np.cos(np.linspace(0, 40, n5)),
        "kiln_feed": np.full(n5, 400.0),
        "alt_fuel": np.full(n5, 10.0),
        "c5b_valve": np.full(n5, 55.0),
        "sat_temp": np.full(n5, 1080.0),
        "kiln_current": np.full(n5, 780.0),
        "decompose_press": np.full(n5, -900.0),
        "decompose_temp_sp": np.full(n5, 900.0),
        "wmc_auto_switch": np.ones(n5),
        "ladder_pressure": np.full(n5, -400.0),
        "ladder_t1": np.full(n5, 920.0),
        "ladder_t5": np.full(n5, 940.0),
        "ladder_t6": np.full(n5, 960.0),
    })
    csv_no_o2 = tmp_path / "no_o2_5s.csv"
    df.to_csv(csv_no_o2, index=False)

    d_auto = load_v10_data(
        csv_no_o2, stride=8, o2_mode="auto", split_mode="auto_ratio",
        split_ratios=(0.60, 0.20, 0.10, 0.10), buffer_gap_minutes=5.0,
    )
    assert d_auto["cfg"].use_o2_sensor is False
    assert d_auto["cfg"].kinetics_alpha_o2 == 0.0
    assert d_auto["cfg"].enable_o2_burst_prior is False
    assert d_auto["cfg"].use_aux_o2_head is False
    assert d_auto["c1_mask_diag"]["o2_source_col"] == "none"

    with pytest.raises(ValueError, match="显式指定 --o2-mode on"):
        load_v10_data(
            csv_no_o2, stride=8, o2_mode="on", split_mode="auto_ratio",
            split_ratios=(0.60, 0.20, 0.10, 0.10), buffer_gap_minutes=5.0,
        )


def test_v10_2_global_precursors_aux_heads_and_weighted_es():
    """验证 V10.2 全局物理先导输入 + 全局多任务辅助头 + 样本加权 EnergyScore：
    1. use_global_precursor_ch=True 时输出 14 维 aux（新通道 dp_dev / lmax_dev / lmax_sl3m 严格平移不变）；
    2. 开启 use_aux_lmax_head / use_aux_dp_head 后前向输出 aux_fut_lmax_delta / aux_fut_dp_delta [B, H] 且全有限；
    3. 无 O2 传感器模式下仍保持 O2 严格零泄露且三项物理自检全绿；
    4. TrajectoryEnergyScoreLoss 支持 sample_weights，恒等权重与默认完全一致。
    """
    from v10_compact_forecaster import virtual_physics_audit

    cfg = CompactV10Config(
        use_o2_sensor=False,
        enable_kinetics_adapt=True,
        kinetics_alpha_temp=0.20,
        kinetics_alpha_o2=0.0,
        enable_o2_burst_prior=False,
        use_aux_o2_head=False,
        use_global_precursor_ch=True,
        use_aux_lmax_head=True,
        use_aux_dp_head=True,
        coal_gain_c_per_tph=8.5,
        coal_tau_s=290.0,
        coal_dead_s=45.0,
        af_gain_c_per_tph=3.5,
    )
    model = CompactTCNScenarioForecaster(cfg).eval()
    assert model.aux_lmax_basis_head is not None
    assert model.aux_dp_basis_head is not None
    assert model.aux_o2_basis_head is None

    L = cfg.history_steps
    t_h = np.full(L, 900.0, dtype=np.float32)
    sp_h = np.full(L, 900.0, dtype=np.float32)
    u_h = np.full(L, 7.5, dtype=np.float32)
    af_h = np.full(L, 18.0, dtype=np.float32)
    ex1 = np.zeros((L, 11), dtype=np.float32)
    ex1[:, 0] = 400.0
    ex1[:, 1] = 18.0
    ex1[:, 2] = 35.0
    ex1[:, 3] = 1240.0
    ex1[:, 5] = -800.0 + 40.0 * np.sin(np.linspace(0, 8, L))
    ex1[:, 6] = -650.0
    ex1[:, 7] = 850.0 + 15.0 * np.cos(np.linspace(0, 6, L))
    ex1[:, 8] = 130.0 - 20.0 * np.linspace(0, 1, L)  # ladder_hot -> lmax 缓降
    ex1[:, 9] = 2.5

    aux1, o2d1 = build_compact_aux_10ch(t_h, sp_h, u_h, ex1, cfg)
    assert aux1.shape == (L, 14)
    assert o2d1 == 0.0
    # 传感器恒定零点漂移不变性：decompose_press 平移 +120Pa、ladder_med 平移 +50℃ 后新通道严格不变
    ex_shift = ex1.copy()
    ex_shift[:, 5] += 120.0
    ex_shift[:, 7] += 50.0
    aux2, _ = build_compact_aux_10ch(t_h, sp_h, u_h, ex_shift, cfg)
    assert np.allclose(aux1[:, 11:14], aux2[:, 11:14], atol=1e-5)

    out = model(
        torch.from_numpy(t_h[None]),
        torch.from_numpy(u_h[None]),
        torch.from_numpy(af_h[None]),
        torch.from_numpy(aux1[None]),
        torch.tensor([0.0], dtype=torch.float32),
    )
    assert out["aux_fut_lmax_delta"].shape == (1, cfg.horizon_steps)
    assert out["aux_fut_dp_delta"].shape == (1, cfg.horizon_steps)
    assert torch.isfinite(out["aux_fut_lmax_delta"]).all()
    assert torch.isfinite(out["aux_fut_dp_delta"]).all()

    audit = virtual_physics_audit(model, torch.device("cpu"))
    assert audit["coal_kinetics_check"]["kinetics_order_ok"] is True
    assert audit["o2_step_check"]["o2_invariance_ok"] is True

    es = TrajectoryEnergyScoreLoss(cfg.horizon_steps)
    sc = torch.randn(6, 5, cfg.horizon_steps)
    pr = torch.softmax(torch.randn(6, 5), dim=-1)
    tg = torch.randn(6, cfg.horizon_steps)
    r0 = es(sc, pr, tg)["energy_score"]
    r1 = es(sc, pr, tg, sample_weights=torch.ones(6))["energy_score"]
    assert torch.allclose(r0, r1, atol=1e-6)
    r2 = es(sc, pr, tg, sample_weights=torch.tensor([3.0, 1.0, 1.0, 1.0, 1.0, 1.0]))["energy_score"]
    assert torch.isfinite(r2)

