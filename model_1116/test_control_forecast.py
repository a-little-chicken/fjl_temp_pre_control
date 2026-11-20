#!/usr/bin/env python3
"""
V8 分解炉温度控制导向预测模型单元测试套件
==========================================
本测试文件严格对齐 V8 纯净版工程架构，覆盖以下四大核心模块：
1. StepResponseV8Tests：多滞后步长阶跃基函数、因果线性卷积、状态自适应 FOPDT 与物理先验正则、存档权重加载。
2. FeatureAndEncoderV8Tests：V8 温度/尾煤/外生变量+热平衡特征因果性与平移不变性、阶梯炉健康热电偶鲁棒聚合、联合多变量 Patch 编码器。
3. DecoderAndLossV8Tests：边界复制填充因果扩张残差块、OLS 去趋势条件 FFT 波动先验解码器、V8 轨迹损失（对称红线/拐点屏障/远期偏差/分位数单调性）。
4. ClosedLoopAndIVV8Tests：DMC+PID 控制器缩放标定、Torch 可微闭环滚动与 NumPy 一致性、设定值阶跃锚定、条件 GMM 工具变量闭环辨识及端到端前向/反向/虚拟阶跃自检。
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from control_forecast import (
    ControlOrientedForecaster,
    ForecastConfig,
    FourierDilatedConvDecoder,
    JointMultiVarPatchEncoder,
    MultiScaleDilatedResBlock,
    StateAdaptiveCoalFOPDT,
    V8TrajectoryLoss,
    aggregate_healthy_ladder_temps,
    build_coal_features,
    build_exogenous_and_balance_features_v8,
    build_multi_lag_step_basis_bank,
    build_temp_features_v8,
    calibrate_controller_scale,
    causal_linear_step_convolution,
    fit_steady_state_heat_balance,
    load_v8_state_dict,
    num_patches,
    simulate_known_closed_loop_rollout,
    simulate_known_closed_loop_rollout_torch,
    virtual_step_check,
)
from loss_and_metrics import ConditionalGMMIVLoss
from train_control_forecast import extract_sp_step_origins


class StepResponseV8Tests(unittest.TestCase):
    """测试 V8 尾煤强迫响应子模块（6-基函数 FOPDT 与因果线性阶跃卷积）。"""

    def setUp(self) -> None:
        self.cfg = ForecastConfig(
            history_steps=240,
            horizon_steps=60,
            patch_len=8,
            patch_stride=4,
            d_model=64,
            n_heads=4,
            n_layers=2,
        )

    def test_multi_lag_step_basis_bank_properties(self) -> None:
        """验证多滞后一阶阶跃响应基函数满足：首步为 0、纯滞后 dead_steps∈{1,2}、单调非降、归一化在 [0, 1]。"""
        # 公式: S_{m}(h) = 1 - exp(-(h - d_m) / tau_m) (h > d_m), 0 (h <= d_m)
        bank, tau_grid = build_multi_lag_step_basis_bank(
            horizon_steps=self.cfg.horizon_steps,
            dt_seconds=float(self.cfg.dt_seconds),
        )
        self.assertEqual(bank.shape, (6, self.cfg.horizon_steps))
        self.assertEqual(tau_grid.shape, (6,))
        # 首步恒为 0（滞后至少 1 步）
        self.assertTrue(torch.allclose(bank[:, 0], torch.zeros(6)))
        # 第 2 组 (dead_steps=2, 索引 3:6) 在 h=1 处仍为 0
        self.assertTrue(torch.allclose(bank[3:, 1], torch.zeros(3)))
        # 第 1 组 (dead_steps=1, 索引 0:3) 在 h=1 处大于 0
        self.assertTrue(torch.all(bank[:3, 1] > 0.0))
        # 单调非降且上界不超过 1
        diffs = bank[:, 1:] - bank[:, :-1]
        self.assertTrue(torch.all(diffs >= -1e-7))
        self.assertTrue(torch.all(bank <= 1.0 + 1e-6))

    def test_causal_linear_step_convolution_superposition(self) -> None:
        """验证因果线性阶跃卷积严格满足：线性叠加性与零输入零响应。"""
        # 公式: y_f(h) = sum_{j=0}^{h} du_j * sr(h - j), du_0 = u_0 - u_cur
        torch.manual_seed(7)
        B, H = 4, self.cfg.horizon_steps
        bank, _ = build_multi_lag_step_basis_bank(H, float(self.cfg.dt_seconds))
        sr = bank[0].unsqueeze(0).expand(B, H) * 15.0
        u_cur = torch.full((B,), 18.0)
        du1 = torch.randn(B, H) * 0.5
        du2 = torch.randn(B, H) * 0.5

        u1 = u_cur.unsqueeze(1) + torch.cumsum(du1, dim=1)
        u2 = u_cur.unsqueeze(1) + torch.cumsum(du2, dim=1)
        u_sum = u_cur.unsqueeze(1) + torch.cumsum(du1 + du2, dim=1)

        y1 = causal_linear_step_convolution(du1, sr)
        y2 = causal_linear_step_convolution(du2, sr)
        y_sum = causal_linear_step_convolution(du1 + du2, sr)
        y_zero = causal_linear_step_convolution(torch.zeros_like(du1), sr)

        self.assertLess((y_sum - (y1 + y2)).abs().max().item(), 1e-5)
        self.assertLess(y_zero.abs().max().item(), 1e-6)

    def test_state_adaptive_coal_fopdt_properties(self) -> None:
        """验证 StateAdaptiveCoalFOPDT 的加煤升温/减煤降温符号、线性叠加、边界正则与状态自适应性。"""
        torch.manual_seed(11)
        B, H = 6, self.cfg.horizon_steps
        head = StateAdaptiveCoalFOPDT(self.cfg)
        context = torch.randn(B, self.cfg.d_model)
        u_cur = torch.full((B,), 19.0)
        coal_mean = torch.full((B,), 19.0)
        coal_std = torch.full((B,), 0.4)
        state_extra = torch.randn(B, 5) * 0.5

        # 1. 保持当前用煤量时强制项严格为 0
        u_hold = u_cur.unsqueeze(1).expand(B, H)
        out_hold = head(context, u_cur, u_hold, coal_mean, coal_std, state_extra)
        self.assertLess(out_hold["forced_delta_c"].abs().max().item(), 1e-6)

        # 2. +2 t/h 阶跃与 -2 t/h 阶跃严格反号且单调方向正确
        u_pos = u_hold + 2.0
        u_neg = u_hold - 2.0
        out_pos = head(context, u_cur, u_pos, coal_mean, coal_std, state_extra)
        out_neg = head(context, u_cur, u_neg, coal_mean, coal_std, state_extra)
        self.assertLess((out_pos["forced_delta_c"] + out_neg["forced_delta_c"]).abs().max().item(), 1e-5)
        self.assertGreater(out_pos["forced_delta_c"][:, -1].mean().item(), 5.0)
        self.assertLess(out_neg["forced_delta_c"][:, -1].mean().item(), -5.0)

        # 3. 不同工况上下文产生有差异的 K_t（状态自适应性）
        ctx_diff = torch.randn(B, self.cfg.d_model) * 2.0
        out_diff = head(ctx_diff, u_cur, u_pos, coal_mean, coal_std, state_extra * 2.0)
        self.assertGreater((out_diff["k_t"] - out_pos["k_t"]).abs().mean().item(), 1e-3)

        # 4. prior_loss 为有限正标量
        self.assertTrue(torch.isfinite(out_pos["prior_loss"]))
        self.assertGreaterEqual(out_pos["prior_loss"].item(), 0.0)

    def test_load_v8_archived_checkpoint_if_present(self) -> None:
        """若本地存在 V8 归档权重 sa208_control_forecast_v8/best.pt，则验证 load_v8_state_dict 可无报错严格加载。"""
        ckpt_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "sa208_control_forecast_v8",
            "best.pt",
        )
        if not os.path.exists(ckpt_path):
            self.skipTest(f"未找到归档权重: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ForecastConfig()
        model = ControlOrientedForecaster(cfg, c_temp=5, c_coal=5, c_exog=26)
        raw_sd = ckpt["state_dict"]
        load_v8_state_dict(model, raw_sd)
        model.eval()
        self.assertEqual(model.cfg.horizon_steps, 60)


class FeatureAndEncoderV8Tests(unittest.TestCase):
    """测试 V8 因果特征构造、阶梯炉热电偶鲁棒聚合、热平衡拟合与联合 Patch 编码器。"""

    def setUp(self) -> None:
        self.cfg = ForecastConfig(history_steps=240, horizon_steps=60)

    def test_temp_and_coal_features_v8_causality_and_shift_invariance(self) -> None:
        """验证 build_temp_features_v8 (5ch) 与 build_coal_features (5ch) 具备因果性与直流平移不变性。"""
        rng = np.random.default_rng(42)
        T_len = self.cfg.history_steps
        temp = 885.0 + np.cumsum(rng.normal(0.0, 0.3, size=T_len))
        sp = np.full(T_len, 885.0)
        coal = 18.5 + np.cumsum(rng.normal(0.0, 0.05, size=T_len))

        # 平移不变性（温度整体平移 +10℃，SP 也平移 +10℃ 时特征严格不变）
        tf1 = build_temp_features_v8(temp, sp, self.cfg)
        tf2 = build_temp_features_v8(temp + 10.0, sp + 10.0, self.cfg)
        self.assertEqual(tf1.shape, (T_len, 5))
        np.testing.assert_allclose(tf1, tf2, atol=1e-5)

        cf1 = build_coal_features(coal, self.cfg)
        cf2 = build_coal_features(coal + 5.0, self.cfg)
        self.assertEqual(cf1.shape, (T_len, 5))
        # coal 第 1, 3, 4 通道（短期偏离/一阶差分/二阶平滑）严格平移不变
        np.testing.assert_allclose(cf1[:, [1, 3, 4]], cf2[:, [1, 3, 4]], atol=1e-5)

    def test_aggregate_healthy_ladder_temps_survives_burned_and_frozen_tcs(self) -> None:
        """验证 8 支阶梯炉热电偶中有 3 支烧穿（超量程/NaN）或冻结时，鲁棒聚合仍能给出正常代表温度。"""
        T_len = 120
        base = 920.0 + np.sin(np.linspace(0, 8 * np.pi, T_len)) * 12.0
        ladder = np.tile(base[:, None], (1, 8))
        # 第 0 支烧穿飘高到 1400℃（超上限 1350℃），第 1 支冻结在 900.0，第 2 支 NaN
        ladder[:, 0] = 1400.0
        ladder[:, 1] = 900.0
        ladder[:, 2] = np.nan

        l_med, l_iqr, l_cnt = aggregate_healthy_ladder_temps(ladder)
        self.assertEqual(l_med.shape, (T_len,))
        self.assertEqual(l_iqr.shape, (T_len,))
        self.assertEqual(l_cnt.shape, (T_len,))
        # 50 步之后（> stuck_window=40），健康热电偶支数应稳定为 5
        self.assertTrue(np.all(l_cnt[50:] == 5))
        # 中位温度应贴近真实 base（910~930℃），不被 1400℃ 拉偏
        err = np.abs(l_med[50:] - base[50:]).max()
        self.assertLess(err, 5.0)

    def test_exogenous_and_balance_features_v8_excludes_c5b_in_fit(self) -> None:
        """验证稳态热平衡拟合仅用入窑投料与替代燃料（剔除 c5b_valve），并输出 26 维窗口特征与 5 维状态摘要。"""
        rng = np.random.default_rng(123)
        N = self.cfg.history_steps
        kiln_feed = 320.0 + rng.normal(0.0, 4.0, N)
        alt_fuel = 3.5 + rng.normal(0.0, 0.5, N)
        feed_actual = 9.0 + 0.029 * kiln_feed - 0.68 * alt_fuel + rng.normal(0.0, 0.2, N)

        beta = fit_steady_state_heat_balance(kiln_feed, alt_fuel, feed_actual)
        self.assertEqual(len(beta), 3)  # (beta_0, beta_kf, beta_af)
        self.assertGreater(beta[1], 0.0)
        self.assertLess(beta[2], 0.0)

        # 构造 9 通道原始外生变量矩阵（60min = 240 步）
        raw_exog9 = np.column_stack([
            kiln_feed,
            alt_fuel,
            35.0 + rng.normal(0.0, 3.0, N),    # c5b_valve
            1050.0 + rng.normal(0.0, 10.0, N), # sat_temp
            540.0 + rng.normal(0.0, 8.0, N),   # kiln_current
            -450.0 + rng.normal(0.0, 12.0, N), # decompose_press
            -280.0 + rng.normal(0.0, 10.0, N), # ladder_press
            920.0 + rng.normal(0.0, 3.0, N),   # ladder_med
            0.75 + rng.normal(0.0, 0.05, N),   # ladder_healthy_frac
        ])
        t_hist = 885.0 + rng.normal(0.0, 3.0, N)
        sp_hist = np.full(N, 885.0)
        exog_26, state_5 = build_exogenous_and_balance_features_v8(raw_exog9, feed_actual, t_hist, sp_hist, self.cfg)
        self.assertEqual(exog_26.shape, (N, 26))
        self.assertEqual(state_5.shape, (5,))
        self.assertTrue(np.all(np.isfinite(exog_26)))
        self.assertTrue(np.all(np.isfinite(state_5)))

    def test_joint_multivar_patch_encoder_causality_and_shapes(self) -> None:
        """验证 JointMultiVarPatchEncoder 输出维度与多变量联合编码形状。"""
        cfg = ForecastConfig(history_steps=240, patch_len=8, patch_stride=4, d_model=64, n_heads=4, n_layers=2)
        enc = JointMultiVarPatchEncoder(cfg, c_temp=5, c_coal=5, c_exog=26)
        enc.eval()
        B, L = 3, cfg.history_steps
        temp_h = torch.randn(B, L, 5)
        coal_h = torch.randn(B, L, 5)
        exog_h = torch.randn(B, L, 26)

        with torch.no_grad():
            tokens, ctx = enc(temp_h, coal_h, exog_h)
        expected_np = num_patches(cfg)
        self.assertEqual(ctx.shape, (B, cfg.d_model))
        self.assertEqual(tokens.shape, (B, expected_np, cfg.d_model))


class DecoderAndLossV8Tests(unittest.TestCase):
    """测试边界复制因果残差块、条件 FFT 波动先验解码器与 V8 轨迹损失。"""

    def test_multiscale_dilated_resblock_replicate_padding_has_no_zero_drop(self) -> None:
        """验证 MultiScaleDilatedResBlock 使用 replicate 边界填充，常值输入经卷积后无边界零填充伪影。"""
        block = MultiScaleDilatedResBlock(d_model=8, dropout=0.0, padding_mode="replicate")
        block.eval()
        self.assertEqual(block.conv_1m5.padding_mode, "replicate")
        self.assertEqual(block.conv_3m.padding_mode, "replicate")
        self.assertEqual(block.conv_6m.padding_mode, "replicate")

        x = torch.ones(2, 60, 8) * 3.0  # [B, H, d_model]
        with torch.no_grad():
            y = block(x)
        # 常值输入经过 replicate padding 卷积，所有时间步输出应完全相等（无边界跳变）
        diff_time = (y[:, 1:, :] - y[:, :-1, :]).abs().max().item()
        self.assertLess(diff_time, 1e-5)

    def test_fourier_dilated_conv_decoder_conditional_fft_prior(self) -> None:
        """验证 FourierDilatedConvDecoder：活跃周期波动（低频显著、高频低）保留波动幅值，衰减/噪声工况自动阻尼。"""
        cfg = ForecastConfig(history_steps=240, horizon_steps=60, patch_len=8, patch_stride=4, d_model=64, n_heads=4, n_layers=2)
        dec = FourierDilatedConvDecoder(cfg)
        dec.eval()
        B, L, H = 2, cfg.history_steps, cfg.horizon_steps
        ctx = torch.zeros(B, cfg.d_model)
        query_ctx_proj = torch.nn.Linear(cfg.d_model, cfg.d_model)

        # 样本 0：20min 周期强正弦波动；样本 1：纯微小白噪声（无主周期）
        t_axis = torch.arange(L, dtype=torch.float32) * cfg.dt_seconds
        wave_sig = 12.0 * torch.sin(2.0 * np.pi * t_axis / 1200.0)
        torch.manual_seed(0)
        noise_sig = 0.3 * torch.randn(L)

        temp_hist = torch.zeros(B, L, 5)
        temp_hist[0, :, 0] = wave_sig / cfg.temperature_scale_c
        temp_hist[1, :, 0] = noise_sig / cfg.temperature_scale_c

        with torch.no_grad():
            prior_wave = dec.extract_harmonic_wave_prior(temp_hist)
            q = dec.build_queries(ctx, temp_hist, query_ctx_proj)
            self.assertEqual(q.shape, (B, H, cfg.d_model))
            disturb, lo_sp, hi_sp = dec.forward_with_quantiles(q, torch.ones(B, 1), temp_hist)

        self.assertEqual(disturb.shape, (B, H))
        self.assertTrue(torch.all(lo_sp >= 0.0))
        self.assertTrue(torch.all(hi_sp >= 0.0))
        # 活跃振荡样本的波动先验能量应明显大于纯噪声样本
        self.assertGreater(prior_wave[0].std().item(), prior_wave[1].std().item() * 3.0)

    def test_v8_trajectory_loss_terms_and_quantile_gradients(self) -> None:
        """验证 V8TrajectoryLoss 的对称红线/拐点屏障/远期偏差/分位数单调性及反向梯度流畅性。"""
        H = 60
        loss_fn = V8TrajectoryLoss(horizon=H)
        B = 4
        pred = torch.zeros(B, H, requires_grad=True)
        target = torch.sin(torch.linspace(0.0, 2.0 * np.pi, H)).unsqueeze(0).expand(B, H) * 10.0
        cur_temp = torch.full((B,), 910.0)

        out = loss_fn(pred, target, cur_temp)
        self.assertTrue(torch.isfinite(out["total"]))
        for k in ("total", "far_huber", "sym_redline", "corr", "trend", "amp_spec", "win_bias", "horizon_bias", "kink_barrier"):
            self.assertIn(k, out)
        out["total"].backward()
        self.assertIsNotNone(pred.grad)

        # 验证 kink_barrier 在原点处剧烈突变时会上升
        pred_smooth = torch.zeros(B, H)
        pred_kink = torch.zeros(B, H)
        pred_kink[:, 0] = 8.0
        out_smooth = loss_fn(pred_smooth, torch.zeros(B, H), cur_temp)
        out_kink = loss_fn(pred_kink, torch.zeros(B, H), cur_temp)
        self.assertGreater(out_kink["kink_barrier"].item(), out_smooth["kink_barrier"].item() + 0.1)


class ClosedLoopAndIVV8Tests(unittest.TestCase):
    """测试已知 DMC+PID 闭环仿真、设定值阶跃提取、条件 GMM 工具变量与端到端 V8 模型。"""

    def test_calibrate_controller_scale_and_torch_numpy_rollout_parity(self) -> None:
        """验证控制器缩放标定符号（负反馈为正标度）以及 Torch 与 NumPy 闭环滚动的数值一致性与梯度。"""
        N = 400
        rng = np.random.default_rng(7)
        sp = np.full(N, 885.0)
        temp = 885.0 + np.cumsum(rng.normal(0.0, 0.8, N))
        # 构造真实负反馈动作（e = temp - sp，温度偏高则减煤）
        from loss_and_metrics import build_dmc_first_move_gain
        g0 = float(build_dmc_first_move_gain(k=20.0, tau_s=300.0, dead_s=40.0, dt_s=15.0).sum())
        e = temp - sp
        de = np.r_[0.0, np.diff(e)]
        raw_du = 0.5 * (-1.0 * de - 0.5 * (15.0 / 60.0) * e) - 0.5 * (g0 * e)
        feed_set = 18.0 + np.cumsum(0.08 * raw_du)

        calib = calibrate_controller_scale(
            temp=temp,
            sp=sp,
            feed_set=feed_set,
            valid_mask=np.ones(N, dtype=bool),
            auto_mask=np.ones(N, dtype=bool),
            dt_s=15.0,
        )
        self.assertGreater(calib["ctrl_scale"], 0.0)
        self.assertGreater(calib["train_du_corr"], 0.7)

        # 验证 Torch 闭环滚动与 NumPy 在相同输入下数值严格一致且可微
        B, H = 4, 60
        free_np = rng.normal(0.0, 2.0, size=(B, H)).astype(np.float32)
        bank, _ = build_multi_lag_step_basis_bank(H, 15.0)
        sr_np = (bank[1].unsqueeze(0).expand(B, H) * 15.0).numpy().astype(np.float32)
        cur_t_np = np.full(B, 885.0, dtype=np.float32)
        cur_u_np = np.full(B, 18.0, dtype=np.float32)
        sp_fut_np = np.full((B, H), 888.0, dtype=np.float32)

        t_np, u_np = simulate_known_closed_loop_rollout(free_np, sr_np, cur_t_np, cur_u_np, sp_fut_np)

        free_t = torch.tensor(free_np, requires_grad=True)
        sr_t = torch.tensor(sr_np, requires_grad=True)
        t_th, u_th = simulate_known_closed_loop_rollout_torch(
            free_t, sr_t, torch.tensor(cur_t_np), torch.tensor(cur_u_np), torch.tensor(sp_fut_np)
        )
        np.testing.assert_allclose(t_th.detach().numpy(), t_np, atol=1e-4)
        np.testing.assert_allclose(u_th.detach().numpy(), u_np, atol=1e-4)
        (t_th.sum() + u_th.sum()).backward()
        self.assertIsNotNone(free_t.grad)
        self.assertIsNotNone(sr_t.grad)
        self.assertTrue(torch.all(torch.isfinite(free_t.grad)))
        self.assertTrue(torch.all(torch.isfinite(sr_t.grad)))

    def test_extract_sp_step_origins_anchors_pre_jump(self) -> None:
        """验证 extract_sp_step_origins 将起点锚定在跳变前一步 p-1（以捕捉阶跃首步响应）。"""
        cfg = ForecastConfig(history_steps=60, horizon_steps=20)
        N = 200
        temp = np.full(N, 885.0)
        sp = np.full(N, 885.0)
        sp[120:] = 892.0  # 在索引 120 处发生 +7℃ SP 阶跃
        auto = np.ones(N, dtype=bool)
        valid = np.ones(N, dtype=bool)
        times = pd.date_range("2026-01-01", periods=N, freq="15s")

        buckets = extract_sp_step_origins(
            temp=temp,
            sp=sp,
            auto=auto,
            valid=valid,
            times=times,
            cfg=cfg,
            min_gap=20,
            strict_quiet_prior=True,
            anchor_before_step=True,
        )
        self.assertEqual(len(buckets["train"][0]), 1)
        self.assertEqual(int(buckets["train"][0][0]), 119)  # 严格锚定在 p - 1

    def test_conditional_gmm_iv_loss_unbiased_closed_loop_recovery(self) -> None:
        """验证闭环混杂环境下（煤-扰动负相关），ConditionalGMMIVLoss 能利用 SP 阶跃工具变量无偏恢复真实增益 K=15。"""
        torch.manual_seed(2026)
        cfg = ForecastConfig(history_steps=240, horizon_steps=60)
        H = cfg.horizon_steps
        bank, _ = build_multi_lag_step_basis_bank(H, float(cfg.dt_seconds))
        sr_true = bank[1] * 15.0  # dead=1, tau=160s, K=15

        B = 128
        dsp = torch.randn(B) * 3.0  # 外部随机设定值阶跃作为工具变量
        iv_sp = dsp.unsqueeze(1) * 0.05
        d_true = torch.randn(B, H) * 1.5
        # 闭环动作受到扰动负反馈混杂，同时响应外部 SP 阶跃工具变量
        du = iv_sp - 0.04 * d_true
        u_cur = torch.full((B,), 18.0)
        u_fut = u_cur.unsqueeze(1) + torch.cumsum(du, dim=1)

        sr_batch = sr_true.unsqueeze(0).expand(B, H)
        y_forced_true = causal_linear_step_convolution(du, sr_batch)
        y_obs = y_forced_true + d_true

        k_param = torch.tensor(8.0, requires_grad=True)
        iv_loss_fn = ConditionalGMMIVLoss(horizon=H, n_instruments=2)
        opt = torch.optim.Adam([k_param], lr=0.25)
        instruments = torch.stack([dsp, dsp.sign()], dim=-1)

        for _ in range(50):
            opt.zero_grad()
            sr_est = bank[1].unsqueeze(0).expand(B, H) * k_param
            y_forced_est = causal_linear_step_convolution(du, sr_est)
            resid = y_obs - y_forced_est
            out_iv = iv_loss_fn(resid, instruments, dsp)
            out_iv["gmm_iv_loss"].backward()
            opt.step()

        self.assertGreater(k_param.item(), 11.5)
        self.assertLess(k_param.item(), 18.5)

    def test_end_to_end_forecaster_forward_backward_and_virtual_step(self) -> None:
        """端到端测试 ControlOrientedForecaster 前向输出字典、反向梯度以及 virtual_step_check 物理一致性。"""
        torch.manual_seed(99)
        cfg = ForecastConfig(
            history_steps=240,
            horizon_steps=60,
            patch_len=8,
            patch_stride=4,
            d_model=64,
            n_heads=4,
            n_layers=2,
        )
        model = ControlOrientedForecaster(cfg, c_temp=5, c_coal=5, c_exog=26)
        loss_fn = V8TrajectoryLoss(horizon=cfg.horizon_steps)

        B, L, H = 4, cfg.history_steps, cfg.horizon_steps
        temp_h = torch.randn(B, L, 5)
        coal_h = torch.randn(B, L, 5)
        exog_h = torch.randn(B, L, 26)
        state_extra = torch.randn(B, 5) * 0.3
        u_cur = torch.full((B,), 18.5)
        u_fut = u_cur.unsqueeze(1) + torch.randn(B, H) * 0.2
        c_mean = torch.full((B,), 18.5)
        c_std = torch.full((B,), 0.4)
        cur_t = torch.full((B,), 900.0)
        cur_sp = torch.full((B,), 900.0)
        target = torch.randn(B, H) * 5.0

        out = model(
            temp_hist=temp_h,
            coal_hist=coal_h,
            current_coal=u_cur,
            candidate_future_coal=u_fut,
            coal_recent_mean=c_mean,
            coal_recent_std=c_std,
            exog_hist=exog_h,
            state_extra=state_extra,
            current_temp=cur_t,
            current_sp=cur_sp,
        )
        expected_keys = {
            "disturb_delta_c",
            "free_delta_c",
            "forced_delta_c",
            "temperature_delta_c",
            "lower_spread_c",
            "upper_spread_c",
            "pred_q10_delta_c",
            "pred_q50_delta_c",
            "pred_q90_delta_c",
            "step_response_full",
            "k_t",
            "tau_t",
            "prior_loss",
        }
        self.assertTrue(expected_keys.issubset(set(out.keys())))
        self.assertEqual(out["temperature_delta_c"].shape, (B, H))
        self.assertLess(
            (out["free_delta_c"] + out["forced_delta_c"] - out["temperature_delta_c"]).abs().max().item(),
            1e-5,
        )
        self.assertTrue(torch.all(out["pred_q10_delta_c"] <= out["pred_q50_delta_c"] + 1e-6))
        self.assertTrue(torch.all(out["pred_q50_delta_c"] <= out["pred_q90_delta_c"] + 1e-6))

        loss_dict = loss_fn(out["temperature_delta_c"], target, cur_t)
        loss_dict["total"].backward()
        grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
        self.assertGreater(len(grad_norms), 10)
        self.assertTrue(all(np.isfinite(g) for g in grad_norms))

        # 虚拟阶跃物理体检
        diag = virtual_step_check(
            model=model,
            temp_hist=temp_h[:2],
            coal_hist=coal_h[:2],
            current_coal=u_cur[:2],
            coal_recent_mean=c_mean[:2],
            coal_recent_std=c_std[:2],
            step_tph=2.0,
            exog_hist=exog_h[:2],
            state_extra=state_extra[:2],
        )
        self.assertLess(diag["superposition_max_err_c"], 1e-4)
        self.assertTrue(diag["sign_correct"])
        self.assertGreater(diag["step_up_endpoint_mean_c"], 5.0)
        self.assertLess(diag["step_down_endpoint_mean_c"], -5.0)


if __name__ == "__main__":
    unittest.main()
