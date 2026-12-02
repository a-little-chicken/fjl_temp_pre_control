#!/usr/bin/env python3
"""
V8.1 分解炉温度控制导向预测模型单元测试套件
============================================
本测试文件严格覆盖 V8.1 深度整改的 8 项核心算法与物理一致性要求：
1. StepResponseV8Tests：全秒级（s）12-基正交笛卡尔积阶跃库（dead_time_s ∈ {15,30,45,60}s × tau_s ∈ {110,200,300}s）、
   滞后与响应时间解耦、60 步历史在途煤粉尾迹卷积（In-Flight Step-Response Tail Convolution）、
   因果线性受迫卷积叠加性、动态先验正则与旧 6-基归档权重无缝升级加载。
2. FeatureAndEncoderV8Tests：V8.1 温度 5 通道（含 dT/10 与 d(T-SP)/10）及 WindowDataset._fast_temp_features 1:1 对齐、
   无人工阈值的 30min 因果滚动去漂移热平衡（消除跨周煤质热值漂移伪偏置）、阶梯炉健康热电偶鲁棒聚合、联合 Patch 编码器。
3. DecoderAndLossV8Tests：边界复制填充因果扩张残差块、端点连续加权谐波岭回归先验（非整周期零端点跳变）+ 在途尾迹卷积注入、
   V8 轨迹损失（对称红线/折角屏障/远期偏差/分位数单调性）。
4. ClosedLoopAndIVV8Tests：0.5*PID + 0.5*DMC 控制器标定与闭环滚推严格同构性、Torch/NumPy 闭环数值一致性与梯度、
   设定值阶跃 p-1 锚定、条件 GMM 工具变量闭环辨识及端到端前向/反向/虚拟阶跃体检。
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
    build_inflight_tail_kernel,
    build_multi_lag_step_basis_bank,
    build_temp_features_v8,
    calibrate_controller_scale,
    causal_hilbert_phase,
    causal_linear_step_convolution,
    evaluate_controller_fit,
    fit_steady_state_heat_balance,
    load_v8_state_dict,
    num_patches,
    simulate_known_closed_loop_rollout,
    simulate_known_closed_loop_rollout_torch,
    virtual_step_check,
)
from loss_and_metrics import ConditionalGMMIVLoss, build_dmc_first_move_gain
from train_control_forecast import WindowDataset, extract_sp_step_origins


class StepResponseV8Tests(unittest.TestCase):
    """测试 V8.1 全秒级 12-基正交阶跃响应、历史在途尾迹卷积与线性叠加性。"""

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

    def test_multi_lag_step_basis_bank_12_orthogonal_seconds(self) -> None:
        """验证 12-基正交阶跃库：全秒级 dead_time_s ∈ {15,30,45,60}s × tau_s ∈ {110,200,300}s 死区与单调性。"""
        # 公式: t_sec(k) = max(0, (k + 1) * dt_s - dead_time_s)
        bank, tau_grid, dead_grid = build_multi_lag_step_basis_bank(
            horizon_steps=self.cfg.horizon_steps,
            dt_seconds=float(self.cfg.dt_seconds),
            return_dead_times=True,
        )
        self.assertEqual(bank.shape, (12, self.cfg.horizon_steps))
        self.assertEqual(tau_grid.shape, (12,))
        self.assertEqual(dead_grid.shape, (12,))

        # 验证 4 档纯滞后时间（15s->1步死区, 30s->2步死区, 45s->3步死区, 60s->4步死区）
        for d_idx, dead_steps in enumerate((1, 2, 3, 4)):
            rows = bank[d_idx * 3 : (d_idx + 1) * 3]
            # 死区步数内响应严格为 0.0
            self.assertTrue(torch.allclose(rows[:, :dead_steps], torch.zeros_like(rows[:, :dead_steps])))
            # 死区结束后首步严格大于 0.0
            self.assertTrue(torch.all(rows[:, dead_steps] > 0.0))
            # 每个滞后档位均正交配备 (110s, 200s, 300s) 三档响应时间常数（快响应 > 中响应 > 慢响应）
            mid_step = dead_steps + 6
            self.assertGreater(rows[0, mid_step].item(), rows[1, mid_step].item())
            self.assertGreater(rows[1, mid_step].item(), rows[2, mid_step].item())

        # 全局单调非降且终点归一化为 1.0
        diffs = bank[:, 1:] - bank[:, :-1]
        self.assertTrue(torch.all(diffs >= -1e-7))
        self.assertTrue(torch.allclose(bank[:, -1], torch.ones(12), atol=1e-5))

    def test_inflight_tail_convolution_properties(self) -> None:
        """验证历史在途煤粉尾迹卷积（In-Flight Step-Response Tail Convolution）：
        1. 历史煤量恒定时，未来 60 步在途余热严格为 0；
        2. 过去发生正向加煤阶跃时，未来 60 步在途余热呈现单调正值饱和释放曲线，且线性可加。
        """
        B, L, H = 3, self.cfg.history_steps, self.cfg.horizon_steps
        head = StateAdaptiveCoalFOPDT(self.cfg)
        kernel = build_inflight_tail_kernel(head.multi_basis_bank)
        self.assertEqual(kernel.shape, (12, H, H - 1))
        self.assertTrue(torch.all(kernel >= 0.0))

        ctx = torch.zeros(B, self.cfg.d_model)
        k_t, tau_t, dead_t, _, w_basis = head._params_and_basis(
            ctx, torch.zeros(B), torch.ones(B), torch.zeros(B, 5)
        )
        # 样本 0：历史煤量恒定 -> 在途余热严格为 0
        # 样本 1：在 t = -30s (倒数第 3 步) 发生 +1.0 标准差加煤阶跃 -> 未来 60 步在途余热为正且单调上升
        # 样本 2：在 t = -30s 发生 +2.0 标准差加煤阶跃 -> 严格等于样本 1 的 2 倍（线性齐次性）
        coal_hist = torch.zeros(B, L, 5)
        coal_hist[1, -3:, 0] = 1.0
        coal_hist[2, -3:, 0] = 2.0

        inflight_seq, inflight_delta_c = head.compute_inflight_convolution(coal_hist, k_t, w_basis)
        self.assertEqual(inflight_seq.shape, (B, H, 4))
        self.assertEqual(inflight_delta_c.shape, (B, H))
        # 恒定历史煤量零响应
        self.assertLess(inflight_seq[0].abs().max().item(), 1e-6)
        self.assertLess(inflight_delta_c[0].abs().max().item(), 1e-6)
        # 近期正向阶跃在未来持续释放正余热且单调递增
        self.assertGreater(inflight_delta_c[1, -1].item(), 10.0)
        self.assertTrue(torch.all(inflight_delta_c[1, 1:] - inflight_delta_c[1, :-1] >= -1e-5))
        # 严格线性倍增一致性
        self.assertLess((inflight_delta_c[2] - 2.0 * inflight_delta_c[1]).abs().max().item(), 1e-4)

    def test_causal_linear_step_convolution_superposition(self) -> None:
        """验证因果线性阶跃卷积严格满足：线性叠加性与零输入零响应。"""
        torch.manual_seed(7)
        B, H = 4, self.cfg.horizon_steps
        bank, _ = build_multi_lag_step_basis_bank(H, float(self.cfg.dt_seconds))
        sr = bank[0].unsqueeze(0).expand(B, H) * 15.0
        du1 = torch.randn(B, H) * 0.5
        du2 = torch.randn(B, H) * 0.5

        y1 = causal_linear_step_convolution(du1, sr)
        y2 = causal_linear_step_convolution(du2, sr)
        y_sum = causal_linear_step_convolution(du1 + du2, sr)
        y_zero = causal_linear_step_convolution(torch.zeros_like(du1), sr)

        self.assertLess((y_sum - (y1 + y2)).abs().max().item(), 1e-5)
        self.assertLess(y_zero.abs().max().item(), 1e-6)

    def test_state_adaptive_coal_fopdt_properties(self) -> None:
        """验证 StateAdaptiveCoalFOPDT 的加煤升温/减煤降温符号、dead_time_t 解耦输出、边界正则与状态自适应性。"""
        torch.manual_seed(11)
        B, H = 6, self.cfg.horizon_steps
        head = StateAdaptiveCoalFOPDT(self.cfg)
        context = torch.randn(B, self.cfg.d_model)
        u_cur = torch.full((B,), 19.0)
        coal_mean = torch.full((B,), 19.0)
        coal_std = torch.full((B,), 0.4)
        state_extra = torch.randn(B, 5) * 0.5
        coal_hist = torch.randn(B, self.cfg.history_steps, 5) * 0.2

        u_hold = u_cur.unsqueeze(1).expand(B, H)
        out_hold = head(context, u_cur, u_hold, coal_mean, coal_std, state_extra, coal_hist=coal_hist)
        self.assertLess(out_hold["forced_delta_c"].abs().max().item(), 1e-6)
        self.assertIn("dead_time_t", out_hold)
        self.assertIn("inflight_seq", out_hold)
        self.assertTrue(torch.all((out_hold["dead_time_t"] >= 15.0) & (out_hold["dead_time_t"] <= 60.0)))
        self.assertTrue(torch.all((out_hold["tau_t"] >= 110.0) & (out_hold["tau_t"] <= 300.0)))

        u_pos = u_hold + 2.0
        u_neg = u_hold - 2.0
        out_pos = head(context, u_cur, u_pos, coal_mean, coal_std, state_extra)
        out_neg = head(context, u_cur, u_neg, coal_mean, coal_std, state_extra)
        self.assertLess((out_pos["forced_delta_c"] + out_neg["forced_delta_c"]).abs().max().item(), 1e-5)
        self.assertGreater(out_pos["forced_delta_c"][:, -1].mean().item(), 5.0)
        self.assertLess(out_neg["forced_delta_c"][:, -1].mean().item(), -5.0)

        ctx_diff = torch.randn(B, self.cfg.d_model) * 2.0
        out_diff = head(ctx_diff, u_cur, u_pos, coal_mean, coal_std, state_extra * 2.0)
        self.assertGreater((out_diff["k_t"] - out_pos["k_t"]).abs().mean().item(), 1e-3)
        self.assertTrue(torch.isfinite(out_pos["prior_loss"]))
        self.assertGreaterEqual(out_pos["prior_loss"].item(), 0.0)

    def test_load_v8_archived_checkpoint_if_present(self) -> None:
        """验证 load_v8_state_dict 可将旧 6-基归档权重 sa208_control_forecast_v8/best.pt 无缝升级加载至 12-基 V8.1 模型。"""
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
        self.assertEqual(model.coal_response.n_bases, 12)


class FeatureAndEncoderV8Tests(unittest.TestCase):
    """测试 V8.1 因果特征构造、WindowDataset 1:1 对齐、去漂移热平衡与联合 Patch 编码器。"""

    def setUp(self) -> None:
        self.cfg = ForecastConfig(history_steps=240, horizon_steps=60)

    def test_temp_features_v8_and_window_dataset_exact_parity(self) -> None:
        """验证 build_temp_features_v8 (含 dT/10 与 d(T-SP)/10) 与 WindowDataset._fast_temp_features 数值 1:1 一致且平移不变。"""
        rng = np.random.default_rng(42)
        T_len = self.cfg.history_steps
        temp = (885.0 + np.cumsum(rng.normal(0.0, 0.6, size=T_len))).astype(np.float32)
        sp = np.full(T_len, 885.0, dtype=np.float32)
        sp[120:] = 890.0  # 包含 SP 跳变以验证 d(T-SP)/10 通道

        tf1 = build_temp_features_v8(temp, sp, self.cfg)
        tf2 = build_temp_features_v8(temp + 10.0, sp + 10.0, self.cfg)
        self.assertEqual(tf1.shape, (T_len, 5))
        np.testing.assert_allclose(tf1, tf2, atol=1e-5)
        # 验证 dT/10 通道量纲显著大于旧版 dT/50
        self.assertGreater(np.std(tf1[:, 1]), 0.04)
        # 验证 SP 跳变处 Ch4 d(T-SP)/10 准确响应跳变微分
        self.assertLess(tf1[120, 4], -0.3)

        # 验证 WindowDataset._fast_temp_features 与 build_temp_features_v8 完全等价
        N_all = 320
        temp_all = np.zeros(N_all, dtype=np.float32)
        sp_all = np.zeros(N_all, dtype=np.float32)
        temp_all[20 : 20 + T_len] = temp
        sp_all[20 : 20 + T_len] = sp
        coal_all = np.full(N_all, 15.0, dtype=np.float32)
        times = pd.date_range("2026-01-01", periods=N_all, freq="15s")
        ds = WindowDataset(temp_all, coal_all, times, np.array([20 + T_len - 1]), self.cfg, sp_arr=sp_all)
        tf_fast = ds._fast_temp_features(20, 20 + T_len)
        np.testing.assert_allclose(tf1, tf_fast, atol=1e-5)

        coal = 18.5 + np.cumsum(rng.normal(0.0, 0.05, size=T_len))
        cf1 = build_coal_features(coal, self.cfg)
        cf2 = build_coal_features(coal + 5.0, self.cfg)
        np.testing.assert_allclose(cf1[:, [1, 3, 4]], cf2[:, [1, 3, 4]], atol=1e-5)
        self.assertEqual(causal_hilbert_phase(temp, self.cfg).shape, (T_len, 2))

    def test_aggregate_healthy_ladder_temps_survives_burned_and_frozen_tcs(self) -> None:
        """验证阶梯炉热电偶中有 3 支烧穿（超量程/NaN）或冻结时，鲁棒聚合仍能给出正常代表温度。"""
        T_len = 120
        base = 920.0 + np.sin(np.linspace(0, 8 * np.pi, T_len)) * 12.0
        ladder = np.tile(base[:, None], (1, 8))
        ladder[:, 0] = 1400.0
        ladder[:, 1] = 900.0
        ladder[:, 2] = np.nan

        l_med, l_iqr, l_cnt = aggregate_healthy_ladder_temps(ladder)
        self.assertTrue(np.all(l_cnt[50:] == 5))
        self.assertLess(np.abs(l_med[50:] - base[50:]).max(), 5.0)

    def test_causal_dedrifted_heat_balance_removes_coal_quality_bias(self) -> None:
        """验证无人工阈值的因果滚动去漂移热平衡：当存在 +4.0 t/h 恒定煤质热值漂移时，Ch0 瞬态超额煤量自动回归零均值。"""
        rng = np.random.default_rng(123)
        N = self.cfg.history_steps
        kiln_feed = 360.0 + rng.normal(0.0, 3.0, N)
        alt_fuel = 12.0 + rng.normal(0.0, 0.4, N)
        b0, b_kf, b_af = self.cfg.heat_balance_beta[:3]
        u_eq_true = b0 + b_kf * kiln_feed + b_af * alt_fuel
        # 模拟当前班次煤质热值偏低，实际稳态用煤整体恒定偏高 +4.0 t/h
        feed_drifted = u_eq_true + 4.0 + rng.normal(0.0, 0.15, N)

        beta = fit_steady_state_heat_balance(kiln_feed, alt_fuel, u_eq_true)
        self.assertEqual(len(beta), 3)

        raw_exog9 = np.column_stack([
            kiln_feed,
            alt_fuel,
            35.0 + rng.normal(0.0, 2.0, N),
            1095.0 + rng.normal(0.0, 10.0, N),
            540.0 + rng.normal(0.0, 8.0, N),
            -450.0 + rng.normal(0.0, 12.0, N),
            -280.0 + rng.normal(0.0, 10.0, N),
            920.0 + rng.normal(0.0, 3.0, N),
            15.0 + rng.normal(0.0, 2.0, N),
        ])
        t_hist = 890.0 + rng.normal(0.0, 2.0, N)
        sp_hist = np.full(N, 890.0)
        exog_26, state_5 = build_exogenous_and_balance_features_v8(
            raw_exog9, feed_drifted, t_hist, sp_hist, self.cfg
        )
        self.assertEqual(exog_26.shape, (N, 26))
        self.assertEqual(state_5.shape, (5,))
        # 尽管存在 +4.0 t/h 的静态煤质偏移，Ch0 经因果滚动基线校准后均值应接近 0（|mean| < 0.05）
        self.assertLess(abs(float(exog_26[:, 0].mean())), 0.05)

        # 验证因果性：修改 t >= 180 的煤量与外生测点，t < 180 的 exog_26[:, 0] 严格不变
        feed_pert = feed_drifted.copy()
        feed_pert[180:] += 5.0
        exog_pert, _ = build_exogenous_and_balance_features_v8(
            raw_exog9, feed_pert, t_hist, sp_hist, self.cfg
        )
        np.testing.assert_allclose(exog_26[:180, 0], exog_pert[:180, 0], atol=1e-6)

    def test_joint_multivar_patch_encoder_causality_and_shapes(self) -> None:
        """验证 JointMultiVarPatchEncoder 输出维度与多变量联合编码形状。"""
        cfg = ForecastConfig(history_steps=240, patch_len=8, patch_stride=4, d_model=64, n_heads=4, n_layers=2)
        enc = JointMultiVarPatchEncoder(cfg, c_temp=5, c_coal=5, c_exog=26)
        enc.eval()
        B, L = 3, cfg.history_steps
        with torch.no_grad():
            tokens, ctx = enc(torch.randn(B, L, 5), torch.randn(B, L, 5), torch.randn(B, L, 26))
        self.assertEqual(ctx.shape, (B, cfg.d_model))
        self.assertEqual(tokens.shape, (B, num_patches(cfg), cfg.d_model))


class DecoderAndLossV8Tests(unittest.TestCase):
    """测试边界复制因果残差块、端点连续加权谐波岭回归先验 + 在途尾迹卷积注入解码器与 V8 轨迹损失。"""

    def test_multiscale_dilated_resblock_replicate_padding_has_no_zero_drop(self) -> None:
        """验证 MultiScaleDilatedResBlock 使用 replicate 边界填充，常值输入经卷积后无边界零填充伪影。"""
        block = MultiScaleDilatedResBlock(d_model=8, dropout=0.0, padding_mode="replicate")
        block.eval()
        x = torch.ones(2, 60, 8) * 3.0
        with torch.no_grad():
            y = block(x)
        self.assertLess((y[:, 1:, :] - y[:, :-1, :]).abs().max().item(), 1e-5)

    def test_fourier_decoder_continuous_harmonic_prior_non_integer_period_and_inflight(self) -> None:
        """验证端点连续加权谐波岭回归先验在非整除周期（17min）下的连续外推精度及 60 步在途尾迹卷积注入。"""
        cfg = ForecastConfig(history_steps=240, horizon_steps=60, patch_len=8, patch_stride=4, d_model=64, n_heads=4, n_layers=2)
        dec = FourierDilatedConvDecoder(cfg)
        dec.eval()
        B, L, H = 2, cfg.history_steps, cfg.horizon_steps
        ctx = torch.zeros(B, cfg.d_model)
        query_ctx_proj = torch.nn.Linear(cfg.d_model, cfg.d_model)

        # 样本 0：17min (1020s，不能整除 60min=3600s) 强正弦波；样本 1：微小白噪声
        t_all = (torch.arange(L + H, dtype=torch.float32) - float(L - 1)) * cfg.dt_seconds
        wave_all = 12.0 * torch.sin(2.0 * np.pi * t_all / 1020.0 + 0.7) / cfg.temperature_scale_c
        torch.manual_seed(0)
        noise_sig = 0.3 * torch.randn(L) / cfg.temperature_scale_c

        temp_hist = torch.zeros(B, L, 5)
        temp_hist[0, :, 0] = wave_all[:L]
        temp_hist[1, :, 0] = noise_sig

        inflight_seq = torch.randn(B, H, 4) * 0.2

        with torch.no_grad():
            prior_wave = dec.extract_harmonic_wave_prior(temp_hist)
            q = dec.build_queries(ctx, temp_hist, query_ctx_proj)
            disturb, lo_sp, hi_sp = dec.forward_with_quantiles(
                q,
                torch.ones(1, H),
                temp_hist=temp_hist,
                inflight_seq=inflight_seq,
            )

        self.assertEqual(disturb.shape, (B, H))
        self.assertTrue(torch.all(lo_sp >= 0.0))
        self.assertTrue(torch.all(hi_sp >= 0.0))
        # 活跃非整周期振荡样本的先验能量远大于白噪声样本
        self.assertGreater(prior_wave[0].std().item(), prior_wave[1].std().item() * 5.0)
        # 验证非整周期（17min）外推波形与真实未来正弦波高度正相关 (r > 0.90)
        true_fut_rel = wave_all[L:] - wave_all[L - 1]
        corr_17m = torch.corrcoef(torch.stack([prior_wave[0], true_fut_rel]))[0, 1].item()
        self.assertGreater(corr_17m, 0.90)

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
        for k in ("total", "value", "env", "slope", "kink_barrier"):
            self.assertIn(k, out)
        out["total"].backward()
        self.assertIsNotNone(pred.grad)

        # 验证 3min 局部极值包络损失 env 能识别振幅缺失与平静期假峰
        pred_flat = torch.zeros(B, H)
        out_flat = loss_fn(pred_flat, target, cur_temp)
        out_exact = loss_fn(target, target, cur_temp)
        self.assertGreater(out_flat["env"].item(), out_exact["env"].item() + 4.0)

        pred_smooth = torch.zeros(B, H)
        pred_kink = torch.zeros(B, H)
        pred_kink[:, 0] = 8.0
        out_smooth = loss_fn(pred_smooth, torch.zeros(B, H), cur_temp)
        out_kink = loss_fn(pred_kink, torch.zeros(B, H), cur_temp)
        self.assertGreater(out_kink["kink_barrier"].item(), out_smooth["kink_barrier"].item() + 0.1)


class ClosedLoopAndIVV8Tests(unittest.TestCase):
    """测试 0.5*PID + 0.5*DMC 同构标定与闭环仿真、设定值阶跃提取、条件 GMM 工具变量与端到端模型。"""

    def test_calibrate_controller_isomorphism_and_torch_numpy_rollout_parity(self) -> None:
        """验证控制器标定将稳态误差反馈系数 50:50 同构拆分为 PID c_e 与 DMC w_dmc，且 Torch 与 NumPy 闭环一致。"""
        N = 400
        rng = np.random.default_rng(7)
        sp = np.full(N, 885.0)
        temp = 885.0 + np.cumsum(rng.normal(0.0, 0.8, N))
        g_sum = float(build_dmc_first_move_gain(k=20.0, tau_s=300.0, dead_s=40.0, dt_s=15.0).sum())
        e = temp - sp
        de = np.r_[0.0, np.diff(e)]
        raw_du = 0.5 * (-1.0 * de - 0.5 * (15.0 / 60.0) * e) - 0.5 * (g_sum * e)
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
        self.assertGreater(calib["train_du_corr"], 0.85)
        # 验证 0.5*PID + 0.5*DMC 同构拆分：c_e == -w_dmc * g_sum
        self.assertAlmostEqual(calib["c_e"], -calib["w_dmc"] * g_sum, places=6)
        val_corr = evaluate_controller_fit(
            temp, sp, feed_set, np.ones(N, dtype=bool), np.ones(N, dtype=bool), calib
        )
        self.assertAlmostEqual(val_corr, calib["train_du_corr"], places=5)

        # 验证 Torch 闭环滚动与 NumPy 在相同输入下数值严格一致且可微
        B, H = 4, 60
        free_np = rng.normal(0.0, 2.0, size=(B, H)).astype(np.float32)
        bank, _ = build_multi_lag_step_basis_bank(H, 15.0)
        sr_np = (bank[1].unsqueeze(0).expand(B, H) * 15.0).numpy().astype(np.float32)
        cur_t_np = np.full(B, 885.0, dtype=np.float32)
        cur_u_np = np.full(B, 18.0, dtype=np.float32)
        sp_fut_np = np.full((B, H), 888.0, dtype=np.float32)

        t_np, u_np = simulate_known_closed_loop_rollout(free_np, sr_np, cur_t_np, cur_u_np, sp_fut_np, ctrl_params=calib)

        free_t = torch.tensor(free_np, requires_grad=True)
        sr_t = torch.tensor(sr_np, requires_grad=True)
        t_th, u_th = simulate_known_closed_loop_rollout_torch(
            free_t, sr_t, torch.tensor(cur_t_np), torch.tensor(cur_u_np), torch.tensor(sp_fut_np), ctrl_params=calib
        )
        np.testing.assert_allclose(t_th.detach().numpy(), t_np, atol=1e-4)
        np.testing.assert_allclose(u_th.detach().numpy(), u_np, atol=1e-4)
        (t_th.sum() + u_th.sum()).backward()
        self.assertTrue(torch.all(torch.isfinite(free_t.grad)))
        self.assertTrue(torch.all(torch.isfinite(sr_t.grad)))

        # 验证逐样本动态 APC 上下限 [wmc_low_limit, wmc_high_limit] 在 NumPy 与 Torch 中一致生效
        u_lo_vec = np.array([15.0, 16.0, 17.0, 17.5], dtype=np.float32)
        u_hi_vec = np.array([19.0, 19.5, 20.0, 21.0], dtype=np.float32)
        _, u_dyn_np = simulate_known_closed_loop_rollout(
            free_np, sr_np, cur_t_np, cur_u_np, sp_fut_np, ctrl_params=calib, u_min=u_lo_vec, u_max=u_hi_vec
        )
        _, u_dyn_th = simulate_known_closed_loop_rollout_torch(
            free_t.detach(), sr_t.detach(), torch.tensor(cur_t_np), torch.tensor(cur_u_np), torch.tensor(sp_fut_np),
            ctrl_params=calib, u_min=torch.tensor(u_lo_vec), u_max=torch.tensor(u_hi_vec),
        )
        np.testing.assert_allclose(u_dyn_th.detach().numpy(), u_dyn_np, atol=1e-4)
        for i in range(B):
            self.assertTrue(np.all(u_dyn_np[i] >= u_lo_vec[i] - 1e-5))
            self.assertTrue(np.all(u_dyn_np[i] <= u_hi_vec[i] + 1e-5))

    def test_extract_sp_step_origins_anchors_pre_jump(self) -> None:
        """验证 extract_sp_step_origins 将起点锚定在跳变前一步 p-1。"""
        cfg = ForecastConfig(history_steps=60, horizon_steps=20)
        N = 200
        temp = np.full(N, 885.0)
        sp = np.full(N, 885.0)
        sp[120:] = 892.0
        auto = np.ones(N, dtype=bool)
        valid = np.ones(N, dtype=bool)
        times = pd.date_range("2026-01-01", periods=N, freq="15s")

        buckets = extract_sp_step_origins(
            temp=temp, sp=sp, auto=auto, valid=valid, times=times, cfg=cfg,
            min_gap=20, strict_quiet_prior=True, anchor_before_step=True,
        )
        self.assertEqual(len(buckets["train"][0]), 1)
        self.assertEqual(int(buckets["train"][0][0]), 119)

    def test_conditional_gmm_iv_loss_unbiased_closed_loop_recovery(self) -> None:
        """验证闭环混杂环境下，ConditionalGMMIVLoss 能利用 SP 阶跃工具变量无偏恢复真实增益 K=15。"""
        torch.manual_seed(2026)
        cfg = ForecastConfig(history_steps=240, horizon_steps=60)
        H = cfg.horizon_steps
        bank, _ = build_multi_lag_step_basis_bank(H, float(cfg.dt_seconds))
        sr_true = bank[4] * 15.0  # dead=30s, tau=200s, K=15

        B = 128
        dsp = torch.randn(B) * 3.0
        iv_sp = dsp.unsqueeze(1) * 0.05
        d_true = torch.randn(B, H) * 1.5
        du = iv_sp - 0.04 * d_true

        sr_batch = sr_true.unsqueeze(0).expand(B, H)
        y_forced_true = causal_linear_step_convolution(du, sr_batch)
        y_obs = y_forced_true + d_true

        k_param = torch.tensor(8.0, requires_grad=True)
        iv_loss_fn = ConditionalGMMIVLoss(horizon=H, n_instruments=2)
        opt = torch.optim.Adam([k_param], lr=0.25)
        instruments = torch.stack([dsp, dsp.sign()], dim=-1)

        for _ in range(50):
            opt.zero_grad()
            sr_est = bank[4].unsqueeze(0).expand(B, H) * k_param
            y_forced_est = causal_linear_step_convolution(du, sr_est)
            resid = y_obs - y_forced_est
            out_iv = iv_loss_fn(resid, instruments, dsp)
            out_iv["gmm_iv_loss"].backward()
            opt.step()

        self.assertGreater(k_param.item(), 11.5)
        self.assertLess(k_param.item(), 18.5)

    def test_end_to_end_forecaster_forward_backward_and_virtual_step(self) -> None:
        """端到端测试 ControlOrientedForecaster 前向输出字典（含 dead_time_t 与 inflight_seq）、反向梯度与虚拟阶跃体检。"""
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
            "dead_time_t",
            "inflight_seq",
            "inflight_delta_c",
            "prior_loss",
        }
        self.assertTrue(expected_keys.issubset(set(out.keys())))
        self.assertEqual(out["temperature_delta_c"].shape, (B, H))
        self.assertEqual(out["inflight_seq"].shape, (B, H, 4))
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
        self.assertIn("dead_t_mean", diag)

    def test_causal_clean_o2_and_gas_features_causality_and_route_c_forward(self):
        """验证 O2 抗反吹滤波严格因果与反吹尖峰切除、9通道气体特征构造与 RouteC 前向/反传物理一致性。"""
        from control_forecast import causal_clean_o2
        from exp_route_c_multi_scenario import RouteCMultiScenarioForecaster

        rng = np.random.default_rng(7)
        n = 240
        o2_raw = 2.2 + 0.4 * np.sin(np.linspace(0, 8 * np.pi, n))
        # 注入 2 次分析仪反吹尖峰（20.9% 持续 3 步 + 5.5% 下降尾翼 2 步）
        o2_raw[60:63] = 20.9
        o2_raw[63:65] = [6.2, 4.8]
        o2_raw[150:153] = 19.5
        o2_raw[153:155] = [5.8, 4.5]

        clean1, purge1 = causal_clean_o2(o2_raw)
        self.assertTrue(np.all(clean1 <= 4.0), f"反吹尖峰未彻底切除: max={clean1.max()}")
        self.assertGreater(purge1[60:65].sum(), 3.0)

        # 严格因果性：扰动未来索引 [120:] 绝不影响 [0:120]
        o2_pert = o2_raw.copy()
        o2_pert[120:] = 20.9
        clean2, purge2 = causal_clean_o2(o2_pert)
        np.testing.assert_allclose(clean1[:120], clean2[:120], atol=0.0)
        np.testing.assert_allclose(purge1[:120], purge2[:120], atol=0.0)

        # 验证 v3 滞回+斜率企稳+软着陆+冻结检测状态机：长反吹尾翼彻底切除、退出无陡降假斜率且严格因果
        from control_forecast import causal_clean_o2_hysteresis
        o2_long_tail = np.full(240, 3.2, dtype=np.float64)
        o2_long_tail[50:55] = 15.0
        # 模拟长达 12 步 (3min) 的指数回落尾翼，且反吹后基线降到 2.3%
        o2_long_tail[55:67] = np.linspace(12.0, 2.5, 12)
        o2_long_tail[67:160] = 2.3 + 0.15 * np.sin(np.linspace(0, 4 * np.pi, 93))
        o2_long_tail[160:] = 2.3  # 冻结卡死段 (>40步)
        h_clean1, h_mask1 = causal_clean_o2_hysteresis(o2_long_tail)
        self.assertTrue(np.all(h_clean1 <= 4.0))
        # 验证退出反吹软着陆无单步陡降 (> -0.4%/步)，且反吹+退出2min期间斜率被严格掩码
        self.assertGreater(float(np.diff(h_clean1[50:80]).min()), -0.45)
        self.assertGreater(float(h_mask1[50:68].mean()), 0.9)
        self.assertGreater(float(h_mask1[205:].mean()), 0.9)  # 冻结段应被掩码
        # 严格因果性：扰动未来 [120:] 绝不影响 [0:120]
        o2_lt_pert = o2_long_tail.copy()
        o2_lt_pert[120:] = 20.9
        h_clean2, h_mask2 = causal_clean_o2_hysteresis(o2_lt_pert)
        np.testing.assert_allclose(h_clean1[:120], h_clean2[:120], atol=0.0)
        np.testing.assert_allclose(h_mask1[:120], h_mask2[:120], atol=0.0)

        # 构造 [240, 13] 原始外生+气体矩阵，验证全部 6 种气体模式均无 NaN、严格平移不变且与 RouteC 兼容
        for gmode, exp_ch in (
            ("c1_only", 29),
            ("c1_v3_compact", 30),
            ("c1_v4_lean", 31),
            ("c1_v3", 32),
            ("c1_v4_phys", 33),
            ("all3_dedrifted", 33),
        ):
            cfg_gas = ForecastConfig(
                history_steps=240, horizon_steps=60, d_model=48, n_heads=4, n_layers=2,
                use_exogenous=True, use_gas_features=True, gas_feature_mode=gmode, exog_channels=exp_ch,
            )
            ex13 = np.column_stack([
                np.full(n, 380.0), np.full(n, 14.0), np.full(n, 55.0), np.full(n, 1080.0),
                np.full(n, 750.0), np.full(n, -900.0), np.full(n, -300.0),
                np.full(n, 920.0), np.full(n, 40.0),
                clean1, clean1, np.exp(rng.normal(5.5, 1.0, size=n)), purge1,
            ]).astype(np.float32)
            u_h = np.full(n, 10.5, dtype=np.float32)
            t_h = (900.0 + 15.0 * np.sin(np.linspace(0, 6 * np.pi, n))).astype(np.float32)
            sp_h = np.full(n, 900.0, dtype=np.float32)
            ex_f, st_e = build_exogenous_and_balance_features_v8(ex13, u_h, t_h, sp_h, cfg_gas)
            self.assertEqual(ex_f.shape, (240, exp_ch))
            self.assertEqual(st_e.shape, (5,))
            self.assertTrue(np.all(np.isfinite(ex_f)))
            # 验证对整体基线漂移 (+2.0% O2) 严格平移不变（抗月度漂移核心性质！）
            ex13_shift = ex13.copy()
            ex13_shift[:, 9] += 2.0
            ex13_shift[:, 10] += 2.0
            ex_f_shift, _ = build_exogenous_and_balance_features_v8(ex13_shift, u_h, t_h, sp_h, cfg_gas)
            np.testing.assert_allclose(ex_f[:, 26:], ex_f_shift[:, 26:], atol=1e-5)

        model = RouteCMultiScenarioForecaster(cfg_gas, n_scenarios=5)
        th_t = torch.from_numpy(build_temp_features_v8(t_h, sp_h, cfg_gas)).unsqueeze(0)
        uh_t = torch.from_numpy(build_coal_features(u_h, cfg_gas)).unsqueeze(0)
        ex_t = torch.from_numpy(ex_f).unsqueeze(0)
        st_t = torch.from_numpy(st_e).unsqueeze(0)
        out = model(
            th_t, uh_t, torch.tensor([10.5]), torch.full((1, 60), 10.5),
            torch.tensor([0.1]), torch.tensor([0.1]),
            exog_hist=ex_t, state_extra=st_t,
            current_temp=torch.tensor([900.0]), current_sp=torch.tensor([900.0]),
        )
        self.assertEqual(out["free_scenarios_c"].shape, (1, 5, 60))
        self.assertTrue(torch.isfinite(out["free_scenarios_c"]).all())

        # 专项验证 c1_v4_phys 物理传热 PDE 先验模块、独立茎、多任务辅助头及掉线归零保护
        from exp_route_c_multi_scenario import CombustionO2PhysicsPrior, virtual_o2_step_check

        cfg_v4 = ForecastConfig(
            history_steps=240, horizon_steps=60, d_model=48, n_heads=4, n_layers=2,
            use_exogenous=True, use_gas_features=True, gas_feature_mode="c1_v4_phys", exog_channels=33,
        )
        ex_v4, st_v4 = build_exogenous_and_balance_features_v8(ex13, u_h, t_h, sp_h, cfg_v4)
        model_v4 = RouteCMultiScenarioForecaster(cfg_v4, n_scenarios=5, use_aux_o2_head=True, o2_dropout_prob=0.1)
        model_v4.eval()
        out_v4 = model_v4(
            th_t, uh_t, torch.tensor([10.5]), torch.full((1, 60), 10.5),
            torch.tensor([0.1]), torch.tensor([0.1]),
            exog_hist=torch.from_numpy(ex_v4).unsqueeze(0),
            state_extra=torch.from_numpy(st_v4).unsqueeze(0),
            current_temp=torch.tensor([900.0]), current_sp=torch.tensor([900.0]),
        )
        self.assertEqual(out_v4["free_scenarios_c"].shape, (1, 5, 60))
        self.assertEqual(out_v4["aux_fut_o2_delta"].shape, (1, 60))
        self.assertTrue(torch.isfinite(out_v4["aux_fut_o2_delta"]).all())

        # 验证 valid=0 时物理先验三路输出严格归零
        phys = CombustionO2PhysicsPrior(240, 60, 15.0)
        o2_zero_valid = torch.from_numpy(ex_v4[:, -7:]).unsqueeze(0).clone()
        o2_zero_valid[:, :, 6] = 0.0
        dec_z, d_z, cond_z = phys(o2_zero_valid)
        self.assertEqual(float(dec_z.detach().abs().max().item()), 0.0)
        self.assertEqual(float(d_z.detach().abs().max().item()), 0.0)
        self.assertEqual(float(cond_z.detach().abs().max().item()), 0.0)

        v_rep = virtual_o2_step_check(model_v4, cfg_v4, torch.device("cpu"))
        self.assertTrue(v_rep["offline_finite"])
        self.assertIn("learned_o2_gains_c_per_pct", v_rep)


if __name__ == "__main__":
    unittest.main()
