"""V9 分解炉温度多情景预测器独立部署推理封装与上线前体检脚本。

核心职责：
1. 零 CSV 依赖加载上线权重 `best.pt` 与标定元信息 `protocol.json`（强制 `strict=True` 校验权重完整性）；
2. 提供单样本在线推理接口 `V9OnlinePredictor.predict(...)`，与 `controller/service.py` 共享完全一致的
   因果特征工程，输出未来 15min（60 步×15s）的 K=5 自由演进情景、情景概率、期望轨迹、
   P10/P90 风险带、煤量阶跃响应与自适应增益/时间常数；
3. 提供命令行一键上线体检：权重 NaN 审查、虚拟煤量阶跃物理一致性检验（单调性/正号/纯滞后/线性叠加误差）、
   二阶差分平滑度检查（`|Δ²|`）与纯 CPU 单次推理 P50/P95/P99 延迟基准测试。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

MODEL_DIR = Path(__file__).resolve().parent
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from control_forecast import (
    ForecastConfig,
    build_coal_features,
    build_exogenous_and_balance_features_v8,
    build_temp_features_v8,
    coal_recent_stats,
)
from exp_route_c_multi_scenario import RouteCMultiScenarioForecaster


class V9OnlinePredictor:
    """V9 多情景分解炉温度预测器（零 CSV 依赖，支持工控机纯 CPU 毫秒级推理）。"""

    def __init__(
        self,
        checkpoint_path: str | Path,
        protocol_path: str | Path | None = None,
        device: str = "cpu",
        num_threads: int = 4,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.protocol_path = (
            Path(protocol_path)
            if protocol_path is not None
            else self.checkpoint_path.parent / "protocol.json"
        )
        self.device = torch.device(device)
        if self.device.type == "cpu" and num_threads > 0:
            torch.set_num_threads(int(num_threads))

        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        if self.protocol_path.exists():
            proto = json.loads(self.protocol_path.read_text(encoding="utf-8"))
            meta = proto.get("model_meta", {})
            cfg_raw = proto.get("config", {})
            n_scenarios = int(proto.get("n_scenarios", 5))
        else:
            meta = ckpt.get("model_meta", {})
            cfg_raw = {}
            n_scenarios = 5

        hb = tuple(
            float(x)
            for x in meta.get(
                "heat_balance_beta",
                cfg_raw.get("heat_balance_beta", (9.086435483670037, 0.028976260005033932, -0.6747474070366711)),
            )
        )
        use_gas = bool(meta.get("use_gas_features", cfg_raw.get("use_gas_features", False)))
        gas_mode = str(meta.get("gas_feature_mode", cfg_raw.get("gas_feature_mode", "all3_dedrifted" if use_gas else "none")))
        exog_ch = int(meta.get("exog_channels", cfg_raw.get("exog_channels", 26)))
        self.cfg = ForecastConfig(
            history_steps=int(cfg_raw.get("history_steps", 240)),
            horizon_steps=int(cfg_raw.get("horizon_steps", 60)),
            dt_seconds=float(cfg_raw.get("dt_seconds", 15.0)),
            d_model=int(cfg_raw.get("d_model", 96)),
            n_heads=int(cfg_raw.get("n_heads", 4)),
            n_layers=int(cfg_raw.get("n_layers", 2)),
            temperature_scale_c=float(meta.get("temperature_scale_c", cfg_raw.get("temperature_scale_c", 50.0))),
            coal_mean_tph=float(meta.get("coal_mean_tph", cfg_raw.get("coal_mean_tph", 10.529467582702637))),
            coal_scale_tph=float(meta.get("coal_scale_tph", cfg_raw.get("coal_scale_tph", 5.303619384765625))),
            heat_balance_beta=hb,
            origin_ramp_steps=float(cfg_raw.get("origin_ramp_steps", 3.0)),
            use_gas_features=use_gas,
            gas_feature_mode=gas_mode,
            exog_channels=exog_ch,
            gain_low=float(meta.get("gain_low", cfg_raw.get("gain_low", 10.0))),
            gain_high=float(meta.get("gain_high", cfg_raw.get("gain_high", 20.0))),
            prior_gain_c_per_tph=float(meta.get("prior_gain_c_per_tph", cfg_raw.get("prior_gain_c_per_tph", 15.0))),
            prior_tau_s=float(meta.get("prior_tau_s", cfg_raw.get("prior_tau_s", 200.0))),
            prior_delay_steps=int(meta.get("prior_delay_steps", cfg_raw.get("prior_delay_steps", 2))),
        )
        self.n_scenarios = n_scenarios
        self.model = RouteCMultiScenarioForecaster(self.cfg, n_scenarios=n_scenarios).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.eval()
        self.ckpt_epoch = int(ckpt.get("epoch", -1))
        self.data_end = ckpt.get("data_end", None)

    def _prepare_tensors(
        self,
        temp_hist: np.ndarray,
        coal_hist: np.ndarray,
        exog_hist: np.ndarray,
        current_sp: float,
        sp_hist: np.ndarray | None = None,
        future_coal: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        """将 240 步×15s 物理历史序列构造为模型输入张量（与 controller/service.py 完全同源，严格因果）。

        参数：
        - temp_hist: [240]，分解炉出口温度历史 (℃)
        - coal_hist: [240]，尾煤实际流量历史 (t/h)
        - exog_hist: [240, 9]，9 维上游外生状态历史 [kiln_feed, alt_fuel, c5b_valve, sat_temp,
          kiln_current, decompose_press, ladder_pressure, ladder_med, ladder_hot]
        - current_sp: 当前温度设定值 (℃)
        - sp_hist: 可选 [240] 温度设定值历史 (℃)；为 None 时默认常值 current_sp
        - future_coal: 可选 [60] 未来假设尾煤计划 (t/h)；为 None 时默认维持当前尾煤不变
        """
        th_raw = np.asarray(temp_hist, dtype=np.float32)
        ch_raw = np.asarray(coal_hist, dtype=np.float32)
        ex_raw = np.asarray(exog_hist, dtype=np.float32)
        if th_raw.shape != (self.cfg.history_steps,) or ch_raw.shape != (self.cfg.history_steps,):
            raise ValueError(f"temp_hist/coal_hist 维度必须为 ({self.cfg.history_steps},)")
        exp_cols = 13 if self.cfg.use_gas_features else 9
        if ex_raw.shape != (self.cfg.history_steps, exp_cols):
            raise ValueError(f"exog_hist 维度必须为 ({self.cfg.history_steps}, {exp_cols})")

        sp_h = (
            np.full(self.cfg.history_steps, float(current_sp), dtype=np.float32)
            if sp_hist is None
            else np.asarray(sp_hist, dtype=np.float32)
        )
        cur_t = float(th_raw[-1])
        cur_u = float(ch_raw[-1])
        if future_coal is None:
            fc_raw = np.full(self.cfg.horizon_steps, cur_u, dtype=np.float32)
        else:
            fc_raw = np.asarray(future_coal, dtype=np.float32)

        # 公式: 与 WindowDataset / controller/service.py 完全一致的因果特征构造
        th_feat = build_temp_features_v8(th_raw, sp_h, self.cfg)                                         # [240, 4]
        uh_feat = build_coal_features(ch_raw, self.cfg)                                                  # [240, 3]
        ex_feat, st_ex = build_exogenous_and_balance_features_v8(ex_raw, ch_raw, th_raw, sp_h, self.cfg) # [240, 12], [5]
        c_mean, c_std = coal_recent_stats(ch_raw, self.cfg)

        return {
            "th": torch.from_numpy(th_feat).unsqueeze(0).to(self.device),            # [1, 240, 4]
            "ch": torch.from_numpy(uh_feat).unsqueeze(0).to(self.device),            # [1, 240, 3]
            "cc": torch.tensor([cur_u], dtype=torch.float32, device=self.device),    # [1]
            "fc": torch.from_numpy(fc_raw).unsqueeze(0).to(self.device),             # [1, 60]
            "cm": torch.tensor([c_mean], dtype=torch.float32, device=self.device),   # [1]
            "cs": torch.tensor([c_std], dtype=torch.float32, device=self.device),    # [1]
            "ex": torch.from_numpy(ex_feat).unsqueeze(0).to(self.device),            # [1, 240, 12]
            "se": torch.from_numpy(st_ex).unsqueeze(0).to(self.device),              # [1, 5]
            "ct": torch.tensor([cur_t], dtype=torch.float32, device=self.device),    # [1]
            "csp": torch.tensor([float(current_sp)], dtype=torch.float32, device=self.device),  # [1]
        }

    @torch.inference_mode()
    def predict(
        self,
        temp_hist: np.ndarray,
        coal_hist: np.ndarray,
        exog_hist: np.ndarray,
        current_sp: float = 900.0,
        sp_hist: np.ndarray | None = None,
        future_coal: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """执行单次前向预测并返回物理量纲结果（单位：℃、t/h、s、ms）。"""
        t0 = time.perf_counter()
        inp = self._prepare_tensors(temp_hist, coal_hist, exog_hist, current_sp, sp_hist, future_coal)
        out = self.model(
            inp["th"], inp["ch"], inp["cc"], inp["fc"], inp["cm"], inp["cs"],
            exog_hist=inp["ex"], state_extra=inp["se"], detach_forced=True,
            current_temp=inp["ct"], current_sp=inp["csp"],
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0

        cur_t = float(temp_hist[-1])
        free_sc = out["free_scenarios_c"][0].cpu().numpy().astype(np.float64)     # [5, 60] ℃
        probs = out["scenario_probs"][0].cpu().numpy().astype(np.float64)         # [5]
        free_mean = out["free_delta_c"][0].cpu().numpy().astype(np.float64)       # [60] ℃
        forced_d = out["forced_delta_c"][0].cpu().numpy().astype(np.float64)      # [60] ℃
        total_d = out["temperature_delta_c"][0].cpu().numpy().astype(np.float64)  # [60] ℃
        sr_full = out["step_response_full"][0].cpu().numpy().astype(np.float64)   # [60] ℃/(t/h)
        lo_sp = out["lower_spread_c"][0].cpu().numpy().astype(np.float64)         # [60] ℃
        hi_sp = out["upper_spread_c"][0].cpu().numpy().astype(np.float64)         # [60] ℃
        return {
            "current_temp_c": cur_t,
            "free_scenarios_c": free_sc,
            "scenario_probs": probs,
            "free_mean_delta_c": free_mean,
            "forced_delta_c": forced_d,
            "total_delta_c": total_d,
            "total_abs_temp_c": cur_t + total_d,
            "q10_abs_temp_c": cur_t + total_d - lo_sp,
            "q90_abs_temp_c": cur_t + total_d + hi_sp,
            "step_response_full": sr_full,
            "k_t_c_per_tph": float(out["k_t"][0].item()),
            "tau_t_s": float(out["tau_t"][0].item()),
            "infer_ms": float(infer_ms),
        }

    def run_deployment_audit(self, n_warmup: int = 10, n_bench: int = 100) -> dict[str, Any]:
        """执行部署前一键体检：权重有限性、虚拟煤量阶跃物理检验、平滑度检查与 CPU 延迟基准。"""
        bad_params = [
            name for name, tensor in list(self.model.named_parameters()) + list(self.model.named_buffers())
            if not torch.isfinite(tensor).all()
        ]
        n_params = sum(p.numel() for p in self.model.parameters())

        # 构造贴近真实工况的 60min 合成周期波动窗口（20min 周期 ±18℃ + 闭环煤量反相动作）
        t_axis = np.arange(self.cfg.history_steps, dtype=np.float32) * float(self.cfg.dt_seconds)
        temp_h = 900.0 + 18.0 * np.sin(2.0 * np.pi * t_axis / 1200.0)
        coal_h = np.clip(10.5 - 1.2 * np.sin(2.0 * np.pi * t_axis / 1200.0), 4.0, 22.0)
        exog_h = np.column_stack([
            np.full(self.cfg.history_steps, 290.0, dtype=np.float32),   # kiln_feed (t/h)
            np.full(self.cfg.history_steps, 8.5, dtype=np.float32),     # alt_fuel (t/h)
            np.full(self.cfg.history_steps, 55.0, dtype=np.float32),    # c5b_valve (%)
            np.full(self.cfg.history_steps, 1080.0, dtype=np.float32),  # sat_temp (℃)
            np.full(self.cfg.history_steps, 520.0, dtype=np.float32),   # kiln_current (A)
            np.full(self.cfg.history_steps, -1200.0, dtype=np.float32), # decompose_press (Pa)
            np.full(self.cfg.history_steps, -220.0, dtype=np.float32),  # ladder_pressure (Pa)
            870.0 + 15.0 * np.sin(2.0 * np.pi * (t_axis + 180.0) / 1200.0),  # ladder_med (℃)
            905.0 + 18.0 * np.sin(2.0 * np.pi * (t_axis + 180.0) / 1200.0),  # ladder_hot (℃)
        ]).astype(np.float32)
        if self.cfg.use_gas_features:
            gas_pad = np.column_stack([
                3.0 - 0.5 * np.sin(2.0 * np.pi * t_axis / 1200.0),          # c1_o2 (%)
                2.5 - 0.4 * np.sin(2.0 * np.pi * t_axis / 1200.0),          # decomp_o2 (%)
                np.full(self.cfg.history_steps, 200.0, dtype=np.float32),   # co (ppm)
                np.zeros(self.cfg.history_steps, dtype=np.float32),         # purge_flag
            ]).astype(np.float32)
            exog_h = np.concatenate([exog_h, gas_pad], axis=1)

        cur_u = float(coal_h[-1])
        res_0 = self.predict(temp_h, coal_h, exog_h, current_sp=900.0, future_coal=np.full(60, cur_u, dtype=np.float32))
        res_p1 = self.predict(temp_h, coal_h, exog_h, current_sp=900.0, future_coal=np.full(60, cur_u + 1.0, dtype=np.float32))
        res_m1 = self.predict(temp_h, coal_h, exog_h, current_sp=900.0, future_coal=np.full(60, cur_u - 1.0, dtype=np.float32))
        res_p2 = self.predict(temp_h, coal_h, exog_h, current_sp=900.0, future_coal=np.full(60, cur_u + 2.0, dtype=np.float32))

        # 虚拟阶跃物理一致性检验
        # 公式: ΔT(+1) = y(u0+1) - y(u0); 线性叠加误差 = max_h |ΔT(+2) - 2·ΔT(+1)|
        dt_p1 = res_p1["total_delta_c"] - res_0["total_delta_c"]
        dt_m1 = res_m1["total_delta_c"] - res_0["total_delta_c"]
        dt_p2 = res_p2["total_delta_c"] - res_0["total_delta_c"]
        monotonic_ok = bool(np.all(np.diff(dt_p1) >= -1e-5))
        sign_ok = bool(dt_p1[-1] > 5.0 and dt_m1[-1] < -5.0)
        superposition_err = float(np.max(np.abs(dt_p2 - 2.0 * dt_p1)))
        symmetry_err = float(np.max(np.abs(dt_p1 + dt_m1)))
        dead_time_15s_zero_ok = bool(abs(dt_p1[0]) < 1e-4)  # 最小物理纯滞后 15s（第 1 步）必须严格为 0

        # 平滑度检验（二阶差分 |Δ²free_mean| 与情景均值）
        fm = res_0["free_mean_delta_c"]
        d2_free_mean = float(np.mean(np.abs(fm[2:] - 2.0 * fm[1:-1] + fm[:-2])))
        fsc = res_0["free_scenarios_c"]
        d2_sc_mean = float(np.mean(np.abs(fsc[:, 2:] - 2.0 * fsc[:, 1:-1] + fsc[:, :-2])))
        prob_ent = float(-np.sum(res_0["scenario_probs"] * np.log(np.clip(res_0["scenario_probs"], 1e-8, 1.0))))

        # CPU 端到端推理延迟基准测试（含特征构造 + PyTorch 前向）
        for _ in range(n_warmup):
            self.predict(temp_h, coal_h, exog_h, current_sp=900.0)
        latencies = [self.predict(temp_h, coal_h, exog_h, current_sp=900.0)["infer_ms"] for _ in range(n_bench)]
        lat_arr = np.asarray(latencies, dtype=np.float64)

        all_pass = (
            len(bad_params) == 0
            and monotonic_ok
            and sign_ok
            and dead_time_15s_zero_ok
            and superposition_err < 1e-4
            and symmetry_err < 1e-4
            and d2_free_mean < 1.0
        )
        return {
            "all_pass": all_pass,
            "checkpoint": str(self.checkpoint_path),
            "device": str(self.device),
            "epoch": self.ckpt_epoch,
            "data_end": self.data_end,
            "n_parameters": int(n_params),
            "non_finite_params": bad_params,
            "physics_check": {
                "k_t_c_per_tph": round(res_0["k_t_c_per_tph"], 4),
                "tau_t_s": round(res_0["tau_t_s"], 2),
                "step_plus1_15s_c": round(float(dt_p1[0]), 6),
                "step_plus1_30s_c": round(float(dt_p1[1]), 4),
                "step_plus1_15m_c": round(float(dt_p1[-1]), 4),
                "step_minus1_15m_c": round(float(dt_m1[-1]), 4),
                "step_plus2_15m_c": round(float(dt_p2[-1]), 4),
                "dead_time_15s_zero_ok": dead_time_15s_zero_ok,
                "monotonic_non_decreasing": monotonic_ok,
                "sign_ok": sign_ok,
                "superposition_max_err_c": round(superposition_err, 6),
                "symmetry_max_err_c": round(symmetry_err, 6),
            },
            "smoothness_and_scenarios": {
                "mean_abs_d2_free_mean_c": round(d2_free_mean, 4),
                "mean_abs_d2_scenarios_c": round(d2_sc_mean, 4),
                "scenario_probs": [round(float(x), 4) for x in res_0["scenario_probs"]],
                "scenario_prob_entropy": round(prob_ent, 4),
            },
            "latency_ms": {
                "iters": int(n_bench),
                "p50": round(float(np.percentile(lat_arr, 50)), 2),
                "p95": round(float(np.percentile(lat_arr, 95)), 2),
                "p99": round(float(np.percentile(lat_arr, 99)), 2),
                "mean": round(float(np.mean(lat_arr)), 2),
            },
        }


def main() -> None:
    p = argparse.ArgumentParser(description="V9 上线前独立 CPU 推理与物理体检工具")
    p.add_argument("--checkpoint-dir", required=True, help="包含 best.pt 与 protocol.json 的模型目录")
    p.add_argument("--device", default="cpu", help="推理设备（默认 cpu）")
    p.add_argument("--threads", type=int, default=4, help="CPU 推理线程数")
    p.add_argument("--bench-iters", type=int, default=100, help="延迟压测迭代次数")
    p.add_argument("--out-json", default=None, help="可选：保存体检报告 JSON 路径")
    args = p.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    predictor = V9OnlinePredictor(
        checkpoint_path=ckpt_dir / "best.pt",
        protocol_path=ckpt_dir / "protocol.json",
        device=args.device,
        num_threads=args.threads,
    )
    report = predictor.run_deployment_audit(n_warmup=10, n_bench=args.bench_iters)
    txt = json.dumps(report, ensure_ascii=False, indent=2)
    print(txt)
    if args.out_json:
        Path(args.out_json).write_text(txt, encoding="utf-8")
    if not report["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
