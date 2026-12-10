"""分解炉尾煤「预测 + 控制」极简 HTTP 子服务（对接现有 APC 平台）。

核心定位：
- 后台守护线程按 `iiot-platform` 协议自动采集实时测点并维护 60min (240步×15s) 环形历史队列，
  启动时自动从 InfluxDB 拉取过去 60min 完成秒级冷启动回填；
- 现有 APC 平台只需传入极简配置项（尾煤上下限、分解炉温度安全边际、dmv 上限、设定值等），
  调用 `POST /v1/control` 即可在 ~5ms（纯 CPU）内获得目标煤量 `mv_target`、增量 `dmv` 与未来 15min 多情景预测。

启动示例：
    python3 controller/service.py --config controller/service_config.yaml --port 8090
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import asynccontextmanager
import copy
from datetime import datetime
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
import torch
import uvicorn
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "model_1116"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from control_forecast import (
    ForecastConfig,
    aggregate_healthy_ladder_temps,
    build_coal_features,
    build_exogenous_and_balance_features_v8,
    build_temp_features_v8,
    causal_clean_o2,
    causal_clean_o2_hysteresis,
    coal_recent_stats,
)
from exp_route_c_multi_scenario import RouteCMultiScenarioForecaster
from v10_compact_forecaster import (
    CompactTCNScenarioForecaster,
    CompactV10Config,
    _build_fopdt_step_np,
    build_compact_aux_10ch,
    causal_clean_o2_v10,
)

from controller.iot_buffer import (
    CORE_FIELDS,
    CalcinerHistoryBuffer,
    IIoTDataClient,
    LADDER_FIELDS,
    LiveDataProvider,
)
from controller.mpc_controller import MPCConfig, V9ScenarioMPCController

logger = logging.getLogger("fjl_mpc_service")


# ---------------------------------------------------------------------------
# API 请求 / 响应模型（极简配置项入参，零历史数组负担）
# ---------------------------------------------------------------------------

class ControlRequest(BaseModel):
    """APC 平台每次调用传入的实时配置项（全部可选，未传项自动取 IoT 实时值或服务默认配置）。"""

    mv_low: float | None = Field(default=None, description="尾煤下限 (t/h)，默认取 IoT APC_WMC_MVL 或配置值")
    mv_high: float | None = Field(default=None, description="尾煤上限 (t/h)，默认取 IoT APC_WMC_MVH 或配置值")
    dmv_max: float | None = Field(default=None, gt=0.0, description="单控制拍 (默认 5s) 最大允许变化幅值 |dmv| 上限 (t/h)")
    temp_low: float | None = Field(default=None, description="分解炉温度安全下边际 (℃)，默认 880.0")
    temp_high: float | None = Field(default=None, description="分解炉温度安全上边际 (℃)，默认 930.0")
    sp: float | None = Field(default=None, description="分解炉温度设定值 SP (℃)，默认取 IoT APC_WMC_SP")
    mv_current: float | None = Field(default=None, description="可选：指定本拍增量起点基准煤量 (t/h)，默认取实时 feed_actual")
    # 可选微调旋钮（一般无需传，保持 V3 5s 最优默认）
    w_low: float | None = Field(default=None, ge=0.0, description="欠温越界惩罚权重（默认 12.0，防灭火优先）")
    w_high: float | None = Field(default=None, ge=0.0, description="超温越界惩罚权重（默认 8.0）")
    w_move: float | None = Field(default=None, ge=0.0, description="尾煤动作阻尼权重 R（15s 基准默认 220.0，5s 内部自动尺度换算）")
    dmv_deadband: float | None = Field(default=None, ge=0.0, description="安全区内部防抖死区 (t/h，5s 默认 0.01)")
    pred_start_s: float | None = Field(default=None, ge=0.0, description="DMC 最小预测时域死区屏蔽秒数 N1（默认 45.0s）")
    reset_state: bool = Field(default=False, description="手切自动时可置 true 重置内部 IMC 滤波与热启动状态")


class StepResponseUpdateRequest(BaseModel):
    """看板/API 热更新双燃料阶跃响应参数的请求模型（全部字段可选，带严格物理安全范围校验）。"""

    coal_gain_c_per_tph: float | None = Field(default=None, ge=1.0, le=40.0, description="尾煤稳态增益 K_u (℃/(t/h))")
    coal_tau_s: float | None = Field(default=None, ge=30.0, le=900.0, description="尾煤二阶 Erlang 主时间常数 τ_u0 (s)")
    coal_dead_s: float | None = Field(default=None, ge=15.0, le=120.0, description="尾煤纯滞后 θ_u0 (s，严格 >=15s 保零代数环)")
    af_gain_c_per_tph: float | None = Field(default=None, ge=0.0, le=30.0, description="替代燃料短期在途增益 K_af (℃/(t/h))")
    af_tau_s: float | None = Field(default=None, ge=30.0, le=900.0, description="替代燃料主时间常数 τ_af0 (s)")
    af_dead_s: float | None = Field(default=None, ge=15.0, le=600.0, description="替代燃料输送与燃烧纯滞后 θ_af0 (s)")
    kinetics_alpha_temp: float | None = Field(default=None, ge=0.0, le=0.50, description="阿伦尼乌斯温度动力学加速系数 α_T (0=固定阶跃核)")
    pred_start_s: float | None = Field(default=None, ge=0.0, le=180.0, description="MPC 最小预测时域死区屏蔽秒数 N1 (s)")
    reset_default: bool = Field(default=False, description="置 true 时一键恢复权重内原始辨识参数")
    persist: bool = Field(default=False, description="置 true 时同步写入服务 YAML 配置文件，重启不丢失")


class MPCWeightsUpdateRequest(BaseModel):
    """看板/API 无扰热更新控制器温度上下限越界惩罚权重 (w_low / w_high) 的请求模型。"""

    w_low: float | None = Field(default=None, ge=0.0, le=200.0, description="欠温 (<temp_low) 越界基础权重，越大保下限越强")
    w_high: float | None = Field(default=None, ge=0.0, le=200.0, description="超温 (>temp_high) 越界基础权重，越大压上限越强")
    reset_default: bool = Field(default=False, description="置 true 时一键恢复服务启动时的默认权重")
    persist: bool = Field(default=False, description="置 true 时同步原子写入服务 YAML 的 default_mpc，重启保留")


# ---------------------------------------------------------------------------
# 预测 + 控制执行引擎（线程安全，封装 V9 推理与 M2_Robust_IMC_V2）
# ---------------------------------------------------------------------------

class V9ControlEngine:
    """加载锁模 V9 权重，消费后台环形队列，按实时配置项计算下一拍控制输出与 15min 预测。"""

    def __init__(
        self,
        cfg_dict: dict[str, Any],
        provider: LiveDataProvider | None = None,
        config_path: str | Path | None = None,
    ):
        self.cfg_dict = cfg_dict
        self.config_path: Path | None = Path(config_path) if config_path is not None else None
        svc = cfg_dict.get("service", {})
        meta = cfg_dict.get("model_meta", {})
        self.def_mpc = cfg_dict.get("default_mpc", {})
        iiot_cfg = cfg_dict.get("iiot", {}) or {}
        self.company = str(svc.get("company") or iiot_cfg.get("company") or "未配置子公司").strip()
        self.line_name = str(svc.get("line_name", "") or "").strip()
        self.site_label = f"{self.company} · {self.line_name}" if self.line_name else self.company
        self.max_data_age_s = float(svc.get("max_data_age_seconds", 30.0))
        self.control_step_s = float(svc.get("control_step_seconds", svc.get("poll_seconds", 5.0)))
        self.min_control_interval_s = float(svc.get("min_control_interval_seconds", 0.5 * self.control_step_s))
        self.enable_actuator_pending_comp = bool(svc.get("enable_actuator_pending_comp", True))

        # 1. 加载锁模权重（自动/显式支持 V10.1 极简动力学预测器与 V9 历史兼容分支）
        req_dev = str(svc.get("device", "cpu"))
        self.device = torch.device(req_dev if (req_dev == "cpu" or torch.cuda.is_available()) else "cpu")
        if self.device.type == "cpu":
            # 纯 CPU 推理时限制 OpenMP 线程数，避免多核工控机线程自旋争抢导致 200ms+ 抖动
            n_threads = int(svc.get("torch_num_threads", 1))
            if n_threads > 0:
                try:
                    torch.set_num_threads(n_threads)
                except Exception:
                    pass
        ckpt_path = Path(svc.get("model_checkpoint", "model_1116/sa208_control_forecast_v9/best.pt"))
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT_DIR / ckpt_path
        self.ckpt_path = ckpt_path

        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        req_arch = str(svc.get("model_arch", "auto")).strip().lower()
        ckpt_cfg_dict = ckpt.get("config") if isinstance(ckpt, dict) else None
        is_v10_ckpt = isinstance(ckpt_cfg_dict, dict) and ("n_smooth_basis" in ckpt_cfg_dict)
        self.model_arch: str = "v10_compact" if (req_arch == "v10_compact" or (req_arch == "auto" and is_v10_ckpt)) else "v9"

        self.fcfg: ForecastConfig | None = None
        self.v10_cfg: CompactV10Config | None = None
        self._v10_af_imp: np.ndarray | None = None

        if self.model_arch == "v10_compact":
            if not isinstance(ckpt_cfg_dict, dict):
                raise ValueError(f"V10.1 权重缺少 config 字典: {self.ckpt_path}")
            self.v10_cfg = CompactV10Config(**ckpt_cfg_dict)
            self.model = CompactTCNScenarioForecaster(self.v10_cfg).to(self.device)
            self.model.load_state_dict(ckpt["state_dict"], strict=True)
            self.model.eval()
            _, self._v10_af_imp = _build_fopdt_step_np(
                self.v10_cfg.kernel_steps,
                self.v10_cfg.dt_seconds,
                self.v10_cfg.af_tau_s,
                self.v10_cfg.af_dead_s,
                order=self.v10_cfg.kernel_order,
            )
            self.history_steps = int(self.v10_cfg.history_steps)
            self.horizon_steps = int(self.v10_cfg.horizon_steps)
            self.dt_seconds = float(self.v10_cfg.dt_seconds)
            self.model_version = (
                "V10.2_GlobalPrecursor_M2_Robust_IMC_5s"
                if bool(getattr(self.v10_cfg, "use_global_precursor_ch", False))
                else "V10.1_Kinetics_M2_Robust_IMC_5s"
            )
        else:
            use_gas = bool(meta.get("use_gas_features", False))
            gas_mode = str(meta.get("gas_feature_mode", "all3_dedrifted" if use_gas else "none"))
            exog_ch = int(meta.get("exog_channels", 26))
            self.fcfg = ForecastConfig(
                history_steps=int(svc.get("history_steps", 240)),
                horizon_steps=60,
                d_model=96,
                n_heads=4,
                n_layers=2,
                temperature_scale_c=float(meta.get("temperature_scale_c", 50.0)),
                coal_mean_tph=float(meta.get("coal_mean_tph", 10.529467582702637)),
                coal_scale_tph=float(meta.get("coal_scale_tph", 5.303619384765625)),
                heat_balance_beta=tuple(float(x) for x in meta.get("heat_balance_beta", [9.086435, 0.028976, -0.674747])),
                origin_ramp_steps=3.0,
                use_gas_features=use_gas,
                gas_feature_mode=gas_mode,
                exog_channels=exog_ch,
                gain_low=float(meta.get("gain_low", 10.0)),
                gain_high=float(meta.get("gain_high", 20.0)),
                prior_gain_c_per_tph=float(meta.get("prior_gain_c_per_tph", 15.0)),
                prior_tau_s=float(meta.get("prior_tau_s", 200.0)),
                prior_delay_steps=int(meta.get("prior_delay_steps", 2)),
            )
            self.model = RouteCMultiScenarioForecaster(self.fcfg, n_scenarios=5).to(self.device)
            self.model.load_state_dict(ckpt["state_dict"], strict=True)
            self.model.eval()
            self.history_steps = int(self.fcfg.history_steps)
            self.horizon_steps = int(self.fcfg.horizon_steps)
            self.dt_seconds = float(self.fcfg.dt_seconds)
            self.model_version = "V9_smooth_M2_Robust_IMC_V3_5s"

        # 3. 初始化多情景鲁棒 MPC 控制器（支持每次请求热覆盖配置项）与同拍防重入缓存
        self._model_lock = threading.RLock()
        self._ctrl_lock = threading.Lock()
        self._default_step_response: dict[str, float | int] = self._snapshot_step_response_params()
        self._default_mpc_weights: dict[str, float] = {
            "w_low": round(float(self.def_mpc.get("w_low", 14.0)), 4),
            "w_high": round(float(self.def_mpc.get("w_high", 11.0)), 4),
        }
        # 若 YAML 持久化配置了 step_response 覆盖项，则在启动阶段自动热加载
        init_sr = cfg_dict.get("step_response")
        if self.model_arch == "v10_compact" and isinstance(init_sr, dict) and init_sr:
            self._apply_step_response_values(init_sr)
        self.controller = V9ScenarioMPCController(self._build_mpc_config(None))
        self._last_ctrl_mono: float | None = None
        self._last_ctrl_wall_ts: float = 0.0
        self._last_ctrl_key: tuple | None = None
        self._last_ctrl_result: dict[str, Any] | None = None
        self._last_dashboard_decision: dict[str, Any] | None = None
        self._recent_decisions: deque[dict[str, Any]] = deque(maxlen=60)

        # 4. 决策轨迹轮转日志（仅生产运行 provider=None 且配置非空时落盘，避免污染单测）
        self._trace_logger: logging.Logger | None = None
        trace_path_str = str(svc.get("trace_log_path", "") or "").strip()
        if provider is None and trace_path_str:
            tp = Path(trace_path_str)
            if not tp.is_absolute():
                tp = ROOT_DIR / tp
            try:
                tp.parent.mkdir(parents=True, exist_ok=True)
                tlog = logging.getLogger(f"fjl_control_trace_{id(self)}")
                tlog.setLevel(logging.INFO)
                tlog.propagate = False
                handler = RotatingFileHandler(str(tp), maxBytes=20 * 1024 * 1024, backupCount=5, encoding="utf-8")
                handler.setFormatter(logging.Formatter("%(message)s"))
                tlog.addHandler(handler)
                self._trace_logger = tlog
            except Exception as exc:
                logger.warning("初始化决策轨迹日志失败 (%s): %s", tp, exc)

        # 5. 初始化后台 IIoT 5s 滑动采集与 60min 环形缓冲（含逐点新鲜度看门狗）
        tags_cfg = cfg_dict.get("tags", {}) or {}
        cfg_ladders = sorted(k for k in tags_cfg if str(k).startswith("ladder_t"))
        self.ladder_fields: tuple[str, ...] = tuple(cfg_ladders) if cfg_ladders else LADDER_FIELDS
        extra_gas_fields: tuple[str, ...] = ()
        self._co_field: str = "decomp_co"
        self.v10_use_o2: bool = bool(getattr(self.v10_cfg, "use_o2_sensor", True)) if self.v10_cfg is not None else False
        self._v10_o2_field: str | None = None
        if self.model_arch == "v10_compact":
            if self.v10_use_o2:
                self._v10_o2_field = "c1_o2" if "c1_o2" in tags_cfg else ("decomp_o2" if "decomp_o2" in tags_cfg else "c1_o2")
                extra_gas_fields = (self._v10_o2_field,)
            else:
                extra_gas_fields = ()
        elif self.fcfg is not None and self.fcfg.use_gas_features:
            self._co_field = "decomp_co" if "decomp_co" in tags_cfg else ("c1_co" if "c1_co" in tags_cfg else "decomp_co")
            extra_gas_fields = ("c1_o2", "decomp_o2", self._co_field)
        self.o2_mode: str = (
            ("on" if self.v10_use_o2 else "off")
            if self.model_arch == "v10_compact"
            else ("on" if (self.fcfg is not None and self.fcfg.use_gas_features) else "off")
        )
        active_fields = tuple(dict.fromkeys([
            *(f for f in CORE_FIELDS if not f.startswith("ladder_t")),
            *self.ladder_fields,
            *extra_gas_fields,
        ]))
        self.provider: LiveDataProvider = provider if provider is not None else IIoTDataClient(cfg_dict)
        model_step_s = float(svc.get("model_step_seconds", svc.get("step_seconds", 15.0)))
        self.buffer = CalcinerHistoryBuffer(
            provider=self.provider,
            history_steps=self.history_steps,
            poll_seconds=float(svc.get("poll_seconds", 5.0)),
            step_seconds=model_step_s,
            max_temp_jump_c=float(svc.get("max_temp_jump_c", 10.0)),
            max_tag_age_s=self.max_data_age_s,
            active_fields=active_fields,
        )

    def _build_mpc_config(self, req: ControlRequest | None) -> MPCConfig:
        """融合服务默认配置与本次请求实时透传的参数。"""
        svc = self.cfg_dict.get("service", {})
        d = self.def_mpc
        model_dt = float(svc.get("model_step_seconds", svc.get("step_seconds", 15.0)))
        ctrl_dt = float(svc.get("control_step_seconds", svc.get("poll_seconds", 5.0)))
        return MPCConfig(
            mode=str(d.get("mode", "scenario")),
            dt_s=ctrl_dt,
            model_dt_s=model_dt,
            pred_horizon=int(d.get("pred_horizon", 60)),
            pred_start_s=float(req.pred_start_s if (req and req.pred_start_s is not None) else d.get("pred_start_s", 45.0)),
            pred_end_s=float(d.get("pred_end_s", 600.0)),
            ctrl_horizon=int(d.get("ctrl_horizon", 3)),
            move_block_seconds=tuple(float(x) for x in d.get("move_block_seconds", [])),
            du_max=float(req.dmv_max if (req and req.dmv_max is not None) else d.get("dmv_max", 0.30)),
            du_deadband=float(req.dmv_deadband if (req and req.dmv_deadband is not None) else d.get("dmv_deadband", 0.01)),
            temp_low_c=float(req.temp_low if (req and req.temp_low is not None) else d.get("temp_low", 880.0)),
            temp_high_c=float(req.temp_high if (req and req.temp_high is not None) else d.get("temp_high", 930.0)),
            w_track=float(d.get("w_track", 2.5)),
            w_low=float(req.w_low if (req and req.w_low is not None) else d.get("w_low", 14.0)),
            w_high=float(req.w_high if (req and req.w_high is not None) else d.get("w_high", 11.0)),
            w_move=float(req.w_move if (req and req.w_move is not None) else d.get("w_move", 75.0)),
            w_accel=float(d.get("w_accel", 8.0)),
            over_huber_delta_c=float(d.get("over_huber_delta_c", 35.0)),
            under_huber_delta_c=float(d.get("under_huber_delta_c", 25.0)),
            risk_beta=float(d.get("risk_beta", 0.00008)),
            risk_weight=float(d.get("risk_weight", 0.15)),
            risk_weight_low=(None if d.get("risk_weight_low") is None else float(d.get("risk_weight_low"))),
            risk_weight_high=(None if d.get("risk_weight_high") is None else float(d.get("risk_weight_high"))),
            temp_low_margin_c=float(d.get("temp_low_margin_c", 0.0)),
            mean_zone_weight=float(d.get("mean_zone_weight", 3.0)),
            horizon_decay=float(d.get("horizon_decay", 0.025)),
            pred_filter_alpha=float(d.get("pred_filter_alpha", 0.55)),
            pred_filter_alpha_max=float(d.get("pred_filter_alpha_max", 0.70)),
            imc_innov_low_c=float(d.get("imc_innov_low_c", 4.0)),
            imc_innov_high_c=float(d.get("imc_innov_high_c", 15.0)),
            robust_gain_scales=tuple(float(x) for x in d.get("robust_gain_scales", [1.0, 1.28])),
            robust_gain_weights=tuple(float(x) for x in d.get("robust_gain_weights", [0.65, 0.35])),
            adapt_move_damping=bool(d.get("adapt_move_damping", self.model_arch == "v10_compact")),
            adapt_move_min_scale=float(d.get("adapt_move_min_scale", 0.45)),
            adapt_move_max_scale=float(d.get("adapt_move_max_scale", 1.60)),
            adapt_ref_gain_c_per_tph=float(
                d.get("adapt_ref_gain_c_per_tph", self.v10_cfg.coal_gain_c_per_tph if self.v10_cfg is not None else 15.0)
            ),
            adapt_ref_tau_s=float(
                d.get("adapt_ref_tau_s", self.v10_cfg.coal_tau_s if self.v10_cfg is not None else 200.0)
            ),
            adapt_ref_dead_s=float(
                d.get("adapt_ref_dead_s", self.v10_cfg.coal_dead_s if self.v10_cfg is not None else 30.0)
            ),
        )

    def _snapshot_step_response_params(self) -> dict[str, float | int]:
        """读取当前生效的阶跃响应物理核参数快照（用于默认值留档与看板回显）。"""
        pred_start_s = float(self.def_mpc.get("pred_start_s", 45.0))
        if self.model_arch == "v10_compact" and self.v10_cfg is not None:
            return {
                "coal_gain_c_per_tph": round(float(self.v10_cfg.coal_gain_c_per_tph), 4),
                "coal_tau_s": round(float(self.v10_cfg.coal_tau_s), 2),
                "coal_dead_s": round(float(self.v10_cfg.coal_dead_s), 2),
                "af_gain_c_per_tph": round(float(self.v10_cfg.af_gain_c_per_tph), 4),
                "af_tau_s": round(float(self.v10_cfg.af_tau_s), 2),
                "af_dead_s": round(float(self.v10_cfg.af_dead_s), 2),
                "kinetics_alpha_temp": round(float(self.v10_cfg.kinetics_alpha_temp), 4),
                "kernel_order": int(self.v10_cfg.kernel_order),
                "pred_start_s": round(pred_start_s, 2),
            }
        assert self.fcfg is not None
        return {
            "coal_gain_c_per_tph": round(float(self.fcfg.prior_gain_c_per_tph), 4),
            "coal_tau_s": round(float(self.fcfg.prior_tau_s), 2),
            "coal_dead_s": round(float(self.fcfg.prior_delay_steps) * float(self.dt_seconds), 2),
            "af_gain_c_per_tph": 0.0,
            "af_tau_s": 260.0,
            "af_dead_s": 180.0,
            "kinetics_alpha_temp": 0.0,
            "kernel_order": 1,
            "pred_start_s": round(pred_start_s, 2),
        }

    def _apply_step_response_values(self, updates: dict[str, Any]) -> None:
        """在锁内原子更新 V10.1 双燃料物理核（前后端同源生效）及 MPC 阻尼参考核。

        公式:
          s_c(t) = 1 - (1 + (t - θ_c)/τ_c) * exp(-(t - θ_c)/τ_c)  (二阶 Erlang, t > θ_c)
          更新 DualFuelKineticsPhysicsLayer 的 buffer (k_u, tau_u0, dead_u0, k_af, tau_af0, dead_af0, alpha_temp)
          后，前端燃料剥离、后端在途煤尾迹与未来受迫矩阵 A 立即保持 100% 物理同源。
        """
        if self.model_arch != "v10_compact" or self.v10_cfg is None:
            raise ValueError("当前仅 V10.1 动力学模型支持在线热修改阶跃响应参数")

        from dataclasses import replace as dc_replace

        cfg = self.v10_cfg
        phys = self.model.physics
        cfg_patch: dict[str, Any] = {}

        if updates.get("coal_gain_c_per_tph") is not None:
            v = float(updates["coal_gain_c_per_tph"])
            cfg_patch["coal_gain_c_per_tph"] = v
            phys.k_u.fill_(v)
        if updates.get("coal_tau_s") is not None:
            v = float(updates["coal_tau_s"])
            cfg_patch["coal_tau_s"] = v
            phys.tau_u0.fill_(v)
        if updates.get("coal_dead_s") is not None:
            v = max(float(self.dt_seconds), float(updates["coal_dead_s"]))
            cfg_patch["coal_dead_s"] = v
            phys.dead_u0.fill_(v)
        if updates.get("af_gain_c_per_tph") is not None:
            v = max(0.0, float(updates["af_gain_c_per_tph"]))
            cfg_patch["af_gain_c_per_tph"] = v
            phys.k_af.fill_(v)
        if updates.get("af_tau_s") is not None:
            v = float(updates["af_tau_s"])
            cfg_patch["af_tau_s"] = v
            phys.tau_af0.fill_(v)
        if updates.get("af_dead_s") is not None:
            v = max(float(self.dt_seconds), float(updates["af_dead_s"]))
            cfg_patch["af_dead_s"] = v
            phys.dead_af0.fill_(v)
        if updates.get("kinetics_alpha_temp") is not None:
            v = max(0.0, float(updates["kinetics_alpha_temp"]))
            cfg_patch["kinetics_alpha_temp"] = v
            phys.alpha_temp.fill_(v)

        if cfg_patch:
            cfg = dc_replace(cfg, **cfg_patch)
            self.v10_cfg = cfg
            self.model.cfg = cfg
            phys.cfg = cfg

        # 同步重建替代燃料冲击响应核（供 build_compact_aux_10ch 特征使用）
        _, self._v10_af_imp = _build_fopdt_step_np(
            cfg.kernel_steps,
            cfg.dt_seconds,
            cfg.af_tau_s,
            cfg.af_dead_s,
            order=cfg.kernel_order,
        )

        # 同步更新 MPC 动态矩阵阻尼参考锚点（避免改 K_u/τ 后 move_gain_scale 偏离 1.0）
        self.def_mpc["adapt_ref_gain_c_per_tph"] = float(cfg.coal_gain_c_per_tph)
        self.def_mpc["adapt_ref_tau_s"] = float(cfg.coal_tau_s)
        self.def_mpc["adapt_ref_dead_s"] = float(cfg.coal_dead_s)
        if updates.get("pred_start_s") is not None:
            self.def_mpc["pred_start_s"] = float(updates["pred_start_s"])

    def get_step_response_config(self) -> dict[str, Any]:
        """返回当前阶跃响应参数、模型默认参数以及 0~15min 单位阶跃响应预览曲线。"""
        with self._model_lock:
            cur = self._snapshot_step_response_params()
            defaults = dict(self._default_step_response)
            order = int(cur.get("kernel_order", 2))
            s_u, _ = _build_fopdt_step_np(
                self.horizon_steps, self.dt_seconds, float(cur["coal_tau_s"]), float(cur["coal_dead_s"]), order=order
            )
            s_af, _ = _build_fopdt_step_np(
                self.horizon_steps, self.dt_seconds, float(cur["af_tau_s"]), float(cur["af_dead_s"]), order=order
            )
            coal_curve = [round(float(x * float(cur["coal_gain_c_per_tph"])), 3) for x in s_u]
            af_curve = [round(float(x * float(cur["af_gain_c_per_tph"])), 3) for x in s_af]
            horizon_s = [int(round((k + 1) * self.dt_seconds)) for k in range(self.horizon_steps)]
            modified = any(
                abs(float(cur[k]) - float(defaults[k])) > 1e-4
                for k in ("coal_gain_c_per_tph", "coal_tau_s", "coal_dead_s", "af_gain_c_per_tph", "af_tau_s", "af_dead_s", "kinetics_alpha_temp", "pred_start_s")
            )
        return {
            "editable": self.model_arch == "v10_compact",
            "can_persist": self.config_path is not None,
            "modified": modified,
            "current": cur,
            "defaults": defaults,
            "preview_curve": {
                "horizon_seconds": horizon_s,
                "coal_unit_step_c": coal_curve,
                "af_unit_step_c": af_curve,
            },
        }

    def update_step_response(self, req: StepResponseUpdateRequest) -> dict[str, Any]:
        """线程安全地热更新阶跃响应物理核，重置陈旧 IMC 状态并按需持久化至 YAML。"""
        if self.model_arch != "v10_compact" or self.v10_cfg is None:
            raise ValueError("当前模型架构不支持在线热修改阶跃响应参数")

        with self._model_lock:
            with self._ctrl_lock:
                if req.reset_default:
                    self._apply_step_response_values(self._default_step_response)
                else:
                    raw_updates = req.model_dump(exclude={"reset_default", "persist"}, exclude_none=True)
                    if not raw_updates:
                        raise ValueError("未提供任何待更新的阶跃响应参数")
                    self._apply_step_response_values(raw_updates)

                # 重置控制器内部 IMC 历史与决策缓存，杜绝旧核预测残留串味
                self.controller.cfg = self._build_mpc_config(None)
                self.controller.reset(prev_du=0.0)
                self._last_ctrl_key = None
                self._last_ctrl_result = None
                self._last_dashboard_decision = None
                self._last_ctrl_mono = None
                cur = self._snapshot_step_response_params()

            persisted = False
            if req.persist and self.config_path is not None:
                cfg_file = self.config_path
                raw_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
                if req.reset_default:
                    raw_cfg.pop("step_response", None)
                else:
                    raw_cfg["step_response"] = {
                        k: cur[k]
                        for k in (
                            "coal_gain_c_per_tph",
                            "coal_tau_s",
                            "coal_dead_s",
                            "af_gain_c_per_tph",
                            "af_tau_s",
                            "af_dead_s",
                            "kinetics_alpha_temp",
                            "pred_start_s",
                        )
                    }
                def_mpc_y = raw_cfg.setdefault("default_mpc", {})
                def_mpc_y["adapt_ref_gain_c_per_tph"] = float(cur["coal_gain_c_per_tph"])
                def_mpc_y["adapt_ref_tau_s"] = float(cur["coal_tau_s"])
                def_mpc_y["adapt_ref_dead_s"] = float(cur["coal_dead_s"])
                def_mpc_y["pred_start_s"] = float(cur["pred_start_s"])
                tmp_path = cfg_file.with_suffix(cfg_file.suffix + ".tmp")
                tmp_path.write_text(
                    yaml.safe_dump(raw_cfg, allow_unicode=True, sort_keys=False),
                    encoding="utf-8",
                )
                tmp_path.replace(cfg_file)
                persisted = True

            logger.info(
                "阶跃响应参数已热更新 (reset=%s, persist=%s): K_u=%.2f tau_u=%.0fs dead_u=%.0fs K_af=%.2f tau_af=%.0fs dead_af=%.0fs alpha_T=%.2f N1=%.0fs",
                req.reset_default,
                persisted,
                cur["coal_gain_c_per_tph"],
                cur["coal_tau_s"],
                cur["coal_dead_s"],
                cur["af_gain_c_per_tph"],
                cur["af_tau_s"],
                cur["af_dead_s"],
                cur["kinetics_alpha_temp"],
                cur["pred_start_s"],
            )
        out = self.get_step_response_config()
        out["ok"] = True
        out["persisted"] = persisted
        return out

    def get_mpc_weights_config(self) -> dict[str, Any]:
        """返回当前生效的温度上下限惩罚权重 (w_low / w_high)、启动默认值及走廊刚度换算参考项。"""
        with self._ctrl_lock:
            cur = {
                "w_low": round(float(self.def_mpc.get("w_low", 14.0)), 4),
                "w_high": round(float(self.def_mpc.get("w_high", 11.0)), 4),
            }
            defaults = dict(self._default_mpc_weights)
            context = {
                "w_track": round(float(self.def_mpc.get("w_track", 2.5)), 4),
                "mean_zone_weight": round(float(self.def_mpc.get("mean_zone_weight", 3.0)), 4),
                "risk_weight": round(float(self.def_mpc.get("risk_weight", 0.15)), 4),
                "risk_weight_low": round(
                    float(self.def_mpc.get("risk_weight_low") if self.def_mpc.get("risk_weight_low") is not None else self.def_mpc.get("risk_weight", 0.15)),
                    4,
                ),
                "risk_weight_high": round(
                    float(self.def_mpc.get("risk_weight_high") if self.def_mpc.get("risk_weight_high") is not None else self.def_mpc.get("risk_weight", 0.15)),
                    4,
                ),
                "temp_low_margin_c": round(float(self.def_mpc.get("temp_low_margin_c", 0.0)), 2),
                "under_huber_delta_c": round(float(self.def_mpc.get("under_huber_delta_c", 25.0)), 2),
                "over_huber_delta_c": round(float(self.def_mpc.get("over_huber_delta_c", 35.0)), 2),
            }
            modified = any(abs(float(cur[k]) - float(defaults[k])) > 1e-4 for k in ("w_low", "w_high"))
        return {
            "editable": True,
            "can_persist": self.config_path is not None,
            "modified": modified,
            "current": cur,
            "defaults": defaults,
            "context": context,
        }

    def update_mpc_weights(self, req: MPCWeightsUpdateRequest) -> dict[str, Any]:
        """线程安全地无扰热更新温度上下限权重 (w_low / w_high)，不重置 IMC 历史并按需持久化至 YAML。

        公式:
          L_zone = (1/P) * sum_i q_i * [w_high * φ_{δ_hi}(max(0, T_hat - T_hi)) + w_low * φ_{δ_lo}(max(0, T_lo - T_hat))]
          等效全越界刚度系数 = (1 + risk_weight + mean_zone_weight) * w_low(或 w_high)
        """
        with self._ctrl_lock:
            if req.reset_default:
                new_low = float(self._default_mpc_weights["w_low"])
                new_high = float(self._default_mpc_weights["w_high"])
            else:
                if req.w_low is None and req.w_high is None:
                    raise ValueError("未提供任何待更新的温度权重参数 (w_low / w_high)")
                new_low = float(req.w_low) if req.w_low is not None else float(self.def_mpc.get("w_low", 14.0))
                new_high = float(req.w_high) if req.w_high is not None else float(self.def_mpc.get("w_high", 11.0))

            self.def_mpc["w_low"] = round(new_low, 4)
            self.def_mpc["w_high"] = round(new_high, 4)
            # 无扰热更新控制器默认配置，保留连续 IMC 滤波状态，仅清空同拍去重与预览缓存以即时生效
            self.controller.cfg = self._build_mpc_config(None)
            self._last_ctrl_key = None
            self._last_ctrl_result = None
            self._last_dashboard_decision = None

            persisted = False
            if req.persist and self.config_path is not None:
                cfg_file = self.config_path
                raw_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
                def_mpc_y = raw_cfg.setdefault("default_mpc", {})
                def_mpc_y["w_low"] = round(new_low, 4)
                def_mpc_y["w_high"] = round(new_high, 4)
                tmp_path = cfg_file.with_suffix(cfg_file.suffix + ".tmp")
                tmp_path.write_text(
                    yaml.safe_dump(raw_cfg, allow_unicode=True, sort_keys=False),
                    encoding="utf-8",
                )
                tmp_path.replace(cfg_file)
                persisted = True

            logger.info(
                "温度上下限权重已无扰热更新 (reset=%s, persist=%s): w_low=%.2f, w_high=%.2f",
                req.reset_default,
                persisted,
                new_low,
                new_high,
            )

        out = self.get_mpc_weights_config()
        out["ok"] = True
        out["persisted"] = persisted
        return out

    def start(self, enable_backfill: bool | None = None, start_poller: bool = True) -> None:
        """启动引擎：执行可选 60min 历史回填并拉起后台定时采样线程。"""
        do_bf = self.cfg_dict.get("service", {}).get("enable_influx_backfill", True) if enable_backfill is None else enable_backfill
        if do_bf:
            n_bf = self.buffer.backfill_from_history()
            logger.info("InfluxDB 60min 冷启动回填完成: %d / %d 步", n_bf, self.history_steps)
        if start_poller:
            self.buffer.start_background_polling()

    def stop(self) -> None:
        """停止后台采集线程。"""
        self.buffer.stop_background_polling()

    @torch.no_grad()
    def predict_and_control(self, req: ControlRequest, preview_only: bool = False) -> dict[str, Any]:
        """从后台环形队列读取 60min 历史，执行双坐标系解耦 V9 推理 + 5s 多情景鲁棒 MPC 求解。

        核心设计：
        1. 双坐标系解耦：V9 始终在 feed_actual 坐标系推理 (cur_coal_v9 = u_hist[-1])，
           MPC 决策与限幅严格锚定指令坐标系 (优先 req.mv_current，默认 latest["feed_set"])；
           扣除过去 10min 稳态偏置 steady_bias 后，仅将瞬态在途增量 du_pending 叠加至自由轨迹。
        2. 防重入幂等守卫：同一 5s 拍内 (< min_control_interval_s) 的同参重发直接复用本拍结果，
           绝不重复推进 IMC 状态；参数变更重算或看板预览以 update_state=False 只读执行。
        """
        t_start = time.perf_counter()
        snap = self.buffer.get_window_arrays()
        if snap is None:
            st = self.buffer.status()
            return {
                "ok": False,
                "ready": False,
                "message": f"历史队列预热中 ({st['buffer_len']}/{st['required_len']} 步)，暂不出控",
                "buffer_status": st,
            }

        arrs = snap["arrays"]
        latest = snap["latest"]
        data_age_s = float(snap["data_age_s"])
        core_data_age_s = float(snap.get("core_data_age_s", data_age_s))
        missing_crit: list[str] = list(snap.get("missing_critical_tags", []))
        steady_bias = float(snap.get("steady_bias_tph", 0.0))

        # 1. 参数解析与双坐标系分离
        t_hist = arrs["decompose_temp"]
        u_hist = arrs["feed_actual"]
        sp_hist = arrs["decompose_temp_sp"]
        cur_temp = float(t_hist[-1])
        cur_coal_v9 = float(u_hist[-1])  # V9 热力学反馈坐标系 (feed_actual)
        feed_set_now = float(latest["feed_set"])
        cur_sp = float(req.sp if req.sp is not None else latest.get("decompose_temp_sp", self.def_mpc.get("sp", 900.0)))
        # MPC 指令坐标系起点：优先 APC 传入基准，未传时默认取指令通道 feed_set（避免 feed_set/feed_actual 静态偏置撕裂）
        cur_mv = float(req.mv_current if req.mv_current is not None else feed_set_now)

        mv_low = float(req.mv_low if req.mv_low is not None else latest.get("mv_low", self.def_mpc.get("mv_low", 2.0)))
        mv_high = float(req.mv_high if req.mv_high is not None else latest.get("mv_high", self.def_mpc.get("mv_high", 24.0)))
        if mv_low > mv_high:
            raise ValueError(f"非法尾煤限幅: mv_low({mv_low}) > mv_high({mv_high})")

        mpc_cfg = self._build_mpc_config(req)
        if mpc_cfg.temp_low_c >= mpc_cfg.temp_high_c:
            raise ValueError(f"非法温度安全边际: temp_low({mpc_cfg.temp_low_c}) >= temp_high({mpc_cfg.temp_high_c})")

        req_key = (
            round(cur_mv, 4),
            round(cur_sp, 2),
            round(mv_low, 4),
            round(mv_high, 4),
            round(mpc_cfg.du_max, 4),
            round(mpc_cfg.temp_low_c, 2),
            round(mpc_cfg.temp_high_c, 2),
            round(mpc_cfg.w_low, 3),
            round(mpc_cfg.w_high, 3),
            round(mpc_cfg.w_move, 3),
            round(mpc_cfg.du_deadband, 4),
            round(mpc_cfg.pred_start_s, 2),
        )

        # 同拍幂等快速复用检查（在锁内判定是否距上次真实推进不足 min_control_interval_s）
        now_mono = time.monotonic()
        with self._ctrl_lock:
            if (
                not preview_only
                and not req.reset_state
                and self._last_ctrl_mono is not None
                and self._last_ctrl_result is not None
                and (now_mono - self._last_ctrl_mono) < self.min_control_interval_s
                and req_key == self._last_ctrl_key
            ):
                cached = copy.deepcopy(self._last_ctrl_result)
                stale_now = (data_age_s > self.max_data_age_s) or (core_data_age_s > self.max_data_age_s) or bool(missing_crit)
                cached["stale_warning"] = stale_now
                cached["diagnostics"]["data_age_s"] = round(data_age_s, 2)
                cached["diagnostics"]["core_data_age_s"] = round(core_data_age_s, 2)
                cached["diagnostics"]["missing_critical_tags"] = missing_crit
                cached["diagnostics"]["dedup_reused"] = True
                return cached

        # 2~3. 抗断偶阶梯炉聚合 + 模型推理（按 model_arch 自动走 V10.1 双燃料动力学路径或 V9 兼容路径）
        ladder_mat = np.stack([arrs[c] for c in self.ladder_fields], axis=-1)  # [240, K_ladder]
        ladder_med, ladder_hot, healthy_cnt = aggregate_healthy_ladder_temps(ladder_mat)
        healthy_now = int(healthy_cnt[-1])

        t_inf0 = time.perf_counter()
        tau_t_s = 200.0
        dead_t_s = 30.0
        c1_o2_now: float | None = None
        c1_o2_masked: bool = False

        if self.model_arch == "v10_compact":
            assert self.v10_cfg is not None
            if self.v10_use_o2:
                o2_key = self._v10_o2_field or "c1_o2"
                c1_raw = arrs[o2_key].astype(np.float64) if o2_key in arrs else np.full(len(t_hist), 3.0, dtype=np.float64)
                c1_fin = c1_raw[np.isfinite(c1_raw) & (c1_raw >= 0.0) & (c1_raw < 19.5)]
                c1_med = float(np.median(c1_fin)) if len(c1_fin) > 0 else 3.0
                c1_max_norm = 15.0 if c1_med > 6.0 else 9.0
                c1_clean, c1_mask = causal_clean_o2_v10(c1_raw, max_normal_o2=c1_max_norm)
                c1_o2_now = float(c1_clean[-1])
                c1_o2_masked = bool(c1_mask[-1] > 0.5)
            else:
                # 无 O2 传感器模式：不读取也不伪造实时 O2 读数，特征层严格归零
                c1_clean = np.full(len(t_hist), 2.5, dtype=np.float32)
                c1_mask = np.ones(len(t_hist), dtype=np.float32)
                c1_o2_now = None
                c1_o2_masked = False

            af_hist = np.clip(np.nan_to_num(arrs["alt_fuel"].astype(np.float32), nan=0.0), 0.0, 40.0)
            exog_11 = np.column_stack([
                arrs["kiln_feed"].astype(np.float32),
                af_hist,
                arrs["c5b_valve"].astype(np.float32),
                arrs["sat_temp"].astype(np.float32),
                arrs["kiln_current"].astype(np.float32),
                arrs["decompose_press"].astype(np.float32),
                arrs["ladder_pressure"].astype(np.float32),
                ladder_med.astype(np.float32),
                ladder_hot.astype(np.float32),
                c1_clean.astype(np.float32),
                c1_mask.astype(np.float32),
            ]).astype(np.float32)

            with self._model_lock:
                aux_10, o2_dev_now = build_compact_aux_10ch(
                    t_hist.astype(np.float32),
                    sp_hist.astype(np.float32),
                    u_hist.astype(np.float32),
                    exog_11,
                    self.v10_cfg,
                    af_imp_kernel=self._v10_af_imp,
                )
                out = self.model(
                    temp_hist_raw=torch.from_numpy(t_hist.astype(np.float32)).unsqueeze(0).to(self.device),
                    coal_hist_raw=torch.from_numpy(u_hist.astype(np.float32)).unsqueeze(0).to(self.device),
                    af_hist_raw=torch.from_numpy(af_hist).unsqueeze(0).to(self.device),
                    aux_10ch=torch.from_numpy(aux_10).unsqueeze(0).to(self.device),
                    o2_dev_now=torch.tensor([o2_dev_now], dtype=torch.float32, device=self.device),
                )
            tau_t_s = float(out["tau_t"][0].item())
            dead_t_s = float(out["dead_time_t"][0].item())
        else:
            assert self.fcfg is not None
            exog_cols = [
                arrs["kiln_feed"],
                arrs["alt_fuel"],
                arrs["c5b_valve"],
                arrs["sat_temp"],
                arrs["kiln_current"],
                arrs["decompose_press"],
                arrs["ladder_pressure"],
                ladder_med.astype(np.float32),
                ladder_hot.astype(np.float32),
            ]
            if self.fcfg.use_gas_features:
                c1_raw = arrs["c1_o2"].astype(np.float64)
                do2_raw = arrs["decomp_o2"].astype(np.float64)
                c1_max_norm = 15.0 if float(np.median(c1_raw)) > 6.0 else 7.5
                do2_max_norm = 12.0 if float(np.median(do2_raw)) > 5.0 else 8.0
                if self.fcfg.gas_feature_mode in ("c1_v3", "c1_v3_compact"):
                    c1_clean, mask_col = causal_clean_o2_hysteresis(c1_raw, max_normal_o2=c1_max_norm)
                    do2_clean, _ = causal_clean_o2(do2_raw, max_normal_o2=do2_max_norm)
                else:
                    c1_clean, _ = causal_clean_o2(c1_raw, max_normal_o2=max(8.0, c1_max_norm))
                    do2_clean, mask_col = causal_clean_o2(do2_raw, max_normal_o2=do2_max_norm)
                c1_o2_now = float(c1_clean[-1])
                c1_o2_masked = bool(mask_col[-1] > 0.5)
                co_raw = np.clip(arrs.get(self._co_field, np.zeros_like(c1_clean)), 0.0, 30000.0).astype(np.float32)
                exog_cols.extend([c1_clean, do2_clean, co_raw, mask_col])
            exog_raw = np.stack(exog_cols, axis=-1)  # [240, 9 or 13]

            th = build_temp_features_v8(t_hist, sp_hist, self.fcfg)
            uh = build_coal_features(u_hist, self.fcfg)
            ex_h, st_ex = build_exogenous_and_balance_features_v8(exog_raw, u_hist, t_hist, sp_hist, self.fcfg)
            c_mean, c_std = coal_recent_stats(u_hist, self.fcfg)

            out = self.model(
                torch.from_numpy(th).unsqueeze(0).to(self.device),
                torch.from_numpy(uh).unsqueeze(0).to(self.device),
                torch.tensor([cur_coal_v9], dtype=torch.float32, device=self.device),
                torch.full((1, self.horizon_steps), cur_coal_v9, dtype=torch.float32, device=self.device),
                torch.tensor([c_mean], dtype=torch.float32, device=self.device),
                torch.tensor([c_std], dtype=torch.float32, device=self.device),
                exog_hist=torch.from_numpy(ex_h).unsqueeze(0).to(self.device),
                state_extra=torch.from_numpy(st_ex).unsqueeze(0).to(self.device),
                detach_forced=True,
                current_temp=torch.tensor([cur_temp], dtype=torch.float32, device=self.device),
                current_sp=torch.tensor([cur_sp], dtype=torch.float32, device=self.device),
            )
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0

        free_sc = out["free_scenarios_c"][0].cpu().numpy().astype(np.float64)     # [5, 60]
        probs = out["scenario_probs"][0].cpu().numpy().astype(np.float64)         # [5]
        sr_full = out["step_response_full"][0].cpu().numpy().astype(np.float64)   # [60]
        free_mean = out["free_delta_c"][0].cpu().numpy().astype(np.float64)       # [60]
        lo_sp = out["lower_spread_c"][0].cpu().numpy().astype(np.float64)         # [60]
        hi_sp = out["upper_spread_c"][0].cpu().numpy().astype(np.float64)         # [60]

        # 5s 执行器在途瞬态增量补偿：
        # 公式: Δu_pending = clip((u_cmd - u_act) - median_10m(u_set - u_act), -1.0, +1.0)
        # 扣除长期静态偏置 b_u 后，仅将尚未到位炉内的瞬态指令爬坡叠加进自由预测，防 5s 滞后过冲
        if self.enable_actuator_pending_comp:
            du_pending = float(np.clip((cur_mv - cur_coal_v9) - steady_bias, -1.0, 1.0))
        else:
            du_pending = 0.0
        if abs(du_pending) > 1e-6:
            pending_delta_t = sr_full * du_pending
            free_sc = free_sc + pending_delta_t[None, :]
            free_mean = free_mean + pending_delta_t

        # 4. 实时应用本次配置项执行多情景鲁棒 MPC 求解（线程安全 + 防重入时间步控制）
        dedup_reused = False
        with self._ctrl_lock:
            solve_mono = time.monotonic()
            elapsed_s: float | None = None
            should_update_state = not preview_only
            if should_update_state and self._last_ctrl_mono is not None:
                raw_elapsed = solve_mono - self._last_ctrl_mono
                if not req.reset_state and raw_elapsed < self.min_control_interval_s:
                    # 同拍内参数变化重算：实时返回新参数解，但绝不额外推进 IMC 时间轴
                    should_update_state = False
                    dedup_reused = True
                else:
                    elapsed_s = raw_elapsed

            self.controller.cfg = mpc_cfg
            gap_threshold_s = max(30.0, 6.0 * self.control_step_s)
            raw_gap_s = None if self._last_ctrl_mono is None else (solve_mono - self._last_ctrl_mono)
            auto_gap_reset = (
                should_update_state
                and elapsed_s is not None
                and elapsed_s > gap_threshold_s
            )
            if should_update_state and (req.reset_state or auto_gap_reset):
                self.controller.reset(prev_du=0.0)
                elapsed_s = None

            # 看板只读预览若距离上次实控已超过 gap_threshold_s，禁止混入陈旧的 IMC 历史预测
            use_imc_history = not (preview_only and raw_gap_s is not None and raw_gap_s > gap_threshold_s)

            u_target, info = self.controller.compute_action(
                cur_temp_c=cur_temp,
                cur_coal_tph=cur_mv,
                sp_future_c=np.full(self.horizon_steps, cur_sp, dtype=np.float64),
                step_response_full=sr_full,
                free_scenarios_c=free_sc,
                scenario_probs=probs,
                u_min_tph=mv_low,
                u_max_tph=mv_high,
                elapsed_s=elapsed_s,
                update_state=should_update_state,
                use_imc_history=use_imc_history,
            )

        dmv = float(u_target - cur_mv)
        # 严格同源导出（所见即所控）：优先直接取 MPC 内部经 IMC 滤波与精确控制步长卷积算出的全 15min 自由与闭环轨迹，
        # 支持任意 control_step_seconds（如 5s 整除抽样或 10s 非整除精确线性插值），确保绿线 == 橙虚线 + A @ 决策序列
        dt_c = max(float(mpc_cfg.dt_s), 1e-3)
        t_free_p_arr = np.asarray(info["t_free_mean_p"], dtype=np.float64)
        t_closed_p_arr = np.asarray(info["t_closed_plan_p"], dtype=np.float64)
        t_free_k_p_arr = np.asarray(info["t_free_k_p"], dtype=np.float64)
        t_ctrl_end = len(t_free_p_arr) * dt_c
        t_15_end = self.horizon_steps * float(self.dt_seconds)
        ratio_exact = float(self.dt_seconds) / dt_c
        stride_c = max(1, int(round(ratio_exact)))
        is_int_stride = abs(ratio_exact - stride_c) < 1e-4

        if is_int_stride and len(t_free_p_arr) >= self.horizon_steps * stride_c:
            # 整除步长（如 5s -> 15s, stride=3）：精确抽样对应 15s, 30s, ..., 900s（共 60 步）
            idx_15 = np.arange(stride_c - 1, self.horizon_steps * stride_c, stride_c)
            temp_free_abs = t_free_p_arr[idx_15]
            temp_pred_abs = t_closed_p_arr[idx_15]
            free_sc_abs_15 = t_free_k_p_arr[:, idx_15]
            forced_plan_15 = temp_pred_abs - temp_free_abs
        elif len(t_free_p_arr) >= 2 and t_ctrl_end >= t_15_end - 1e-3:
            # 非整除步长（如 10s -> 15s）：锚定 t=0 精确分段线性插值至 15s, 30s, ..., 900s（零时间压缩畸变）
            t_src = np.concatenate(([0.0], (np.arange(len(t_free_p_arr), dtype=np.float64) + 1.0) * dt_c))
            t_dst = (np.arange(self.horizon_steps, dtype=np.float64) + 1.0) * float(self.dt_seconds)
            temp_free_abs = np.interp(t_dst, t_src, np.concatenate(([cur_temp], t_free_p_arr)))
            temp_pred_abs = np.interp(t_dst, t_src, np.concatenate(([cur_temp], t_closed_p_arr)))
            free_sc_abs_15 = np.vstack([
                np.interp(t_dst, t_src, np.concatenate(([cur_temp], t_free_k_p_arr[m])))
                for m in range(t_free_k_p_arr.shape[0])
            ])
            forced_plan_15 = temp_pred_abs - temp_free_abs
        else:
            # 若用户通过配置缩短了 pred_horizon (<60)，前段取精确 MPC 轨迹，后段按 15s 步长补齐 60 步
            du_plan_arr = np.asarray(info["du_plan"], dtype=np.float64)
            n_15_ctrl = int(np.ceil(len(du_plan_arr) / stride_c))
            du_15 = np.zeros(n_15_ctrl, dtype=np.float64)
            for k15 in range(n_15_ctrl):
                du_15[k15] = float(np.sum(du_plan_arr[k15 * stride_c : (k15 + 1) * stride_c]))
            forced_plan_15 = np.zeros(self.horizon_steps, dtype=np.float64)
            for j, du_j in enumerate(du_15):
                if j < self.horizon_steps:
                    forced_plan_15[j:] += du_j * sr_full[: self.horizon_steps - j]
            temp_free_abs = cur_temp + free_mean
            temp_pred_abs = temp_free_abs + forced_plan_15
            free_sc_abs_15 = cur_temp + free_sc

        temp_q10_abs = temp_pred_abs - lo_sp
        temp_q90_abs = temp_pred_abs + hi_sp

        scenarios_summary = [
            {
                "id": int(m),
                "prob": round(float(probs[m]), 4),
                "max_c": round(float(np.max(free_sc_abs_15[m] + forced_plan_15)), 2),
                "min_c": round(float(np.min(free_sc_abs_15[m] + forced_plan_15)), 2),
            }
            for m in range(free_sc_abs_15.shape[0])
        ]

        stale_warning = (
            (data_age_s > self.max_data_age_s)
            or (core_data_age_s > self.max_data_age_s)
            or bool(missing_crit)
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0
        wall_ts = time.time()

        result = {
            "ok": True,
            "ready": True,
            "stale_warning": stale_warning,
            "mv_current": round(cur_mv, 4),
            "mv_target": round(float(u_target), 4),
            "dmv": round(dmv, 4),
            "applied_config": {
                "control_step_s": mpc_cfg.dt_s,
                "pred_start_s": mpc_cfg.pred_start_s,
                "pred_end_s": mpc_cfg.pred_end_s,
                "mv_low": mv_low,
                "mv_high": mv_high,
                "dmv_max": mpc_cfg.du_max,
                "temp_low": mpc_cfg.temp_low_c,
                "temp_high": mpc_cfg.temp_high_c,
                "w_low": mpc_cfg.w_low,
                "w_high": mpc_cfg.w_high,
                "sp": cur_sp,
            },
            "forecast": {
                "horizon_seconds": [int((i + 1) * 15) for i in range(self.horizon_steps)],
                "temp_free_mean_c": [round(float(x), 2) for x in temp_free_abs],
                "temp_pred_c": [round(float(x), 2) for x in temp_pred_abs],
                "temp_q10_c": [round(float(x), 2) for x in temp_q10_abs],
                "temp_q90_c": [round(float(x), 2) for x in temp_q90_abs],
                "u_plan_seconds": [round(float(x), 1) for x in info["u_plan_seconds"]],
                "u_plan_tph": [round(float(x), 4) for x in info["u_plan"]],
                "scenarios_summary": scenarios_summary,
            },
            "diagnostics": {
                "model_arch": self.model_arch,
                "o2_mode": self.o2_mode,
                "current_temp_c": round(cur_temp, 2),
                "sp_c": round(cur_sp, 2),
                "feed_actual_tph": round(cur_coal_v9, 4),
                "feed_set_tph": round(feed_set_now, 4),
                "steady_bias_tph": round(steady_bias, 4),
                "du_pending_tph": round(du_pending, 4),
                "tau_t_s": round(tau_t_s, 1),
                "dead_t_s": round(dead_t_s, 1),
                "move_gain_scale": info.get("move_gain_scale", 1.0),
                "c1_o2_pct": None if c1_o2_now is None else round(c1_o2_now, 3),
                "c1_o2_masked": c1_o2_masked,
                "max_free_risk_c": round(float(info["max_free_c"]), 2),
                "min_free_risk_c": round(float(info["min_free_c"]), 2),
                "imc_offset_c": info["imc_offset_c"],
                "innov_rms_c": info["innov_rms_c"],
                "alpha_eff": info["alpha_eff"],
                "healthy_ladder_count": healthy_now,
                "buffer_len": self.history_steps,
                "data_age_s": round(data_age_s, 2),
                "core_data_age_s": round(core_data_age_s, 2),
                "missing_critical_tags": missing_crit,
                "dedup_reused": dedup_reused,
                "infer_ms": round(infer_ms, 2),
                "qp_ms": round(float(info["solve_ms"]), 2),
                "total_ms": round(total_ms, 2),
            },
        }

        # 构造面向可视化看板的完整扩展快照（含 5 条自由剧本绝对温度曲线）
        dash_decision = copy.deepcopy(result)
        dash_decision["preview_only"] = preview_only
        dash_decision["timestamp"] = datetime.fromtimestamp(wall_ts).strftime("%Y-%m-%d %H:%M:%S")
        dash_decision["forecast"]["free_scenarios_c"] = [
            [round(float(v), 2) for v in free_sc_abs_15[m]] for m in range(free_sc_abs_15.shape[0])
        ]
        dash_decision["forecast"]["scenario_probs"] = [round(float(p), 4) for p in probs]

        if not preview_only:
            with self._ctrl_lock:
                if should_update_state:
                    self._last_ctrl_mono = time.monotonic()
                    self._last_ctrl_wall_ts = wall_ts
                    self._last_ctrl_key = req_key
                    self._last_ctrl_result = copy.deepcopy(result)
                self._last_dashboard_decision = dash_decision
                self._recent_decisions.append(
                    {
                        "time": datetime.fromtimestamp(wall_ts).strftime("%H:%M:%S"),
                        "temp_c": round(cur_temp, 1),
                        "sp_c": round(cur_sp, 1),
                        "feed_set": round(feed_set_now, 2),
                        "feed_actual": round(cur_coal_v9, 2),
                        "mv_current": round(cur_mv, 3),
                        "mv_target": round(float(u_target), 3),
                        "dmv": round(dmv, 3),
                        "mv_low": round(mv_low, 2),
                        "mv_high": round(mv_high, 2),
                        "min_free_c": round(float(info["min_free_c"]), 1),
                        "max_free_c": round(float(info["max_free_c"]), 1),
                        "alpha_eff": info["alpha_eff"],
                        "dedup": dedup_reused,
                        "total_ms": round(total_ms, 1),
                    }
                )
            if self._trace_logger is not None:
                trace_row = {
                    "ts": datetime.fromtimestamp(wall_ts).isoformat(timespec="seconds"),
                    "req_mv_cur": req.mv_current,
                    "feed_set": round(feed_set_now, 4),
                    "feed_act": round(cur_coal_v9, 4),
                    "bias": round(steady_bias, 4),
                    "du_pend": round(du_pending, 4),
                    "T": round(cur_temp, 2),
                    "SP": round(cur_sp, 2),
                    "mv_lo": round(mv_low, 3),
                    "mv_hi": round(mv_high, 3),
                    "dmv_max": round(mpc_cfg.du_max, 3),
                    "u_cur": round(cur_mv, 4),
                    "u_tgt": round(float(u_target), 4),
                    "dmv": round(dmv, 4),
                    "free_min": round(float(info["min_free_c"]), 2),
                    "free_max": round(float(info["max_free_c"]), 2),
                    "imc_off": info["imc_offset_c"],
                    "alpha": info["alpha_eff"],
                    "tau_s": round(tau_t_s, 1),
                    "r_scale": info.get("move_gain_scale", 1.0),
                    "c1_o2": None if c1_o2_now is None else round(c1_o2_now, 2),
                    "dedup": dedup_reused,
                    "stale": stale_warning,
                    "miss": missing_crit,
                    "ms": round(total_ms, 2),
                }
                self._trace_logger.info(json.dumps(trace_row, ensure_ascii=False))

        return result if not preview_only else dash_decision

    def get_dashboard_snapshot(self) -> dict[str, Any]:
        """构造实时监控看板只读快照：包含 60min 输入曲线、未来 15min 预测与未来决策曲线。

        严格只读：若最近 15s 内有真实 APC 调用则直接复用最新决策快照；否则以 preview_only=True
        执行一次零副作用预览求解，绝不推进控制器内部 IMC 状态。
        """
        st = self.buffer.status()
        history = self.buffer.get_recent_history_for_dashboard(max_points=360)

        with self._ctrl_lock:
            cached_dash = copy.deepcopy(self._last_dashboard_decision)
            last_wall = self._last_ctrl_wall_ts
            recent_list = list(self._recent_decisions)[::-1]

        decision = cached_dash
        if st["ready"] and (decision is None or (time.time() - last_wall) > 15.0):
            try:
                decision = self.predict_and_control(ControlRequest(), preview_only=True)
            except Exception as exc:
                logger.warning("看板只读预览推理异常: %s", exc)

        return {
            "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "ui_version": _get_dashboard_ui_version(),
            "health": {
                "status": "ok",
                "company": self.company,
                "line_name": self.line_name,
                "site_label": self.site_label,
                "model_version": self.model_version,
                "model_arch": self.model_arch,
                "o2_mode": self.o2_mode,
                "ladder_total": len(self.ladder_fields),
                "control_step_s": self.control_step_s,
                "device": str(self.device),
                **{k: v for k, v in st.items() if k != "latest"},
            },
            "latest": st.get("latest"),
            "history": history,
            "decision": decision,
            "step_response": self.get_step_response_config(),
            "mpc_weights": self.get_mpc_weights_config(),
            "recent_decisions": recent_list[:30],
        }


_UI_VERSION_CACHE: tuple[int, int, str] = (0, 0, "unknown")


def _get_dashboard_ui_version() -> str:
    """按 dashboard.html 的文件元数据缓存短 SHA-1 版本号，供浏览器端自动感知前端热更新。"""
    global _UI_VERSION_CACHE
    html_path = Path(__file__).resolve().parent / "dashboard.html"
    try:
        st = html_path.stat()
        mtime_ns, size = int(st.st_mtime_ns), int(st.st_size)
        if _UI_VERSION_CACHE[0] == mtime_ns and _UI_VERSION_CACHE[1] == size:
            return _UI_VERSION_CACHE[2]
        digest = hashlib.sha1(html_path.read_bytes()).hexdigest()[:10]
        _UI_VERSION_CACHE = (mtime_ns, size, digest)
        return digest
    except OSError:
        return "missing"


def create_app(
    config_path: str | Path = ROOT_DIR / "controller/service_config.yaml",
    provider: LiveDataProvider | None = None,
    enable_backfill: bool | None = None,
    start_poller: bool = True,
) -> Starlette:
    """构建 ASGI (Starlette + Pydantic) 预测+控制子服务应用实例。

    选用底层 Starlette 路由避免 FastAPI/Starlette 跨版本兼容问题，并支持注入
    Mock Provider 进行离线联调与单元测试。
    """
    cfg_dict = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    engine = V9ControlEngine(cfg_dict, provider=provider, config_path=config_path)

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        engine.start(enable_backfill=enable_backfill, start_poller=start_poller)
        try:
            yield
        finally:
            engine.stop()

    async def health(_request: Request) -> JSONResponse:
        st = engine.buffer.status()
        return JSONResponse(
            {
                "status": "ok",
                "company": engine.company,
                "line_name": engine.line_name,
                "site_label": engine.site_label,
                "model_version": engine.model_version,
                "model_arch": engine.model_arch,
                "o2_mode": engine.o2_mode,
                "ladder_total": len(engine.ladder_fields),
                "control_step_s": engine.control_step_s,
                "device": str(engine.device),
                "ready": st["ready"],
                "buffer_len": st["buffer_len"],
                "required_len": st["required_len"],
                "data_age_s": st["data_age_s"],
                "core_data_age_s": st["core_data_age_s"],
                "missing_critical_tags": st["missing_critical_tags"],
                "poll_ok_count": st["poll_ok_count"],
                "poll_err_count": st["poll_err_count"],
                "poll_partial_err_count": st["poll_partial_err_count"],
                "last_error": st["last_error"],
            }
        )

    async def buffer_latest(_request: Request) -> JSONResponse:
        """查看后台队列最新一拍已清洗的实时测点值，方便现场联调核对点位。"""
        return JSONResponse(engine.buffer.status())

    async def dashboard_page(_request: Request) -> HTMLResponse:
        """返回零外部 CDN 依赖的实时输入/预测/决策可视化监控页面（禁用浏览器缓存，热更新立即可见）。"""
        html_path = Path(__file__).resolve().parent / "dashboard.html"
        if not html_path.exists():
            return HTMLResponse("<h3>dashboard.html 未找到</h3>", status_code=404)
        return HTMLResponse(
            html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    async def dashboard_snapshot(_request: Request) -> JSONResponse:
        """返回监控页面所需的只读历史输入、未来 15min 预测与未来决策计划快照。"""
        return JSONResponse(engine.get_dashboard_snapshot())

    async def get_step_response(_request: Request) -> JSONResponse:
        """读取当前生效的阶跃响应物理核参数与 0~15min 单位阶跃响应预览曲线。"""
        return JSONResponse(engine.get_step_response_config())

    async def post_step_response(request: Request) -> JSONResponse:
        """热更新阶跃响应参数（尾煤/替代燃料 K、τ、θ 与温度加速系数），支持持久化与一键重置。"""
        raw_body = await request.body()
        if not raw_body or not raw_body.strip():
            return JSONResponse({"detail": "请求体不能为空"}, status_code=400)
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"detail": f"请求体不是合法 JSON: {exc}"}, status_code=400)
        if not isinstance(parsed, dict):
            return JSONResponse({"detail": "请求体必须为 JSON 对象"}, status_code=400)
        try:
            req_model = StepResponseUpdateRequest.model_validate(parsed)
        except ValidationError as exc:
            return JSONResponse({"detail": exc.errors()}, status_code=422)
        try:
            updated = engine.update_step_response(req_model)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        return JSONResponse(updated)

    async def get_mpc_weights(_request: Request) -> JSONResponse:
        """读取当前生效的温度上下限惩罚权重 (w_low / w_high) 与默认值。"""
        return JSONResponse(engine.get_mpc_weights_config())

    async def post_mpc_weights(request: Request) -> JSONResponse:
        """无扰热更新控制器温度上下限权重 (w_low / w_high)，支持 YAML 持久化与一键重置。"""
        raw_body = await request.body()
        if not raw_body or not raw_body.strip():
            return JSONResponse({"detail": "请求体不能为空"}, status_code=400)
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"detail": f"请求体不是合法 JSON: {exc}"}, status_code=400)
        if not isinstance(parsed, dict):
            return JSONResponse({"detail": "请求体必须为 JSON 对象"}, status_code=400)
        try:
            req_model = MPCWeightsUpdateRequest.model_validate(parsed)
        except ValidationError as exc:
            return JSONResponse({"detail": exc.errors()}, status_code=422)
        try:
            updated = engine.update_mpc_weights(req_model)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        return JSONResponse(updated)

    async def control(request: Request) -> JSONResponse:
        """执行一次预测 + 前瞻控制求解；请求体可为空或仅传需要覆盖的配置项。"""
        raw_body = await request.body()
        if not raw_body or not raw_body.strip():
            payload: dict[str, Any] = {}
        else:
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return JSONResponse({"detail": f"请求体不是合法 JSON: {exc}"}, status_code=400)
            if parsed is None:
                payload = {}
            elif isinstance(parsed, dict):
                payload = parsed
            else:
                return JSONResponse({"detail": "请求体必须为 JSON 对象"}, status_code=400)

        try:
            req_model = ControlRequest.model_validate(payload)
        except ValidationError as exc:
            return JSONResponse({"detail": exc.errors()}, status_code=422)

        try:
            result = engine.predict_and_control(req_model)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        return JSONResponse(result)

    app = Starlette(
        routes=[
            Route("/", dashboard_page, methods=["GET"]),
            Route("/dashboard", dashboard_page, methods=["GET"]),
            Route("/health", health, methods=["GET"]),
            Route("/v1/buffer/latest", buffer_latest, methods=["GET"]),
            Route("/v1/dashboard/snapshot", dashboard_snapshot, methods=["GET"]),
            Route("/v1/step-response", get_step_response, methods=["GET"]),
            Route("/v1/step-response", post_step_response, methods=["POST"]),
            Route("/v1/mpc-weights", get_mpc_weights, methods=["GET"]),
            Route("/v1/mpc-weights", post_mpc_weights, methods=["POST"]),
            Route("/v1/control", control, methods=["POST"]),
        ],
        lifespan=lifespan,
    )
    app.state.engine = engine
    return app


def main() -> None:
    p = argparse.ArgumentParser(description="启动分解炉尾煤 V9 预测+控制 HTTP 子服务")
    p.add_argument("--config", default=str(ROOT_DIR / "controller/service_config.yaml"), help="YAML 配置文件路径")
    p.add_argument("--host", default=None, help="监听地址（覆盖 YAML）")
    p.add_argument("--port", type=int, default=None, help="监听端口（覆盖 YAML）")
    p.add_argument("--no-backfill", action="store_true", help="跳过启动时 InfluxDB 60min 回填")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    svc = cfg.get("service", {})
    host = args.host or str(svc.get("host", "0.0.0.0"))
    port = args.port or int(svc.get("port", 8090))

    app = create_app(
        config_path=args.config,
        enable_backfill=(False if args.no_backfill else None),
        start_poller=True,
    )
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
