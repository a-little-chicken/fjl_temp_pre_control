"""分解炉尾煤预测+控制 HTTP 子服务与 IIoT 环形缓冲端到端测试。

覆盖：
1. 未蓄满 240 步时 `/health` 与 `/v1/control` 优雅返回 `ready=false`；
2. 60min 冷启动历史回填后 `/v1/control` 极简配置项（甚至空体 `{}`）即毫秒级返回有效 `mv_target / dmv / forecast`；
3. 动态传入 `mv_low / mv_high / dmv_max / temp_low / temp_high / sp` 实时严格生效；
4. 5s→15s 3 点抗野值中位聚合与主温度突发毛刺钳位保护；
5. 非法限幅参数返回 HTTP 400 明确报错。
"""

from __future__ import annotations

from starlette.testclient import TestClient
import numpy as np

from controller.iot_buffer import CalcinerHistoryBuffer, CORE_FIELDS, FIELD_FALLBACK_DEFAULTS
from controller.service import create_app


class MockIIoTProvider:
    """离线可复现的模拟 IIoT + InfluxDB 数据源（可模拟稳定态、大热浪与热电偶毛刺）。"""

    def __init__(self, history_len: int = 720, base_temp: float = 900.0, trend_c: float = 0.0):
        self.history_len = history_len
        self.base_temp = base_temp
        self.trend_c = trend_c
        self.calls = 0

    def _make_point(self, temp_c: float) -> dict[str, float]:
        pt = dict(FIELD_FALLBACK_DEFAULTS)
        pt["decompose_temp"] = temp_c
        pt["decompose_temp_sp"] = 900.0
        pt["feed_actual"] = 10.5
        pt["feed_set"] = 10.5
        pt["mv_low"] = 2.0
        pt["mv_high"] = 24.0
        return pt

    def read_latest_batch(self) -> dict[str, float]:
        self.calls += 1
        return self._make_point(self.base_temp + self.trend_c)

    def fetch_history_60m(self, steps: int = 720, interval_s: int = 5) -> list[dict[str, float]]:
        n = min(self.history_len, steps)
        temps = np.linspace(self.base_temp - self.trend_c, self.base_temp + self.trend_c, max(n, 1))
        return [self._make_point(float(t)) for t in temps[:n]]


def test_buffer_5s_hampel_spike_rejection_and_stride_window():
    """验证 5s 实时即时入队：正常变化零滞后、单拍 1500℃ 尖峰 Hampel 剔除、连续突跳 ±10℃ 钳位与 15s 等距锚定切片。"""
    prov = MockIIoTProvider(history_len=0)
    buf = CalcinerHistoryBuffer(prov, history_steps=10, poll_seconds=5.0, step_seconds=15.0, max_temp_jump_c=10.0)

    # 正常 5s 采样立即入队，零滞后
    assert buf.ingest_sample({"decompose_temp": 900.0, "feed_actual": 10.0})
    assert buf.ingest_sample({"decompose_temp": 902.0, "feed_actual": 10.0})
    assert abs(buf.status()["latest"]["decompose_temp"] - 902.0) < 1e-6

    # 单拍热电偶 1500℃ 尖峰毛刺 -> 近 3 拍中位数 median(900, 902, 1500) = 902.0 完全剔除毛刺
    assert buf.ingest_sample({"decompose_temp": 1500.0, "feed_actual": 10.0})
    assert abs(buf.status()["latest"]["decompose_temp"] - 902.0) < 1e-6

    # 若连续多拍均异常卡高 1200℃，单步突变钳位应严格限制最多只涨 +10℃ (912℃)
    assert buf.ingest_sample({"decompose_temp": 1200.0, "feed_actual": 10.0})
    assert abs(buf.status()["latest"]["decompose_temp"] - 912.0) < 1e-6

    # 继续补齐至 28 步 (=(10-1)*3+1)，验证 get_window_arrays 切出严格 10 步且末端严格等于最新 5s 采样
    for i in range(25):
        buf.ingest_sample({"decompose_temp": 912.0 + i * 0.1, "feed_actual": 10.0})
    snap = buf.get_window_arrays()
    assert snap is not None
    assert len(snap["arrays"]["decompose_temp"]) == 10
    assert abs(snap["arrays"]["decompose_temp"][-1] - snap["latest"]["decompose_temp"]) < 1e-4


def test_service_warmup_not_ready():
    """缓冲不足 718 步 (60min×5s) 时，服务健康探活正常，/v1/control 安全返回 ready=False 不出控。"""
    app = create_app(provider=MockIIoTProvider(history_len=60), enable_backfill=True, start_poller=False)
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["status"] == "ok" and h["ready"] is False and h["buffer_len"] == 60 and h["control_step_s"] == 5.0

        resp = client.post("/v1/control", json={"dmv_max": 0.25}).json()
        assert resp["ok"] is False and resp["ready"] is False


def test_service_control_end_to_end_and_dynamic_config_override():
    """验证 60min (720步×5s) 回填后：空请求与动态配置项（含 5s 控制周期与 pred_start_s）毫秒级正确生效。"""
    app = create_app(
        provider=MockIIoTProvider(history_len=720, base_temp=920.0, trend_c=25.0),
        enable_backfill=True,
        start_poller=False,
    )
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["ready"] is True and h["buffer_len"] == 720 and h["control_step_s"] == 5.0

        # 1. 空请求体（不传 body 或传 {}）均可直接使用默认 5s 配置 + 队列最新限幅计算
        r_empty = client.post("/v1/control")
        assert r_empty.status_code == 200 and r_empty.json()["ok"] is True

        r0 = client.post("/v1/control", json={})
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["ok"] is True and d0["ready"] is True
        assert d0["applied_config"]["control_step_s"] == 5.0
        assert d0["applied_config"]["pred_start_s"] == 45.0
        assert len(d0["forecast"]["temp_pred_c"]) == 60
        assert len(d0["forecast"]["scenarios_summary"]) == 5
        assert d0["diagnostics"]["total_ms"] < 200.0

        # 查看队列快照接口
        b = client.get("/v1/buffer/latest")
        assert b.status_code == 200 and b.json()["ready"] is True

        # 2. 动态收紧 dmv_max=0.20 与 mv_low=10.35，输出必须严格服从实时下发配置
        r1 = client.post(
            "/v1/control",
            json={
                "mv_low": 10.35,
                "mv_high": 12.0,
                "dmv_max": 0.20,
                "temp_low": 885.0,
                "temp_high": 925.0,
                "sp": 900.0,
                "mv_current": 10.50,
                "reset_state": True,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert 10.35 - 1e-6 <= d1["mv_target"] <= 12.0 + 1e-6
        assert abs(d1["dmv"]) <= 0.20 + 1e-6
        assert d1["applied_config"]["temp_low"] == 885.0
        assert d1["applied_config"]["temp_high"] == 925.0
        assert d1["applied_config"]["dmv_max"] == 0.20

        # 3. 非法配置项返回 400 / 422
        assert client.post("/v1/control", json={"mv_low": 20.0, "mv_high": 10.0}).status_code == 400
        assert client.post("/v1/control", json={"temp_low": 930.0, "temp_high": 880.0}).status_code == 400
        assert client.post("/v1/control", json={"dmv_max": -0.5}).status_code == 422


def test_critical_tag_missing_watchdog_triggers_stale():
    """验证核心测点看门狗：当 feed_actual 与 alt_fuel 断更超阈值时，立即暴露 missing_critical_tags 并置 stale_warning=True。"""

    class MissingFuelProvider(MockIIoTProvider):
        def read_latest_batch(self) -> dict[str, float]:
            pt = super().read_latest_batch()
            pt.pop("feed_actual", None)
            pt.pop("alt_fuel", None)
            return pt

    app = create_app(provider=MissingFuelProvider(history_len=720), enable_backfill=True, start_poller=False)
    with TestClient(app) as client:
        buf = app.state.engine.buffer
        # 连续 6 拍 (=30s) 缺失 feed_actual 与 alt_fuel
        for _ in range(6):
            assert buf.poll_once() is True

        h = client.get("/health").json()
        assert "feed_actual" in h["missing_critical_tags"]
        assert "alt_fuel" in h["missing_critical_tags"]
        assert h["poll_partial_err_count"] == 6

        resp = client.post("/v1/control", json={}).json()
        assert resp["ok"] is True
        assert resp["stale_warning"] is True
        assert "feed_actual" in resp["diagnostics"]["missing_critical_tags"]


def test_dual_coordinate_bias_decoupling_dedup_and_dashboard():
    """验证双坐标系稳态偏置解耦 (+1.1 t/h)、同拍重复调用去重与实时监控看板只读快照。"""

    class BiasedCoalProvider(MockIIoTProvider):
        def _make_point(self, temp_c: float) -> dict[str, float]:
            pt = super()._make_point(temp_c)
            pt["feed_actual"] = 10.5
            pt["feed_set"] = 11.6  # 模拟兴业现场 +1.1 t/h 稳态系统偏置
            return pt

    app = create_app(provider=BiasedCoalProvider(history_len=720, base_temp=905.0, trend_c=10.0), enable_backfill=True, start_poller=False)
    with TestClient(app) as client:
        # 1. 不传 mv_current 时默认锚定指令坐标系 feed_set=11.6，扣除稳态偏置后 du_pending≈0
        r1 = client.post("/v1/control", json={"reset_state": True}).json()
        assert r1["ok"] is True
        assert abs(r1["mv_current"] - 11.6) < 1e-4
        assert abs(r1["diagnostics"]["feed_actual_tph"] - 10.5) < 1e-4
        assert abs(r1["diagnostics"]["steady_bias_tph"] - 1.1) < 1e-4
        assert abs(r1["diagnostics"]["du_pending_tph"]) < 1e-4
        assert r1["diagnostics"]["dedup_reused"] is False
        assert len(r1["forecast"]["u_plan_tph"]) == 18
        assert r1["applied_config"]["pred_end_s"] == 600.0

        # 2. 同拍 (<2.5s) 重复发送相同请求必须复用本拍结果 (dedup_reused=True)，不重复推进 IMC
        prev_free = app.state.engine.controller._prev_t_free_k.copy()
        r2 = client.post("/v1/control", json={}).json()
        assert r2["diagnostics"]["dedup_reused"] is True
        assert r2["mv_target"] == r1["mv_target"]
        assert np.allclose(app.state.engine.controller._prev_t_free_k, prev_free)

        # 3. 监控看板页面与只读快照接口验证（绝不推进控制状态）
        page = client.get("/")
        assert page.status_code == 200 and "分解炉尾煤预测控制实时监控看板" in page.text and 'id="siteBadge"' in page.text

        snap = client.get("/v1/dashboard/snapshot").json()
        assert snap["health"]["ready"] is True
        assert isinstance(snap["ui_version"], str) and len(snap["ui_version"]) >= 8
        assert snap["history"]["count"] > 0
        assert len(snap["decision"]["forecast"]["free_scenarios_c"]) == 5
        assert len(snap["decision"]["forecast"]["temp_free_mean_c"]) == 60
        assert len(snap["decision"]["forecast"]["u_plan_tph"]) == 18
        assert len(snap["recent_decisions"]) == 1
        assert np.allclose(app.state.engine.controller._prev_t_free_k, prev_free)


def test_yingpeng_dual_scale_and_5_ladders():
    """验证鹰鹏厂双尾煤秤聚合、单秤限幅倍率 (2x) 与 5 路气体阶梯炉热电偶动态适配。"""
    from controller.iot_buffer import IIoTDataClient

    cfg = {
        "service": {"mv_limit_scale": 2.0},
        "tags": {
            "feed_set_1": {"node": "DCS", "tag": "APC_Ftemp_MV1.VALUE"},
            "feed_set_2": {"node": "DCS", "tag": "APC_Ftemp_MV2.VALUE"},
            "mv_low": {"node": "DCS", "tag": "APC_Ftemp_min.value"},
            "mv_high": {"node": "DCS", "tag": "APC_Ftemp_max.value"},
            "ladder_t06": {"node": "DCS", "tag": "AI4G1NC01T06.PV"},
            "ladder_t07": {"node": "DCS", "tag": "AI4G1NC01T07.PV"},
            "ladder_t08": {"node": "DCS", "tag": "AI4G1NC01T08.PV"},
            "ladder_t09": {"node": "DCS", "tag": "AI4G1NC01T09.PV"},
            "ladder_t10": {"node": "DCS", "tag": "AI4G1NC01T10.PV"},
        },
    }
    client_iot = IIoTDataClient(cfg)
    post = client_iot._postprocess_record({"feed_set_1": 5.3, "feed_set_2": 4.2, "mv_low": 3.0, "mv_high": 8.0})
    assert abs(post["feed_set"] - 9.5) < 1e-6
    assert abs(post["mv_low"] - 6.0) < 1e-6
    assert abs(post["mv_high"] - 16.0) < 1e-6

    class YPMockProvider(MockIIoTProvider):
        def _make_point(self, temp_c: float) -> dict[str, float]:
            pt = super()._make_point(temp_c)
            for k in ("ladder_t1", "ladder_t5", "ladder_t6", "ladder_t7", "ladder_t8", "ladder_t9", "ladder_t10"):
                pt.pop(k, None)
            delta = temp_c - self.base_temp
            pt.update({
                "ladder_t06": 530.0 + delta,
                "ladder_t07": 845.0 + delta,
                "ladder_t08": 955.0 + delta,
                "ladder_t09": 860.0 + delta,
                "ladder_t10": 775.0 + delta,
            })
            pt["feed_actual"] = 12.0
            pt["feed_set"] = 12.0
            pt["mv_low"] = 6.0
            pt["mv_high"] = 16.0
            return pt

    from pathlib import Path
    app = create_app(
        config_path=Path(__file__).resolve().parent / "service_config_yp.yaml",
        provider=YPMockProvider(history_len=720, base_temp=905.0, trend_c=8.0),
        enable_backfill=True,
        start_poller=False,
    )
    with TestClient(app) as client:
        assert app.state.engine.ladder_fields == ("ladder_t06", "ladder_t07", "ladder_t08", "ladder_t09", "ladder_t10")
        resp = client.post("/v1/control", json={"reset_state": True}).json()
        assert resp["ok"] is True
        assert resp["diagnostics"]["healthy_ladder_count"] == 5
        assert resp["applied_config"]["mv_low"] == 6.0
        assert resp["applied_config"]["mv_high"] == 16.0
        h_yp = client.get("/health").json()
        assert h_yp["company"] == "鹰鹏"
        assert h_yp["site_label"] == "鹰鹏"
        assert h_yp["ladder_total"] == 5


def test_service_v10_compact_end_to_end_and_apc_script_contract(tmp_path):
    """验证 V10.1 (73K 双燃料动力学模型 + 自适应阻尼 MPC) 在线服务全链路，并直连校验 APC 脚本契约。"""
    import yaml
    from pathlib import Path
    from controller import script_file_fjl_control as apc_script

    v10_ckpt = Path(__file__).resolve().parent.parent / "model_1116/sa208_v10_1_hybrid/best.pt"
    assert v10_ckpt.exists(), f"缺少 V10.1 权重文件: {v10_ckpt}"

    base_cfg = yaml.safe_load((Path(__file__).resolve().parent / "service_config.yaml").read_text(encoding="utf-8"))
    base_cfg["service"]["model_arch"] = "v10_compact"
    base_cfg["service"]["model_checkpoint"] = str(v10_ckpt)
    base_cfg["tags"]["c1_o2"] = {"node": "DCS", "tag": "AIC1_O2.PV"}
    base_cfg["default_mpc"]["adapt_move_damping"] = True
    cfg_file = tmp_path / "service_v10.yaml"
    cfg_file.write_text(yaml.safe_dump(base_cfg, allow_unicode=True), encoding="utf-8")

    class V10MockProvider(MockIIoTProvider):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._o2_idx = 0

        def _make_point(self, temp_c: float) -> dict[str, float]:
            pt = super()._make_point(temp_c)
            self._o2_idx += 1
            # 模拟正常微波动 C1_O2（避免被 10min 恒值堵塞检测判为探头冻结）
            pt["c1_o2"] = 2.4 + 0.15 * float(np.sin(self._o2_idx * 0.15))
            return pt

    app = create_app(
        config_path=cfg_file,
        provider=V10MockProvider(history_len=720, base_temp=925.0, trend_c=15.0),
        enable_backfill=True,
        start_poller=False,
    )
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["status"] == "ok" and h["ready"] is True
        assert h["model_arch"] == "v10_compact"
        assert h["o2_mode"] == "on"
        assert h["company"] == "兴业" and h["site_label"] == "兴业"
        assert "V10.1" in h["model_version"]

        resp = client.post("/v1/control", json={"sp": 900.0, "mv_low": 4.0, "mv_high": 22.0, "dmv_max": 0.30}).json()
        assert resp["ok"] is True and resp["ready"] is True and resp["stale_warning"] is False
        diag = resp["diagnostics"]
        assert diag["model_arch"] == "v10_compact"
        assert 150.0 <= diag["tau_t_s"] <= 266.0
        assert 0.45 <= diag["move_gain_scale"] <= 1.60
        assert diag["c1_o2_pct"] is not None and abs(diag["c1_o2_pct"] - 2.4) < 0.2
        assert diag["c1_o2_masked"] is False
        assert len(resp["forecast"]["temp_pred_c"]) == 60
        assert len(resp["forecast"]["scenarios_summary"]) == 5

        # 端到端校验 APC 平台脚本 script_file_fjl_control.py 100% 接纳 V10.1 回包
        out_apc, _ = apc_script.main({"control_response": resp, "fallback_mv_target": 12.0}, {"k": 1})
        assert out_apc["mpc_valid"] == 1
        assert abs(out_apc["mv_target"] - resp["mv_target"]) < 1e-6

        # 校验看板快照接口只读正常
        snap = client.get("/v1/dashboard/snapshot").json()
        assert snap["health"]["model_arch"] == "v10_compact"
        assert snap["decision"]["ok"] is True


def test_service_v10_compact_no_o2_sensor_mode(tmp_path):
    """验证无 O2 传感器子公司部署 V10.1 (use_o2_sensor=False)：
    1. 配置 tags 中无需配置 c1_o2 / decomp_o2，后台采集不轮询 O2、零缺失告警；
    2. /health 与 /v1/control 明确回报 o2_mode='off' 且 c1_o2_pct=None（绝不伪造 3.00%）。
    """
    from dataclasses import asdict
    from pathlib import Path
    import torch
    import yaml
    from model_1116.v10_compact_forecaster import CompactTCNScenarioForecaster, CompactV10Config

    cfg_no_o2 = CompactV10Config(
        use_o2_sensor=False,
        enable_kinetics_adapt=True,
        kinetics_alpha_temp=0.20,
        kinetics_alpha_o2=0.0,
        enable_o2_burst_prior=False,
        use_aux_o2_head=False,
    )
    model_no_o2 = CompactTCNScenarioForecaster(cfg_no_o2).eval()
    ckpt_file = tmp_path / "v10_no_o2_best.pt"
    torch.save({"state_dict": model_no_o2.state_dict(), "epoch": 1, "config": asdict(cfg_no_o2)}, ckpt_file)

    base_cfg = yaml.safe_load((Path(__file__).resolve().parent / "service_config.yaml").read_text(encoding="utf-8"))
    base_cfg["service"]["model_arch"] = "v10_compact"
    base_cfg["service"]["model_checkpoint"] = str(ckpt_file)
    base_cfg["tags"].pop("c1_o2", None)
    base_cfg["tags"].pop("decomp_o2", None)
    cfg_file = tmp_path / "service_v10_no_o2.yaml"
    cfg_file.write_text(yaml.safe_dump(base_cfg, allow_unicode=True), encoding="utf-8")

    app = create_app(
        config_path=cfg_file,
        provider=MockIIoTProvider(history_len=720, base_temp=910.0, trend_c=8.0),
        enable_backfill=True,
        start_poller=False,
    )
    with TestClient(app) as client:
        assert "c1_o2" not in app.state.engine.buffer.active_fields
        assert "decomp_o2" not in app.state.engine.buffer.active_fields
        h = client.get("/health").json()
        assert h["status"] == "ok" and h["ready"] is True
        assert h["model_arch"] == "v10_compact"
        assert h["o2_mode"] == "off"
        assert h["missing_critical_tags"] == []

        resp = client.post("/v1/control", json={"sp": 900.0, "mv_low": 4.0, "mv_high": 22.0, "dmv_max": 0.30}).json()
        assert resp["ok"] is True and resp["ready"] is True
        diag = resp["diagnostics"]
        assert diag["o2_mode"] == "off"
        assert diag["c1_o2_pct"] is None
        assert diag["c1_o2_masked"] is False


def test_service_v10_step_response_hot_update_persist_and_stale_imc_guard(tmp_path):
    """验证看板阶跃响应参数热配置接口与预览态陈旧 IMC 隔离：
    1. GET /v1/step-response 返回默认参数与 60 步单位阶跃预览曲线；
    2. POST /v1/step-response 热更新 (K_u, τ_u0, θ_u0, K_af, α_T, N1) 并 persist=True 后，
       模型物理核 buffer、MPC 阻尼参考核、看板快照与重启重载均严格同步生效；
    3. 越界参数（如 coal_dead_s=5 < 15s）被 Pydantic 拦截返回 422；
    4. 距离上次 /v1/control 超过 30s 后，看板只读预览不混入陈旧 IMC 偏移 (imc_offset_c == 0)；
    5. reset_default=True 一键恢复权重原始默认值并清理 YAML 覆盖段。
    """
    from dataclasses import asdict
    from pathlib import Path
    import time
    import torch
    import yaml
    from model_1116.v10_compact_forecaster import CompactTCNScenarioForecaster, CompactV10Config

    cfg_v10 = CompactV10Config(
        use_o2_sensor=False,
        coal_gain_c_per_tph=17.0,
        coal_tau_s=210.0,
        coal_dead_s=60.0,
        af_gain_c_per_tph=6.5,
        af_tau_s=260.0,
        af_dead_s=180.0,
        kinetics_alpha_temp=0.20,
        kinetics_alpha_o2=0.0,
        enable_o2_burst_prior=False,
        use_aux_o2_head=False,
    )
    model_v10 = CompactTCNScenarioForecaster(cfg_v10).eval()
    ckpt_file = tmp_path / "v10_sr_best.pt"
    torch.save({"state_dict": model_v10.state_dict(), "epoch": 1, "config": asdict(cfg_v10)}, ckpt_file)

    base_cfg = yaml.safe_load((Path(__file__).resolve().parent / "service_config.yaml").read_text(encoding="utf-8"))
    base_cfg["service"]["model_arch"] = "v10_compact"
    base_cfg["service"]["model_checkpoint"] = str(ckpt_file)
    base_cfg["tags"].pop("c1_o2", None)
    base_cfg["tags"].pop("decomp_o2", None)
    cfg_file = tmp_path / "service_v10_sr.yaml"
    cfg_file.write_text(yaml.safe_dump(base_cfg, allow_unicode=True), encoding="utf-8")

    app = create_app(
        config_path=cfg_file,
        provider=MockIIoTProvider(history_len=720, base_temp=900.0, trend_c=10.0),
        enable_backfill=True,
        start_poller=False,
    )
    with TestClient(app) as client:
        # 1. GET 初始阶跃响应参数
        sr0 = client.get("/v1/step-response").json()
        assert sr0["editable"] is True
        assert sr0["modified"] is False
        assert sr0["current"]["coal_gain_c_per_tph"] == 17.0
        assert len(sr0["preview_curve"]["coal_unit_step_c"]) == 60

        # 2. 越界校验拒绝（纯滞后 < 15s 会破坏零代数环）
        r_bad = client.post("/v1/step-response", json={"coal_dead_s": 5.0})
        assert r_bad.status_code == 422

        # 3. 热更新并持久化至 YAML
        upd = client.post(
            "/v1/step-response",
            json={
                "coal_gain_c_per_tph": 6.7,
                "coal_tau_s": 310.0,
                "coal_dead_s": 45.0,
                "af_gain_c_per_tph": 4.2,
                "af_tau_s": 340.0,
                "af_dead_s": 240.0,
                "kinetics_alpha_temp": 0.10,
                "pred_start_s": 45.0,
                "persist": True,
            },
        ).json()
        assert upd["ok"] is True
        assert upd["modified"] is True
        assert upd["persisted"] is True
        eng = app.state.engine
        assert abs(float(eng.model.physics.k_u.item()) - 6.7) < 1e-5
        assert abs(float(eng.model.physics.tau_u0.item()) - 310.0) < 1e-4
        assert abs(float(eng.model.physics.dead_u0.item()) - 45.0) < 1e-4
        assert abs(float(eng.model.physics.k_af.item()) - 4.2) < 1e-5
        assert abs(float(eng.model.physics.alpha_temp.item()) - 0.10) < 1e-5

        # 4. 看板快照同步展示已热调参数，且实控后若间隔 >30s 预览不混入陈旧 IMC 偏移
        r_ctrl = client.post("/v1/control", json={"sp": 888.0}).json()
        assert r_ctrl["ok"] is True
        # 模拟 12 分钟未再调用 /v1/control，并人为在缓冲中制造温差
        eng._last_ctrl_mono = time.monotonic() - 720.0
        eng._last_ctrl_wall_ts = time.time() - 720.0
        snap = client.get("/v1/dashboard/snapshot").json()
        assert snap["step_response"]["modified"] is True
        assert snap["step_response"]["current"]["coal_gain_c_per_tph"] == 6.7
        assert snap["decision"]["preview_only"] is True
        assert abs(float(snap["decision"]["diagnostics"]["imc_offset_c"])) < 1e-6

    # 5. 验证服务重启后自动从 YAML 加载持久化的 step_response 覆盖项
    app2 = create_app(
        config_path=cfg_file,
        provider=MockIIoTProvider(history_len=720, base_temp=900.0, trend_c=10.0),
        enable_backfill=True,
        start_poller=False,
    )
    with TestClient(app2) as client2:
        sr_reloaded = client2.get("/v1/step-response").json()
        assert sr_reloaded["modified"] is True
        assert sr_reloaded["current"]["coal_gain_c_per_tph"] == 6.7
        assert sr_reloaded["current"]["coal_tau_s"] == 310.0
        assert sr_reloaded["current"]["af_dead_s"] == 240.0

        # 6. 一键恢复模型默认并同步清理 YAML
        rst = client2.post("/v1/step-response", json={"reset_default": True, "persist": True}).json()
        assert rst["ok"] is True
        assert rst["modified"] is False
        assert rst["current"]["coal_gain_c_per_tph"] == 17.0
        saved_yaml = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        assert "step_response" not in saved_yaml


def test_service_mpc_weights_hot_update_persist_and_request_override(tmp_path):
    """验证看板温度上下限惩罚权重 (w_low / w_high) 在线无扰热配置与持久化全链路：
    1. GET /v1/mpc-weights 与 /v1/dashboard/snapshot 返回初始权重及刚度换算参考项；
    2. POST /v1/mpc-weights 热更新 w_low/w_high 并 persist=True 后，/v1/control 默认自动采用新权重且写入 YAML；
    3. /v1/control 显式透传 w_low/w_high 时仍以请求入参优先；
    4. 越界负值/超限值被 Pydantic 拦截返回 422，空对象返回 400；
    5. 重启重载与 reset_default=True 一键恢复均严格生效。
    """
    from dataclasses import asdict
    from pathlib import Path
    import torch
    import yaml
    from model_1116.v10_compact_forecaster import CompactTCNScenarioForecaster, CompactV10Config

    cfg_v10 = CompactV10Config(use_o2_sensor=False, enable_o2_burst_prior=False, use_aux_o2_head=False)
    model_v10 = CompactTCNScenarioForecaster(cfg_v10).eval()
    ckpt_file = tmp_path / "v10_mw_best.pt"
    torch.save({"state_dict": model_v10.state_dict(), "epoch": 1, "config": asdict(cfg_v10)}, ckpt_file)

    base_cfg = yaml.safe_load((Path(__file__).resolve().parent / "service_config.yaml").read_text(encoding="utf-8"))
    base_cfg["service"]["model_arch"] = "v10_compact"
    base_cfg["service"]["model_checkpoint"] = str(ckpt_file)
    base_cfg["tags"].pop("c1_o2", None)
    base_cfg["default_mpc"]["w_low"] = 14.0
    base_cfg["default_mpc"]["w_high"] = 11.0
    cfg_file = tmp_path / "service_mw.yaml"
    cfg_file.write_text(yaml.safe_dump(base_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    app = create_app(
        config_path=cfg_file,
        provider=MockIIoTProvider(history_len=720, base_temp=876.0, trend_c=-6.0),
        enable_backfill=True,
        start_poller=False,
    )
    with TestClient(app) as client:
        # 1. 初始读取与看板 HTML 元素核验
        html = client.get("/dashboard").text
        assert "toggleMwBtn" in html and "mwWLow" in html and "mwWHigh" in html and "/v1/mpc-weights" in html

        mw0 = client.get("/v1/mpc-weights").json()
        assert mw0["editable"] is True and mw0["can_persist"] is True and mw0["modified"] is False
        assert mw0["current"] == {"w_low": 14.0, "w_high": 11.0}
        assert mw0["defaults"] == {"w_low": 14.0, "w_high": 11.0}
        assert mw0["context"]["w_track"] == base_cfg["default_mpc"]["w_track"]

        snap0 = client.get("/v1/dashboard/snapshot").json()
        assert snap0["mpc_weights"]["current"] == {"w_low": 14.0, "w_high": 11.0}
        assert snap0["decision"]["applied_config"]["w_low"] == 14.0
        assert snap0["decision"]["applied_config"]["w_high"] == 11.0

        # 2. 非法参数校验
        assert client.post("/v1/mpc-weights", json={"w_low": -1.0}).status_code == 422
        assert client.post("/v1/mpc-weights", json={"w_high": 500.0}).status_code == 422
        assert client.post("/v1/mpc-weights", json={}).status_code == 400

        # 3. 热更新并持久化至 YAML
        upd = client.post("/v1/mpc-weights", json={"w_low": 32.0, "w_high": 10.0, "persist": True}).json()
        assert upd["ok"] is True and upd["persisted"] is True and upd["modified"] is True
        assert upd["current"] == {"w_low": 32.0, "w_high": 10.0}

        # 控制接口未传 w_low/w_high 时自动使用热更新值
        ctrl1 = client.post("/v1/control", json={"sp": 890.0, "mv_low": 2.0, "mv_high": 26.0, "dmv_max": 0.30}).json()
        assert ctrl1["ok"] is True
        assert ctrl1["applied_config"]["w_low"] == 32.0
        assert ctrl1["applied_config"]["w_high"] == 10.0

        # 控制接口显式传参时仍优先采用请求入参
        ctrl2 = client.post(
            "/v1/control",
            json={"sp": 890.0, "mv_low": 2.0, "mv_high": 26.0, "dmv_max": 0.30, "w_low": 20.0, "w_high": 15.0},
        ).json()
        assert ctrl2["ok"] is True
        assert ctrl2["applied_config"]["w_low"] == 20.0
        assert ctrl2["applied_config"]["w_high"] == 15.0

        # 核对 YAML 持久化落盘
        saved = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        assert saved["default_mpc"]["w_low"] == 32.0
        assert saved["default_mpc"]["w_high"] == 10.0

        # 4. 一键恢复启动默认并写回 YAML
        rst = client.post("/v1/mpc-weights", json={"reset_default": True, "persist": True}).json()
        assert rst["ok"] is True and rst["persisted"] is True and rst["modified"] is False
        assert rst["current"] == {"w_low": 14.0, "w_high": 11.0}
        saved_rst = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        assert saved_rst["default_mpc"]["w_low"] == 14.0
        assert saved_rst["default_mpc"]["w_high"] == 11.0


def test_v10_2_asymmetric_bottom_protection_and_service(tmp_path):
    """验证 V10.2 全局前兆模型 + 非对称防灭火保护 (risk_weight_low/high + temp_low_margin_c)：
    1. _scenario_cost_and_grad_split 与 _combine_scenarios_risk 的解析梯度与有限差分严格一致 (<1e-5)；
    2. 当底部情景跌向 880℃ 以下时，risk_weight_low=0.60 + temp_low_margin_c=3.0 比对称默认更积极补煤防灭火；
    3. 端到端 V10.2 (use_global_precursor_ch=True, o2=False) 在 CalcinerControlService 中 /v1/control 正常出控。
    """
    from dataclasses import asdict
    from pathlib import Path
    import numpy as np
    import torch
    import yaml
    from controller.mpc_controller import MPCConfig, V9ScenarioMPCController, build_dynamic_matrix
    from model_1116.v10_compact_forecaster import CompactTCNScenarioForecaster, CompactV10Config

    # 1. 解析梯度 vs 有限差分核对（含非对称 CVaR 与 temp_low_margin_c）
    cfg_asym = MPCConfig(
        dt_s=15.0,
        model_dt_s=15.0,
        pred_horizon=30,
        ctrl_horizon=4,
        risk_beta=0.0005,
        risk_weight=0.15,
        risk_weight_low=0.60,
        risk_weight_high=0.12,
        temp_low_margin_c=3.0,
        under_huber_delta_c=35.0,
        over_huber_delta_c=25.0,
        u_hard_penalty=0.0,
    )
    ctrl_asym = V9ScenarioMPCController(cfg_asym)
    sr = 9.8 * (1.0 - np.exp(-np.arange(1, 31, dtype=np.float64) / 18.0))
    dyn = build_dynamic_matrix(sr, 30, 4)
    sp = np.full(30, 900.0)
    t_free_k = np.vstack([
        np.full(30, 875.0),
        np.full(30, 882.0),
        np.full(30, 900.0),
        np.full(30, 922.0),
        np.full(30, 936.0),
    ])
    probs = np.array([0.15, 0.25, 0.30, 0.20, 0.10])
    x = np.array([0.12, -0.05, 0.08, -0.02], dtype=np.float64)

    def _eval_tot(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
        bc, z_lo, z_hi, bg, zg_lo, zg_hi = [], [], [], [], [], []
        for m in range(5):
            b, l1, l2, g0, g1, g2 = ctrl_asym._scenario_cost_and_grad_split(
                x_vec, t_free_k[m], sp, dyn, 10.0, 2.0, 24.0, prev_du=0.02
            )
            bc.append(b); z_lo.append(l1); z_hi.append(l2)
            bg.append(g0); zg_lo.append(g1); zg_hi.append(g2)
        zc = np.asarray(z_lo) + np.asarray(z_hi)
        zg = [zg_lo[m] + zg_hi[m] for m in range(5)]
        tot, c_grads = ctrl_asym._combine_scenarios_risk(
            probs, np.asarray(bc), zc, bg, zg,
            zone_low_costs=np.asarray(z_lo), zone_high_costs=np.asarray(z_hi),
            zone_low_grads=zg_lo, zone_high_grads=zg_hi,
        )
        return tot, np.sum(c_grads, axis=0)

    _, ana_g = _eval_tot(x)
    eps = 1e-6
    num_g = np.zeros_like(x)
    for idx in range(len(x)):
        xp = x.copy(); xp[idx] += eps
        xm = x.copy(); xm[idx] -= eps
        num_g[idx] = (_eval_tot(xp)[0] - _eval_tot(xm)[0]) / (2.0 * eps)
    assert np.allclose(ana_g, num_g, atol=1e-5, rtol=1e-5)

    # 2. 底部风险保护动作对比：非对称防灭火配置应比对称基线给出更大的正加煤动作
    sr_full = 9.8 * (1.0 - np.exp(-np.arange(1, 61, dtype=np.float64) / 18.0))
    free_k_60 = np.vstack([
        np.full(60, -18.0),
        np.full(60, -10.0),
        np.full(60, -2.0),
        np.full(60, +3.0),
        np.full(60, +8.0),
    ])
    sp_60 = np.full(60, 900.0)
    cfg_sym = MPCConfig(
        dt_s=5.0, model_dt_s=15.0, pred_horizon=60, ctrl_horizon=3,
        move_block_seconds=(5.0, 15.0, 30.0, 40.0), w_move=32.5, w_accel=3.5,
        risk_weight=0.15, temp_low_margin_c=0.0,
    )
    cfg_bot = MPCConfig(
        dt_s=5.0, model_dt_s=15.0, pred_horizon=60, ctrl_horizon=3,
        move_block_seconds=(5.0, 15.0, 30.0, 40.0), w_move=32.5, w_accel=3.5,
        risk_weight=0.15, risk_weight_low=0.60, risk_weight_high=0.12,
        temp_low_margin_c=3.0, under_huber_delta_c=35.0, over_huber_delta_c=25.0,
    )
    u_sym, _ = V9ScenarioMPCController(cfg_sym).compute_action(890.0, 10.0, sp_60, sr_full, free_k_60, probs, 1.0, 20.0)
    u_bot, _ = V9ScenarioMPCController(cfg_bot).compute_action(890.0, 10.0, sp_60, sr_full, free_k_60, probs, 1.0, 20.0)
    assert u_bot > u_sym

    # 3. V10.2 全局前兆模型 + 非对称配置端到端服务推理与权重上下文验证
    cfg_v102 = CompactV10Config(
        use_o2_sensor=False,
        coal_gain_c_per_tph=9.8,
        coal_tau_s=280.0,
        coal_dead_s=45.0,
        af_gain_c_per_tph=4.0,
        af_tau_s=340.0,
        af_dead_s=240.0,
        use_global_precursor_ch=True,
        use_aux_lmax_head=True,
        use_aux_dp_head=True,
    )
    model_v102 = CompactTCNScenarioForecaster(cfg_v102).eval()
    ckpt_file = tmp_path / "v10_2_best.pt"
    torch.save({"state_dict": model_v102.state_dict(), "epoch": 1, "config": asdict(cfg_v102)}, ckpt_file)

    base_cfg = yaml.safe_load((Path(__file__).resolve().parent / "service_config_yc.yaml").read_text(encoding="utf-8"))
    base_cfg["service"]["model_checkpoint"] = str(ckpt_file)
    cfg_file = tmp_path / "service_v10_2.yaml"
    cfg_file.write_text(yaml.safe_dump(base_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    app = create_app(
        config_path=cfg_file,
        provider=MockIIoTProvider(history_len=720, base_temp=884.0, trend_c=-5.0),
        enable_backfill=True,
        start_poller=False,
    )
    with TestClient(app) as client:
        mw = client.get("/v1/mpc-weights").json()
        assert mw["current"]["w_low"] == 14.0
        assert mw["current"]["w_high"] == 11.0
        assert mw["context"]["risk_weight_low"] == 0.15
        assert mw["context"]["risk_weight_high"] == 0.15
        assert mw["context"]["temp_low_margin_c"] == 0.0

        h = client.get("/health").json()
        assert h["model_version"] == "V10.2_GlobalPrecursor_M2_Robust_IMC_5s"
        assert h["control_step_s"] == 10.0
        # 验证 dmv_max 以 APC 请求传入参数为准
        resp = client.post("/v1/control", json={"sp": 900.0, "mv_low": 0.2, "mv_high": 9.0, "dmv_max": 1.20}).json()
        assert resp["ok"] is True and resp["ready"] is True
        assert resp["applied_config"]["dmv_max"] == 1.20
        assert resp["applied_config"]["pred_end_s"] == 600.0
        assert abs(resp["dmv"]) <= 1.2001
        assert resp["diagnostics"]["o2_mode"] == "off"
        fc = resp["forecast"]
        assert len(fc["temp_pred_c"]) == 60 and len(fc["temp_free_mean_c"]) == 60
        assert fc["u_plan_seconds"][0] == 10.0 and fc["u_plan_seconds"][-1] == 100.0
        assert len(fc["u_plan_seconds"]) == 10


def test_ignore_stopped_scale_sv_dual_scale_postprocess():
    """双秤厂停运秤残留 SV 屏蔽开关单测：默认关闭保兼容，开启后仅累加在运秤给定且保留正常在途滞后。"""
    import pytest
    from controller.iot_buffer import IIoTDataClient

    base_tags = {
        "feed_set_1": {"node": "DCS", "tag": "S1"},
        "feed_set_2": {"node": "DCS", "tag": "S2"},
        "feed_actual_1": {"node": "DCS", "tag": "A1"},
        "feed_actual_2": {"node": "DCS", "tag": "A2"},
    }
    stopped_sample = {
        "feed_set_1": 2.0,
        "feed_actual_1": 0.0,
        "feed_set_2": 9.7,
        "feed_actual_2": 9.69,
    }

    # 1. 默认关闭开关：保持既有双秤直接求和行为
    c_off = IIoTDataClient({"service": {}, "tags": base_tags})
    res_off = c_off._postprocess_record(dict(stopped_sample))
    assert res_off["feed_set"] == pytest.approx(11.7)
    assert res_off["feed_actual"] == pytest.approx(9.69)

    # 2. 开启开关：1#秤停运（PV=0.0 < 0.1）时忽略其残留 SV=2.0，消除假偏置
    c_on = IIoTDataClient({
        "service": {"ignore_stopped_scale_sv": True, "stopped_scale_pv_thresh_tph": 0.1},
        "tags": base_tags,
    })
    res_on = c_on._postprocess_record(dict(stopped_sample))
    assert res_on["feed_set"] == pytest.approx(9.7)
    assert res_on["feed_actual"] == pytest.approx(9.69)

    # 3. 双秤均在运时：保留真实在途差值 (5.0+6.0) - (4.9+5.8) = 0.3
    res_both = c_on._postprocess_record({
        "feed_set_1": 5.0,
        "feed_actual_1": 4.9,
        "feed_set_2": 6.0,
        "feed_actual_2": 5.8,
    })
    assert res_both["feed_set"] == pytest.approx(11.0)
    assert res_both["feed_actual"] == pytest.approx(10.7)

    # 4. 双秤均停运时：总给定与反馈均为 0.0
    res_zero = c_on._postprocess_record({
        "feed_set_1": 2.0,
        "feed_actual_1": 0.0,
        "feed_set_2": 1.5,
        "feed_actual_2": 0.05,
    })
    assert res_zero["feed_set"] == pytest.approx(0.0)
    assert res_zero["feed_actual"] == pytest.approx(0.05)



