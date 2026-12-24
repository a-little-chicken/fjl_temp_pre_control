"""多厂统一聚合看板服务单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from starlette.testclient import TestClient

from controller.portal_service import (
    PortalConfig,
    SiteConfig,
    _rewrite_drilldown_html,
    create_app,
    load_portal_config,
)


def _make_config(allow_tuning: bool = True) -> PortalConfig:
    return PortalConfig(
        title="测试多厂看板",
        host="127.0.0.1",
        port=8091,
        fetch_mode="direct",
        refresh_seconds=5,
        upstream_timeout_s=2.0,
        cache_ttl_s=0.0,
        allow_tuning=allow_tuning,
        sites=[
            SiteConfig(id="xingye", name="兴业", full_name="兴业红狮", base_url="http://10.0.0.1:8091"),
            SiteConfig(id="yongzhou", name="永州", full_name="永州红狮", base_url="http://10.0.0.2:8091"),
        ],
    )


def test_load_default_portal_config() -> None:
    cfg = load_portal_config(Path("controller/portal_config.yaml"))
    ids = [s.id for s in cfg.sites]
    assert ids == ["xingye", "yongzhou", "yingpeng", "yichun", "huixin"]
    assert cfg.port == 8091


def test_rewrite_drilldown_html_prefixes_all_api_calls() -> None:
    sample = (
        "<html><head></head><body>"
        '<h1>单厂</h1>'
        '<script>fetch("/v1/dashboard/snapshot");'
        'fetch("/v1/step-response", {method:"POST"});'
        "fetch('/v1/mpc-weights');</script></body></html>"
    )
    sites = [
        SiteConfig(id="yongzhou", name="永州", full_name="永州红狮", base_url="http://192.168.159.227:8091"),
        SiteConfig(id="yichun", name="宜春", full_name="宜春红狮", base_url="http://192.168.99.131:8091"),
    ]
    out = _rewrite_drilldown_html(sample, sites[0], sites)
    assert 'fetch("/sites/yongzhou/v1/dashboard/snapshot")' in out
    assert 'fetch("/sites/yongzhou/v1/step-response"' in out
    assert "fetch('/sites/yongzhou/v1/mpc-weights')" in out
    assert 'href="/"' in out
    assert "← 多厂总览" in out
    assert 'href="/sites/yichun/"' in out


def test_portal_overview_and_security_guards() -> None:
    app = create_app(_make_config(allow_tuning=True))
    client = TestClient(app)

    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert resp_health.json()["service"] == "fjl_portal"

    # 严格禁止代理 POST /v1/control
    resp_ctrl = client.post("/sites/yongzhou/v1/control", json={})
    assert resp_ctrl.status_code == 403

    # 未知站点返回 404
    assert client.get("/sites/unknown/").status_code == 404
    assert client.get("/sites/unknown/v1/dashboard/snapshot").status_code == 404

    def fake_get(url: str, timeout: float = 2.0) -> MagicMock:
        mock = MagicMock()
        if "10.0.0.1" in url:
            raise TimeoutError("simulated timeout")
        mock.status_code = 200
        mock.json.return_value = {
            "server_time": "2026-12-21 10:30:00",
            "health": {
                "ready": True,
                "model_version": "V10.1",
                "model_arch": "v10_compact",
                "o2_mode": "off",
                "core_data_age_s": 2.1,
                "poll_ok_count": 100,
                "poll_err_count": 0,
                "control_step_s": 5.0,
            },
            "latest": {
                "decompose_temp": 895.5,
                "decompose_temp_sp": 895.0,
                "sat_temp": 1050.0,
                "feed_actual": 12.3,
                "alt_fuel": 8.2,
                "kiln_feed": 380.0,
            },
            "decision": {"mv_target": 12.4, "dmv": 0.1, "stale_warning": False},
            "history": {
                "count": 3,
                "series": {
                    "decompose_temp": [890.0, 892.0, 895.5],
                    "decompose_temp_sp": [895.0, 895.0, 895.0],
                    "feed_actual": [12.0, 12.1, 12.3],
                },
            },
        }
        return mock

    with patch("controller.portal_service.requests.get", side_effect=fake_get):
        ov = client.get("/api/portal/overview")
        assert ov.status_code == 200
        data = ov.json()
        assert data["summary"] == {
            "total": 2,
            "online": 1,
            "running": 1,
            "warn": 0,
            "offline": 1,
        }
        by_id = {s["id"]: s for s in data["sites"]}
        assert by_id["xingye"]["status"] == "offline"
        assert by_id["yongzhou"]["status"] == "online"
        assert by_id["yongzhou"]["metrics"]["pv"] == 895.5
        assert len(by_id["yongzhou"]["sparkline"]) == 3


def test_portal_page_renders() -> None:
    app = create_app(_make_config())
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "统一控制台" in resp.text
    assert "/api/portal/config" in resp.text

    cfg_resp = client.get("/api/portal/config")
    assert cfg_resp.status_code == 200
    cfg_data = cfg_resp.json()
    assert cfg_data["fetch_mode"] == "direct"
    assert len(cfg_data["sites"]) == 2
    assert cfg_data["sites"][0]["drill_url"] == "/drill/xingye/"

    drill_resp = client.get("/drill/yongzhou/")
    assert drill_resp.status_code == 200
    assert 'iframe id="siteFrame" src="http://10.0.0.2:8091/"' in drill_resp.text
    assert "← 多厂总览" in drill_resp.text
    assert client.get("/drill/unknown/").status_code == 404


def test_params_matrix_page_and_api() -> None:
    cfg = load_portal_config(Path("controller/portal_config.yaml"))
    app = create_app(cfg)
    client = TestClient(app)

    page = client.get("/params/")
    assert page.status_code == 200
    assert "多厂参数管控矩阵" in page.text

    api = client.get("/api/portal/params")
    assert api.status_code == 200
    data = api.json()
    assert data["summary"]["site_count"] == 5
    assert data["summary"]["config_loaded_count"] == 5
    assert data["summary"]["total_params"] > 20
    assert data["summary"]["diff_params"] > 0
    assert len(data["groups"]) == 5
