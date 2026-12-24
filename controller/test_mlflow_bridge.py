"""MLflow 轻量 REST 桥接层单元测试（全离线 mock，验证核心协议、红线防呆与降级容错）。"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_AUTO_DIR = _REPO_ROOT / "automation"
for _p in (str(_REPO_ROOT), str(_AUTO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mlflow_bridge import MAX_ARTIFACT_BYTES, MLflowBridge


class _FakeResponse:
    def __init__(self, status_code: int = 200, payload: dict[str, Any] | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or ("{}" if payload is not None else "")

    def json(self) -> dict[str, Any]:
        return self._payload


def test_mlflow_bridge_record_apc_run_and_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证一站式记录 APC Run：创建实验/Run、上传轻量产物、批量写指标并注册别名。"""
    bridge = MLflowBridge(tracking_uri="http://127.0.0.1:5000")
    calls: list[tuple[str, str, Any]] = []

    def fake_request(method: str, url: str, params=None, json=None, timeout=None):
        calls.append((method, url, json or params))
        if url.endswith("/experiments/get-by-name"):
            return _FakeResponse(404, text='{"error_code":"RESOURCE_DOES_NOT_EXIST"}')
        if url.endswith("/experiments/create"):
            return _FakeResponse(200, {"experiment_id": "12"})
        if url.endswith("/runs/create"):
            return _FakeResponse(200, {"run": {"info": {"run_id": "run_abc123", "artifact_uri": "mlflow-artifacts:/12/run_abc123/artifacts"}}})
        if url.endswith("/registered-models/get"):
            return _FakeResponse(404, text='{"error_code":"RESOURCE_DOES_NOT_EXIST"}')
        if url.endswith("/registered-models/create"):
            return _FakeResponse(200, {"registered_model": {"name": "calciner-xingye"}})
        if url.endswith("/model-versions/create"):
            return _FakeResponse(200, {"model_version": {"version": "2"}})
        return _FakeResponse(200, {})

    def fake_put(url: str, data=None, timeout=None):
        calls.append(("PUT", url, "bytes"))
        return _FakeResponse(200, {})

    monkeypatch.setattr(bridge._session, "request", fake_request)
    monkeypatch.setattr(bridge._session, "put", fake_put)

    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"fake_ckpt_bytes")
    png = tmp_path / "v10_acceptance_report.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")

    res = bridge.record_apc_run(
        site_id="xingye",
        run_name="xingye_20261224",
        run_type="weekly_retrain",
        physics={"coal_gain": 15.0, "coal_tau": 200.0, "o2_mode": "on"},
        metrics={"free_w_rmse_c": 18.2, "cl_w_rmse_c": 15.1, "bad_nan": float("nan")},
        ckpt_path=ckpt,
        extra_artifacts={"eval/v10_acceptance_report.png": png},
        register_alias="challenger",
    )

    assert res["ok"] is True
    assert res["run_id"] == "run_abc123"
    assert res["model_version"] == "2"
    assert res["alias"] == "challenger"
    # 确认 log-batch 过滤掉了 NaN 指标
    batch_call = next(c for c in calls if c[1].endswith("/runs/log-batch"))
    metric_keys = [m["key"] for m in batch_call[2]["metrics"]]
    assert "free_w_rmse_c" in metric_keys and "bad_nan" not in metric_keys
    # 确认设置了 challenger 别名
    alias_call = next(c for c in calls if c[1].endswith("/registered-models/alias"))
    assert alias_call[2] == {"name": "calciner-xingye", "alias": "challenger", "version": "2"}


def test_mlflow_bridge_rejects_oversized_csv_artifact(tmp_path: Path) -> None:
    """红线校验：超过 50 MB 的大文件（如 5s 原始宽表）严禁上传至 MLflow Artifacts。"""
    bridge = MLflowBridge(tracking_uri="http://127.0.0.1:5000")
    huge = tmp_path / "fjl_5s_all.csv"
    with huge.open("wb") as fp:
        fp.truncate(MAX_ARTIFACT_BYTES + 1024)

    with pytest.raises(ValueError, match="拒绝上传超大文件"):
        bridge.upload_artifact("1", "run_1", huge, "data/fjl_5s_all.csv")


def test_mlflow_bridge_health_graceful_degrade() -> None:
    """服务不可达时 health 与 get_site_registry_summary 均优雅降级，不抛未捕获异常。"""
    bridge = MLflowBridge(tracking_uri="http://127.0.0.1:1", timeout_s=0.3)
    h = bridge.health()
    assert h["ok"] is False
    s = bridge.get_site_registry_summary("xingye")
    assert s["ok"] is False
