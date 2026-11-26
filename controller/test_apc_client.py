"""离线验证控制调用脚本；不访问现场服务。"""

import io
import json
from unittest.mock import Mock, patch

import pytest

from controller.apc_client import FjlPreControlClient


def _result(**overrides):
    """生成符合服务回包契约的模拟数据，煤量单位为 t/h。"""
    return {
        "ok": True,
        "ready": True,
        "stale_warning": False,
        "mv_current": 10.0,
        "mv_target": 10.2,
        "dmv": 0.2,
        "applied_config": {"mv_low": 4.0, "mv_high": 18.0, "dmv_max": 0.3},
        **overrides,
    }


def test_posts_once_with_selected_config():
    """发送一拍 JSON，未指定的参数不覆盖服务端默认项。"""
    client = FjlPreControlClient("http://mock.invalid:8091/", timeout_s=1.25)
    response = Mock()
    response.__enter__ = Mock(return_value=io.BytesIO(json.dumps(_result()).encode()))
    response.__exit__ = Mock(return_value=False)
    with patch("urllib.request.urlopen", return_value=response) as urlopen:
        result = client.step(sp=900.0, mv_current=10.0)
    urlopen.assert_called_once()
    request = urlopen.call_args.args[0]
    assert request.full_url == "http://mock.invalid:8091/v1/control"
    assert request.get_method() == "POST"
    assert urlopen.call_args.kwargs["timeout"] == 1.25
    assert json.loads(request.data) == {"sp": 900.0, "mv_current": 10.0, "reset_state": False}
    assert result["ok"] and not result["use_fallback"]
    assert (result["mv_target"], result["dmv"]) == (10.2, 0.2)


@pytest.mark.parametrize("overrides", [
    {"stale_warning": True},
    {"stale_warning": None},
    {"ready": False},
    {"mv_target": None},
    {"mv_target": 10.4, "dmv": 0.4},
    {"mv_target": 10.2, "dmv": 0.0},
    {"applied_config": {}},
])
def test_unusable_response_requests_fallback(overrides):
    """陈旧、未就绪、回包缺项或动作越限均不采纳。"""
    client = FjlPreControlClient()
    with patch.object(client, "_request_json", return_value=_result(**overrides)):
        result = client.step(mv_current=10.0)
    assert not result["ok"] and result["use_fallback"]
    assert (result["mv_target"], result["dmv"]) == (10.0, 0.0)


@pytest.mark.parametrize("params", [{"sp": float("nan")}, {"mv_low": 18, "mv_high": 4}, {"dmv_max": 0.0}])
def test_invalid_input_does_not_send_request(params):
    """非法输入在发请求前拒绝。"""
    client = FjlPreControlClient()
    with patch.object(client, "_request_json") as request:
        result = client.step(**params)
    request.assert_not_called()
    assert result["use_fallback"] and result["mv_target"] is None
    json.dumps(result, allow_nan=False)


def test_ramp_back_when_initial_coal_is_above_high_limit():
    """限外起步时保留服务的逐拍回归建议，不能一步跨过速率上限。"""
    client = FjlPreControlClient()
    response = _result(mv_current=19.0, mv_target=18.7, dmv=-0.3)
    with patch.object(client, "_request_json", return_value=response):
        result = client.step(mv_current=19.0, mv_high=18.0, dmv_max=0.3)
    assert result["ok"]
    assert (result["mv_target"], result["dmv"]) == (18.7, -0.3)


def test_timeout_is_not_retried_and_next_successful_cycle_resets():
    """超时当拍不重发有状态请求；下拍重新初始化。"""
    client = FjlPreControlClient()
    with patch.object(client, "_request_json", side_effect=[TimeoutError(), _result()]) as request:
        assert client.step(mv_current=10.0)["use_fallback"]
        assert request.call_count == 1
        assert client.step(mv_current=10.0)["ok"]
        assert request.call_args.kwargs["payload"]["reset_state"] is True
