"""APC 尾煤控制建议节点：校验上游本轮控制器回包，不发 HTTP、不写点。

新建节点时按以下 code 配置裸值，不使用 {"value": ...} 包装：
- 输入 control_response：上游本轮 POST /v1/control 的 JSON 对象。通信失败时不传该项，
  或传 {"ok": false}；不得沿用上轮响应。
- 输入 fallback_mv_target：现有 APC 策略给出的本轮备用煤量目标，单位 t/h，
  可由平台选择保位或旧控。仅在 MPC 建议不可用时读取。
- 输出 mv_target：本轮建议目标，单位 t/h，仍需经过 APC 现有投运联锁及输出限幅。
- 输出 mpc_valid：1 表示采用 MPC 建议，0 表示使用上游备用目标。

本节点无跨轮状态；原有 context_data 原样传回。
"""

import math


# 服务将 mv_current、mv_target 和 dmv 分别保留 4 位小数，容差仅用于校验舍入误差。
ROUNDING_TOL_TPH = 0.0002


def _finite_number(value):
    """接收裸的有限 JSON 数值，不把布尔值或字符串当作煤量。"""
    if type(value) not in (int, float):
        raise ValueError("需要数值型输入")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("数值超出浮点范围") from exc
    if not math.isfinite(result):
        raise ValueError("数值必须有限")
    return result


def _validated_target(response):
    """返回通过状态、煤量约束和增量一致性校验的 MPC 目标，无效时返回 None。"""
    if not isinstance(response, dict):
        return None
    if (response.get("ok") is not True or response.get("ready") is not True
            or response.get("stale_warning") is not False):
        return None

    config = response.get("applied_config")
    if not isinstance(config, dict):
        return None
    try:
        current = _finite_number(response["mv_current"])
        target = _finite_number(response["mv_target"])
        reported_delta = _finite_number(response["dmv"])
        low = _finite_number(config["mv_low"])
        high = _finite_number(config["mv_high"])
        max_delta = _finite_number(config["dmv_max"])
    except (KeyError, ValueError):
        return None
    if min(current, target, low) < 0.0 or low > high or max_delta <= 0.0:
        return None

    # 公式: Δu = u_target - u_current，且 |Δu| ≤ Δu_max；煤量单位均为 t/h。
    delta = target - current
    tol = ROUNDING_TOL_TPH
    if abs(delta - reported_delta) > tol or abs(delta) > max_delta + tol:
        return None
    if abs(reported_delta) > max_delta + tol:
        return None

    # 公式: u_min,eff = min(u_min, u_current + Δu_max)，
    #       u_max,eff = max(u_max, u_current - Δu_max)。
    # 起点在限外时允许按单拍速率回归，不能直接把建议钳到正常区间。
    effective_low = min(low, current + max_delta)
    effective_high = max(high, current - max_delta)
    if not effective_low - tol <= target <= effective_high + tol:
        return None
    return target


def main(input_data, context_data):
    """校验本轮控制建议，失败时使用平台提供的备用目标，返回输出和原上下文。"""
    target = _validated_target(input_data.get("control_response"))
    if target is not None:
        return {"mv_target": target, "mpc_valid": 1}, context_data

    # 控制建议无效且无合法备用值时，显式报错，不输出 0、空值或上轮目标。
    try:
        fallback = _finite_number(input_data["fallback_mv_target"])
    except (KeyError, ValueError) as exc:
        raise ValueError("尾煤建议不可用，且本轮未提供有效备用煤量目标") from exc
    if fallback < 0.0:
        raise ValueError("备用煤量目标不能为负数")
    return {"mv_target": fallback, "mpc_valid": 0}, context_data
