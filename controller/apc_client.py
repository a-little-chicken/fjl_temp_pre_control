#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""APC 平台调用分解炉尾煤 V9 预测控制子服务客户端脚本。

设计目标：
1. 纯 Python 标准库实现（仅依赖 urllib/json/time/logging/argparse），零第三方包依赖，
   可直接复制到 APC 平台（支持 Python 3.7+）独立运行或作为模块被 APC 主循环 import。
2. 工业级安全兜底：内置超时保护（默认 1.5s）、数据陈旧检测（stale_warning）、
   手自动无扰切入边沿检测（手动->自动首拍自动置 reset_state=True），以及异常时
   返回 use_fallback=True 交给 APC 决定如何接管，不直接写点。

典型用法 1（作为模块嵌入 APC 平台 5s 主循环）：
    from apc_client import FjlPreControlClient

    client = FjlPreControlClient(base_url="http://192.168.172.224:8091", timeout_s=1.5)
    # 在每个 5s 控制周期调用：
    res = client.step(
        mv_low=wmc_mvl,
        mv_high=wmc_mvh,
        dmv_max=0.30,
        temp_low=880.0,
        temp_high=930.0,
        sp=wmc_sp,
        mv_current=wmc_mv_actual,
        auto_mode=bool(wmc_auto),
    )
    if res["ok"] and not res["use_fallback"]:
        # 采纳 V9 MPC 目标煤量下发给 DCS/APC 输出限幅器
        target_coal = res["mv_target"]
    else:
        # 预热中 / 数据陈旧 / 通信异常：保持原煤量或由原有 PID+DMC 接管
        target_coal = wmc_mv_actual

典型用法 2（命令行单次联调 / 在独立实例上周期观察）：
    python3 apc_client.py --url http://192.168.172.224:8091 --once --json
    python3 apc_client.py --url http://127.0.0.1:8090 --loop --interval 5

注意：POST /v1/control 会推进服务端求解状态；APC 投运时不要用第二个客户端循环调用同一实例。
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

logger = logging.getLogger("fjl_apc_client")
# 服务将 mv_current/mv_target/dmv 各自四舍五入至 4 位小数 (t/h)。
RESPONSE_TOL_TPH = 0.0002


def _finite_float(value: Any) -> float:
    """转换有限数值；布尔值不是有效的工程量。"""
    if isinstance(value, bool):
        raise ValueError("不能把布尔值用作工程量")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("工程量必须是有限数值")
    return number


def _reject_json_constant(value: str) -> None:
    """拒绝服务端响应中的 NaN/Infinity。"""
    raise ValueError(f"非法 JSON 数值: {value}")


class FjlPreControlClient:
    """分解炉尾煤 V9 控制服务客户端；同一实例由一个 APC 循环串行使用。"""

    def __init__(
        self,
        base_url: str = "http://192.168.172.224:8091",
        timeout_s: float = 1.5,
        reject_stale: bool = True,
    ) -> None:
        """初始化 APC 调用客户端。

        参数:
            base_url: 预测控制 HTTP 子服务地址（兴业-RTO 默认 http://192.168.172.224:8091）。
            timeout_s: 单次 HTTP 请求超时时间（秒），建议 1.0~2.0s，确保不拖慢 5s 控制周期。
            reject_stale: 当服务端返回 stale_warning=True（IIoT 采数超时）时是否触发安全降级。
        """
        self.base_url = str(base_url).rstrip("/")
        self.timeout_s = _finite_float(timeout_s)
        if self.timeout_s <= 0.0:
            raise ValueError("HTTP 超时必须大于 0 秒")
        self.reject_stale = bool(reject_stale)
        self._last_auto_mode: Optional[bool] = None

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """发送 HTTP JSON 请求并解析响应。"""
        url = f"{self.base_url}{path}"
        data_bytes = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url=url, data=data_bytes, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            result = json.loads(raw, parse_float=_finite_float, parse_constant=_reject_json_constant)
            if not isinstance(result, dict):
                raise ValueError("服务响应不是 JSON 对象")
            return result

    def health(self) -> Dict[str, Any]:
        """查询服务健康状态与队列预热进度（GET /health）。"""
        return self._request_json("GET", "/health")

    def latest(self) -> Dict[str, Any]:
        """查询后台 5s 队列最新一拍已清洗的 20 路测点（GET /v1/buffer/latest）。"""
        return self._request_json("GET", "/v1/buffer/latest")

    def step(
        self,
        mv_low: Optional[float] = None,
        mv_high: Optional[float] = None,
        dmv_max: Optional[float] = None,
        temp_low: Optional[float] = None,
        temp_high: Optional[float] = None,
        sp: Optional[float] = None,
        mv_current: Optional[float] = None,
        w_low: Optional[float] = None,
        w_high: Optional[float] = None,
        w_move: Optional[float] = None,
        dmv_deadband: Optional[float] = None,
        pred_start_s: Optional[float] = None,
        reset_state: bool = False,
        auto_mode: bool = True,
    ) -> Dict[str, Any]:
        """执行一次 5s 预测+控制调用，失败或未就绪时自动安全降级。

        参数:
            mv_low: 尾煤下限 (t/h)，None 时由服务端读取 IoT APC_WMC_MVL 或默认值。
            mv_high: 尾煤上限 (t/h)，None 时由服务端读取 IoT APC_WMC_MVH 或默认值。
            dmv_max: 单控制拍 (5s) 最大变化幅值 |dmv| 上限 (t/h)，服务端默认 0.30。
            temp_low: 分解炉温度安全下边际 (℃)，默认 880.0。
            temp_high: 分解炉温度安全上边际 (℃)，默认 930.0。
            sp: 分解炉温度设定值 (℃)，None 时由服务端读取 IoT APC_WMC_SP。
            mv_current: 当前尾煤基准流量 (t/h)，异常兜底时也将返回该值。
            w_low / w_high / w_move / dmv_deadband / pred_start_s: 可选在线微调权重。
            reset_state: 是否强制重置服务端内部 IMC 滤波与热启动缓存。
            auto_mode: APC 当前是否处于自动投运状态；当检测到 False -> True 上升沿时
                       自动置 reset_state=True 实现无扰切入。

        返回:
            统一结构字典，必含字段:
            - ok (bool): 是否成功计算出有效控制动作
            - use_fallback (bool): 是否需要 APC 平台保持原值或切回旧控制器
            - mv_target (float | None): 建议下发的目标尾煤流量 (t/h)
            - dmv (float): 本拍建议煤量增量 (t/h)
            - reason (str): 状态或降级原因说明
            - raw (dict | None): 服务端完整原始 JSON（含 forecast 未来 15min 轨迹与 diagnostics）
        """
        optional_fields = {
            "mv_low": mv_low,
            "mv_high": mv_high,
            "dmv_max": dmv_max,
            "temp_low": temp_low,
            "temp_high": temp_high,
            "sp": sp,
            "mv_current": mv_current,
            "w_low": w_low,
            "w_high": w_high,
            "w_move": w_move,
            "dmv_deadband": dmv_deadband,
            "pred_start_s": pred_start_s,
        }
        fallback_mv = None
        try:
            if mv_current is not None:
                fallback_mv = _finite_float(mv_current)
            payload = {k: _finite_float(v) for k, v in optional_fields.items() if v is not None}
            if mv_low is not None and mv_high is not None and payload["mv_low"] > payload["mv_high"]:
                raise ValueError("煤量下限不能高于上限")
            if temp_low is not None and temp_high is not None and payload["temp_low"] >= payload["temp_high"]:
                raise ValueError("温度下边界必须低于上边界")
            if dmv_max is not None and payload["dmv_max"] <= 0.0:
                raise ValueError("单拍限幅必须大于 0 t/h")
        except (TypeError, ValueError, OverflowError) as exc:
            self._last_auto_mode = False
            return self._fallback_result(fallback_mv, f"调用参数无效: {exc}", 0.0)

        # 仅在成功拿到可用结果后确认自动状态；降级后自动模式下一拍重新初始化 IMC。
        payload["reset_state"] = bool(reset_state or (auto_mode and self._last_auto_mode is False))
        self._last_auto_mode = False
        t0 = time.perf_counter()
        try:
            resp = self._request_json("POST", "/v1/control", payload=payload)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            return self._fallback_result(
                mv_current=fallback_mv,
                reason=f"HTTP {exc.code} 错误: {detail or exc.reason}",
                rtt_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return self._fallback_result(
                mv_current=fallback_mv,
                reason=f"通信超时或响应解析异常: {exc}",
                rtt_ms=(time.perf_counter() - t0) * 1000.0,
            )

        rtt_ms = (time.perf_counter() - t0) * 1000.0

        if resp.get("ready") is not True or resp.get("ok") is not True:
            reason = resp.get("detail") or resp.get("message") or "服务未就绪或未返回有效控制建议"
            return self._fallback_result(fallback_mv, str(reason), rtt_ms, resp)
        if self.reject_stale and resp.get("stale_warning") is not False:
            return self._fallback_result(fallback_mv, "数据陈旧或响应缺少有效的新鲜度标志", rtt_ms, resp)

        try:
            current = _finite_float(resp["mv_current"])
            mv_target = _finite_float(resp["mv_target"])
            dmv = _finite_float(resp["dmv"])
            applied = resp["applied_config"]
            low, high, limit = (_finite_float(applied[k]) for k in ("mv_low", "mv_high", "dmv_max"))
            for key, actual in (("mv_low", low), ("mv_high", high), ("dmv_max", limit)):
                if key in payload and not math.isclose(actual, payload[key], abs_tol=1e-9):
                    raise ValueError(f"服务返回的 {key} 与请求不一致")
            if low > high or limit <= 0.0:
                raise ValueError("控制限幅无效")
            tol = RESPONSE_TOL_TPH
            if abs(current - payload.get("mv_current", current)) > tol:
                raise ValueError("服务返回的煤量基准与请求不一致")
            # 公式: dmv = mv_target - mv_current，且 |dmv| <= 单拍限幅 (t/h)。
            if abs(mv_target - current - dmv) > tol or max(abs(dmv), abs(mv_target - current)) > limit + tol:
                raise ValueError("目标煤量、增量不一致或超过单拍限幅")
            # 初值在限外时按单拍能力回归，不能直接把目标钳到正常区间，否则可能突破单拍限幅。
            eff_low = min(low, current + limit)
            eff_high = max(high, current - limit)
            if not eff_low - tol <= mv_target <= eff_high + tol:
                raise ValueError("目标煤量超过本拍可行范围")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            return self._fallback_result(fallback_mv, f"控制响应无效: {exc}", rtt_ms, resp)

        self._last_auto_mode = bool(auto_mode)
        return {
            "ok": True,
            "use_fallback": False,
            "mv_target": mv_target,
            "mv_current": current,
            "dmv": dmv,
            "rtt_ms": round(rtt_ms, 2),
            "reason": "ok",
            "raw": resp,
        }

    @staticmethod
    def _fallback_result(
        mv_current: Optional[float],
        reason: str,
        rtt_ms: float,
        raw: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """构造统一的安全降级返回体。"""
        logger.warning("FjlPreControlClient 触发安全降级: %s", reason)
        return {
            "ok": False,
            "use_fallback": True,
            "mv_target": mv_current,
            "mv_current": mv_current,
            "dmv": 0.0,
            "rtt_ms": round(rtt_ms, 2),
            "reason": reason,
            "raw": raw,
        }


# 模块级默认单例，方便 APC 脚本直接函数式调用
_DEFAULT_CLIENT: Optional[FjlPreControlClient] = None


def call_fjl_mpc(
    base_url: str = "http://192.168.172.224:8091",
    timeout_s: float = 1.5,
    **kwargs: Any,
) -> Dict[str, Any]:
    """便捷单函数调用入口（复用底层客户端状态以支持 auto_mode 边沿检测）。"""
    global _DEFAULT_CLIENT
    if (_DEFAULT_CLIENT is None or _DEFAULT_CLIENT.base_url != str(base_url).rstrip("/")
            or _DEFAULT_CLIENT.timeout_s != timeout_s):
        _DEFAULT_CLIENT = FjlPreControlClient(base_url=base_url, timeout_s=timeout_s)
    return _DEFAULT_CLIENT.step(**kwargs)


def _format_step_summary(res: Dict[str, Any]) -> str:
    """格式化单拍调用结果为中文可观测日志。"""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    if not res["ok"] or res["use_fallback"]:
        return (
            f"[{ts}] [降级保护] ok={res['ok']} rtt={res['rtt_ms']}ms "
            f"mv_target={res['mv_target']} reason={res['reason']}"
        )

    raw = res["raw"] or {}
    diag = raw.get("diagnostics", {})
    fc = raw.get("forecast", {})
    pred = fc.get("temp_pred_c", [])
    pred_5m = pred[19] if len(pred) >= 20 else None
    pred_15m = pred[-1] if pred else None
    return (
        f"[{ts}] [正常出控] T_now={diag.get('current_temp_c')}℃ SP={diag.get('sp_c')}℃ | "
        f"煤量 {res['mv_current']:.3f} -> {res['mv_target']:.3f} t/h (dmv={res['dmv']:+.3f}) | "
        f"自由风险[{diag.get('min_free_risk_c')}~{diag.get('max_free_risk_c')}℃] "
        f"闭环预测(5m/15m)={pred_5m}/{pred_15m}℃ | "
        f"健康热偶={diag.get('healthy_ladder_count')} 服务耗时={diag.get('total_ms')}ms 往返={res['rtt_ms']}ms"
    )


def main() -> int:
    """执行一次控制联调，或在独立实例上做周期观察；不写现场点位。"""
    parser = argparse.ArgumentParser(description="APC 平台调用分解炉尾煤 V9 预测控制服务 CLI")
    parser.add_argument("--url", default="http://192.168.172.224:8091", help="子服务地址")
    parser.add_argument("--timeout", type=float, default=1.5, help="HTTP 超时时间 (秒)")
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument("--once", action="store_true", help="执行一次健康检查和控制调用（默认）")
    run_mode.add_argument("--loop", action="store_true", help="仅在独立实例上按固定周期调用观察")
    parser.add_argument("--json", action="store_true", help="向 stdout 输出 JSON；循环模式每拍一行")
    parser.add_argument("--interval", type=float, default=5.0, help="循环调用周期 (秒)")
    parser.add_argument("--mv-current", type=float, help="可选：本拍增量基准煤量 (t/h)")
    parser.add_argument("--mv-low", type=float, default=None, help="可选覆盖尾煤下限 (t/h)")
    parser.add_argument("--mv-high", type=float, default=None, help="可选覆盖尾煤上限 (t/h)")
    parser.add_argument("--dmv-max", type=float, default=None, help="可选覆盖单拍步长上限 (t/h)")
    parser.add_argument("--sp", type=float, default=None, help="可选覆盖分解炉温度设定值 (℃)")
    parser.add_argument("--temp-low", type=float, default=None, help="可选覆盖安全下边际 (℃)")
    parser.add_argument("--temp-high", type=float, default=None, help="可选覆盖安全上边际 (℃)")
    parser.add_argument("--reset-state", action="store_true", help="首拍重置服务端 IMC 滤波状态")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        parser.error("--timeout 必须是有限正数")
    if not math.isfinite(args.interval) or args.interval <= 0.0:
        parser.error("--interval 必须是有限正数")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    client = FjlPreControlClient(base_url=args.url, timeout_s=args.timeout)

    # 探活信息走 stderr，便于 APC 调试工具按行消费 stdout JSON。
    try:
        h = client.health()
        print(
            f"服务连接成功: version={h.get('model_version')} ready={h.get('ready')} "
            f"buffer={h.get('buffer_len')} age={h.get('data_age_s')}s err={h.get('poll_err_count')}",
            file=sys.stderr,
        )
    except (OSError, ValueError) as exc:
        print(f"健康探活失败 ({args.url}/health): {exc}", file=sys.stderr)
        if not args.loop:
            return 1

    if args.loop:
        print(f"每 {args.interval}s 调用一次，请确认该服务实例没有被 APC 同时使用。Ctrl+C 退出。", file=sys.stderr)
    first_call = True
    try:
        while True:
            t_start = time.monotonic()
            res = client.step(
                mv_low=args.mv_low,
                mv_high=args.mv_high,
                dmv_max=args.dmv_max,
                temp_low=args.temp_low,
                temp_high=args.temp_high,
                sp=args.sp,
                mv_current=args.mv_current,
                reset_state=(args.reset_state and first_call),
            )
            first_call = False
            print(json.dumps(res, ensure_ascii=False, allow_nan=False) if args.json else _format_step_summary(res), flush=True)
            if not args.loop:
                return 0 if res["ok"] else 1
            elapsed = time.monotonic() - t_start
            time.sleep(max(0.1, args.interval - elapsed))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
