#!/usr/bin/env python3
"""DeepSeek Harness (dsh) 原生 MCP 插件：APC 自动化运维工具集（纯薄壳适配器）。

所有业务逻辑（状态机、防重入、进程组中止、物理核继承、T6 锁模）全部收敛在
`automation/retrain_service.py`，本文件仅负责 stdio JSON-RPC 2.0 协议编解码与参数路由。
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from mlflow_bridge import MLflowBridge
import retrain_service as svc
from retrain_store import load_retrain_config


def _get_enabled_site_ids() -> tuple[list[str], str]:
    """动态读取 retrain_sites.yaml 中全部已启用子公司 ID 列表及中文展示串，避免新增厂遗漏。"""
    try:
        cfg = load_retrain_config()
        sites = [s for s in (cfg.get("sites") or []) if s.get("enabled", True) and s.get("id")]
        ids = [str(s["id"]) for s in sites]
        names = "、".join(str(s.get("name") or s["id"]) for s in sites)
        if ids:
            return ids, names
    except Exception:
        pass
    return ["xingye", "yongzhou", "yichun", "huixin"], "兴业、永州、宜春、汇鑫"


def _build_tools_schema() -> list[dict[str, Any]]:
    """按最新配置动态构建 MCP 工具 Schema，确保新接入子公司立即可用。"""
    site_ids, site_names = _get_enabled_site_ids()
    ids_hint = " | ".join(site_ids)
    return [
        {
            "name": "fjl_list_retrain_status",
            "description": f"查询全部已接入子公司（{site_names}）的周度重训进度、数据新鲜度（末时间戳/落后天数）、物理核信息与待确认数量。",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "fjl_get_accuracy_history",
            "description": "查询重训前后模型精度差异历史台账（Before 现役冠军 vs After 挑战者 vs Delta 变化，负值代表 RMSE 改善）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "description": f"可选：{ids_hint}；不传返回全部子公司。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_check_influx_relay",
            "description": f"实测检查 sa-208 本地 rto-influx-relay 转发端口（覆盖 {site_names}）连通性。",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "fjl_pull_incremental",
            "description": "异步在宿主机后台启动指定子公司的增量拉数与拼接（立即返回 run_id，严禁在 bash 中同步执行 pull_and_curate_5s.py 或 retrain_runner.py 阻塞会话）。",
            "inputSchema": {
                "type": "object",
                "properties": {"site_id": {"type": "string", "enum": site_ids}},
                "required": ["site_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_trigger_retrain",
            "description": "异步在宿主机后台启动指定子公司的完整重训任务（自动含 T1 增量拉数→T2 物理核→T3 GPU 训练→T4 PK→T5 待确认，立即返回 run_id，严禁在 bash 中同步执行脚本阻塞会话）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "enum": site_ids},
                    "mode": {"type": "string", "enum": ["full", "dry_run"], "default": "full"},
                    "allow_stale_data": {"type": "boolean", "default": False, "description": "仅当用户明确同意跳过在线拉数复用旧宽表时置 true"},
                },
                "required": ["site_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_cancel_run",
            "description": "安全中止指定子公司正在运行的重训任务（向进程组发 SIGTERM 释放 GPU 并更新状态）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "enum": site_ids},
                    "reason": {"type": "string", "default": "人工中止"},
                },
                "required": ["site_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_get_run_log",
            "description": "读取指定子公司最新一轮重训（或拉数）任务的执行日志末尾，用于跟踪训练进度与排查报错。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "enum": site_ids},
                    "tail_lines": {"type": "integer", "default": 60},
                },
                "required": ["site_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_record_review_decision",
            "description": "记录人工审批结论（approve 批准晋级 / hold 维持现役 / skip 本周跳过如停窑检修），可选同时触发 T6 全量锁模打包。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "enum": site_ids},
                    "action": {"type": "string", "enum": ["approve", "hold", "skip"]},
                    "reason": {"type": "string", "description": "中文备注或归因说明"},
                    "operator": {"type": "string", "description": "可选操作人姓名，默认 ai_assistant"},
                    "auto_build_release": {"type": "boolean", "default": False, "description": "approve 时是否同时启动 T6 --full-train 锁模打包"},
                },
                "required": ["site_id", "action", "reason"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_trigger_release_build",
            "description": "对已批准晋级的子公司启动 T6 全量锁模（--full-train）并产出带 SHA256 与 10 秒回滚说明的发布包。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "enum": site_ids},
                },
                "required": ["site_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_get_stage_checklist",
            "description": "查看指定子公司从现役权重自动读取的物理核参数与 Stage 6 清单（仅供参考）。",
            "inputSchema": {
                "type": "object",
                "properties": {"site_id": {"type": "string", "enum": site_ids}},
                "required": ["site_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_audit_dataset",
            "description": "[新厂接入 Stage 1] 对任意子公司 5s 宽表执行标准 6 项入训质检并自动记录到 site_manifest.json。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "csv_path": {"type": "string", "description": "标准 5s 宽表绝对路径 (.csv 或 .csv.gz)"},
                    "site_dir": {"type": "string", "description": "可选：该厂工作目录，用于更新 site_manifest.json"},
                    "min_windows": {"type": "integer", "default": 10000},
                },
                "required": ["csv_path"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_run_step_id",
            "description": "[新厂接入 Stage 2] 异步启动双燃料阶跃响应四路辨识脚本并写入 site_manifest.json（立即返回 PID）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "site_dir": {"type": "string", "description": "该厂工作目录，如 /opt/wwl_temp/hx_fjl"},
                    "csv_path": {"type": "string", "description": "标准 5s 宽表路径"},
                },
                "required": ["site_dir", "csv_path"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_run_train_and_eval",
            "description": "[新厂接入 Stage 3+4] 异步启动自动选卡 GPU 训练并在训练完成后自动串联单线程五维验收与四联图（严禁再用 bash sleep 轮询）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "site_dir": {"type": "string"},
                    "csv_path": {"type": "string"},
                    "run_name": {"type": "string", "description": "输出子目录名，如 run_hx_v10_1_eval"},
                    "coal_gain": {"type": "number"},
                    "coal_tau": {"type": "number"},
                    "coal_dead": {"type": "number"},
                    "o2_mode": {"type": "string", "enum": ["auto", "on", "off"], "default": "off"},
                    "af_gain": {"type": "number"},
                    "af_tau": {"type": "number", "default": 260.0},
                    "af_dead": {"type": "number", "default": 180.0},
                    "cl_reg_weight": {"type": "number", "default": 0.0},
                    "epochs": {"type": "integer", "default": 12},
                    "use_global_precursors": {"type": "boolean", "default": False},
                    "disable_kinetics": {"type": "boolean", "default": False},
                    "full_train": {"type": "boolean", "default": False},
                    "run_eval": {"type": "boolean", "default": True},
                },
                "required": ["site_dir", "csv_path", "run_name", "coal_gain", "coal_tau", "coal_dead"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_calc_mpc_damping",
            "description": "[新厂接入 Stage 5] 按短窗优化动态矩阵能量比 ρ 一键计算推荐 MPC 速度/加速度阻尼及红线核验。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "coal_gain": {"type": "number"},
                    "coal_tau": {"type": "number"},
                    "coal_dead": {"type": "number"},
                    "control_dt_s": {"type": "number", "default": 5.0},
                },
                "required": ["coal_gain", "coal_tau", "coal_dead"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_mlflow_list_versions",
            "description": "[MLflow Registry] 查询指定子公司在 MLflow 模型注册表中的全部版本及 @champion / @challenger / @release / @rollback 别名。",
            "inputSchema": {
                "type": "object",
                "properties": {"site_id": {"type": "string", "enum": site_ids}},
                "required": ["site_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "fjl_mlflow_compare_runs",
            "description": "[MLflow Tracking] 横向对比指定子公司最近 N 次训练/重训实验的物理核参数与五维指标趋势。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "enum": site_ids},
                    "limit": {"type": "integer", "default": 5},
                },
                "required": ["site_id"],
                "additionalProperties": False,
            },
        },
    ]


TOOLS_SCHEMA: list[dict[str, Any]] = _build_tools_schema()


def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """将 MCP 工具调用薄转发至 `retrain_service` 统一领域层。"""
    if name == "fjl_list_retrain_status":
        return svc.get_overview()
    if name == "fjl_get_accuracy_history":
        return svc.get_accuracy_history(args.get("site_id"))
    if name == "fjl_check_influx_relay":
        return svc.check_influx_relays()
    if name == "fjl_pull_incremental":
        return svc.trigger_pull_only(str(args["site_id"]))
    if name == "fjl_trigger_retrain":
        return svc.trigger_retrain(
            site_id=str(args["site_id"]),
            mode=str(args.get("mode") or "full"),
            allow_stale_data=bool(args.get("allow_stale_data", False)),
        )
    if name == "fjl_cancel_run":
        return svc.cancel_run(
            site_id=str(args["site_id"]),
            reason=str(args.get("reason") or "人工中止"),
        )
    if name == "fjl_get_run_log":
        return svc.get_run_log(
            site_id=str(args["site_id"]),
            tail_lines=int(args.get("tail_lines") or 60),
        )
    if name == "fjl_record_review_decision":
        return svc.record_review_decision(
            site_id=str(args["site_id"]),
            action=str(args["action"]),
            reason=str(args["reason"]),
            operator=str(args.get("operator") or "ai_assistant"),
            auto_build_release=bool(args.get("auto_build_release", False)),
        )
    if name == "fjl_trigger_release_build":
        return svc.trigger_release_build(site_id=str(args["site_id"]))
    if name == "fjl_get_stage_checklist":
        return svc.get_stage_checklist(site_id=str(args["site_id"]))
    if name == "fjl_audit_dataset":
        return svc.audit_dataset(
            csv_path=str(args["csv_path"]),
            site_dir=args.get("site_dir"),
            min_windows=int(args.get("min_windows") or 10000),
        )
    if name == "fjl_run_step_id":
        return svc.run_step_id_async(site_dir=str(args["site_dir"]), csv_path=str(args["csv_path"]))
    if name == "fjl_run_train_and_eval":
        return svc.run_custom_train_and_eval_async(
            site_dir=str(args["site_dir"]),
            csv_path=str(args["csv_path"]),
            run_name=str(args["run_name"]),
            coal_gain=float(args["coal_gain"]),
            coal_tau=float(args["coal_tau"]),
            coal_dead=float(args["coal_dead"]),
            o2_mode=str(args.get("o2_mode") or "off"),
            af_gain=float(args["af_gain"]) if args.get("af_gain") is not None else None,
            af_tau=float(args.get("af_tau") or 260.0),
            af_dead=float(args.get("af_dead") or 180.0),
            cl_reg_weight=float(args.get("cl_reg_weight") or 0.0),
            epochs=int(args.get("epochs") or 12),
            use_global_precursors=bool(args.get("use_global_precursors", False)),
            disable_kinetics=bool(args.get("disable_kinetics", False)),
            full_train=bool(args.get("full_train", False)),
            run_eval=bool(args.get("run_eval", True)),
        )
    if name == "fjl_calc_mpc_damping":
        return svc.calc_mpc_damping_params(
            coal_gain=float(args["coal_gain"]),
            coal_tau=float(args["coal_tau"]),
            coal_dead=float(args["coal_dead"]),
            control_dt_s=float(args.get("control_dt_s") or 5.0),
        )
    if name == "fjl_mlflow_list_versions":
        return MLflowBridge(timeout_s=3.0).get_site_registry_summary(str(args["site_id"]))
    if name == "fjl_mlflow_compare_runs":
        sid = str(args["site_id"])
        lim = max(1, min(20, int(args.get("limit") or 5)))
        runs = MLflowBridge(timeout_s=3.0).search_runs(f"fjl/{sid}", max_results=lim)
        return {"ok": True, "site_id": sid, "count": len(runs), "runs": runs}
    raise ValueError(f"未知工具: {name}")


def _send(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    """标准 stdio MCP JSON-RPC 2.0 事件循环。"""
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            req = json.loads(raw_line)
        except Exception:
            continue

        msg_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if method == "initialize":
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fjl-mlops", "version": "2.0.0"},
                    },
                }
            )
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": _build_tools_schema()}})
        elif method == "tools/call":
            t_name = str(params.get("name") or "")
            t_args = params.get("arguments") or {}
            try:
                res = _call_tool(t_name, t_args)
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}],
                            "isError": False,
                        },
                    }
                )
            except Exception as exc:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "content": [{"type": "text", "text": f"工具执行失败: {exc}"}],
                            "isError": True,
                        },
                    }
                )
        elif msg_id is not None:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            )


if __name__ == "__main__":
    main()
