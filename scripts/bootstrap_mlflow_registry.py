#!/usr/bin/env python3
"""一次性幂等回填脚本：将现役 4 家子公司冠军模型与既有 PK 历史注册至 MLflow 底座。

执行位置：sa-208 宿主机（读取 /opt/wwl_temp/fjl_portal/automation/retrain_sites.yaml）。
特性：
- 幂等安全：若 `calciner-{site}` 已存在 `@champion` 别名，则跳过重复注册；
- 同步回填 `retrain_history.jsonl` 中既有 PK 记录（按 `legacy_run_id` Tag 去重）；
- 严禁上传 5s 原始 CSV 宽表，仅记录路径与末时间戳元数据。
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_AUTO_DIR = _REPO_ROOT / "automation"
for _p in (str(_REPO_ROOT), str(_AUTO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mlflow_bridge import MLflowBridge
from retrain_service import extract_champion_physics
from retrain_store import get_runs_root, load_retrain_config, probe_dataset_freshness


def bootstrap_all(tracking_uri: str | None = None) -> dict[str, Any]:
    bridge = MLflowBridge(tracking_uri=tracking_uri)
    h = bridge.health()
    if not h.get("ok"):
        raise RuntimeError(f"MLflow Server 不可达 ({h.get('uri')}): {h.get('error')}")

    cfg = load_retrain_config()
    runs_root = get_runs_root(cfg)
    report: dict[str, Any] = {"mlflow_uri": bridge.tracking_uri, "champions": {}, "history_imported": 0, "history_skipped": 0}

    # 1. 注册各厂现役冠军为 @champion
    for site in cfg.get("sites") or []:
        if not site.get("enabled", True):
            continue
        sid = str(site["id"])
        model_name = f"calciner-{sid}"
        existing_champ = bridge.get_model_by_alias(model_name, "champion")
        if existing_champ:
            report["champions"][sid] = {
                "action": "skipped_exists",
                "version": existing_champ.get("version"),
                "run_id": existing_champ.get("run_id"),
            }
            continue

        ckpt_path = Path(str(site["champion_ckpt"]))
        physics = extract_champion_physics(ckpt_path, site)
        fresh = probe_dataset_freshness(Path(str(site["data_gz"])))

        # 尝试收集现役模型同目录的评估指标与协议文件
        metrics: dict[str, Any] = {}
        extra_artifacts: dict[str, Path] = {}
        proto_path = ckpt_path.parent / "protocol.json"
        if proto_path.is_file():
            extra_artifacts["eval/protocol.json"] = proto_path
            try:
                pdata = json.loads(proto_path.read_text(encoding="utf-8"))
                corr = (pdata.get("ctrl_params") or {}).get("val_du_corr")
                if isinstance(corr, (int, float)):
                    metrics["val_du_corr"] = float(corr)
            except Exception:
                pass
        splits_path = ckpt_path.parent / "all_splits_metrics.json"
        if splits_path.is_file():
            extra_artifacts["eval/all_splits_metrics.json"] = splits_path
            try:
                sdata = json.loads(splits_path.read_text(encoding="utf-8"))
                for k_src, k_dst in (
                    ("weighted_free", "free_w_rmse_c"),
                    ("weighted_cl", "cl_w_rmse_c"),
                ):
                    if isinstance(sdata.get(k_src), (int, float)):
                        metrics[k_dst] = float(sdata[k_src])
            except Exception:
                pass

        res = bridge.record_apc_run(
            site_id=sid,
            run_name=f"champion_bootstrap_{sid}",
            run_type="champion_bootstrap",
            physics=physics,
            metrics=metrics,
            extra_params={
                "control_step_s": site.get("control_step_s"),
                "champion_version_label": site.get("champion_version"),
                "dataset_path": str(site.get("data_gz")),
                "dataset_last_ts": fresh.get("last_ts"),
                "dataset_size_mb": fresh.get("size_mb"),
                "rto_host": site.get("rto_host"),
            },
            extra_tags={
                "rto_deployed": "true",
                "review_decision": "approved",
                "bootstrap_source": str(ckpt_path),
            },
            ckpt_path=ckpt_path if ckpt_path.is_file() else None,
            extra_artifacts=extra_artifacts,
            register_alias="champion",
            model_description=f"{site['name']}现役冠军模型 ({site.get('champion_version')})",
        )
        report["champions"][sid] = {
            "action": "registered",
            "version": res.get("model_version"),
            "run_id": res.get("run_id"),
        }

    # 2. 回填 retrain_history.jsonl 中既有 PK 记录（按 legacy_run_id 去重）
    hist_path = runs_root / "retrain_history.jsonl"
    if hist_path.is_file():
        existing_legacy_ids: set[str] = set()
        for site in cfg.get("sites") or []:
            if not site.get("enabled", True):
                continue
            for r in bridge.search_runs(f"fjl/{site['id']}", max_results=50):
                lid = (r.get("tags") or {}).get("legacy_run_id")
                if lid:
                    existing_legacy_ids.add(str(lid))

        for line in hist_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            rid = str(row.get("run_id") or "")
            sid = str(row.get("site_id") or "")
            if not rid or not sid:
                continue
            if rid in existing_legacy_ids:
                report["history_skipped"] += 1
                continue

            aft = row.get("accuracy_after") or {}
            dlt = row.get("accuracy_delta") or {}
            metrics = {
                "free_w_rmse_c": aft.get("free_w_rmse_c"),
                "cl_w_rmse_c": aft.get("cl_w_rmse_c"),
                "nominal_rmse_c": aft.get("nominal_rmse_c"),
                "fastharsh_rmse_c": aft.get("fastharsh_rmse_c"),
                "cpu_p50_ms": aft.get("cpu_p50_ms"),
                "delta_free_w_rmse_c": dlt.get("free_w_rmse_c"),
                "delta_cl_w_rmse_c": dlt.get("cl_w_rmse_c"),
                "delta_fastharsh_rmse_c": dlt.get("fastharsh_rmse_c"),
            }
            # 尝试附带本地已有的状态、四联图与验收 JSON
            run_dir = runs_root / rid
            state_path = run_dir / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
            extra_artifacts: dict[str, Path] = {}
            png_p = run_dir / "challenger_eval" / "v10_acceptance_report.png"
            json_p = run_dir / "challenger_eval" / "v10_acceptance_summary.json"
            if png_p.is_file():
                extra_artifacts["eval/v10_acceptance_report.png"] = png_p
            if json_p.is_file():
                extra_artifacts["eval/v10_acceptance_summary.json"] = json_p

            bridge.record_apc_run(
                site_id=sid,
                run_name=rid,
                run_type="weekly_retrain_legacy",
                physics=state.get("physics_kernel"),
                metrics=metrics,
                extra_tags={
                    "legacy_run_id": rid,
                    "recorded_at": row.get("recorded_at"),
                    "pk_verdict": row.get("decision"),
                    "review_decision": state.get("overall_status"),
                    "reviewed_by": state.get("reviewed_by"),
                },
                extra_artifacts=extra_artifacts,
            )
            existing_legacy_ids.add(rid)
            report["history_imported"] += 1

    return report


if __name__ == "__main__":
    res = bootstrap_all()
    print(json.dumps(res, ensure_ascii=False, indent=2))
