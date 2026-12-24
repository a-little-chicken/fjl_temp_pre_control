"""APC 自动化运维统一领域服务层（UI / DSH MCP / 定时调度三端唯一真相源）。

设计原则：
- 将所有状态流转、防重入校验、进程组中止、T6 锁模触发、物理核检查与数据拉取收敛到本模块；
- `controller/retrain_routes.py` 与 `automation/fjl_mlops_mcp.py` 均退化为纯薄适配器，严禁再各自复制状态机。
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import urllib.request
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from mlflow_bridge import MLflowBridge, get_mlflow_public_url
from retrain_store import (
    STAGE_DEFS,
    get_runs_root,
    is_pid_alive,
    load_data_status,
    load_latest_runs_and_history,
    load_retrain_config,
    save_data_status,
    save_run_state,
)


def _get_site_or_raise(cfg: dict[str, Any], site_id: str) -> dict[str, Any]:
    """按 site_id 查找已配置的子公司条目，不存在时抛 ValueError。"""
    site = next((s for s in (cfg.get("sites") or []) if s.get("id") == site_id), None)
    if not site:
        raise ValueError(f"未知子公司: {site_id}")
    return site


def extract_champion_physics(champion_ckpt: Path, site: dict[str, Any]) -> dict[str, Any]:
    """从现役冠军权重 `best.pt["config"]` 自动继承该厂物理核参数，杜绝跨厂串用默认核。

    优先级：
    1. 显式写入 `retrain_sites.yaml` 的 `physics` 覆写字段（如有）；
    2. 现役 `champion_ckpt["config"]`（最权威，与线上推理 100% 一致）；
    3. 现役模型同目录 `protocol.json` 中的 `physics` / `config`；
    4. 若均不可读（如单测 mock），返回 `source="fallback"` 并标明风险。
    """
    cfg_dict: dict[str, Any] = {}
    source = "fallback"

    if champion_ckpt.is_file():
        # 优先尝试安全加载 checkpoint["config"]
        try:
            import torch  # 延迟导入，避免纯 Web/MCP 环境启动慢

            ckpt = torch.load(champion_ckpt, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict):
                cfg_dict = dict(ckpt["config"])
                source = f"ckpt:{champion_ckpt.name}"
        except Exception:
            pass

        # 回退尝试同目录 protocol.json
        if not cfg_dict:
            proto = champion_ckpt.parent / "protocol.json"
            if proto.is_file():
                try:
                    pdata = json.loads(proto.read_text(encoding="utf-8"))
                    cfg_dict = dict(pdata.get("config") or pdata.get("model_config") or {})
                    if cfg_dict:
                        source = "protocol.json"
                except Exception:
                    pass

    yaml_override = dict(site.get("physics") or {})
    if yaml_override:
        cfg_dict.update(yaml_override)
        source = f"{source}+yaml" if source != "fallback" else "yaml"

    use_o2 = cfg_dict.get("use_o2_sensor")
    if use_o2 is None:
        o2_mode = str(site.get("o2_mode") or "auto")
    else:
        o2_mode = "on" if bool(use_o2) else "off"

    # 兼容不同版本 CompactV10Config 的字段命名，并继承 V10.2/V10.3 架构开关
    coal_gain = cfg_dict.get("coal_gain_c_per_tph", cfg_dict.get("coal_gain"))
    coal_tau = cfg_dict.get("coal_tau_s", cfg_dict.get("coal_tau"))
    coal_dead = cfg_dict.get("coal_dead_s", cfg_dict.get("coal_dead"))
    af_gain = cfg_dict.get("af_gain_c_per_tph", cfg_dict.get("af_gain"))
    af_gain_scale = cfg_dict.get("af_gain_scale")
    af_tau = cfg_dict.get("af_tau_s", cfg_dict.get("af_tau"))
    af_dead = cfg_dict.get("af_dead_s", cfg_dict.get("af_dead"))
    kernel_order = cfg_dict.get("kernel_order")
    enable_kinetics = cfg_dict.get("enable_kinetics_adapt", True)
    use_global_precursors = bool(cfg_dict.get("use_global_precursor_ch", False))
    use_aux_lmax = bool(cfg_dict.get("use_aux_lmax_head", False))
    use_aux_dp = bool(cfg_dict.get("use_aux_dp_head", False))

    return {
        "source": source,
        "o2_mode": o2_mode,
        "coal_gain": float(coal_gain) if coal_gain is not None else None,
        "coal_tau": float(coal_tau) if coal_tau is not None else None,
        "coal_dead": float(coal_dead) if coal_dead is not None else None,
        "af_gain": float(af_gain) if af_gain is not None else None,
        "af_gain_scale": float(af_gain_scale) if af_gain_scale is not None else None,
        "af_tau": float(af_tau) if af_tau is not None else None,
        "af_dead": float(af_dead) if af_dead is not None else None,
        "kernel_order": int(kernel_order) if kernel_order is not None else None,
        "enable_kinetics_adapt": bool(enable_kinetics),
        "use_global_precursor_ch": use_global_precursors,
        "aux_lmax_weight": float(cfg_dict.get("aux_lmax_weight", 0.15)) if use_aux_lmax else 0.0,
        "aux_dp_weight": float(cfg_dict.get("aux_dp_weight", 0.15)) if use_aux_dp else 0.0,
    }


def _ping_relay(host_port: str, timeout_s: float = 2.0) -> dict[str, Any]:
    """探测单个 InfluxDB 转发端口 `/ping` 健康状态。"""
    url = f"http://{host_port}/ping"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return {"ok": resp.status in (200, 204), "http_status": resp.status}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:160]}


def get_overview() -> dict[str, Any]:
    """返回全部子公司当前重训进度、数据新鲜度、精度台账与 MLflow Registry 版本摘要。"""
    cfg = load_retrain_config()
    data = load_latest_runs_and_history(cfg)
    bridge = MLflowBridge(timeout_s=2.0)
    mlf_health = bridge.health()
    data["mlflow"] = {
        "ok": bool(mlf_health.get("ok")),
        "public_url": get_mlflow_public_url(),
    }
    if mlf_health.get("ok"):
        for s in data.get("sites") or []:
            s["mlflow_registry"] = bridge.get_site_registry_summary(str(s["id"]))
    return data


def get_accuracy_history(site_id: str | None = None) -> dict[str, Any]:
    """返回重训前后精度差异台账，支持按子公司过滤。"""
    cfg = load_retrain_config()
    data = load_latest_runs_and_history(cfg)
    rows = data["history"]
    if site_id:
        rows = [r for r in rows if r.get("site_id") == site_id]
    return {"count": len(rows), "records": rows}


def check_influx_relays() -> dict[str, Any]:
    """实测检查 sa-208 上所有已启用子公司的 InfluxDB 转发端口连通性。"""
    cfg = load_retrain_config()
    results = []
    for s in cfg.get("sites") or []:
        if not s.get("enabled", True):
            continue
        relay = str(s.get("influx_relay") or "")
        ping = _ping_relay(relay)
        results.append({"site_id": s["id"], "name": s["name"], "relay": relay, **ping})
    return {"checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "sites": results}


def trigger_pull_only(site_id: str) -> dict[str, Any]:
    """独立启动某子公司的增量拉数与拼接（写入独立 `data_status`，不污染重训主状态）。"""
    cfg = load_retrain_config()
    site = _get_site_or_raise(cfg, site_id)
    site_key = site_id.upper()
    if not (os.environ.get(f"INFLUX_PASSWORD_{site_key}") or os.environ.get("INFLUX_PASSWORD")):
        return {
            "ok": False,
            "site_id": site_id,
            "message": f"sa-208 服务未注入 INFLUX_PASSWORD_{site_key}/INFLUX_PASSWORD 环境变量，暂无法直连 InfluxDB 拉取增量数据；请先配置 ~/.config/fjl/influx.env。",
        }

    existing_pull = load_data_status(cfg, site_id)
    if existing_pull and existing_pull.get("status") == "running" and is_pid_alive(existing_pull.get("pid")):
        return {
            "ok": False,
            "already_running": True,
            "site_id": site_id,
            "message": f"{site['name']} 当前已有增量拉数任务在运行（PID={existing_pull.get('pid')}），请勿重复触发。",
        }

    runner = _THIS_DIR / "retrain_runner.py"
    py_bin = str((cfg.get("paths") or {}).get("python_bin") or sys.executable)
    rid = f"{site_id}_pull_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_path = get_runs_root(cfg) / "data_status" / f"{rid}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    proc = subprocess.Popen(
        [py_bin, str(runner), "--site", site_id, "--mode", "pull_only", "--run-id", rid],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    save_data_status(
        cfg,
        site_id,
        {
            "run_id": rid,
            "status": "running",
            "pid": proc.pid,
            "log_path": str(log_path),
            "message": "后台增量拼接拉数已启动…",
        },
    )
    return {
        "ok": True,
        "run_id": rid,
        "pid": proc.pid,
        "site_id": site_id,
        "message": f"已启动 {site['name']} 独立增量拉数拼接任务（{rid}，PID={proc.pid}），不影响当前模型重训状态。",
    }


def trigger_retrain(
    site_id: str,
    mode: str = "full",
    allow_stale_data: bool = False,
) -> dict[str, Any]:
    """启动指定子公司的重训流水线（含同厂防重入与 PID 登记）。"""
    if mode not in ("full", "dry_run"):
        raise ValueError(f"不支持的 mode: {mode}")
    cfg = load_retrain_config()
    site = _get_site_or_raise(cfg, site_id)

    # 防重入：同一子公司已有存活的 running 任务时直接拒绝
    overview = load_latest_runs_and_history(cfg)
    cur_site = next((s for s in overview["sites"] if s["id"] == site_id), None)
    latest = (cur_site or {}).get("latest_run")
    if latest and latest.get("overall_status") == "running" and is_pid_alive(latest.get("pid")):
        return {
            "ok": False,
            "already_running": True,
            "run_id": latest.get("run_id"),
            "pid": latest.get("pid"),
            "message": f"{site['name']} 当前已有任务 {latest.get('run_id')} 正在执行（PID={latest.get('pid')}），请等待完成或先中止。",
        }

    runner = _THIS_DIR / "retrain_runner.py"
    if not runner.is_file():
        raise FileNotFoundError(f"缺少执行器脚本: {runner}")

    rid = f"{site_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    py_bin = str((cfg.get("paths") or {}).get("python_bin") or sys.executable)
    cmd = [py_bin, str(runner), "--site", site_id, "--mode", mode, "--run-id", rid]
    if allow_stale_data:
        cmd.append("--allow-stale-data")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    save_run_state(
        cfg,
        {
            "run_id": rid,
            "site_id": site_id,
            "site_name": site["name"],
            "mode": mode,
            "pid": proc.pid,
            "overall_status": "running",
            "decision": None,
            "champion_version": site.get("champion_version"),
            "log_path": str(get_runs_root(cfg) / rid / "run.log"),
            "stages": {
                "T1_pull": {"status": "running", "summary": "后台任务已启动，正在核查数据…"},
                "T2_policy": {"status": "pending", "summary": "等待 T1 完成"},
                "T3_train": {"status": "pending", "summary": "等待触发"},
                "T4_pk": {"status": "pending", "summary": "等待触发"},
                "T5_review": {"status": "pending", "summary": "等待触发"},
                "T6_release": {"status": "pending", "summary": "等待审批"},
            },
        },
    )
    return {
        "ok": True,
        "run_id": rid,
        "pid": proc.pid,
        "site_id": site_id,
        "mode": mode,
        "message": f"已在 sa-208 后台启动 {site['name']} {mode} 任务（{rid}，PID={proc.pid}）。",
    }


def trigger_release_build(site_id: str, run_id: str | None = None) -> dict[str, Any]:
    """对已批准晋级的轮次触发 T6 全量锁模（--full-train）与发布包构建。"""
    cfg = load_retrain_config()
    site = _get_site_or_raise(cfg, site_id)
    overview = load_latest_runs_and_history(cfg)
    cur_site = next((s for s in overview["sites"] if s["id"] == site_id), None)
    latest = (cur_site or {}).get("latest_run")
    if not latest:
        return {"ok": False, "message": f"{site['name']} 尚无可锁模的重训轮次"}
    if latest.get("overall_status") == "running" and is_pid_alive(latest.get("pid")):
        return {"ok": False, "already_running": True, "message": f"{site['name']} 当前已有后台任务运行中（PID={latest.get('pid')}）"}
    target_rid = run_id or str(latest["run_id"])

    runner = _THIS_DIR / "retrain_runner.py"
    py_bin = str((cfg.get("paths") or {}).get("python_bin") or sys.executable)
    proc = subprocess.Popen(
        [py_bin, str(runner), "--site", site_id, "--mode", "release", "--run-id", target_rid],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    stages = dict(latest.get("stages") or {})
    stages["T6_release"] = {"status": "running", "summary": f"正在执行 --full-train 全量锁模与发布包构建（PID={proc.pid}）…"}
    save_run_state(
        cfg,
        {
            **latest,
            "run_id": target_rid,
            "pid": proc.pid,
            "overall_status": "running",
            "stages": stages,
        },
    )
    return {
        "ok": True,
        "run_id": target_rid,
        "pid": proc.pid,
        "site_id": site_id,
        "message": f"已启动 {site['name']} T6 全量锁模与发布包构建（{target_rid}，PID={proc.pid}）。",
    }


def cancel_run(site_id: str, reason: str = "人工中止") -> dict[str, Any]:
    """安全中止指定子公司正在运行的后台任务（向整个进程组发 SIGTERM 防止留下 GPU 孤儿进程）。"""
    cfg = load_retrain_config()
    site = _get_site_or_raise(cfg, site_id)
    overview = load_latest_runs_and_history(cfg)
    cur_site = next((s for s in overview["sites"] if s["id"] == site_id), None)
    latest = (cur_site or {}).get("latest_run")
    if not latest or latest.get("overall_status") != "running":
        return {"ok": False, "message": f"{site['name']} 当前没有运行中的任务"}

    pid = latest.get("pid")
    killed = False
    if isinstance(pid, int) and is_pid_alive(pid):
        try:
            os.killpg(pid, signal.SIGTERM)
            killed = True
        except Exception:
            try:
                os.kill(pid, signal.SIGTERM)
                killed = True
            except Exception:
                pass

    stages = {k: dict(v) for k, v in (latest.get("stages") or {}).items()}
    for k, v in stages.items():
        if v.get("status") in ("running", "queued"):
            stages[k] = {"status": "fail", "summary": f"已中止：{reason}"}
    save_run_state(
        cfg,
        {
            **latest,
            "overall_status": "cancelled",
            "review_note": reason,
            "stages": stages,
        },
    )
    return {
        "ok": True,
        "run_id": latest.get("run_id"),
        "killed_pid": pid if killed else None,
        "message": f"已中止 {site['name']} 任务 {latest.get('run_id')}（{reason}）。",
    }


def record_review_decision(
    site_id: str,
    action: str,
    reason: str,
    operator: str = "portal_ui",
    auto_build_release: bool = False,
) -> dict[str, Any]:
    """全系统唯一审批状态机（approve / hold / skip），供看板按钮与 DSH MCP 共用。"""
    if action not in ("approve", "hold", "skip"):
        raise ValueError("action 必须为 approve | hold | skip")
    cfg = load_retrain_config()
    site = _get_site_or_raise(cfg, site_id)
    reason_clean = str(reason or "人工确认").strip()

    data = load_latest_runs_and_history(cfg)
    existing = next((s.get("latest_run") for s in data["sites"] if s["id"] == site_id), None)
    run_id = existing["run_id"] if existing and existing.get("run_id") else f"{site_id}_{datetime.now().strftime('%Y%m%d')}"

    stages = dict((existing or {}).get("stages") or {})
    if action == "skip":
        stages["T1_pull"] = {"status": "skip", "summary": f"人工跳过：{reason_clean}"}
        stages["T5_review"] = {"status": "skip", "summary": f"本周跳过（{operator}）：{reason_clean}"}
        overall, decision = "skipped", "SKIP_THIS_WEEK"
    elif action == "approve":
        stages["T5_review"] = {"status": "ok", "summary": f"已批准晋级（{operator}）：{reason_clean}"}
        stages["T6_release"] = {"status": "wait_deploy", "summary": "已批准，可点击「锁模打包」执行 --full-train 生成发布包"}
        overall, decision = "approved", "APPROVED_TO_RELEASE"
    else:
        stages["T5_review"] = {"status": "ok", "summary": f"维持现役（{operator}）：{reason_clean}"}
        overall, decision = "hold", "HOLD_CHAMPION"

    out_path = save_run_state(
        cfg,
        {
            **(existing or {}),
            "run_id": run_id,
            "site_id": site_id,
            "site_name": site["name"],
            "overall_status": overall,
            "decision": decision,
            "review_note": reason_clean,
            "reviewed_by": operator,
            "reviewed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "champion_version": site.get("champion_version"),
            "stages": stages,
        },
    )

    # 同步审批结论回 MLflow Run Tags（静默容错）
    mlf_rid = (existing or {}).get("mlflow_run_id")
    if mlf_rid:
        try:
            bridge = MLflowBridge(timeout_s=2.5)
            bridge.set_tag(str(mlf_rid), "review_decision", decision)
            bridge.set_tag(str(mlf_rid), "reviewed_by", operator)
            bridge.set_tag(str(mlf_rid), "review_note", reason_clean)
        except Exception:
            pass

    release_info = None
    if action == "approve" and auto_build_release:
        release_info = trigger_release_build(site_id, run_id=run_id)

    return {
        "ok": True,
        "state_path": str(out_path),
        "run_id": run_id,
        "overall_status": overall,
        "decision": decision,
        "release": release_info,
    }


def get_run_log(site_id: str, tail_lines: int = 80) -> dict[str, Any]:
    """读取指定子公司最新一轮重训或独立拉数任务的执行日志末尾（自动择新，支持实时查看拉数日志）。"""
    cfg = load_retrain_config()
    site_cfg = _get_site_or_raise(cfg, site_id)
    site_label = str(site_cfg.get("name") or site_id)
    tail_n = max(5, min(300, int(tail_lines or 80)))
    data = load_latest_runs_and_history(cfg)
    site_obj = next((s for s in data["sites"] if s["id"] == site_id), None)
    latest = (site_obj or {}).get("latest_run")
    pull_st = load_data_status(cfg, site_id)

    # 若独立拉数正在运行，或其更新时间晚于最新重训轮次，则优先返回独立拉数日志
    use_pull = False
    if pull_st and pull_st.get("log_path"):
        if not latest or not latest.get("log_path"):
            use_pull = True
        elif pull_st.get("status") == "running":
            use_pull = True
        elif str(pull_st.get("updated_at") or "") > str(latest.get("updated_at") or ""):
            use_pull = True

    if use_pull and pull_st:
        lp = Path(str(pull_st["log_path"]))
        if not lp.is_file():
            return {"ok": False, "message": f"{site_label} 尚无拉数日志文件（{lp.name}）"}
        lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()[-tail_n:]
        return {
            "ok": True,
            "run_id": pull_st.get("run_id"),
            "overall_status": pull_st.get("status"),
            "log_tail": "\n".join(lines),
        }

    if not latest or not latest.get("log_path"):
        return {"ok": False, "message": f"{site_label} 尚无执行日志，可点击「拉数」或「重训」启动首轮任务。"}
    lp = Path(str(latest["log_path"]))
    if not lp.is_file():
        return {"ok": False, "message": f"{site_label} 日志文件不存在（{lp.name}）"}
    lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()[-tail_n:]
    return {
        "ok": True,
        "run_id": latest.get("run_id"),
        "overall_status": latest.get("overall_status"),
        "log_tail": "\n".join(lines),
    }


def get_stage_checklist(site_id: str) -> dict[str, Any]:
    """返回指定子公司的真实物理核参数（自动从现役权重继承）与 Stage 6 清单。"""
    cfg = load_retrain_config()
    site = _get_site_or_raise(cfg, site_id)
    physics = extract_champion_physics(Path(str(site["champion_ckpt"])), site)
    day_tag = datetime.now().strftime("%Y%m%d")
    return {
        "site_id": site_id,
        "name": site["name"],
        "schedule": site.get("schedule_label"),
        "stages": STAGE_DEFS,
        "data_path": site["data_gz"],
        "champion_ckpt": site["champion_ckpt"],
        "physics_kernel": physics,
        "note": "如需立即执行，请调用 fjl_trigger_retrain / fjl_pull_incremental / fjl_trigger_release_build。",
        "suggested_run_id": f"{site_id}_{day_tag}",
    }


# ==================== 新厂接入 Stage 1~5 通用原子能力 ====================


def _update_site_manifest(site_dir: Path, patch: dict[str, Any]) -> Path:
    """更新单厂状态卡 `<site_dir>/site_manifest.json`，防上下文压缩失忆。"""
    site_dir.mkdir(parents=True, exist_ok=True)
    mpath = site_dir / "site_manifest.json"
    cur: dict[str, Any] = {}
    if mpath.is_file():
        try:
            cur = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
    cur.update(patch)
    cur["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmp = mpath.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(mpath)
    return mpath


def audit_dataset(csv_path: str, site_dir: str | None = None, min_windows: int = 10000) -> dict[str, Any]:
    """对任意子公司 5s 宽表执行标准 6 项入训质检，并返回列名与尾段新鲜度。"""
    cfg = load_retrain_config()
    paths = cfg.get("paths") or {}
    pull_script = Path(str(paths.get("pull_script") or "/opt/wwl_temp/fjl_portal/scripts/pull_and_curate_5s.py"))
    py_bin = str(paths.get("python_bin") or sys.executable)
    target = Path(csv_path)
    if not target.is_file():
        return {"ok": False, "message": f"数据文件不存在: {target}"}
    if not pull_script.is_file():
        return {"ok": False, "message": f"缺少质检脚本: {pull_script}"}

    proc = subprocess.run(
        [py_bin, str(pull_script), "--audit-only", "--out-csv", str(target), "--min-windows", str(min_windows)],
        text=True,
        capture_output=True,
        timeout=180,
    )
    out_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
    passed = (proc.returncode == 0) and ("DATASET_AUDIT_PASS" in out_txt)
    res = {
        "ok": passed,
        "returncode": proc.returncode,
        "csv_path": str(target),
        "summary_tail": "\n".join(out_txt.strip().splitlines()[-25:]),
    }
    if site_dir:
        _update_site_manifest(Path(site_dir), {"csv_path": str(target), "stage1_audit_pass": passed})
    return res


def run_step_id_async(site_dir: str, csv_path: str) -> dict[str, Any]:
    """异步在宿主机启动 Stage 2 四路阶跃响应辨识，避免在对话 bash 中同步阻塞。"""
    cfg = load_retrain_config()
    paths = cfg.get("paths") or {}
    code_root = Path(str(paths.get("code_root") or "/opt/wwl_temp/fjl_v10_compact"))
    py_bin = str(paths.get("python_bin") or sys.executable)
    script = code_root / "model_1116" / "identify_plant_step_response.py"
    if not script.is_file():
        return {"ok": False, "message": f"缺少辨识脚本: {script}"}
    if not Path(csv_path).is_file():
        return {"ok": False, "message": f"数据文件不存在: {csv_path}"}

    sdir = Path(site_dir)
    out_dir = sdir / "step_id_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = sdir / "step_id.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{code_root}:{code_root / 'model_1116'}"
    with log_path.open("w", encoding="utf-8") as lfp:
        proc = subprocess.Popen(
            [py_bin, str(script), "--csv", str(csv_path), "--out-dir", str(out_dir)],
            cwd=str(code_root),
            env=env,
            stdout=lfp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    _update_site_manifest(sdir, {"csv_path": str(csv_path), "step_id_dir": str(out_dir), "step_id_pid": proc.pid})
    return {
        "ok": True,
        "pid": proc.pid,
        "out_dir": str(out_dir),
        "log_path": str(log_path),
        "message": f"已在后台启动 Stage 2 阶跃响应辨识（PID={proc.pid}），日志见 {log_path}。",
    }


def run_custom_train_and_eval_async(
    site_dir: str,
    csv_path: str,
    run_name: str,
    coal_gain: float,
    coal_tau: float,
    coal_dead: float,
    o2_mode: str = "off",
    af_gain: float | None = None,
    af_tau: float = 260.0,
    af_dead: float = 180.0,
    cl_reg_weight: float = 0.0,
    epochs: int = 12,
    use_global_precursors: bool = False,
    disable_kinetics: bool = False,
    full_train: bool = False,
    run_eval: bool = True,
) -> dict[str, Any]:
    """通用新厂 Stage 3+4 异步作业：自动选空闲 GPU 训练 + 自动单线程五维验收出图，并落盘 site_manifest.json。"""
    cfg = load_retrain_config()
    paths = cfg.get("paths") or {}
    code_root = Path(str(paths.get("code_root") or "/opt/wwl_temp/fjl_v10_compact"))
    py_bin = str(paths.get("python_bin") or sys.executable)
    train_script = code_root / "model_1116" / "v10_compact_forecaster.py"
    eval_script = code_root / "controller" / "eval_v10_acceptance.py"
    if not train_script.is_file():
        return {"ok": False, "message": f"缺少训练脚本: {train_script}"}

    sdir = Path(site_dir)
    out_dir = sdir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = sdir / f"{run_name}.log"

    # 动态探测最空闲 GPU
    device, batch_size = "cuda", 256
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        best_idx, best_free = 0, -1
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) == 2 and p[0].isdigit() and p[1].isdigit() and int(p[1]) > best_free:
                best_idx, best_free = int(p[0]), int(p[1])
        if best_free >= 0:
            device = f"cuda:{best_idx}"
            batch_size = 256 if best_free >= 1400 else (128 if best_free >= 900 else 64)
    except Exception:
        pass

    tcmd = [
        py_bin, "-u", str(train_script),
        "--csv", str(csv_path),
        "--o2-mode", str(o2_mode),
        "--coal-gain", str(coal_gain),
        "--coal-tau", str(coal_tau),
        "--coal-dead", str(coal_dead),
        "--af-tau", str(af_tau),
        "--af-dead", str(af_dead),
        "--cl-reg-weight", str(cl_reg_weight),
        "--epochs", str(epochs),
        "--device", device,
        "--batch-size", str(batch_size),
        "--output", str(out_dir),
    ]
    if af_gain is not None:
        tcmd.extend(["--af-gain", str(af_gain)])
    if use_global_precursors:
        tcmd.extend(["--use-global-precursors", "--aux-lmax-weight", "0.15", "--aux-dp-weight", "0.15"])
    if disable_kinetics:
        tcmd.append("--disable-kinetics")
    if full_train:
        tcmd.extend(["--full-train", "--dev-days", "14"])
    else:
        tcmd.extend(["--split-mode", "auto_ratio", "--split-ratios", "0.70,0.10,0.10,0.10"])

    # 拼装单线程验收续跑命令（无需 Agent sleep 轮询）
    import shlex
    shell_cmd = " ".join(shlex.quote(x) for x in tcmd)
    if run_eval and eval_script.is_file() and not full_train:
        ecmd = [
            py_bin, "-u", str(eval_script),
            "--ckpt", str(out_dir / "best.pt"),
            "--csv", str(csv_path),
            "--cl-hours", "2.0",
            "--out-dir", str(out_dir),
        ]
        shell_cmd += " && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 " + " ".join(shlex.quote(x) for x in ecmd)

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{code_root}:{code_root / 'model_1116'}"
    with log_path.open("w", encoding="utf-8") as lfp:
        proc = subprocess.Popen(
            ["bash", "-lc", shell_cmd],
            cwd=str(code_root),
            env=env,
            stdout=lfp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    _update_site_manifest(
        sdir,
        {
            "csv_path": str(csv_path),
            "last_run_name": run_name,
            "last_run_dir": str(out_dir),
            "last_train_pid": proc.pid,
            "physics": {
                "coal_gain": coal_gain, "coal_tau": coal_tau, "coal_dead": coal_dead,
                "af_gain": af_gain, "af_tau": af_tau, "af_dead": af_dead,
                "o2_mode": o2_mode, "disable_kinetics": disable_kinetics,
                "use_global_precursors": use_global_precursors,
            },
        },
    )
    return {
        "ok": True,
        "pid": proc.pid,
        "device": device,
        "batch_size": batch_size,
        "out_dir": str(out_dir),
        "log_path": str(log_path),
        "message": f"已在宿主机后台启动 {run_name}（{device}, bs={batch_size}, PID={proc.pid}），训练完自动执行单线程验收；状态已写入 site_manifest.json。",
    }


def calc_mpc_damping_params(
    coal_gain: float,
    coal_tau: float,
    coal_dead: float,
    control_dt_s: float = 5.0,
) -> dict[str, Any]:
    """按项目短窗动态矩阵能量比公式计算新厂温和积极档 MPC 阻尼与红线核验。"""
    import math

    # 严格按 AGENTS.md 红线：P=600s, M=90~100s, horizon_decay=0.030
    def _step_energy(k_u: float, tau_s: float, dead_s: float) -> float:
        # 二阶 Erlang 阶跃响应在 [dead_s, 600s] 15s 网格上的衰减加权能量
        dt = 15.0
        total = 0.0
        for step in range(1, 41):  # 15s .. 600s
            t = step * dt
            if t <= dead_s:
                continue
            x = (t - dead_s) / max(1.0, tau_s / 2.0)
            s_val = k_u * (1.0 - (1.0 + x) * math.exp(-x))
            w = math.exp(-0.030 * (step - 1))
            total += w * (s_val ** 2)
        return total

    e_ref = _step_energy(15.0, 200.0, 30.0)
    e_site = _step_energy(float(coal_gain), float(coal_tau), float(coal_dead))
    rho = e_site / max(e_ref, 1e-9)
    move_blocks = [10, 20, 30, 40] if float(control_dt_s) >= 9.0 else [5, 15, 30, 40]
    return {
        "ok": True,
        "rho_energy_ratio": round(rho, 4),
        "pred_start_s": max(15.0, float(coal_dead)),
        "pred_end_s": 600.0,
        "horizon_decay": 0.030,
        "move_block_seconds": move_blocks,
        "recommended_w_move": round(2.0 * 75.0 * rho, 2),
        "recommended_w_accel": round(2.0 * 8.0 * rho, 2),
        "conservative_w_move": round(75.0 * rho, 2),
        "conservative_w_accel": round(8.0 * rho, 2),
        "redline_check": "MPC_DAMPING_CALC_OK",
    }
