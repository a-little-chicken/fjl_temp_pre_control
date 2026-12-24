"""分解炉尾煤模型每周重训任务账本与前后精度差异管理工具（单一真相源）。

职责边界：
- 仅负责配置读取、原子落盘、指标差值计算、进程存活校验与数据新鲜度探测；
- 不包含任何子进程拉起或审批流转业务逻辑（全部收敛在 `automation/retrain_service.py`）；
- 每轮任务落盘一份 `runs/<run_id>/state.json`；
- 独立拉数状态落盘在 `runs/data_status/<site_id>.json`，绝不污染重训主状态；
- 每轮完成同卷 PK 后，追加写入 `retrain_history.jsonl`，长期追踪重训前后精度变化 (Before / After / Delta)。
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import yaml

_DEFAULT_CFG = Path(__file__).resolve().parent / "retrain_sites.yaml"

# 标准 6 阶段流水线定义（供看板、MCP 与执行器统一引用）
STAGE_DEFS: list[dict[str, str]] = [
    {"id": "T1_pull", "label": "T1 增量拉数与质检"},
    {"id": "T2_policy", "label": "T2 漂移与物理核继承"},
    {"id": "T3_train", "label": "T3 周度 GPU 训练"},
    {"id": "T4_pk", "label": "T4 冠军 vs 挑战者 PK"},
    {"id": "T5_review", "label": "T5 待确认"},
    {"id": "T6_release", "label": "T6 锁模与发布包"},
]

_METRIC_KEYS = (
    "free_w_rmse_c",
    "cl_w_rmse_c",
    "nominal_rmse_c",
    "fastharsh_rmse_c",
    "cpu_p50_ms",
)


def load_retrain_config(path: Path | None = None) -> dict[str, Any]:
    """加载声明式周度重训配置。"""
    cfg_path = path or _DEFAULT_CFG
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}


def get_runs_root(cfg: dict[str, Any]) -> Path:
    """获取重训运行账本根目录，优先读取环境变量 `FJL_RETRAIN_RUNS_ROOT` 便于单测隔离。"""
    env_root = os.environ.get("FJL_RETRAIN_RUNS_ROOT")
    if env_root:
        return Path(env_root)
    return Path(str((cfg.get("paths") or {}).get("runs_root") or "/opt/wwl_temp/fjl_retrain_runs"))


def is_pid_alive(pid: int | None) -> bool:
    """判断本机指定 PID 进程是否仍在运行（排除僵尸进程）。"""
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    # Linux 上进一步检查 /proc/<pid>/stat 是否为僵尸态 Z
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            parts = stat_path.read_text(encoding="utf-8", errors="ignore").rsplit(")", 1)
            if len(parts) == 2 and parts[1].strip().startswith("Z"):
                return False
        except Exception:
            pass
    return True


def compute_metric_deltas(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, float | None]:
    """计算重训前后（挑战者 - 现役冠军）精度差值；负值表示 RMSE/耗时下降（改进）。"""
    b = before or {}
    a = after or {}
    deltas: dict[str, float | None] = {}
    for k in _METRIC_KEYS:
        vb, va = b.get(k), a.get(k)
        if isinstance(vb, (int, float)) and isinstance(va, (int, float)):
            deltas[k] = round(float(va) - float(vb), 4)
        else:
            deltas[k] = None
    return deltas


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """原子写入 JSON，避免看板并发读取时拿到半截文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def save_run_state(cfg: dict[str, Any], state: dict[str, Any]) -> Path:
    """写入或更新单轮重训状态 `runs/<run_id>/state.json`。"""
    runs_root = get_runs_root(cfg)
    run_id = str(state["run_id"]).strip()
    state = dict(state)
    state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if "accuracy_before" in state or "accuracy_after" in state:
        state["accuracy_delta"] = compute_metric_deltas(
            state.get("accuracy_before"),
            state.get("accuracy_after"),
        )
    out_path = runs_root / run_id / "state.json"
    _atomic_write_json(out_path, state)
    return out_path


def save_data_status(cfg: dict[str, Any], site_id: str, status: dict[str, Any]) -> Path:
    """写入某子公司独立的数据拉取/质检状态，不覆盖重训主流程的 `latest_run`。"""
    runs_root = get_runs_root(cfg)
    payload = dict(status)
    payload["site_id"] = site_id
    payload["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out_path = runs_root / "data_status" / f"{site_id}.json"
    _atomic_write_json(out_path, payload)
    return out_path


def load_data_status(cfg: dict[str, Any], site_id: str) -> dict[str, Any] | None:
    """读取某子公司最近一次独立数据拉取/质检记录。"""
    path = get_runs_root(cfg) / "data_status" / f"{site_id}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def probe_csv_last_ts(data_path: Path, cached_status: dict[str, Any] | None = None) -> str | None:
    """探测标准 5s 宽表末时间戳（.csv 用 tail 秒级读取；.csv.gz 优先取拉数缓存，避免全表解压 OOM）。"""
    if not data_path.is_file():
        return None
    if data_path.suffix != ".gz":
        try:
            out = subprocess.check_output(["tail", "-n", "1", str(data_path)], text=True, timeout=5).strip()
            if out and "," in out:
                cand = out.split(",", 1)[0].strip()
                if len(cand) >= 10 and cand[0].isdigit():
                    return cand
        except Exception:
            pass
    if cached_status and cached_status.get("last_ts"):
        return str(cached_status["last_ts"])
    return None


def probe_dataset_freshness(
    data_path: Path,
    cached_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """返回子公司 5s 宽表体量、末时间戳与落后天数，供看板展示数据新鲜度。"""
    if not data_path.is_file():
        return {"exists": False, "path": str(data_path), "error": "数据文件不存在"}
    st = data_path.stat()
    size_mb = round(st.st_size / (1024 * 1024), 1)
    mtime_dt = datetime.fromtimestamp(st.st_mtime)
    last_ts = probe_csv_last_ts(data_path, cached_status=cached_status)
    lag_days: float | None = None
    ref_str = last_ts or mtime_dt.strftime("%Y-%m-%d %H:%M:%S")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            ts_dt = datetime.strptime(ref_str[:19], fmt)
            lag_days = round(max(0.0, (datetime.now() - ts_dt).total_seconds() / 86400.0), 1)
            break
        except ValueError:
            continue
    return {
        "exists": True,
        "path": str(data_path),
        "size_mb": size_mb,
        "mtime": mtime_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "last_ts": last_ts,
        "lag_days": lag_days,
        "is_gz": data_path.suffix == ".gz",
        "pull_status": (cached_status or {}).get("status"),
        "pull_message": (cached_status or {}).get("message"),
    }


def reconcile_stale_run(cfg: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """自动识别后台意外死亡的僵尸 running 任务，将其翻转为 crashed 防止界面永久卡死。"""
    if state.get("overall_status") != "running":
        return state
    pid = state.get("pid")
    if pid is None:
        return state
    if is_pid_alive(int(pid)):
        return state
    # 进程已不在，给 3 秒启动宽限期防刚写 state 时的竞态
    updated_str = str(state.get("updated_at") or "")
    try:
        age_s = (datetime.now() - datetime.strptime(updated_str[:19], "%Y-%m-%d %H:%M:%S")).total_seconds()
        if age_s < 3.0:
            return state
    except Exception:
        pass

    patched = dict(state)
    stages = {k: dict(v) for k, v in (state.get("stages") or {}).items()}
    for k, v in stages.items():
        if v.get("status") in ("running", "queued"):
            stages[k] = {
                "status": "fail",
                "summary": f"后台进程 (PID={pid}) 意外退出，请检查执行日志",
            }
    patched["stages"] = stages
    patched["overall_status"] = "failed"
    patched["pid_alive"] = False
    save_run_state(cfg, patched)
    return patched


def reconcile_stale_data_status(
    cfg: dict[str, Any],
    site_id: str,
    status: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """自动识别后台意外死亡的独立拉数进程，防止看板永久卡在“增量拉数中…”。"""
    if not status or status.get("status") != "running":
        return status
    pid = status.get("pid")
    if pid is None or is_pid_alive(int(pid)):
        return status
    updated_str = str(status.get("updated_at") or "")
    try:
        age_s = (datetime.now() - datetime.strptime(updated_str[:19], "%Y-%m-%d %H:%M:%S")).total_seconds()
        if age_s < 3.0:
            return status
    except Exception:
        pass
    patched = dict(status)
    patched["status"] = "fail"
    patched["message"] = f"后台拉数进程 (PID={pid}) 意外退出，请查看日志"
    save_data_status(cfg, site_id, patched)
    return patched


def append_accuracy_history(cfg: dict[str, Any], record: dict[str, Any]) -> Path:
    """向 `retrain_history.jsonl` 追加一条重训前后精度差异记录（用于周度趋势对比）。"""
    runs_root = get_runs_root(cfg)
    runs_root.mkdir(parents=True, exist_ok=True)
    hist_path = runs_root / "retrain_history.jsonl"
    row = dict(record)
    row.setdefault("recorded_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    if "accuracy_before" in row or "accuracy_after" in row:
        row["accuracy_delta"] = compute_metric_deltas(
            row.get("accuracy_before"),
            row.get("accuracy_after"),
        )
    with hist_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hist_path


def load_latest_runs_and_history(cfg: dict[str, Any]) -> dict[str, Any]:
    """汇总 3 家子公司最新一轮重训状态（含僵尸自愈与数据新鲜度）与历史前后精度记录。"""
    runs_root = get_runs_root(cfg)
    sites = [s for s in (cfg.get("sites") or []) if s.get("enabled", True)]

    all_states: list[dict[str, Any]] = []
    if runs_root.is_dir():
        for state_file in sorted(runs_root.glob("*/state.json")):
            try:
                all_states.append(json.loads(state_file.read_text(encoding="utf-8")))
            except Exception:
                continue

    latest_by_site: dict[str, dict[str, Any]] = {}
    state_by_run_id: dict[str, dict[str, Any]] = {}
    for st in all_states:
        rid = str(st.get("run_id") or "")
        if rid:
            state_by_run_id[rid] = st
        sid = str(st.get("site_id") or "")
        if not sid:
            continue
        prev = latest_by_site.get(sid)
        if prev is None or str(st.get("updated_at") or "") >= str(prev.get("updated_at") or ""):
            latest_by_site[sid] = st

    history: list[dict[str, Any]] = []
    hist_path = runs_root / "retrain_history.jsonl"
    if hist_path.is_file():
        for line in hist_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                rid = str(row.get("run_id") or "")
                st_match = state_by_run_id.get(rid)
                if st_match:
                    row["overall_status"] = st_match.get("overall_status")
                    row["review_decision"] = st_match.get("decision") if st_match.get("reviewed_at") else None
                    row["reviewed_by"] = st_match.get("reviewed_by")
                    row["reviewed_at"] = st_match.get("reviewed_at")
                    row["review_note"] = st_match.get("review_note")
                    if st_match.get("report_png"):
                        row["report_png"] = st_match.get("report_png")
                # 标记明显量级异常的历史脏记录（如早期多线程延迟或掉零考卷）
                aft = row.get("accuracy_after") or {}
                bef = row.get("accuracy_before") or {}
                free_hi = max(float(aft.get("free_w_rmse_c") or 0), float(bef.get("free_w_rmse_c") or 0))
                cpu_hi = float(aft.get("cpu_p50_ms") or 0)
                if free_hi > 120.0 or cpu_hi > 100.0:
                    row["is_anomalous"] = True
                history.append(row)
            except Exception:
                continue
    history.sort(key=lambda r: str(r.get("recorded_at") or ""), reverse=True)

    sites_out: list[dict[str, Any]] = []
    waiting_review = 0
    running_cnt = 0
    pulling_cnt = 0
    promoted_cnt = 0
    for s in sites:
        sid = str(s["id"])
        latest = latest_by_site.get(sid)
        if latest:
            latest = reconcile_stale_run(cfg, latest)
            latest["pid_alive"] = is_pid_alive(latest.get("pid"))
            if latest.get("overall_status") == "wait_review":
                waiting_review += 1
            elif latest.get("overall_status") == "running":
                running_cnt += 1
            elif latest.get("decision") == "PROMOTE_CHALLENGER":
                promoted_cnt += 1

        data_status = reconcile_stale_data_status(cfg, sid, load_data_status(cfg, sid))
        if data_status and data_status.get("status") == "running":
            pulling_cnt += 1
        freshness = probe_dataset_freshness(Path(str(s["data_gz"])), cached_status=data_status)
        sites_out.append(
            {
                **s,
                "latest_run": latest,
                "data_freshness": freshness,
            }
        )

    return {
        "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "schedule_policy": cfg.get("schedule_policy") or {},
        "stages": STAGE_DEFS,
        "summary": {
            "site_count": len(sites_out),
            "running_count": running_cnt,
            "pulling_count": pulling_cnt,
            "waiting_review_count": waiting_review,
            "promoted_count": promoted_cnt,
            "history_count": len(history),
        },
        "sites": sites_out,
        "history": history[:50],
    }
