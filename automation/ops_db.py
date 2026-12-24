"""APC 全生命周期 MLOps SQLite 持久化层（作业队列 + 子公司台账 + RTO 部署不可变审计）。

设计原则：
- 零外部数据库依赖，使用 Python 标准库 `sqlite3` + WAL 模式，支持多进程安全并发读写；
- 默认落盘于 `/opt/wwl_temp/fjl_mlflow/ops_state.db`，支持通过 `FJL_OPS_DB_PATH` 环境变量覆写（便于单测隔离）；
- 统一管理 Stage 1~6 与 RTO 发布/回滚的长耗时作业状态、进程组 PID 自愈与审计流水。
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
from typing import Any
import uuid

from retrain_store import is_pid_alive

DEFAULT_OPS_DB_PATH = Path("/opt/wwl_temp/fjl_mlflow/ops_state.db")


def get_ops_db_path() -> Path:
    env_p = os.environ.get("FJL_OPS_DB_PATH", "").strip()
    if env_p:
        return Path(env_p)
    return DEFAULT_OPS_DB_PATH


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class OpsDB:
    """统一作业与部署审计 SQLite 数据库管理器。"""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else get_ops_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    site_id TEXT NOT NULL,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    pid INTEGER,
                    pgid INTEGER,
                    gpu_required INTEGER DEFAULT 0,
                    mlflow_run_id TEXT,
                    params_json TEXT,
                    result_json TEXT,
                    log_path TEXT,
                    error_msg TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_site_created ON jobs(site_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);

                CREATE TABLE IF NOT EXISTS deploy_audit (
                    audit_id TEXT PRIMARY KEY,
                    site_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    from_version TEXT,
                    to_version TEXT,
                    ckpt_sha256 TEXT,
                    backup_dir TEXT,
                    dry_run_ok INTEGER DEFAULT 0,
                    health_ok INTEGER DEFAULT 0,
                    operator TEXT NOT NULL,
                    note TEXT,
                    detail_json TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_deploy_site_created ON deploy_audit(site_id, created_at DESC);
                """
            )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["gpu_required"] = bool(d.get("gpu_required"))
        d["params"] = json.loads(d.pop("params_json") or "{}")
        d["result"] = json.loads(d.pop("result_json") or "{}")
        return d

    def create_job(
        self,
        *,
        site_id: str,
        job_type: str,
        status: str = "running",
        pid: int | None = None,
        pgid: int | None = None,
        gpu_required: bool = False,
        params: dict[str, Any] | None = None,
        log_path: str | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        jid = job_id or f"{site_id}_{job_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        now = _now_str()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, site_id, job_type, status, pid, pgid, gpu_required,
                    params_json, result_json, log_path, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    jid,
                    site_id,
                    job_type,
                    status,
                    pid,
                    pgid if pgid is not None else pid,
                    1 if gpu_required else 0,
                    json.dumps(params or {}, ensure_ascii=False),
                    "{}",
                    log_path,
                    now,
                    now,
                ),
            )
        return self.get_job(jid) or {"job_id": jid, "status": status}

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        pid: int | None = None,
        mlflow_run_id: str | None = None,
        result: dict[str, Any] | None = None,
        error_msg: str | None = None,
    ) -> dict[str, Any] | None:
        sets: list[str] = ["updated_at = ?"]
        vals: list[Any] = [_now_str()]
        if status is not None:
            sets.append("status = ?")
            vals.append(status)
        if pid is not None:
            sets.append("pid = ?")
            vals.append(pid)
        if mlflow_run_id is not None:
            sets.append("mlflow_run_id = ?")
            vals.append(mlflow_run_id)
        if result is not None:
            sets.append("result_json = ?")
            vals.append(json.dumps(result, ensure_ascii=False))
        if error_msg is not None:
            sets.append("error_msg = ?")
            vals.append(error_msg)
        vals.append(job_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE job_id = ?", vals)
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, site_id: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        self.reconcile_stale_jobs()
        with self._connect() as conn:
            if site_id:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE site_id = ? ORDER BY created_at DESC LIMIT ?",
                    (site_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def reconcile_stale_jobs(self, grace_seconds: float = 3.0) -> int:
        """自动扫描并修复后台进程已死亡的僵尸 running 作业。"""
        fixed = 0
        now_dt = datetime.now()
        with self._connect() as conn:
            rows = conn.execute("SELECT job_id, pid, updated_at FROM jobs WHERE status = 'running'").fetchall()
            for r in rows:
                pid = r["pid"]
                if pid is None or is_pid_alive(int(pid)):
                    continue
                try:
                    age_s = (now_dt - datetime.strptime(str(r["updated_at"])[:19], "%Y-%m-%d %H:%M:%S")).total_seconds()
                    if age_s < grace_seconds:
                        continue
                except Exception:
                    pass
                conn.execute(
                    "UPDATE jobs SET status = 'failed', error_msg = ?, updated_at = ? WHERE job_id = ?",
                    (f"后台进程 (PID={pid}) 意外退出，请检查执行日志", _now_str(), r["job_id"]),
                )
                fixed += 1
        return fixed

    def record_deploy_audit(
        self,
        *,
        site_id: str,
        action: str,
        from_version: str | None,
        to_version: str | None,
        ckpt_sha256: str | None,
        backup_dir: str | None,
        dry_run_ok: bool,
        health_ok: bool,
        operator: str,
        note: str = "",
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        aid = f"dep_{site_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        now = _now_str()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO deploy_audit (
                    audit_id, site_id, action, from_version, to_version, ckpt_sha256,
                    backup_dir, dry_run_ok, health_ok, operator, note, detail_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    site_id,
                    action,
                    from_version,
                    to_version,
                    ckpt_sha256,
                    backup_dir,
                    1 if dry_run_ok else 0,
                    1 if health_ok else 0,
                    operator,
                    note,
                    json.dumps(detail or {}, ensure_ascii=False),
                    now,
                ),
            )
        return {"audit_id": aid, "site_id": site_id, "action": action, "created_at": now}

    def list_deploy_audits(self, site_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if site_id:
                rows = conn.execute(
                    "SELECT * FROM deploy_audit WHERE site_id = ? ORDER BY created_at DESC LIMIT ?",
                    (site_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM deploy_audit ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["dry_run_ok"] = bool(d.get("dry_run_ok"))
            d["health_ok"] = bool(d.get("health_ok"))
            d["detail"] = json.loads(d.pop("detail_json") or "{}")
            out.append(d)
        return out
