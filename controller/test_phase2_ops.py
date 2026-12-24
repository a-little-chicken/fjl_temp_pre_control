"""Phase 2 单元测试：SQLite 作业与审计库、AI 副驾上下文轮换/停止生成、MLflow MCP 工具。"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_AUTO_DIR = _REPO_ROOT / "automation"
for _p in (str(_REPO_ROOT), str(_AUTO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from chat_hub import PersistentChatManager, build_dsh_headless_cmd, build_live_context_header
import fjl_mlops_mcp as mcp_mod
from ops_db import OpsDB


def test_ops_db_jobs_and_stale_reconcile(tmp_path: Path) -> None:
    """验证 SQLite 作业创建、僵尸 PID 自愈与 RTO 部署审计表读写。"""
    db = OpsDB(tmp_path / "ops_state.db")
    j = db.create_job(site_id="huixin", job_type="weekly_retrain", status="running", pid=999999, gpu_required=True)
    assert j["status"] == "running"
    assert j["gpu_required"] is True

    # 强制把 updated_at 拨回 10 秒前触发僵尸自愈
    with db._connect() as conn:
        old_ts = (datetime.now() - timedelta(seconds=10)).strftime("%Y-%m-%d %H:%M:%S")
        conn.execute("UPDATE jobs SET updated_at = ? WHERE job_id = ?", (old_ts, j["job_id"]))

    fixed = db.reconcile_stale_jobs(grace_seconds=1.0)
    assert fixed == 1
    j_after = db.get_job(j["job_id"])
    assert j_after is not None and j_after["status"] == "failed"

    audit = db.record_deploy_audit(
        site_id="huixin",
        action="deploy",
        from_version="1",
        to_version="2",
        ckpt_sha256="abcdef123456",
        backup_dir="/opt/fjl_pre_controller/backup_20261224",
        dry_run_ok=True,
        health_ok=True,
        operator="portal_ui",
        note="测试上线",
    )
    assert audit["site_id"] == "huixin"
    rows = db.list_deploy_audits(site_id="huixin")
    assert len(rows) == 1 and rows[0]["dry_run_ok"] is True and rows[0]["to_version"] == "2"


def test_chat_hub_session_rotation_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 12h TTL 自动轮换、新 run_id 自动轮换、首轮单次注入约束与单次生成取消。"""
    monkeypatch.setenv("FJL_RETRAIN_RUNS_ROOT", str(tmp_path))
    mgr = PersistentChatManager(ttl_seconds=3600.0)

    # 1. TTL 过期触发轮换
    old_ts = (datetime.now() - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")
    reason_ttl = mgr._should_rotate_session({"session_id": "s1", "last_active_at": old_ts}, cur_run_id="r1")
    assert reason_ttl is not None and "小时" in reason_ttl

    # 2. 新 run_id 触发轮换
    now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    reason_run = mgr._should_rotate_session(
        {"session_id": "s1", "last_active_at": now_ts, "context_run_id": "xingye_old"},
        cur_run_id="xingye_new",
    )
    assert reason_run is not None and "xingye_new" in reason_run

    # 3. 仅首轮注入执行约束，续轮不重复拼装
    cmd_new, _, _ = build_dsh_headless_cmd("查状态", None, is_new_session=True)
    cmd_cont, _, _ = build_dsh_headless_cmd("查状态", "sid-123", is_new_session=False)
    assert "[执行约束：" in cmd_new[-1]
    assert "[执行约束：" not in cmd_cont[-1] and "--session-id" in cmd_cont

    # 4. 取消运行中生成：不丢历史且写入 system_notice
    mgr._save_scope("xingye", {"scope": "xingye", "session_id": "sid-1", "messages": [{"role": "user", "content": "hi"}]})
    mgr._live["xingye"] = {"job_id": "j1", "running": True, "cancelled": False}
    res = mgr.cancel_job("xingye")
    assert res["ok"] is True
    st = mgr.get_status("xingye")
    assert st["running"] is False
    assert len(st["messages"]) == 2
    assert st["messages"][-1]["role"] == "system_notice"


def test_live_context_header_and_mcp_mlflow_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证实时状态卡片生成与 MCP 新增 MLflow 工具 Schema。"""
    monkeypatch.setenv("FJL_RETRAIN_RUNS_ROOT", str(tmp_path))
    header, _ = build_live_context_header("brief")
    assert "实时运维快照" in header

    tools = mcp_mod._build_tools_schema()
    names = {t["name"] for t in tools}
    assert "fjl_mlflow_list_versions" in names
    assert "fjl_mlflow_compare_runs" in names
