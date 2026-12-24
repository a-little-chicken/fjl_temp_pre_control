"""APC 自动化运维重构后全链路单元测试：领域服务、物理核透传、PK Schema 解析、僵尸自愈、MCP 与 HTTP 路由。"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from starlette.testclient import TestClient

from automation.retrain_runner import build_train_cmd, parse_acceptance_summary
from automation.retrain_store import (
    append_accuracy_history,
    compute_metric_deltas,
    load_latest_runs_and_history,
    load_retrain_config,
    save_run_state,
)
from controller.portal_service import create_app, load_portal_config


def test_build_train_cmd_passes_site_physics_kernel(tmp_path: Path) -> None:
    """验证训练命令严格透传现役物理核参数，杜绝永州/宜春退回兴业默认核。"""
    physics = {
        "source": "ckpt:best.pt",
        "o2_mode": "off",
        "coal_gain": 6.7,
        "coal_tau": 310.0,
        "coal_dead": 60.0,
        "af_gain": 3.5,
        "af_tau": 260.0,
        "af_dead": 180.0,
        "kernel_order": 2,
    }
    cmd = build_train_cmd(
        "/usr/bin/python3",
        tmp_path / "v10_compact_forecaster.py",
        tmp_path / "yz_5s_all.csv.gz",
        tmp_path / "out",
        physics,
        cl_weight=0.25,
        epochs=12,
        full_train=False,
    )
    joined = " ".join(cmd)
    assert "--o2-mode off" in joined
    assert "--coal-gain 6.7" in joined
    assert "--coal-tau 310.0" in joined
    assert "--coal-dead 60.0" in joined
    assert "--af-gain 3.5" in joined
    assert "--kernel-order 2" in joined
    assert "--split-mode auto_days" in joined

    full_cmd = build_train_cmd(
        "/usr/bin/python3",
        tmp_path / "v10_compact_forecaster.py",
        tmp_path / "yz_5s_all.csv.gz",
        tmp_path / "out_full",
        physics,
        cl_weight=0.25,
        epochs=12,
        full_train=True,
    )
    assert "--full-train" in full_cmd
    assert "--split-mode" not in full_cmd


def test_parse_acceptance_summary_matches_eval_schema() -> None:
    """验证 T4 严格对齐 eval_v10_acceptance.py 产出的真实 JSON Schema。"""
    sample_pk = {
        "offline": {"weighted_cl": 6.42, "weighted_free": 7.85},
        "baseline": {"weighted_cl": 7.10},
        "event_replay": {"cpu_p50_ms": 11.4},
        "champion_vs_challenger": {
            "verdict": "PROMOTE_CHALLENGER",
            "champion_tail_free": {"free_w_rmse": 8.60, "windows": 400},
            "challenger_tail_free": {"free_w_rmse": 7.85, "windows": 400},
            "champion_cl_adapt_on": {
                "Nominal": {"rmse_sp": 5.20},
                "FastHarsh": {"rmse_sp": 9.80},
            },
            "challenger_cl_adapt_on": {
                "Nominal": {"rmse_sp": 4.70},
                "FastHarsh": {"rmse_sp": 8.90},
            },
        },
    }
    decision, before, after = parse_acceptance_summary(sample_pk)
    assert decision == "PROMOTE_CHALLENGER"
    assert before["free_w_rmse_c"] == 8.6
    assert after["free_w_rmse_c"] == 7.85
    assert before["cl_w_rmse_c"] == 7.1
    assert after["cl_w_rmse_c"] == 6.42
    assert before["fastharsh_rmse_c"] == 9.8
    assert after["fastharsh_rmse_c"] == 8.9
    assert after["cpu_p50_ms"] == 11.4

    deltas = compute_metric_deltas(before, after)
    assert deltas["free_w_rmse_c"] == -0.75
    assert deltas["fastharsh_rmse_c"] == -0.9


def test_reconcile_stale_zombie_run(tmp_path: Path, monkeypatch) -> None:
    """验证后台进程意外死亡后，读取状态时自动识别僵尸进程并翻转为 failed。"""
    monkeypatch.setenv("FJL_RETRAIN_RUNS_ROOT", str(tmp_path))
    cfg = load_retrain_config()
    state_path = save_run_state(
        cfg,
        {
            "run_id": "xingye_zombie_test",
            "site_id": "xingye",
            "site_name": "兴业",
            "pid": 99999999,  # 不存在的 PID
            "overall_status": "running",
            "stages": {
                "T1_pull": {"status": "ok", "summary": "ok"},
                "T3_train": {"status": "running", "summary": "训练中"},
            },
        },
    )
    # 回拨 updated_at 超过 3s 宽限期
    data = json.loads(state_path.read_text(encoding="utf-8"))
    data["updated_at"] = "2026-01-01 00:00:00"
    state_path.write_text(json.dumps(data), encoding="utf-8")

    overview = load_latest_runs_and_history(cfg)
    xy = next(s for s in overview["sites"] if s["id"] == "xingye")
    assert xy["latest_run"]["overall_status"] == "failed"
    assert xy["latest_run"]["stages"]["T3_train"]["status"] == "fail"
    assert "意外退出" in xy["latest_run"]["stages"]["T3_train"]["summary"]


def test_retrain_routes_and_artifact_security(tmp_path: Path, monkeypatch) -> None:
    """验证重构后的 HTTP 路由、审批状态机、日志读取与四联图产物防目录穿越。"""
    monkeypatch.setenv("FJL_RETRAIN_RUNS_ROOT", str(tmp_path))
    cfg = load_retrain_config()

    before = {"free_w_rmse_c": 8.5, "cl_w_rmse_c": 7.2, "fastharsh_rmse_c": 10.0, "cpu_p50_ms": 12.0}
    after = {"free_w_rmse_c": 7.9, "cl_w_rmse_c": 6.8, "fastharsh_rmse_c": 9.1, "cpu_p50_ms": 11.5}
    append_accuracy_history(
        cfg,
        {
            "run_id": "xingye_20261221",
            "site_id": "xingye",
            "site_name": "兴业",
            "decision": "PROMOTE_CHALLENGER",
            "accuracy_before": before,
            "accuracy_after": after,
        },
    )

    # 模拟一个四联图产物
    png_path = tmp_path / "xingye_20261221" / "challenger_eval" / "v10_acceptance_report.png"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    portal_app = create_app(load_portal_config(Path("controller/portal_config.yaml")))
    client = TestClient(portal_app)

    page = client.get("/retrain/")
    assert page.status_code == 200
    assert "APC 自动化运维" in page.text
    assert "/api/portal/chat/start" in page.text

    # 服务端持久化 Chat 状态与清空接口
    st0 = client.get("/api/portal/chat/status/xingye")
    assert st0.status_code == 200
    assert st0.json()["running"] is False
    act = client.get("/api/portal/chat/active")
    assert act.status_code == 200
    assert act.json()["active_scopes"] == []
    clr = client.post("/api/portal/chat/clear/xingye")
    assert clr.status_code == 200 and clr.json()["ok"] is True

    resp = client.get("/api/portal/retrain")
    assert resp.status_code == 200
    data = resp.json()
    assert data["summary"]["site_count"] == 4
    assert data["summary"]["history_count"] == 1
    assert data["history"][0]["accuracy_delta"]["free_w_rmse_c"] == -0.6

    # 审批接口走统一领域服务
    dec = client.post(
        "/api/portal/retrain/decision",
        json={"site_id": "yongzhou", "action": "skip", "reason": "停窑检修", "operator": "pytest"},
    )
    assert dec.status_code == 200
    assert dec.json()["overall_status"] == "skipped"

    # 四联图产物正常读取 & 非法文件名拦截
    art_ok = client.get("/api/portal/retrain/artifact/xingye_20261221/v10_acceptance_report.png")
    assert art_ok.status_code == 200
    assert art_ok.headers["content-type"].startswith("image/png")

    art_bad = client.get("/api/portal/retrain/artifact/xingye_20261221/secret.txt")
    assert art_bad.status_code == 400


def test_fjl_mlops_mcp_stdio_protocol(tmp_path: Path) -> None:
    """验证薄壳 MCP 服务暴露完整 10 个工具并正常响应 JSON-RPC 2.0。"""
    mcp_script = Path("automation/fjl_mlops_mcp.py").resolve()
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "fjl_get_stage_checklist", "arguments": {"site_id": "yichun"}},
        },
    ]
    env = {"FJL_RETRAIN_RUNS_ROOT": str(tmp_path), "PATH": "/usr/bin:/bin"}
    proc = subprocess.run(
        [sys.executable, str(mcp_script)],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        text=True,
        capture_output=True,
        env=env,
        timeout=10,
        check=True,
    )
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines()]
    assert len(lines) == 3
    assert lines[0]["result"]["serverInfo"]["version"] == "2.0.0"
    tool_names = [t["name"] for t in lines[1]["result"]["tools"]]
    assert len(tool_names) == 16
    assert "fjl_mlflow_list_versions" in tool_names
    assert "fjl_mlflow_compare_runs" in tool_names
    assert "fjl_cancel_run" in tool_names
    assert "fjl_trigger_release_build" in tool_names
    assert "fjl_audit_dataset" in tool_names
    assert "fjl_run_step_id" in tool_names
    assert "fjl_run_train_and_eval" in tool_names
    assert "fjl_calc_mpc_damping" in tool_names
    assert lines[2]["result"]["isError"] is False


def test_calc_mpc_damping_redline() -> None:
    """验证新厂阻尼计算器严格按兴业基准能量比 ρ 换算并守住 P/M 红线。"""
    from automation.retrain_service import calc_mpc_damping_params

    xy = calc_mpc_damping_params(15.0, 200.0, 30.0, 5.0)
    assert xy["rho_energy_ratio"] == 1.0
    assert xy["recommended_w_move"] == 150.0
    assert xy["recommended_w_accel"] == 16.0
    assert xy["move_block_seconds"] == [5, 15, 30, 40]
    assert xy["redline_check"] == "MPC_DAMPING_CALC_OK"

    yc = calc_mpc_damping_params(9.8, 280.0, 45.0, 10.0)
    assert 0.1 < yc["rho_energy_ratio"] < 0.6
    assert yc["move_block_seconds"] == [10, 20, 30, 40]
