#!/usr/bin/env python3
"""分解炉尾煤模型周度重训后台执行器（运行在 sa-208）。

支持 4 种确定性模式：
- `full`      : T1 增量拼接与质检 → T2 val_du_corr 策略 & 现役物理核自动继承 →
                GPU 阻塞排队锁 → T3 训练挑战者评测版 → T4 同卷 PK（严格对齐 eval_v10_acceptance.py JSON）→ T5 待确认；
- `dry_run`   : 仅执行 T1 数据体检 + T2 物理核与闭环权重核查，不烧 GPU；
- `pull_only` : 独立执行增量拉数与 6 项质检，仅更新 `data_status/<site>.json`，绝不污染重训主状态；
- `release`   : 对已批准晋级的轮次执行 T6 `--full-train` 全量锁模，并产出含 SHA256 与 10s 回滚说明的 `release_bundle/`。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from mlflow_bridge import MLflowBridge
from retrain_service import extract_champion_physics
from retrain_store import (
    append_accuracy_history,
    get_runs_root,
    load_retrain_config,
    probe_csv_last_ts,
    probe_dataset_freshness,
    save_data_status,
    save_run_state,
)


def _log(log_path: Path, msg: str) -> None:
    """将带时间戳的执行日志原子追加到 run.log 并输出至 stdout。"""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}\n"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(line)
    sys.stdout.write(line)
    sys.stdout.flush()


def _decide_cl_weight(champion_ckpt: Path) -> tuple[float, float | None, str]:
    """按 Stage 6 铁律读取现役冠军 protocol.json 的 val_du_corr 自动决定 --cl-reg-weight。"""
    proto = champion_ckpt.parent / "protocol.json"
    if not proto.is_file():
        return 0.0, None, "未找到现役 protocol.json，保守使用纯反事实自由轨迹 cl_reg_weight=0.0"
    try:
        data = json.loads(proto.read_text(encoding="utf-8"))
        corr = (data.get("ctrl_params") or {}).get("val_du_corr")
        if corr is None:
            return 0.0, None, "protocol.json 无 val_du_corr，保守设 cl_reg_weight=0.0"
        c = float(corr)
        if c >= 0.70:
            return 0.60, c, f"val_du_corr={c:.3f} >= 0.70（旧控主体期），设 cl_reg_weight=0.60"
        if c >= 0.45:
            return 0.25, c, f"val_du_corr={c:.3f} ∈ [0.45,0.70)（混合期），设 cl_reg_weight=0.25"
        return 0.0, c, f"val_du_corr={c:.3f} < 0.45（新 MPC 期），设 cl_reg_weight=0.0"
    except Exception as exc:
        return 0.0, None, f"解析 protocol.json 异常 ({exc})，保守设 cl_reg_weight=0.0"


def _pick_best_gpu_and_batch(default_batch: int = 256) -> tuple[str, int, str]:
    """自动查询 nvidia-smi 挑选空闲显存最大的 GPU 卡；若空闲显存偏紧自动缩小 batch_size 防 OOM。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        best_idx, best_free = 0, -1
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                idx, free_mb = int(parts[0]), int(parts[1])
                if free_mb > best_free:
                    best_idx, best_free = idx, free_mb
        if best_free >= 0:
            bs = default_batch if best_free >= 1400 else (128 if best_free >= 900 else 64)
            return f"cuda:{best_idx}", bs, f"自动选卡 cuda:{best_idx} (空闲 {best_free} MiB, batch_size={bs})"
    except Exception:
        pass
    return "cuda", default_batch, f"默认设备 cuda (batch_size={default_batch})"


def build_train_cmd(
    py_bin: str,
    train_script: Path,
    data_path: Path,
    out_dir: Path,
    physics: dict[str, Any],
    cl_weight: float,
    epochs: int,
    full_train: bool = False,
    device: str | None = None,
    batch_size: int | None = None,
) -> list[str]:
    """构建带完整物理核参数的 `v10_compact_forecaster.py` 训练命令，严禁跨厂退回默认核。"""
    cmd = [
        py_bin,
        str(train_script),
        "--csv", str(data_path),
        "--o2-mode", str(physics.get("o2_mode") or "auto"),
        "--cl-reg-weight", str(cl_weight),
        "--epochs", str(epochs),
        "--output", str(out_dir),
    ]
    if device:
        cmd.extend(["--device", device])
    if batch_size:
        cmd.extend(["--batch-size", str(batch_size)])
    if full_train:
        cmd.extend(["--full-train", "--dev-days", "14"])
    else:
        cmd.extend([
            "--split-mode", "auto_days",
            "--dev-days", "14",
            "--blind-days", "14",
            "--post-blind-days", "0",
        ])

    # 严格透传现役物理核参数（K_u / τ_u / θ_u / K_af / τ_af / θ_af / kernel_order）
    if physics.get("coal_gain") is not None:
        cmd.extend(["--coal-gain", str(physics["coal_gain"])])
    if physics.get("coal_tau") is not None:
        cmd.extend(["--coal-tau", str(physics["coal_tau"])])
    if physics.get("coal_dead") is not None:
        cmd.extend(["--coal-dead", str(physics["coal_dead"])])
    if physics.get("af_gain") is not None:
        cmd.extend(["--af-gain", str(physics["af_gain"])])
    elif physics.get("af_gain_scale") is not None:
        cmd.extend(["--af-gain-scale", str(physics["af_gain_scale"])])
    if physics.get("af_tau") is not None:
        cmd.extend(["--af-tau", str(physics["af_tau"])])
    if physics.get("af_dead") is not None:
        cmd.extend(["--af-dead", str(physics["af_dead"])])
    if physics.get("kernel_order") is not None:
        cmd.extend(["--kernel-order", str(physics["kernel_order"])])
    # 完整继承 V10.2 / V10.3 架构开关，杜绝新旧架构错配
    if physics.get("enable_kinetics_adapt") is False:
        cmd.append("--disable-kinetics")
    if physics.get("use_global_precursor_ch"):
        cmd.append("--use-global-precursors")
    if float(physics.get("aux_lmax_weight") or 0.0) > 0.0:
        cmd.extend(["--aux-lmax-weight", str(physics["aux_lmax_weight"])])
    if float(physics.get("aux_dp_weight") or 0.0) > 0.0:
        cmd.extend(["--aux-dp-weight", str(physics["aux_dp_weight"])])
    return cmd


def build_rule_diagnosis(
    decision: str,
    before_m: dict[str, float | None],
    after_m: dict[str, float | None],
    pk_data: dict[str, Any] | None,
    physics: dict[str, Any],
) -> dict[str, Any]:
    """T4.5 确定性劣化快检：自动定位架构错配、考卷异常、CPU 延迟超标与精度退化根因。"""
    findings: list[str] = []
    actions: list[str] = []

    b_free, a_free = before_m.get("free_w_rmse_c"), after_m.get("free_w_rmse_c")
    if isinstance(b_free, (int, float)) and isinstance(a_free, (int, float)):
        if a_free > b_free + 0.2:
            findings.append(f"近 14 天自由演进误差劣化 +{a_free - b_free:.2f}℃（{b_free:.2f} → {a_free:.2f}℃）")
        if a_free > 80.0 or b_free > 80.0:
            findings.append("近 14 天尾窗自由误差异常偏高（>80℃），提示考卷含传感器掉零/非正常开窑数据或通道对齐异常")
            actions.append("核查近 14 天原始温度与替代燃料测点是否存在断偶/归零尖峰")

    b_fh, a_fh = before_m.get("fastharsh_rmse_c"), after_m.get("fastharsh_rmse_c")
    if isinstance(b_fh, (int, float)) and isinstance(a_fh, (int, float)) and a_fh > b_fh + 0.3:
        findings.append(f"闭环 FastHarsh 误差劣化 +{a_fh - b_fh:.2f}℃（{b_fh:.2f} → {a_fh:.2f}℃）")
        actions.append("检查闭环正则权重 cl_reg_weight 与新旧工况漂移幅度")

    cpu_p50 = after_m.get("cpu_p50_ms")
    if isinstance(cpu_p50, (int, float)) and cpu_p50 > 20.0:
        findings.append(f"CPU P50 推理耗时 {cpu_p50:.1f} ms 超过 20 ms 硬门槛（需排查多线程争抢或模型体积）")
        actions.append("确认单线程环境 OMP_NUM_THREADS=1 下复测 CPU 推理延迟")

    if pk_data:
        pvc = pk_data.get("champion_vs_challenger") or {}
        for vr in pvc.get("veto_reasons") or []:
            if vr and vr not in findings:
                findings.append(f"硬门槛否决：{vr}")
        replay = pk_data.get("event_replay") or {}
        act_d = replay.get("actual_delta_c")
        if isinstance(act_d, (int, float)) and abs(act_d) > 250.0:
            findings.append(f"突发回放锚点 ({replay.get('anchor_ts')}) 实测变化 {act_d:+.1f}℃，疑似热电偶掉零/停窑尖峰")
        cand_p = (pk_data.get("offline") or {}).get("params")
        base_p = (pk_data.get("baseline") or {}).get("params")
        if cand_p and base_p and int(cand_p) != int(base_p):
            findings.append(f"挑战者参数量 ({cand_p}) 与现役冠军 ({base_p}) 不一致，存在跨代架构错配风险")
            actions.append("统一训练脚本与现役 V10.2/V10.3 架构开关后再做公平 PK")

    needs_attention = (decision != "PROMOTE_CHALLENGER") or bool(findings)
    summary = (
        "；".join(findings)
        if findings
        else ("全部核心指标与物理门禁正常，可评估晋级" if decision == "PROMOTE_CHALLENGER" else "挑战者未显著优于现役，建议维持现役")
    )
    return {
        "needs_attention": needs_attention,
        "findings": findings,
        "actions": actions,
        "summary": summary,
        "physics_source": physics.get("source"),
    }


def parse_acceptance_summary(pk_data: dict[str, Any]) -> tuple[str, dict[str, float | None], dict[str, float | None]]:
    """严格对齐 `controller/eval_v10_acceptance.py` 产出的 `v10_acceptance_summary.json` Schema。

    返回 `(decision, accuracy_before, accuracy_after)`：
    - `decision`: `PROMOTE_CHALLENGER` | `HOLD_CHAMPION` | `PENDING_REVIEW`
    - `accuracy_before`: 现役冠军同卷指标
    - `accuracy_after` : 挑战者同卷指标
    """
    pvc = pk_data.get("champion_vs_challenger") or {}
    offline = pk_data.get("offline") or {}
    baseline = pk_data.get("baseline") or {}
    replay = pk_data.get("event_replay") or {}
    closed_loop = pk_data.get("closed_loop") or {}

    decision = str(pvc.get("verdict") or pvc.get("decision") or "PENDING_REVIEW")

    ch_free = (pvc.get("champion_tail_free") or {}).get("free_w_rmse")
    cl_free = (pvc.get("challenger_tail_free") or {}).get("free_w_rmse")
    if cl_free is None:
        cl_free = offline.get("weighted_free")

    ch_cl_adapt = pvc.get("champion_cl_adapt_on") or {}
    cl_cl_adapt = pvc.get("challenger_cl_adapt_on") or closed_loop.get("V10_AdaptON") or {}

    before_m: dict[str, float | None] = {
        "free_w_rmse_c": _num_or_none(ch_free),
        "cl_w_rmse_c": _num_or_none(baseline.get("weighted_cl")),
        "nominal_rmse_c": _num_or_none((ch_cl_adapt.get("Nominal") or {}).get("rmse_sp")),
        "fastharsh_rmse_c": _num_or_none((ch_cl_adapt.get("FastHarsh") or {}).get("rmse_sp")),
        "cpu_p50_ms": None,
    }
    after_m: dict[str, float | None] = {
        "free_w_rmse_c": _num_or_none(cl_free),
        "cl_w_rmse_c": _num_or_none(offline.get("weighted_cl")),
        "nominal_rmse_c": _num_or_none((cl_cl_adapt.get("Nominal") or {}).get("rmse_sp")),
        "fastharsh_rmse_c": _num_or_none((cl_cl_adapt.get("FastHarsh") or {}).get("rmse_sp")),
        "cpu_p50_ms": _num_or_none(replay.get("cpu_p50_ms")),
    }
    return decision, before_m, after_m


def _num_or_none(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return round(float(val), 4)
    return None


def _acquire_gpu_lock_blocking(
    lock_fp: Any,
    cfg: dict[str, Any],
    state: dict[str, Any],
    stage_key: str,
    log_path: Path,
    max_wait_s: float = 14400.0,
) -> bool:
    """获取 GPU 串行互斥锁：优先立取；被占用时标记 `queued` 阻塞排队等待，不直接报错退出。"""
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        pass

    wait_start = time.monotonic()
    state["stages"][stage_key] = {"status": "queued", "summary": "sa-208 GPU 正被其他厂占用，排队等待中…"}
    save_run_state(cfg, state)
    _log(log_path, f"{stage_key} 进入 GPU 排队等待（最长等待 {int(max_wait_s // 60)} 分钟）…")

    while (time.monotonic() - wait_start) < max_wait_s:
        time.sleep(5.0)
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            waited_min = round((time.monotonic() - wait_start) / 60.0, 1)
            _log(log_path, f"{stage_key} 已获得 GPU 锁（排队等待 {waited_min} min）")
            return True
        except BlockingIOError:
            continue
    return False


def _run_incremental_pull(
    cfg: dict[str, Any],
    site: dict[str, Any],
    work_dir: Path,
    log_path: Path,
    mode: str = "full",
    allow_stale_data: bool = False,
) -> tuple[bool, str, str | None]:
    """调用 pull_and_curate_5s.py 从既有宽表末时刻向后增量拉取、去重拼接并做 6 项质检。"""
    paths = cfg.get("paths") or {}
    pull_script = Path(str(paths.get("pull_script") or "/opt/wwl_temp/fjl_portal/scripts/pull_and_curate_5s.py"))
    py_bin = str(paths.get("python_bin") or "/usr/bin/python3")
    data_path = Path(str(site["data_gz"]))
    tags_csv = Path(str(site["tags_csv"]))
    relay = str(site.get("influx_relay") or "")
    retain_days = str(paths.get("retain_days") or 365)

    if not pull_script.is_file():
        return False, f"缺少拉数脚本: {pull_script}", None
    if not tags_csv.is_file():
        return False, f"缺少点表: {tags_csv}", None
    if ":" not in relay:
        return False, f"无效 influx_relay 配置: {relay}", None

    site_key = str(site.get("id") or "").upper()
    pw = os.environ.get(f"INFLUX_PASSWORD_{site_key}") or os.environ.get("INFLUX_PASSWORD", "")
    user = os.environ.get(f"INFLUX_USER_{site_key}") or os.environ.get("INFLUX_USER", "root")
    last_ts = probe_csv_last_ts(data_path)
    # 若既有宽表距当前不足 1 小时（刚完成过增量更新），在 full/dry_run 模式下直接复用避免重复重写 1.4GB CSV
    if mode != "pull_only" and last_ts:
        try:
            age_h = (datetime.now() - datetime.strptime(last_ts[:19], "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600.0
            if 0.0 <= age_h < 1.0:
                return True, f"宽表已是最新（末时刻 {last_ts}，距今 {int(age_h * 60)} 分钟），免重复拉数", last_ts
        except Exception:
            pass
    if not pw:
        lag_txt = f"（当前宽表停在 {last_ts}）" if last_ts else ""
        if mode in ("full", "pull_only") and not allow_stale_data:
            return False, f"未注入 INFLUX_PASSWORD_{site_key}/INFLUX_PASSWORD，无法从 InfluxDB 增量拼接最新数据{lag_txt}；请先配置 ~/.config/fjl/influx.env", last_ts
        return True, f"仅复用既有宽表{lag_txt}（未注入 INFLUX_PASSWORD，跳过在线增量拼接）", last_ts

    host, port_str = relay.rsplit(":", 1)
    cmd = [
        py_bin,
        str(pull_script),
        "--tags-csv", str(tags_csv),
        "--host", host,
        "--port", port_str,
        "--user", user,
        "--password", pw,
        "--db", "iot_data",
        "--append-to", str(data_path),
        "--retain-days", retain_days,
        "--work-dir", str(work_dir),
        "--out-csv", str(data_path),
    ]
    _log(log_path, f"执行增量拼接: host={host}:{port_str}, append_to={data_path}, retain_days={retain_days}")
    with log_path.open("a", encoding="utf-8") as lfp:
        proc = subprocess.run(cmd, stdout=lfp, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        return False, f"增量拉数拼接失败 (rc={proc.returncode})，请查看日志", last_ts
    new_ts = probe_csv_last_ts(data_path) or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return True, f"已完成增量拼接并质检通过（最新末时间戳 {new_ts}）", new_ts


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _execute_pull_only(cfg: dict[str, Any], site: dict[str, Any], run_id: str) -> int:
    """独立拉数模式：写入 `data_status/<site>.json`，绝不污染重训主状态。"""
    site_id = str(site["id"])
    runs_root = get_runs_root(cfg)
    status_dir = runs_root / "data_status"
    log_path = status_dir / f"{run_id}.log"
    work_dir = status_dir / f"{run_id}_work"

    save_data_status(
        cfg,
        site_id,
        {
            "run_id": run_id,
            "status": "running",
            "pid": os.getpid(),
            "log_path": str(log_path),
            "message": "正在从 InfluxDB 增量拉取并拼接…",
        },
    )
    ok, msg, new_ts = _run_incremental_pull(cfg, site, work_dir, log_path, mode="pull_only", allow_stale_data=False)
    save_data_status(
        cfg,
        site_id,
        {
            "run_id": run_id,
            "status": "ok" if ok else "fail",
            "pid": os.getpid(),
            "log_path": str(log_path),
            "last_ts": new_ts,
            "message": msg,
        },
    )
    _log(log_path, f"独立拉数结束: ok={ok}, msg={msg}")
    return 0 if ok else 1


def _execute_release_build(cfg: dict[str, Any], site: dict[str, Any], run_id: str) -> int:
    """T6 全量锁模与发布包构建模式：在已批准轮次上执行 `--full-train` 并产出 `release_bundle/`。"""
    runs_root = get_runs_root(cfg)
    run_dir = runs_root / run_id
    state_path = run_dir / "state.json"
    if not state_path.is_file():
        print(f"ERROR: 未找到轮次状态文件 {state_path}", file=sys.stderr)
        return 2
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["pid"] = os.getpid()
    log_path = Path(str(state.get("log_path") or (run_dir / "run.log")))

    paths = cfg.get("paths") or {}
    code_root = Path(str(paths.get("code_root") or "/opt/wwl_temp/fjl_v10_compact"))
    py_bin = str(paths.get("python_bin") or "/usr/bin/python3")
    data_path = Path(str(site["data_gz"]))
    champ_ckpt = Path(str(site["champion_ckpt"]))
    physics = extract_champion_physics(champ_ckpt, site)
    cl_w, _, _ = _decide_cl_weight(champ_ckpt)
    epochs = int(site.get("train_epochs") or 12)
    train_script = code_root / "model_1116" / "v10_compact_forecaster.py"

    if physics.get("coal_gain") is None:
        msg = f"无法从现役权重或配置解析物理核参数（source={physics.get('source')}），拒绝执行全量锁模"
        state["stages"]["T6_release"] = {"status": "fail", "summary": msg}
        state["overall_status"] = "failed"
        save_run_state(cfg, state)
        _log(log_path, f"T6 失败: {msg}")
        return 1

    lock_path = Path(str(paths.get("gpu_lock_file") or (runs_root / ".gpu.lock")))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock_fp:
        if not _acquire_gpu_lock_blocking(lock_fp, cfg, state, "T6_release", log_path):
            state["stages"]["T6_release"] = {"status": "fail", "summary": "GPU 排队超时"}
            state["overall_status"] = "failed"
            save_run_state(cfg, state)
            return 3

        full_dir = run_dir / "release_full_train"
        full_dir.mkdir(parents=True, exist_ok=True)
        dev, bs, gpu_note = _pick_best_gpu_and_batch()
        _log(log_path, f"T6 {gpu_note}")
        cmd = build_train_cmd(
            py_bin, train_script, data_path, full_dir, physics, cl_w, epochs, full_train=True, device=dev, batch_size=bs
        )
        state["stages"]["T6_release"] = {"status": "running", "summary": "正在执行 --full-train 全量锁模…"}
        save_run_state(cfg, state)
        _log(log_path, "T6 启动全量锁模: " + " ".join(cmd))

        env = dict(os.environ)
        env["PYTHONPATH"] = f"{code_root}:{code_root / 'model_1116'}"
        t0 = time.monotonic()
        with log_path.open("a", encoding="utf-8") as lfp:
            proc = subprocess.run(cmd, cwd=str(code_root), env=env, stdout=lfp, stderr=subprocess.STDOUT)
        elapsed_min = round((time.monotonic() - t0) / 60.0, 1)
        full_ckpt = full_dir / "best.pt"
        if proc.returncode != 0 or not full_ckpt.is_file():
            state["stages"]["T6_release"] = {"status": "fail", "summary": f"全量锁模失败 (rc={proc.returncode}, {elapsed_min} min)"}
            state["overall_status"] = "failed"
            save_run_state(cfg, state)
            _log(log_path, f"T6 失败: rc={proc.returncode}")
            return proc.returncode or 1

        # 组装标准发布包（含权重、SHA256 与 Stage 5 零停机部署指令）
        bundle_dir = run_dir / "release_bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        target_ckpt = bundle_dir / "best.pt"
        shutil.copy2(full_ckpt, target_ckpt)
        sha = _sha256_file(target_ckpt)
        day_tag = datetime.now().strftime("%Y%m%d")
        manifest = {
            "run_id": run_id,
            "site_id": site["id"],
            "site_name": site["name"],
            "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "rto_host": site.get("rto_host"),
            "physics_kernel": physics,
            "ckpt_sha256": sha,
            "ckpt_size_kb": round(target_ckpt.stat().st_size / 1024.0, 1),
            "deploy_steps": [
                f"1. 远端备份: ssh {site.get('rto_host')} 'cp -a /opt/fjl_pre_controller/model_1116 /opt/fjl_pre_controller/backup_{day_tag}'",
                f"2. 上传新权重: scp {target_ckpt} {site.get('rto_host')}:/opt/fjl_pre_controller/model_1116/best_new_{day_tag}.pt",
                f"3. 生产 venv 干跑验签通过后切换软链并 supervisorctl restart fjl_pre_controller",
            ],
        }
        (bundle_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        state["release_bundle"] = str(bundle_dir)
        state["release_sha256"] = sha[:16]
        # 同步注册 T6 全量锁模版本至 MLflow Model Registry (@release)
        try:
            mlf_res = MLflowBridge().record_apc_run(
                site_id=str(site["id"]),
                run_name=f"{run_id}_release",
                run_type="full_train_release",
                physics=physics,
                metrics={"train_minutes": elapsed_min},
                extra_params={"epochs": epochs, "cl_reg_weight": cl_w, "full_train": True},
                extra_tags={"legacy_run_id": run_id, "rto_host": site.get("rto_host")},
                ckpt_path=target_ckpt,
                extra_artifacts={"release/manifest.json": bundle_dir / "manifest.json"},
                register_alias="release",
                model_description=f"{site['name']} T6 全量锁模发布包 ({run_id})",
            )
            state["mlflow_release_run_id"] = mlf_res.get("run_id")
            state["mlflow_release_version"] = mlf_res.get("model_version")
            _log(log_path, f"MLflow 已注册 @release 版本: v{mlf_res.get('model_version')} (run={mlf_res.get('run_id')})")
        except Exception as exc:
            _log(log_path, f"MLflow T6 双写跳过（不阻塞主流程）: {exc}")

        state["stages"]["T6_release"] = {
            "status": "ok",
            "summary": f"全量锁模完成（{elapsed_min} min, SHA256={sha[:10]}），发布包已就绪",
        }
        state["overall_status"] = "release_ready"
        save_run_state(cfg, state)
        _log(log_path, f"T6 完成: 发布包已生成于 {bundle_dir} (sha256={sha[:12]})")
        return 0


def execute_retrain(
    site_id: str,
    mode: str = "full",
    run_id: str | None = None,
    allow_stale_data: bool = False,
) -> int:
    cfg = load_retrain_config()
    site = next((s for s in (cfg.get("sites") or []) if s.get("id") == site_id), None)
    if not site:
        print(f"ERROR: 未知子公司 {site_id}", file=sys.stderr)
        return 2

    rid = run_id or f"{site_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if mode == "pull_only":
        return _execute_pull_only(cfg, site, rid)
    if mode == "release":
        return _execute_release_build(cfg, site, rid)

    paths = cfg.get("paths") or {}
    code_root = Path(str(paths.get("code_root") or "/opt/wwl_temp/fjl_v10_compact"))
    py_bin = str(paths.get("python_bin") or "/usr/bin/python3")
    runs_root = get_runs_root(cfg)
    runs_root.mkdir(parents=True, exist_ok=True)

    run_dir = runs_root / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"

    state: dict[str, Any] = {
        "run_id": rid,
        "site_id": site_id,
        "site_name": site["name"],
        "mode": mode,
        "pid": os.getpid(),
        "overall_status": "running",
        "decision": None,
        "champion_version": site.get("champion_version"),
        "stages": {
            "T1_pull": {"status": "running", "summary": "正在核查数据文件与拉数通道…"},
            "T2_policy": {"status": "pending", "summary": "等待 T1 完成"},
            "T3_train": {"status": "pending", "summary": "等待触发"},
            "T4_pk": {"status": "pending", "summary": "等待触发"},
            "T5_review": {"status": "pending", "summary": "等待触发"},
            "T6_release": {"status": "pending", "summary": "等待审批"},
        },
        "log_path": str(log_path),
    }
    save_run_state(cfg, state)
    _log(log_path, f"启动重训任务: site={site_id} ({site['name']}), mode={mode}, run_id={rid}, pid={os.getpid()}")

    data_path = Path(str(site["data_gz"]))
    champ_ckpt = Path(str(site["champion_ckpt"]))

    # === T1: 数据体检与增量拼接 ===
    ds_info = probe_dataset_freshness(data_path)
    if not ds_info.get("exists"):
        state["stages"]["T1_pull"] = {"status": "fail", "summary": ds_info["error"]}
        state["overall_status"] = "failed"
        save_run_state(cfg, state)
        _log(log_path, f"T1 失败: {ds_info['error']}")
        return 1

    pull_ok, pull_msg, new_ts = _run_incremental_pull(
        cfg, site, run_dir / "pull_work", log_path, mode=mode, allow_stale_data=allow_stale_data
    )
    if not pull_ok:
        state["stages"]["T1_pull"] = {"status": "fail", "summary": pull_msg}
        state["overall_status"] = "failed"
        save_run_state(cfg, state)
        _log(log_path, f"T1 失败: {pull_msg}")
        return 1

    if new_ts:
        save_data_status(cfg, site_id, {"run_id": rid, "status": "ok", "last_ts": new_ts, "message": pull_msg})

    t1_note = f"{ds_info['size_mb']} MB · {pull_msg}"
    state["stages"]["T1_pull"] = {"status": "ok", "summary": t1_note}
    state["stages"]["T2_policy"] = {"status": "running", "summary": "正在读取现役物理核与 val_du_corr…"}
    save_run_state(cfg, state)
    _log(log_path, f"T1 完成: {t1_note}")

    # === T2: 闭环权重决策 + 现役物理核强制继承 ===
    if not champ_ckpt.is_file():
        state["stages"]["T2_policy"] = {"status": "fail", "summary": f"现役模型不存在: {champ_ckpt}"}
        state["overall_status"] = "failed"
        save_run_state(cfg, state)
        _log(log_path, f"T2 失败: 现役模型不存在 {champ_ckpt}")
        return 1

    cl_w, _, policy_msg = _decide_cl_weight(champ_ckpt)
    physics = extract_champion_physics(champ_ckpt, site)
    state["physics_kernel"] = physics
    if mode == "full" and physics.get("coal_gain") is None:
        err = f"无法从现役权重 {champ_ckpt.name} 提取物理核 K_u/τ/θ（source={physics.get('source')}），严禁回退兴业默认核"
        state["stages"]["T2_policy"] = {"status": "fail", "summary": err}
        state["overall_status"] = "failed"
        save_run_state(cfg, state)
        _log(log_path, f"T2 拦截: {err}")
        return 1

    kern_txt = (
        f"核({physics['source']}): K={physics['coal_gain']}/τ={physics['coal_tau']}s/θ={physics['coal_dead']}s, O2={physics['o2_mode']}"
        if physics.get("coal_gain") is not None
        else f"核未解析({physics['source']})"
    )
    t2_summary = f"{policy_msg} · {kern_txt}"
    state["stages"]["T2_policy"] = {"status": "ok", "summary": t2_summary}
    _log(log_path, f"T2 完成: {t2_summary}")

    if mode == "dry_run":
        state["stages"]["T3_train"] = {"status": "skip", "summary": "dry_run 模式跳过 GPU 训练"}
        state["stages"]["T4_pk"] = {"status": "skip", "summary": "dry_run 模式跳过同卷 PK"}
        state["stages"]["T5_review"] = {"status": "pending", "summary": "仅完成干跑体检，尚未正式训练"}
        state["overall_status"] = "dry_run_ok"
        state["review_note"] = f"dry_run 体检通过：{t2_summary}"
        save_run_state(cfg, state)
        _log(log_path, "dry_run 流程全部完成。")
        return 0

    # === T3: GPU 阻塞排队锁 + 带完整物理核的挑战者训练 ===
    lock_path = Path(str(paths.get("gpu_lock_file") or (runs_root / ".gpu.lock")))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock_fp:
        if not _acquire_gpu_lock_blocking(lock_fp, cfg, state, "T3_train", log_path):
            msg = "sa-208 GPU 排队等待超时，本次任务退出"
            state["stages"]["T3_train"] = {"status": "fail", "summary": msg}
            state["overall_status"] = "failed"
            save_run_state(cfg, state)
            _log(log_path, msg)
            return 3

        out_model_dir = run_dir / "challenger_eval"
        out_model_dir.mkdir(parents=True, exist_ok=True)
        train_script = code_root / "model_1116" / "v10_compact_forecaster.py"
        if not train_script.is_file():
            state["stages"]["T3_train"] = {"status": "fail", "summary": f"缺少训练脚本: {train_script}"}
            state["overall_status"] = "failed"
            save_run_state(cfg, state)
            _log(log_path, f"T3 失败: 缺少 {train_script}")
            return 1

        epochs = int(site.get("train_epochs") or 12)
        dev, bs, gpu_note = _pick_best_gpu_and_batch()
        _log(log_path, f"T3 {gpu_note}")
        cmd = build_train_cmd(
            py_bin, train_script, data_path, out_model_dir, physics, cl_w, epochs, full_train=False, device=dev, batch_size=bs
        )
        state["stages"]["T3_train"] = {
            "status": "running",
            "summary": f"GPU 训练中（{epochs} epochs, K={physics['coal_gain']}, cl_w={cl_w}）…",
        }
        save_run_state(cfg, state)
        _log(log_path, "T3 启动命令: " + " ".join(cmd))

        env = dict(os.environ)
        env["PYTHONPATH"] = f"{code_root}:{code_root / 'model_1116'}"
        t0 = time.monotonic()
        with log_path.open("a", encoding="utf-8") as lfp:
            proc = subprocess.run(cmd, cwd=str(code_root), env=env, stdout=lfp, stderr=subprocess.STDOUT)
        elapsed_min = round((time.monotonic() - t0) / 60.0, 1)
        if proc.returncode != 0:
            state["stages"]["T3_train"] = {"status": "fail", "summary": f"训练退出码 {proc.returncode}（耗时 {elapsed_min} min）"}
            state["overall_status"] = "failed"
            save_run_state(cfg, state)
            _log(log_path, f"T3 失败: rc={proc.returncode}, elapsed={elapsed_min}min")
            return proc.returncode

        challenger_ckpt = out_model_dir / "best.pt"
        state["stages"]["T3_train"] = {"status": "ok", "summary": f"训练完成（耗时 {elapsed_min} min）"}
        state["stages"]["T4_pk"] = {"status": "running", "summary": "正在执行冠军 vs 挑战者同卷 PK…"}
        save_run_state(cfg, state)
        _log(log_path, f"T3 完成: {challenger_ckpt} ({elapsed_min}min)")

        # === T4: 同卷 PK 验收（严格对齐 eval_v10_acceptance.py JSON Schema，强制单线程 CPU 防延迟虚高）===
        before_m: dict[str, float | None] = {}
        after_m: dict[str, float | None] = {}
        decision = "PENDING_REVIEW"
        pk_data: dict[str, Any] | None = None

        eval_script = code_root / "controller" / "eval_v10_acceptance.py"
        if eval_script.is_file() and challenger_ckpt.is_file():
            pk_cmd = [
                py_bin,
                str(eval_script),
                "--ckpt", str(challenger_ckpt),
                "--champion-ckpt", str(champ_ckpt),
                "--pk-days", "14",
                "--cl-hours", "2.0",
                "--csv", str(data_path),
                "--out-dir", str(out_model_dir),
            ]
            champ_metrics = champ_ckpt.parent / "all_splits_metrics.json"
            if champ_metrics.is_file():
                pk_cmd.extend(["--baseline-metrics", str(champ_metrics)])
            _log(log_path, "T4 启动命令: " + " ".join(pk_cmd))
            eval_env = dict(env)
            eval_env["OMP_NUM_THREADS"] = "1"
            eval_env["MKL_NUM_THREADS"] = "1"
            eval_env["OPENBLAS_NUM_THREADS"] = "1"
            eval_env["NUMEXPR_NUM_THREADS"] = "1"
            with log_path.open("a", encoding="utf-8") as lfp:
                pk_proc = subprocess.run(pk_cmd, cwd=str(code_root), env=eval_env, stdout=lfp, stderr=subprocess.STDOUT)
            pk_json = out_model_dir / "v10_acceptance_summary.json"
            if pk_json.is_file():
                try:
                    pk_data = json.loads(pk_json.read_text(encoding="utf-8"))
                    decision, before_m, after_m = parse_acceptance_summary(pk_data)
                except Exception as exc:
                    _log(log_path, f"T4 解析验收 JSON 异常: {exc}")
            if pk_proc.returncode != 0:
                _log(log_path, f"T4 验收退出码非零: rc={pk_proc.returncode}")
                if pk_data is None:
                    state["stages"]["T4_pk"] = {
                        "status": "fail",
                        "summary": f"同卷 PK 验收脚本异常退出 (rc={pk_proc.returncode})，请检查执行日志",
                    }
                    state["overall_status"] = "failed"
                    save_run_state(cfg, state)
                    return pk_proc.returncode
        else:
            _log(log_path, f"T4 提示: 未找到 {eval_script}")

        report_png = out_model_dir / "v10_acceptance_report.png"
        if report_png.is_file():
            state["report_png"] = f"/api/portal/retrain/artifact/{rid}/v10_acceptance_report.png"

        # T4.5 自动劣化归因诊断（确定性规则快检，直接展示在看板行内）
        diagnosis = build_rule_diagnosis(decision, before_m, after_m, pk_data, physics)
        state["diagnosis"] = diagnosis
        state["accuracy_before"] = before_m
        state["accuracy_after"] = after_m
        state["decision"] = decision
        state["stages"]["T4_pk"] = {"status": "ok", "summary": f"PK 完成：{decision}"}
        state["stages"]["T5_review"] = {"status": "wait_review", "summary": f"待人工确认（{decision}）：{diagnosis['summary'][:90]}"}
        state["overall_status"] = "wait_review"

        # 同步将 T3+T4 训练、五维指标与产物双写至 MLflow Tracking & Registry (@challenger)
        try:
            mlf_metrics: dict[str, Any] = {
                "free_w_rmse_c": after_m.get("free_w_rmse_c"),
                "cl_w_rmse_c": after_m.get("cl_w_rmse_c"),
                "nominal_rmse_c": after_m.get("nominal_rmse_c"),
                "fastharsh_rmse_c": after_m.get("fastharsh_rmse_c"),
                "cpu_p50_ms": after_m.get("cpu_p50_ms"),
                "train_minutes": elapsed_min,
            }
            for k in ("free_w_rmse_c", "cl_w_rmse_c", "fastharsh_rmse_c"):
                vb, va = before_m.get(k), after_m.get(k)
                if isinstance(vb, (int, float)) and isinstance(va, (int, float)):
                    mlf_metrics[f"delta_{k}"] = round(float(va) - float(vb), 4)
            extra_arts: dict[str, Path] = {}
            if report_png.is_file():
                extra_arts["eval/v10_acceptance_report.png"] = report_png
            pk_json_p = out_model_dir / "v10_acceptance_summary.json"
            if pk_json_p.is_file():
                extra_arts["eval/v10_acceptance_summary.json"] = pk_json_p
            proto_p = out_model_dir / "protocol.json"
            if proto_p.is_file():
                extra_arts["eval/protocol.json"] = proto_p

            mlf_res = MLflowBridge().record_apc_run(
                site_id=site_id,
                run_name=rid,
                run_type="weekly_retrain",
                physics=physics,
                metrics=mlf_metrics,
                extra_params={
                    "epochs": epochs,
                    "cl_reg_weight": cl_w,
                    "dataset_path": str(data_path),
                    "dataset_last_ts": new_ts or ds_info.get("last_ts"),
                },
                extra_tags={
                    "legacy_run_id": rid,
                    "pk_verdict": decision,
                    "review_decision": "wait_review",
                },
                ckpt_path=challenger_ckpt if challenger_ckpt.is_file() else None,
                extra_artifacts=extra_arts,
                register_alias="challenger",
                model_description=f"{site['name']}周度重训挑战者 ({rid}, PK={decision})",
            )
            state["mlflow_run_id"] = mlf_res.get("run_id")
            state["mlflow_model_version"] = mlf_res.get("model_version")
            _log(log_path, f"MLflow 已记录周训并注册 @challenger: v{mlf_res.get('model_version')} (run={mlf_res.get('run_id')})")
        except Exception as exc:
            _log(log_path, f"MLflow T4 双写跳过（不阻塞主流程）: {exc}")

        save_run_state(cfg, state)

        append_accuracy_history(
            cfg,
            {
                "run_id": rid,
                "site_id": site_id,
                "site_name": site["name"],
                "decision": decision,
                "accuracy_before": before_m,
                "accuracy_after": after_m,
            },
        )
        _log(log_path, f"T4 完成并已写入精度台账: decision={decision}, before={before_m}, after={after_m}")
        return 0


def main() -> None:
    cfg = load_retrain_config()
    valid_sites = [str(s["id"]) for s in (cfg.get("sites") or []) if s.get("id")]
    p = argparse.ArgumentParser(description="分解炉尾煤模型周度重训后台执行器")
    p.add_argument("--site", required=True, choices=valid_sites or None)
    p.add_argument("--mode", default="full", choices=["full", "dry_run", "pull_only", "release"])
    p.add_argument("--run-id", default=None)
    p.add_argument("--allow-stale-data", action="store_true")
    args = p.parse_args()
    raise SystemExit(
        execute_retrain(args.site, mode=args.mode, run_id=args.run_id, allow_stale_data=args.allow_stale_data)
    )


if __name__ == "__main__":
    main()
