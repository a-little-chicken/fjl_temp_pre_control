"""APC 自动化运维 AI 副驾会话与上下文管理引擎（从 retrain_routes.py 解耦）。

核心升级（Phase 2）：
1. **实时状态卡片前置注入**：每轮对话自动抓取该 scope 的最新实时摘要（当前时间、MLflow @champion/@challenger 版本、
   数据落后天数、最新 run_id/阶段/PK 指标与劣化归因），杜绝陈旧上下文状态幻觉并减少无谓查表；
2. **上下文防陈旧自动轮换（12h TTL + 新 run_id 触发）**：空闲超 12 小时或检测到新重训轮次时，自动重置 dsh session_id，
   前端保留旧记录并插入可读分隔条，模型始终在干净上下文下推理；
3. **可控单次「停止生成」**：`cancel_job(scope)` 向当前 dsh 子进程发 SIGTERM 中止生成，不清空历史对话；
4. **首轮单次注入约束 + VLM 异常显式标红**：消除每轮重复拼装约束文本；图片解析失败时显式标红提示而非静默吞错。
"""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any
import uuid

import requests
import yaml

import retrain_service as svc
from retrain_store import get_runs_root, load_retrain_config

logger = logging.getLogger("fjl_portal.chat_hub")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SESSION_TTL_SECONDS = 12 * 3600  # 会话空闲超过 12 小时自动开启新上下文

_STATE_CHANGING_TOOL_HINTS = (
    "fjl_trigger_retrain",
    "fjl_record_review_decision",
    "fjl_pull_incremental",
    "fjl_cancel_run",
    "fjl_trigger_release_build",
    "bash",
    "shell",
)

_DATA_URL_RE = re.compile(r"^data:image/(png|jpeg|jpg|webp|gif);base64,(.+)$", re.DOTALL | re.IGNORECASE)
_IMAGE_MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "gif": "image/gif"}


def read_dsh_api_key() -> str:
    """从环境变量或 `~/.dsh/.credentials.yaml` 安全读取 61 集群密钥（零明文入库）。"""
    api_key = os.environ.get("QWEN61_API_KEY", "")
    if api_key:
        return api_key
    cred_path = Path.home() / ".dsh/.credentials.yaml"
    if cred_path.is_file():
        try:
            cred = yaml.safe_load(cred_path.read_text(encoding="utf-8")) or {}
            return str((cred.get("refs") or {}).get("QWEN61_API_KEY") or "")
        except Exception as exc:
            logger.warning("读取 ~/.dsh/.credentials.yaml 失败: %s", exc)
    return ""


def save_chat_image(data_url: str) -> tuple[str, Path, str]:
    """将前端粘贴/上传的 base64 图片安全落盘到 chat_uploads/，返回 (url, path, clean_data_url)。"""
    m = _DATA_URL_RE.match(data_url.strip())
    if not m:
        raise ValueError("仅支持 PNG / JPEG / WEBP / GIF 格式图片")
    ext = m.group(1).lower()
    if ext == "jpeg":
        ext = "jpg"
    raw = base64.b64decode(m.group(2))
    if len(raw) > 6 * 1024 * 1024:
        raise ValueError("单张图片不能超过 6 MB")
    fname = f"img_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.{ext}"
    runs_root = get_runs_root(load_retrain_config())
    out_path = runs_root / "chat_uploads" / fname
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    mime = _IMAGE_MIME[ext]
    return f"/api/portal/chat/image/{fname}", out_path, f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def analyze_images_with_vlm(data_urls: list[str], user_prompt: str) -> tuple[bool, str]:
    """调用视觉模型解析截图，返回 `(ok, text_or_error)`，失败时显式上报不静默吞错。"""
    api_key = read_dsh_api_key()
    if not api_key or not data_urls:
        return False, "未配置视觉模型 API Key"
    base_url = os.environ.get("FJL_VLM_BASE_URL", "http://61.153.251.66:8300/v1").rstrip("/")
    vlm_model = os.environ.get("FJL_VLM_MODEL", "Qwen3.8-27B-FP8")
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "你是工业 APC 运维视觉助手。请客观、精准提取下方图片中的所有关键文字、报错信息、曲线趋势、指标数值与界面状态，"
                f"直接输出结构化中文要点供下游工程师/Agent 使用。用户附言：{user_prompt or '请分析图片内容'}"
            ),
        }
    ]
    for url in data_urls[:4]:
        content.append({"type": "image_url", "image_url": {"url": url}})
    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": vlm_model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.1,
                "max_tokens": 1200,
            },
            timeout=60,
        )
        if resp.status_code == 200:
            data = resp.json()
            msg = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
            txt = str(msg).strip()
            return (True, txt) if txt else (False, "视觉模型返回空内容")
        err = f"HTTP {resp.status_code}: {resp.text[:140]}"
        logger.warning("视觉模型解析返回 %s", err)
        return False, err
    except Exception as exc:
        logger.warning("视觉模型解析异常: %s", exc)
        return False, str(exc)[:140]


def build_live_context_header(scope: str) -> tuple[str, str | None]:
    """构建实时状态卡片（<=12 行）并返回 `(header_text, current_run_id)`，消除模型陈旧上下文幻觉。"""
    try:
        ov = svc.get_overview()
    except Exception:
        return f"[实时系统时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]", None

    now_ts = ov.get("server_time") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sites = ov.get("sites") or []
    lines = [f"[实时运维快照 {now_ts} · 请以以下事实为唯一当前真相，忽略历史对话中的过期状态]"]
    cur_run_id: str | None = None

    if scope == "brief":
        for s in sites:
            run = s.get("latest_run") or {}
            fresh = s.get("data_freshness") or {}
            reg = (s.get("mlflow_registry") or {}).get("aliases") or {}
            alias_txt = ",".join(f"@{k}=v{v}" for k, v in reg.items()) or "无"
            lines.append(
                f"- {s['name']}({s['id']}): 状态={run.get('overall_status') or '未运行'}, "
                f"run={run.get('run_id') or '-'}, 落后={fresh.get('lag_days')}天, MLflow=[{alias_txt}]"
            )
    else:
        s = next((x for x in sites if x.get("id") == scope), None)
        if s:
            run = s.get("latest_run") or {}
            cur_run_id = run.get("run_id")
            fresh = s.get("data_freshness") or {}
            reg = (s.get("mlflow_registry") or {}).get("aliases") or {}
            alias_txt = ",".join(f"@{k}=v{v}" for k, v in reg.items()) or "无"
            lines.append(
                f"- 目标厂: {s['name']}({s['id']}) | 排程: {s.get('schedule_label')} | O2={s.get('o2_mode')} | MLflow=[{alias_txt}]"
            )
            lines.append(
                f"- 现役冠军: {s.get('champion_version')} | 数据末时刻={fresh.get('last_ts') or '未知'} (落后 {fresh.get('lag_days')} 天)"
            )
            if run:
                lines.append(
                    f"- 最新轮次: {run.get('run_id')} | 整体状态={run.get('overall_status')} | 决策={run.get('decision')}"
                )
                aft = run.get("accuracy_after") or {}
                dlt = run.get("accuracy_delta") or {}
                if aft:
                    lines.append(
                        f"- 最新 PK: free={aft.get('free_w_rmse_c')}(Δ{dlt.get('free_w_rmse_c')}), "
                        f"cl={aft.get('cl_w_rmse_c')}(Δ{dlt.get('cl_w_rmse_c')}), "
                        f"FastHarsh={aft.get('fastharsh_rmse_c')}(Δ{dlt.get('fastharsh_rmse_c')}), cpuP50={aft.get('cpu_p50_ms')}ms"
                    )
                diag = run.get("diagnosis") or {}
                if diag.get("summary"):
                    lines.append(f"- 诊断摘要: {diag['summary']}")

    return "\n".join(lines), cur_run_id


def build_dsh_headless_cmd(
    prompt: str,
    session_id: str | None,
    *,
    is_new_session: bool,
) -> tuple[list[str], str, dict[str, str]]:
    """构造调用真实 `dsh --profile headless --json` 的命令（仅首轮注入执行约束，动态挂载全部站点目录）。"""
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.local/bin'}:/usr/local/bin:/usr/bin:/bin:" + env.get("PATH", "")
    api_key = read_dsh_api_key()
    if api_key:
        env["QWEN61_API_KEY"] = api_key

    cwd = "/opt/wwl_temp/fjl_v10_compact"
    if not Path(cwd).is_dir():
        cwd = str(_REPO_ROOT)

    cmd = [
        "dsh",
        "--profile", "headless",
        "--json",
        "--permission-mode", "workspace-write",
        "--approval-policy", "never",
    ]
    extra_dirs: list[str] = [
        "/opt/wwl_temp/fjl_retrain_runs",
        "/opt/wwl_temp/fjl_portal",
        "/opt/wwl_temp/fjl_temp_rl",
        "/opt/wwl_temp/fjl_mlflow",
    ]
    try:
        for s in (load_retrain_config().get("sites") or []):
            wd = str(s.get("work_dir") or "").strip()
            if wd and wd not in extra_dirs:
                extra_dirs.append(wd)
    except Exception:
        pass
    for extra_dir in extra_dirs:
        if Path(extra_dir).is_dir():
            cmd.extend(["--add-dir", extra_dir])

    if session_id and not is_new_session:
        cmd.extend(["--session-id", session_id])
        effective_prompt = prompt
    else:
        # 仅在新会话首轮注入一次约束，避免每轮重复污染上下文
        effective_prompt = (
            "[执行约束：1) 默认以只读诊断模式回答，未经用户明确指令禁止修改代码或执行审批晋级；"
            "2) 若需触发拉数或重训必须直接调用异步 MCP 工具 fjl_trigger_retrain / fjl_pull_incremental 并立即回复 run_id，"
            "严禁在 bash 中同步运行长耗时脚本阻塞对话；3) 可用 fjl_mlflow_list_versions / fjl_mlflow_compare_runs 查询模型历史版本]\n"
            + prompt
        )
    cmd.append(effective_prompt)
    return cmd, cwd, env


class PersistentChatManager:
    """服务端托管的持久化 AI 副驾管理器（支持实时快照注入、12h TTL 轮换与单次生成中止）。"""

    def __init__(self, ttl_seconds: float = _SESSION_TTL_SECONDS) -> None:
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._procs: dict[str, Any] = {}
        self._live: dict[str, dict[str, Any]] = {}
        self._ttl_seconds = float(ttl_seconds)

    def _scope_file(self, scope: str) -> Path:
        safe = "".join(c for c in scope if c.isalnum() or c in ("-", "_")) or "brief"
        runs_root = get_runs_root(load_retrain_config())
        path = runs_root / "chat_sessions" / f"{safe}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _load_scope(self, scope: str) -> dict[str, Any]:
        p = self._scope_file(scope)
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("scope", scope)
                    data.setdefault("session_id", None)
                    data.setdefault("messages", [])
                    return data
            except Exception:
                pass
        return {"scope": scope, "session_id": None, "messages": []}

    def _save_scope(self, scope: str, data: dict[str, Any]) -> None:
        p = self._scope_file(scope)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)

    def get_active_scopes(self) -> list[str]:
        return [sc for sc, st in self._live.items() if st.get("running")]

    def get_status(self, scope: str) -> dict[str, Any]:
        saved = self._load_scope(scope)
        live = self._live.get(scope)
        active_job = None
        if live and live.get("running"):
            active_job = {
                "job_id": live["job_id"],
                "running": True,
                "started_at": live["started_at"],
                "elapsed_s": max(0, int(time.monotonic() - live["start_mono"])),
                "status_text": live["status_text"],
                "tools": list(live["tools"]),
                "state_changed": bool(live.get("state_changed")),
            }
        return {
            "scope": scope,
            "session_id": saved.get("session_id"),
            "messages": (saved.get("messages") or [])[-80:],
            "running": active_job is not None,
            "active_job": active_job,
            "last_state_changed_at": saved.get("last_state_changed_at"),
        }

    def clear_scope(self, scope: str) -> dict[str, Any]:
        self._terminate_active_proc(scope)
        task = self._tasks.pop(scope, None)
        if task and not task.done():
            task.cancel()
        self._live.pop(scope, None)
        self._save_scope(scope, {"scope": scope, "session_id": None, "messages": []})
        return {"ok": True, "scope": scope}

    def _terminate_active_proc(self, scope: str) -> bool:
        proc = self._procs.pop(scope, None)
        if proc is None:
            return False
        try:
            proc.terminate()
            return True
        except Exception:
            try:
                proc.kill()
                return True
            except Exception:
                return False

    def cancel_job(self, scope: str) -> dict[str, Any]:
        """中止指定 scope 当前正在执行的单次 AI 生成，保留全部历史对话不清空。"""
        live = self._live.get(scope)
        if not live or not live.get("running"):
            return {"ok": False, "message": "当前没有运行中的 AI 生成任务"}
        live["cancelled"] = True
        self._terminate_active_proc(scope)
        task = self._tasks.pop(scope, None)
        if task and not task.done():
            task.cancel()
        live["running"] = False
        saved = self._load_scope(scope)
        msgs = list(saved.get("messages") or [])
        msgs.append(
            {
                "role": "system_notice",
                "content": "已人工停止本次生成（历史对话已保留）",
                "ts": datetime.now().strftime("%H:%M:%S"),
            }
        )
        saved["messages"] = msgs[-80:]
        self._save_scope(scope, saved)
        return {"ok": True, "scope": scope, "message": "已停止本次 AI 生成"}

    def _should_rotate_session(self, saved: dict[str, Any], cur_run_id: str | None) -> str | None:
        """判断是否应自动轮换 dsh session_id（12h TTL 过期或检测到新重训轮次）。"""
        if not saved.get("session_id"):
            return None
        last_active = saved.get("last_active_at")
        if last_active:
            try:
                age_s = (datetime.now() - datetime.strptime(str(last_active)[:19], "%Y-%m-%d %H:%M:%S")).total_seconds()
                if age_s > self._ttl_seconds:
                    return f"距上次对话已超过 {int(self._ttl_seconds // 3600)} 小时"
            except Exception:
                pass
        prev_run = saved.get("context_run_id")
        if cur_run_id and prev_run and str(cur_run_id) != str(prev_run):
            return f"检测到新重训轮次 ({cur_run_id})"
        return None

    def start_job(
        self,
        scope: str,
        prompt: str,
        session_id: str | None = None,
        images: list[str] | None = None,
    ) -> dict[str, Any]:
        cur_live = self._live.get(scope)
        if cur_live and cur_live.get("running"):
            return {"ok": True, "already_running": True, **self.get_status(scope)}

        image_urls: list[str] = []
        image_paths: list[str] = []
        clean_data_urls: list[str] = []
        for raw_img in (images or [])[:4]:
            if isinstance(raw_img, str) and raw_img.startswith("data:image/"):
                url, path, clean_du = save_chat_image(raw_img)
                image_urls.append(url)
                image_paths.append(str(path))
                clean_data_urls.append(clean_du)

        live_header, cur_run_id = build_live_context_header(scope)
        saved = self._load_scope(scope)
        msgs = list(saved.get("messages") or [])

        rotate_reason = self._should_rotate_session(saved, cur_run_id)
        if rotate_reason:
            sid = None
            msgs.append(
                {
                    "role": "system_notice",
                    "content": f"已自动开启新对话上下文（{rotate_reason}），历史消息仅作回看",
                    "ts": datetime.now().strftime("%H:%M:%S"),
                }
            )
        else:
            sid = session_id or saved.get("session_id")

        msgs.append(
            {
                "role": "user",
                "content": prompt or "（发送了图片）",
                "images": image_urls,
                "ts": datetime.now().strftime("%H:%M:%S"),
            }
        )
        saved["messages"] = msgs[-80:]
        saved["session_id"] = sid
        saved["last_active_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if cur_run_id:
            saved["context_run_id"] = cur_run_id
        self._save_scope(scope, saved)

        job_id = f"job-{uuid.uuid4().hex[:10]}"
        live_state: dict[str, Any] = {
            "job_id": job_id,
            "running": True,
            "cancelled": False,
            "started_at": datetime.now().strftime("%H:%M:%S"),
            "start_mono": time.monotonic(),
            "status_text": "正在解析上传的图片…" if clean_data_urls else "已注入实时状态卡片，dsh 思考中…",
            "tools": [],
            "state_changed": False,
        }
        self._live[scope] = live_state
        self._tasks[scope] = asyncio.create_task(
            self._run_bg(scope, prompt, sid, live_header, live_state, clean_data_urls, image_paths)
        )
        return {"ok": True, "job_id": job_id, **self.get_status(scope)}

    async def _run_bg(
        self,
        scope: str,
        prompt: str,
        session_id: str | None,
        live_header: str,
        live: dict[str, Any],
        clean_data_urls: list[str] | None = None,
        image_paths: list[str] | None = None,
    ) -> None:
        if not read_dsh_api_key():
            self._finish_job(scope, session_id, "未找到 QWEN61_API_KEY 凭据，请检查 sa-208 ~/.dsh/.credentials.yaml。", [], False)
            return

        effective_user_prompt = prompt or "请分析我上传的图片内容，并结合当前 APC 运维状态给出结论与建议。"
        vlm_warn_prefix = ""
        if clean_data_urls:
            live["tools"].append({"name": "vision_analyze", "phase": "call"})
            live["status_text"] = "正在调用多模态视觉模型解析图片…"
            vlm_ok, vlm_desc = await asyncio.to_thread(analyze_images_with_vlm, clean_data_urls, effective_user_prompt)
            live["tools"][-1]["phase"] = "done" if vlm_ok else "error"
            paths_txt = ", ".join(image_paths or [])
            if vlm_ok:
                live["status_text"] = "图片解析完成，正在交由 dsh 综合处理…"
                effective_user_prompt = (
                    f"{effective_user_prompt}\n\n"
                    f"[用户附带了 {len(clean_data_urls)} 张图片（已保存于 {paths_txt}），视觉模型解析内容如下]\n{vlm_desc}"
                )
            else:
                live["status_text"] = "视觉模型暂不可用，继续基于文本上下文回答…"
                vlm_warn_prefix = f"> ⚠️ 图片视觉解析服务暂不可用（`{vlm_desc}`），以下回答仅基于文字与实时状态快照。\n\n"
                effective_user_prompt = (
                    f"{effective_user_prompt}\n\n"
                    f"[用户附带了 {len(clean_data_urls)} 张图片，但视觉解析服务报错不可用，请明确告知用户未能看到图片内容]"
                )

        full_prompt = f"{live_header}\n\n用户问题：{effective_user_prompt}"
        cmd, cwd, env = build_dsh_headless_cmd(full_prompt, session_id, is_new_session=(session_id is None))
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=cwd,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._procs[scope] = proc
        except FileNotFoundError:
            self._finish_job(scope, session_id, "未找到 dsh 可执行文件，请确认 sa-208 已安装 @deepseek-ai/dsh。", [], False)
            return

        new_sid = session_id
        tools_used: list[str] = []
        last_tool = ""
        state_changed = False
        reply_text = ""
        err_msg = ""
        assert proc.stdout is not None

        try:
            deadline = asyncio.get_running_loop().time() + 300.0
            while True:
                rem = deadline - asyncio.get_running_loop().time()
                if rem <= 0:
                    proc.kill()
                    err_msg = "dsh 执行超时 (>300s)，如后台重训已启动请刷新看板查看进度。"
                    state_changed = True
                    break
                try:
                    raw_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=min(10.0, rem))
                except asyncio.TimeoutError:
                    if last_tool:
                        live["status_text"] = f"dsh 后台处理中（当前：{last_tool}）…"
                    continue
                if not raw_bytes:
                    break
                line = raw_bytes.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                etype = ev.get("type")
                if etype == "session" and ev.get("sessionId"):
                    new_sid = str(ev["sessionId"])
                elif etype == "tool_call":
                    tname = str(ev.get("tool") or "")
                    short_name = tname.split("__")[-1] if tname else "tool"
                    last_tool = short_name
                    tools_used.append(short_name)
                    if any(k in tname for k in _STATE_CHANGING_TOOL_HINTS):
                        state_changed = True
                        live["state_changed"] = True
                    existing = next((t for t in live["tools"] if t["name"] == short_name), None)
                    if existing:
                        existing["phase"] = "call"
                    else:
                        live["tools"].append({"name": short_name, "phase": "call"})
                    live["status_text"] = f"正在调用 {short_name} …"
                elif etype == "tool_result":
                    tname = str(ev.get("tool") or "")
                    short_name = tname.split("__")[-1] if tname else last_tool
                    existing = next((t for t in live["tools"] if t["name"] == short_name), None)
                    if existing:
                        existing["phase"] = "done"
                    live["status_text"] = f"已完成 {short_name}，等待 dsh 汇总结果…"
                elif etype == "final":
                    if ev.get("sessionId"):
                        new_sid = str(ev["sessionId"])
                    reply_text = str(ev.get("text") or "")
                    reason = ev.get("reason") or {}
                    if isinstance(reason, dict) and reason.get("kind") == "error":
                        err_obj = reason.get("error") or {}
                        err_msg = str(err_obj.get("message") or err_obj or "dsh 执行失败")
            await proc.wait()
            if not reply_text and not err_msg and proc.returncode != 0 and proc.stderr is not None:
                err_msg = (await proc.stderr.read()).decode("utf-8", errors="ignore")[:300]
        except asyncio.CancelledError:
            self._terminate_active_proc(scope)
            raise
        except Exception as exc:
            err_msg = f"dsh 执行异常：{exc}"
        finally:
            self._procs.pop(scope, None)

        if live.get("cancelled"):
            return

        is_err = bool(err_msg and not reply_text)
        final_reply = vlm_warn_prefix + (reply_text or (f"dsh 返回错误：{err_msg}" if err_msg else "（dsh 已执行完成）"))
        reset_sid = is_err and any(k in err_msg.lower() for k in ("403", "not allowed", "model", "session"))
        self._finish_job(
            scope,
            None if reset_sid else new_sid,
            final_reply,
            tools_used,
            state_changed,
            clear_session=reset_sid,
        )

    def _finish_job(
        self,
        scope: str,
        session_id: str | None,
        reply: str,
        tools_used: list[str],
        state_changed: bool,
        clear_session: bool = False,
    ) -> None:
        saved = self._load_scope(scope)
        msgs = list(saved.get("messages") or [])
        msgs.append(
            {
                "role": "assistant",
                "content": reply,
                "tools_used": tools_used,
                "ts": datetime.now().strftime("%H:%M:%S"),
            }
        )
        saved["messages"] = msgs[-80:]
        saved["last_active_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if clear_session:
            saved["session_id"] = None
        elif session_id:
            saved["session_id"] = session_id
        if state_changed:
            saved["last_state_changed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._save_scope(scope, saved)
        if scope in self._live:
            self._live[scope]["running"] = False


CHAT_MANAGER = PersistentChatManager()
