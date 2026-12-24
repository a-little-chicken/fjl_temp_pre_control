"""APC 自动化运维 HTTP 路由与 DSH 原生流式桥接模块（从 portal_service.py 解耦）。

职责边界：
- 所有重训/拉数/中止/审批/锁模接口均为薄路由，直接调用 `automation/retrain_service.py`；
- 提供 `/api/portal/retrain/artifact/{run_id}/{filename}` 安全静态文件接口（严格校验文件名防目录穿越，用于预览 PK 四联图与 manifest.json）；
- 提供 `/api/portal/chat`（同步兼容）与 `/api/portal/chat/stream`（SSE 实时流式推送 `dsh --profile headless --json` 的 session / tool_call / tool_result / final 事件，彻底消除同步干等体验）。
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
import subprocess
import sys
import time
from typing import Any, AsyncIterator
import uuid

import requests

from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route
import yaml

logger = logging.getLogger("fjl_portal.retrain")

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_PORTAL_RETRAIN_HTML_PATH = _THIS_DIR / "portal_retrain.html"

for _cand_dir in (_REPO_ROOT / "automation", _THIS_DIR.parent / "automation"):
    if _cand_dir.is_dir() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

import retrain_service as svc
from retrain_store import get_runs_root, load_retrain_config

_ALLOWED_ARTIFACT_FILES = {
    "v10_acceptance_report.png": ("challenger_eval", "image/png"),
    "v10_acceptance_summary.json": ("challenger_eval", "application/json"),
    "manifest.json": ("release_bundle", "application/json"),
}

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


def _save_chat_image(data_url: str) -> tuple[str, Path, str]:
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


def _analyze_images_with_vlm(data_urls: list[str], user_prompt: str) -> str:
    """调用 61 集群视觉模型 (Qwen3.8-27B-FP8) 解析用户上传的截图/图表，供 dsh 综合决策与调用工具。"""
    api_key = _read_dsh_api_key()
    if not api_key or not data_urls:
        return ""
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
            return str(msg).strip()
        logger.warning("视觉模型解析返回 HTTP %s: %s", resp.status_code, resp.text[:200])
    except Exception as exc:
        logger.warning("视觉模型解析异常: %s", exc)
    return ""


class PersistentChatManager:
    """服务端托管的持久化 AI 助手会话与异步任务管理器。

    设计目的：
    - 用户在 dsh 左侧切走页面（销毁 iframe）或刷新浏览器后重新进入时，
      正在后台执行的 dsh 任务不会中断，且前端可立刻从服务端拉回实时工具进度、已耗时与最终回复。
    """

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._live: dict[str, dict[str, Any]] = {}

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
        task = self._tasks.pop(scope, None)
        if task and not task.done():
            task.cancel()
        self._live.pop(scope, None)
        self._save_scope(scope, {"scope": scope, "session_id": None, "messages": []})
        return {"ok": True, "scope": scope}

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
                url, path, clean_du = _save_chat_image(raw_img)
                image_urls.append(url)
                image_paths.append(str(path))
                clean_data_urls.append(clean_du)

        saved = self._load_scope(scope)
        sid = session_id or saved.get("session_id")
        msgs = list(saved.get("messages") or [])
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
        self._save_scope(scope, saved)

        job_id = f"job-{uuid.uuid4().hex[:10]}"
        live_state: dict[str, Any] = {
            "job_id": job_id,
            "running": True,
            "started_at": datetime.now().strftime("%H:%M:%S"),
            "start_mono": time.monotonic(),
            "status_text": "正在解析上传的图片…" if clean_data_urls else "dsh 内核已启动，正在思考并调用工具…",
            "tools": [],  # [{"name": str, "phase": "call"|"done"}]
            "state_changed": False,
        }
        self._live[scope] = live_state
        self._tasks[scope] = asyncio.create_task(
            self._run_bg(scope, prompt, sid, live_state, clean_data_urls, image_paths)
        )
        return {"ok": True, "job_id": job_id, **self.get_status(scope)}

    async def _run_bg(
        self,
        scope: str,
        prompt: str,
        session_id: str | None,
        live: dict[str, Any],
        clean_data_urls: list[str] | None = None,
        image_paths: list[str] | None = None,
    ) -> None:
        if not _read_dsh_api_key():
            self._finish_job(scope, session_id, "未找到 QWEN61_API_KEY 凭据，请检查 sa-208 ~/.dsh/.credentials.yaml。", [], False)
            return

        effective_user_prompt = prompt or "请分析我上传的图片内容，并结合当前 APC 运维状态给出结论与建议。"
        if clean_data_urls:
            live["tools"].append({"name": "vision_analyze", "phase": "call"})
            live["status_text"] = "正在调用多模态视觉模型解析图片…"
            vlm_desc = await asyncio.to_thread(_analyze_images_with_vlm, clean_data_urls, effective_user_prompt)
            live["tools"][-1]["phase"] = "done"
            live["status_text"] = "图片解析完成，正在交由 dsh 综合处理…"
            paths_txt = ", ".join(image_paths or [])
            if vlm_desc:
                effective_user_prompt = (
                    f"{effective_user_prompt}\n\n"
                    f"[用户附带了 {len(clean_data_urls)} 张图片（已保存于 {paths_txt}），视觉模型解析内容如下]\n{vlm_desc}"
                )
            else:
                effective_user_prompt = (
                    f"{effective_user_prompt}\n\n"
                    f"[用户附带了 {len(clean_data_urls)} 张图片（已保存于 {paths_txt}），视觉解析暂不可用，请结合上下文响应]"
                )

        cmd, cwd, env = _build_dsh_headless_cmd(effective_user_prompt, session_id)
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=cwd,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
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
            try:
                proc.kill()
            except Exception:
                pass
            raise
        except Exception as exc:
            err_msg = f"dsh 执行异常：{exc}"

        is_err = bool(err_msg and not reply_text)
        final_reply = reply_text or (f"dsh 返回错误：{err_msg}" if err_msg else "（dsh 已执行完成）")
        # 若因旧会话绑定失效模型（如 403 / not allowed）报错，则自动重置 session_id 以便下次无缝新建会话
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
        if clear_session:
            saved["session_id"] = None
        elif session_id:
            saved["session_id"] = session_id
        if state_changed:
            saved["last_state_changed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._save_scope(scope, saved)
        if scope in self._live:
            self._live[scope]["running"] = False


_CHAT_MANAGER = PersistentChatManager()


def _read_dsh_api_key() -> str:
    """从环境或 `~/.dsh/.credentials.yaml` 安全读取 61 集群模型密钥（零明文入库）。"""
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


def _build_dsh_headless_cmd(prompt: str, session_id: str | None) -> tuple[list[str], str, dict[str, str]]:
    """构造调用真实 `dsh --profile headless --json` 的命令、工作目录与环境变量。"""
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.local/bin'}:/usr/local/bin:/usr/bin:/bin:" + env.get("PATH", "")
    api_key = _read_dsh_api_key()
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
    ]
    try:
        cfg_sites = (load_retrain_config().get("sites") or [])
        for s in cfg_sites:
            wd = str(s.get("work_dir") or "").strip()
            if wd and wd not in extra_dirs:
                extra_dirs.append(wd)
    except Exception:
        pass
    for extra_dir in extra_dirs:
        if Path(extra_dir).is_dir():
            cmd.extend(["--add-dir", extra_dir])
    if session_id:
        cmd.extend(["--session-id", session_id])
        effective_prompt = (
            "[执行约束：触发拉数或重训必须直接调用异步 MCP 工具 fjl_trigger_retrain / fjl_pull_incremental 并立即回复 run_id，严禁在 bash 中同步运行 retrain_runner.py 或 pull_and_curate_5s.py 阻塞对话]\n"
            + prompt
        )
    else:
        effective_prompt = (
            "[执行约束：触发拉数或重训必须直接调用异步 MCP 工具 fjl_trigger_retrain / fjl_pull_incremental 并立即回复 run_id，严禁在 bash 中同步运行 retrain_runner.py 或 pull_and_curate_5s.py 阻塞对话]\n"
            + prompt
        )
    cmd.append(effective_prompt)
    return cmd, cwd, env


def run_dsh_headless_chat(prompt: str, session_id: str | None = None) -> dict[str, Any]:
    """同步调用真实 `dsh --profile headless --json`（兼容非流式调用方）。"""
    if not _read_dsh_api_key():
        return {
            "ok": False,
            "reply": "未找到 QWEN61_API_KEY 凭据，请检查 sa-208 ~/.dsh/.credentials.yaml。",
            "tools_used": [],
            "state_changed": False,
            "session_id": session_id,
        }

    cmd, cwd, env = _build_dsh_headless_cmd(prompt, session_id)
    try:
        proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, timeout=180)
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "reply": "dsh 执行超时 (>180s)，如后台重训已启动请刷新看板查看进度。",
            "tools_used": [],
            "state_changed": True,
            "session_id": session_id,
        }
    except FileNotFoundError:
        return {
            "ok": False,
            "reply": "未找到 dsh 可执行文件，请确认 sa-208 已安装 @deepseek-ai/dsh。",
            "tools_used": [],
            "state_changed": False,
            "session_id": session_id,
        }

    new_sid = session_id
    reply_text = ""
    tools_used: list[str] = []
    state_changed = False
    err_msg = ""

    for raw_line in proc.stdout.splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            ev = json.loads(raw_line)
        except Exception:
            continue
        etype = ev.get("type")
        if etype == "session" and ev.get("sessionId"):
            new_sid = str(ev["sessionId"])
        elif etype == "tool_call":
            tname = str(ev.get("tool") or "")
            if tname:
                tools_used.append(tname.split("__")[-1])
                if any(k in tname for k in _STATE_CHANGING_TOOL_HINTS):
                    state_changed = True
        elif etype == "final":
            if ev.get("sessionId"):
                new_sid = str(ev["sessionId"])
            reply_text = str(ev.get("text") or "")
            reason = ev.get("reason") or {}
            if isinstance(reason, dict) and reason.get("kind") == "error":
                err_obj = reason.get("error") or {}
                err_msg = str(err_obj.get("message") or err_obj or "dsh 执行失败")

    if err_msg and not reply_text:
        return {
            "ok": False,
            "engine": "dsh-headless",
            "session_id": new_sid,
            "reply": f"dsh 返回错误：{err_msg}",
            "tools_used": tools_used,
            "state_changed": state_changed,
        }
    if not reply_text and proc.returncode != 0:
        return {
            "ok": False,
            "engine": "dsh-headless",
            "session_id": new_sid,
            "reply": f"dsh 退出码 {proc.returncode}: {(proc.stderr or '')[:300]}",
            "tools_used": tools_used,
            "state_changed": state_changed,
        }
    return {
        "ok": True,
        "engine": "dsh-headless",
        "session_id": new_sid,
        "reply": reply_text or "（dsh 已执行完成，无文本输出）",
        "tools_used": tools_used,
        "state_changed": state_changed,
    }


def _sse_line(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _stream_dsh_headless_sse(prompt: str, session_id: str | None) -> AsyncIterator[str]:
    """异步逐行读取 `dsh --profile headless --json` 标准输出并实时转为 SSE 事件流。"""
    if not _read_dsh_api_key():
        yield _sse_line("error", {"reply": "未找到 QWEN61_API_KEY 凭据，请检查 sa-208 ~/.dsh/.credentials.yaml。"})
        return

    cmd, cwd, env = _build_dsh_headless_cmd(prompt, session_id)
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        yield _sse_line("error", {"reply": "未找到 dsh 可执行文件，请确认 sa-208 已安装 @deepseek-ai/dsh。"})
        return

    new_sid = session_id
    tools_used: list[str] = []
    last_tool = "tool"
    state_changed = False
    got_final = False

    assert proc.stdout is not None
    try:
        total_deadline = asyncio.get_running_loop().time() + 300.0
        while True:
            rem = total_deadline - asyncio.get_running_loop().time()
            if rem <= 0:
                raise asyncio.TimeoutError()
            try:
                raw_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=min(15.0, rem))
            except asyncio.TimeoutError:
                # 每 15s 发送心跳，防止浏览器/代理断开长连接并让前端更新耗时提示
                yield _sse_line("ping", {"session_id": new_sid, "last_tool": last_tool})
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
                yield _sse_line("session", {"session_id": new_sid})
            elif etype == "tool_call":
                tname = str(ev.get("tool") or "")
                short_name = tname.split("__")[-1] if tname else "tool"
                last_tool = short_name
                tools_used.append(short_name)
                if any(k in tname for k in _STATE_CHANGING_TOOL_HINTS):
                    state_changed = True
                yield _sse_line("tool", {"tool": short_name, "phase": "call"})
            elif etype == "tool_result":
                tname = str(ev.get("tool") or "")
                short_name = tname.split("__")[-1] if tname else last_tool
                yield _sse_line("tool", {"tool": short_name, "phase": "done"})
            elif etype == "final":
                got_final = True
                if ev.get("sessionId"):
                    new_sid = str(ev["sessionId"])
                reply_text = str(ev.get("text") or "")
                reason = ev.get("reason") or {}
                err_msg = ""
                if isinstance(reason, dict) and reason.get("kind") == "error":
                    err_obj = reason.get("error") or {}
                    err_msg = str(err_obj.get("message") or err_obj or "dsh 执行失败")
                yield _sse_line(
                    "final",
                    {
                        "ok": not (err_msg and not reply_text),
                        "engine": "dsh-headless",
                        "session_id": new_sid,
                        "reply": reply_text or (f"dsh 返回错误：{err_msg}" if err_msg else "（dsh 已执行完成）"),
                        "tools_used": tools_used,
                        "state_changed": state_changed,
                    },
                )
        await proc.wait()
        if not got_final:
            stderr_txt = ""
            if proc.stderr is not None:
                stderr_txt = (await proc.stderr.read()).decode("utf-8", errors="ignore")[:300]
            yield _sse_line(
                "final",
                {
                    "ok": proc.returncode == 0,
                    "engine": "dsh-headless",
                    "session_id": new_sid,
                    "reply": stderr_txt or f"dsh 进程结束（rc={proc.returncode}）",
                    "tools_used": tools_used,
                    "state_changed": state_changed,
                },
            )
    except asyncio.TimeoutError:
        proc.kill()
        yield _sse_line(
            "final",
            {
                "ok": False,
                "engine": "dsh-headless",
                "session_id": new_sid,
                "reply": "dsh 执行超时 (>180s)，如后台任务已启动请刷新看板查看进度。",
                "tools_used": tools_used,
                "state_changed": True,
            },
        )


def build_retrain_routes() -> list[Route]:
    """构建 APC 自动化运维与 DSH 助手相关 Starlette 路由集合，供 `portal_service.py` 挂载。"""

    async def retrain_page(_request: Request) -> HTMLResponse:
        return HTMLResponse(content=_PORTAL_RETRAIN_HTML_PATH.read_text(encoding="utf-8"))

    async def retrain_overview_api(_request: Request) -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(svc.get_overview))

    async def retrain_trigger_api(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "detail": "请求体必须为合法 JSON"}, status_code=400)
        site_id = str(body.get("site_id") or "").strip()
        action = str(body.get("action") or "retrain").strip()
        try:
            if action == "pull":
                res = await asyncio.to_thread(svc.trigger_pull_only, site_id)
            elif action == "release":
                res = await asyncio.to_thread(svc.trigger_release_build, site_id)
            else:
                mode = str(body.get("mode") or "full")
                allow_stale = bool(body.get("allow_stale_data", False))
                res = await asyncio.to_thread(svc.trigger_retrain, site_id, mode, allow_stale)
        except ValueError as exc:
            return JSONResponse({"ok": False, "detail": str(exc)}, status_code=400)
        return JSONResponse(res, status_code=200 if res.get("ok") else 409)

    async def retrain_cancel_api(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "detail": "请求体必须为合法 JSON"}, status_code=400)
        site_id = str(body.get("site_id") or "").strip()
        reason = str(body.get("reason") or "看板人工中止").strip()
        try:
            res = await asyncio.to_thread(svc.cancel_run, site_id, reason)
        except ValueError as exc:
            return JSONResponse({"ok": False, "detail": str(exc)}, status_code=404)
        return JSONResponse(res, status_code=200 if res.get("ok") else 409)

    async def retrain_decision_api(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"detail": "请求体必须为合法 JSON"}, status_code=400)
        site_id = str(body.get("site_id") or "").strip()
        action = str(body.get("action") or "").strip()
        reason = str(body.get("reason") or "看板人工确认").strip()
        operator = str(body.get("operator") or "portal_ui").strip()
        auto_release = bool(body.get("auto_build_release", False))
        try:
            res = await asyncio.to_thread(
                svc.record_review_decision, site_id, action, reason, operator, auto_release
            )
        except ValueError as exc:
            code = 404 if "未知子公司" in str(exc) else 400
            return JSONResponse({"detail": str(exc)}, status_code=code)
        return JSONResponse(res)

    async def retrain_log_api(request: Request) -> JSONResponse:
        site_id = request.path_params["site_id"]
        tail_lines = int(request.query_params.get("tail") or 80)
        try:
            res = await asyncio.to_thread(svc.get_run_log, site_id, tail_lines)
        except ValueError as exc:
            return JSONResponse({"ok": False, "detail": str(exc)}, status_code=404)
        return JSONResponse(res)

    async def retrain_artifact_api(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        filename = request.path_params["filename"]
        if "/" in run_id or ".." in run_id or filename not in _ALLOWED_ARTIFACT_FILES:
            return JSONResponse({"detail": "非法的产物路径"}, status_code=400)
        subdir, media_type = _ALLOWED_ARTIFACT_FILES[filename]
        runs_root = get_runs_root(load_retrain_config())
        target = runs_root / run_id / subdir / filename
        if not target.is_file():
            return JSONResponse({"detail": "产物文件尚未生成"}, status_code=404)
        return FileResponse(str(target), media_type=media_type)

    async def portal_chat_api(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "reply": "请求体必须为合法 JSON"}, status_code=400)
        prompt = str(body.get("prompt") or "").strip()
        session_id = str(body.get("session_id") or "").strip() or None
        if not prompt:
            msgs = body.get("messages") or []
            if isinstance(msgs, list) and msgs:
                prompt = str((msgs[-1] or {}).get("content") or "").strip()
        if not prompt:
            return JSONResponse({"ok": False, "reply": "prompt 不能为空"}, status_code=400)
        result = await asyncio.to_thread(run_dsh_headless_chat, prompt, session_id)
        return JSONResponse(result, status_code=200 if result.get("ok") else 502)

    async def portal_chat_stream_api(request: Request) -> Response:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "reply": "请求体必须为合法 JSON"}, status_code=400)
        prompt = str(body.get("prompt") or "").strip()
        session_id = str(body.get("session_id") or "").strip() or None
        if not prompt:
            return JSONResponse({"ok": False, "reply": "prompt 不能为空"}, status_code=400)
        return StreamingResponse(
            _stream_dsh_headless_sse(prompt, session_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def portal_chat_start_api(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "detail": "请求体必须为合法 JSON"}, status_code=400)
        scope = str(body.get("scope") or "brief").strip() or "brief"
        prompt = str(body.get("prompt") or "").strip()
        session_id = str(body.get("session_id") or "").strip() or None
        images = body.get("images") if isinstance(body.get("images"), list) else []
        if not prompt and not images:
            return JSONResponse({"ok": False, "detail": "prompt 和图片不能同时为空"}, status_code=400)
        try:
            res = _CHAT_MANAGER.start_job(scope, prompt, session_id, images=images)
        except ValueError as exc:
            return JSONResponse({"ok": False, "detail": str(exc)}, status_code=400)
        return JSONResponse(res)

    async def portal_chat_image_api(request: Request) -> Response:
        fname = str(request.path_params.get("filename") or "")
        if "/" in fname or ".." in fname or not re.match(r"^img_[0-9_]+_[a-f0-9]+\.(png|jpg|webp|gif)$", fname):
            return JSONResponse({"detail": "非法图片文件名"}, status_code=400)
        runs_root = get_runs_root(load_retrain_config())
        target = runs_root / "chat_uploads" / fname
        if not target.is_file():
            return JSONResponse({"detail": "图片不存在"}, status_code=404)
        ext = target.suffix.lstrip(".").lower()
        return FileResponse(str(target), media_type=_IMAGE_MIME.get(ext, "application/octet-stream"))

    async def portal_chat_status_api(request: Request) -> JSONResponse:
        scope = str(request.path_params.get("scope") or "brief").strip() or "brief"
        return JSONResponse(_CHAT_MANAGER.get_status(scope))

    async def portal_chat_clear_api(request: Request) -> JSONResponse:
        scope = str(request.path_params.get("scope") or "brief").strip() or "brief"
        return JSONResponse(_CHAT_MANAGER.clear_scope(scope))

    async def portal_chat_active_api(_request: Request) -> JSONResponse:
        return JSONResponse({"active_scopes": _CHAT_MANAGER.get_active_scopes()})

    return [
        Route("/retrain", retrain_page, methods=["GET"]),
        Route("/retrain/", retrain_page, methods=["GET"]),
        Route("/api/portal/retrain", retrain_overview_api, methods=["GET"]),
        Route("/api/portal/retrain/trigger", retrain_trigger_api, methods=["POST"]),
        Route("/api/portal/retrain/cancel", retrain_cancel_api, methods=["POST"]),
        Route("/api/portal/retrain/decision", retrain_decision_api, methods=["POST"]),
        Route("/api/portal/retrain/log/{site_id}", retrain_log_api, methods=["GET"]),
        Route("/api/portal/retrain/artifact/{run_id}/{filename}", retrain_artifact_api, methods=["GET"]),
        Route("/api/portal/chat", portal_chat_api, methods=["POST"]),
        Route("/api/portal/chat/stream", portal_chat_stream_api, methods=["POST"]),
        Route("/api/portal/chat/start", portal_chat_start_api, methods=["POST"]),
        Route("/api/portal/chat/image/{filename}", portal_chat_image_api, methods=["GET"]),
        Route("/api/portal/chat/status/{scope}", portal_chat_status_api, methods=["GET"]),
        Route("/api/portal/chat/clear/{scope}", portal_chat_clear_api, methods=["POST"]),
        Route("/api/portal/chat/active", portal_chat_active_api, methods=["GET"]),
    ]
