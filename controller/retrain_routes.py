"""APC 自动化运维 HTTP 路由（纯薄适配器）。

职责边界：
- 所有重训/拉数/中止/审批/锁模接口直接调用 `automation/retrain_service.py`；
- 所有 AI 副驾会话、实时状态注入、TTL 轮换与中止生成均收敛在 `automation/chat_hub.py`；
- 提供 `/api/portal/retrain/artifact/{run_id}/{filename}` 安全静态文件接口（防目录穿越）；
- 提供 `/api/portal/mlflow/runs/{site_id}` 轻量只读实验查询接口。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import re
import sys

from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Route

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_PORTAL_RETRAIN_HTML_PATH = _THIS_DIR / "portal_retrain.html"

for _cand_dir in (_REPO_ROOT / "automation", _THIS_DIR.parent / "automation"):
    if _cand_dir.is_dir() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

from chat_hub import CHAT_MANAGER, _IMAGE_MIME
from mlflow_bridge import MLflowBridge
from ops_db import OpsDB
import retrain_service as svc
from retrain_store import get_runs_root, load_retrain_config

_ALLOWED_ARTIFACT_FILES = {
    "v10_acceptance_report.png": ("challenger_eval", "image/png"),
    "v10_acceptance_summary.json": ("challenger_eval", "application/json"),
    "manifest.json": ("release_bundle", "application/json"),
}


def build_retrain_routes() -> list[Route]:
    """构建 APC 自动化运维、MLflow 查询与 AI 副驾 Starlette 路由集合。"""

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

    async def mlflow_runs_api(request: Request) -> JSONResponse:
        site_id = str(request.path_params["site_id"]).strip()
        limit = max(1, min(50, int(request.query_params.get("limit") or 10)))
        bridge = MLflowBridge(timeout_s=3.0)
        runs = await asyncio.to_thread(bridge.search_runs, f"fjl/{site_id}", limit)
        reg = await asyncio.to_thread(bridge.get_site_registry_summary, site_id)
        return JSONResponse({"ok": True, "site_id": site_id, "registry": reg, "runs": runs})

    async def ops_jobs_api(request: Request) -> JSONResponse:
        site_id = str(request.query_params.get("site_id") or "").strip() or None
        limit = max(1, min(100, int(request.query_params.get("limit") or 30)))
        jobs = await asyncio.to_thread(lambda: OpsDB().list_jobs(site_id=site_id, limit=limit))
        return JSONResponse({"ok": True, "jobs": jobs})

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
            res = CHAT_MANAGER.start_job(scope, prompt, session_id, images=images)
        except ValueError as exc:
            return JSONResponse({"ok": False, "detail": str(exc)}, status_code=400)
        return JSONResponse(res)

    async def portal_chat_cancel_api(request: Request) -> JSONResponse:
        scope = str(request.path_params.get("scope") or "brief").strip() or "brief"
        res = CHAT_MANAGER.cancel_job(scope)
        return JSONResponse(res, status_code=200 if res.get("ok") else 409)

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
        return JSONResponse(CHAT_MANAGER.get_status(scope))

    async def portal_chat_clear_api(request: Request) -> JSONResponse:
        scope = str(request.path_params.get("scope") or "brief").strip() or "brief"
        return JSONResponse(CHAT_MANAGER.clear_scope(scope))

    async def portal_chat_active_api(_request: Request) -> JSONResponse:
        return JSONResponse({"active_scopes": CHAT_MANAGER.get_active_scopes()})

    return [
        Route("/retrain/", retrain_page, methods=["GET"]),
        Route("/retrain", retrain_page, methods=["GET"]),
        Route("/api/portal/retrain", retrain_overview_api, methods=["GET"]),
        Route("/api/portal/retrain/trigger", retrain_trigger_api, methods=["POST"]),
        Route("/api/portal/retrain/cancel", retrain_cancel_api, methods=["POST"]),
        Route("/api/portal/retrain/decision", retrain_decision_api, methods=["POST"]),
        Route("/api/portal/retrain/log/{site_id}", retrain_log_api, methods=["GET"]),
        Route("/api/portal/retrain/artifact/{run_id}/{filename}", retrain_artifact_api, methods=["GET"]),
        Route("/api/portal/mlflow/runs/{site_id}", mlflow_runs_api, methods=["GET"]),
        Route("/api/portal/ops/jobs", ops_jobs_api, methods=["GET"]),
        Route("/api/portal/chat/start", portal_chat_start_api, methods=["POST"]),
        Route("/api/portal/chat/cancel/{scope}", portal_chat_cancel_api, methods=["POST"]),
        Route("/api/portal/chat/status/{scope}", portal_chat_status_api, methods=["GET"]),
        Route("/api/portal/chat/clear/{scope}", portal_chat_clear_api, methods=["POST"]),
        Route("/api/portal/chat/active", portal_chat_active_api, methods=["GET"]),
        Route("/api/portal/chat/image/{filename}", portal_chat_image_api, methods=["GET"]),
    ]
