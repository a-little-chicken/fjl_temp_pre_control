"""分解炉尾煤预测控制多厂统一聚合看板服务（轻量 HTTP 网关 + 反向代理）。

功能定位：
- 对外提供统一入口 `/`（多厂总览页）与 `/api/portal/overview`（并发聚合各厂实时状态）；
- 点击任意子公司即可下钻至 `/sites/{site_id}/`，原样透传目标厂自己的 `dashboard.html`
  （自动兼容 V9 / V10.1 / V10.2 等不同前端版本），仅在服务端内存重写 `/v1/` API 前缀并注入
  顶部快速切换导航条，对各厂线上 `:8091` 服务零改动、零重启；
- 安全红线：仅放行监控只读接口与受 `allow_tuning` 控制的调参接口，严格拒绝代理 `POST /v1/control`，
  确保聚合看板绝不会误触发写控制或推进现场 IMC 状态。

运行方式：
    python3 -m controller.portal_service --config controller/portal_config.yaml
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
import html as html_lib
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any

import requests
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route
import uvicorn
import yaml

logger = logging.getLogger("fjl_portal")

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "portal_config.yaml"
_PORTAL_HTML_PATH = Path(__file__).resolve().parent / "portal.html"
_PORTAL_PARAMS_HTML_PATH = Path(__file__).resolve().parent / "portal_params.html"
_PORTAL_THEME_CSS_PATH = Path(__file__).resolve().parent / "portal_theme.css"
_REPO_ROOT = Path(__file__).resolve().parent.parent

# 引入解耦后的 APC 自动化运维路由（兼容直接脚本运行与 python -m 两种方式）
import sys as _sys
if str(Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrain_routes import build_retrain_routes as _build_retrain_routes

# 参数矩阵展示分组与物理含义元数据（集中维护，用于统一呈现与红线审计）
_PARAM_SCHEMA: list[tuple[str, str, list[tuple[str, str, str, str]]]] = [
    (
        "model",
        "模型与采集口径",
        [
            ("service.model_arch", "模型架构", "-", "v10_compact 为 V10.1/V10.2 TCN 燃烧动力学模型；缺省为老版 V9"),
            ("service.model_checkpoint", "权重版本", "-", "当前配置加载的模型 checkpoint 路径"),
            ("service.poll_seconds", "采集周期", "s", "后台轮询 IIoT 实时点位的采样间隔"),
            ("service.control_step_seconds", "控制周期", "s", "与现场 APC 调用 /v1/control 对齐的控制步长"),
            ("service.model_step_seconds", "模型步长", "s", "推理窗口内部离散步长（240 步 × 15s = 60min）"),
            ("service.mv_limit_scale", "限幅倍率", "×", "单秤限幅双秤求和厂需设 2.0；总量限幅厂为 1.0"),
        ],
    ),
    (
        "horizon",
        "时域与控制窗（红线核心）",
        [
            ("default_mpc.mode", "控制模式", "-", "scenario 为 K=5 多情景鲁棒 MPC"),
            ("default_mpc.pred_horizon", "展示视野", "步", "完整 15min 预测展示步数（60 步 × 15s）"),
            ("default_mpc.pred_start_s", "死区屏蔽 N1", "s", "DMC 最小预测时域，一般对齐该厂辨识纯滞后 θ"),
            ("default_mpc.pred_end_s", "优化终点 N2", "s", "红线要求固定 600s (10min)，严禁拉长至 900s"),
            ("default_mpc.move_block_seconds", "控制时域分段", "s", "红线要求总长 90~100s（5s 厂 [5,15,30,40]；10s 厂 [10,20,30,40]）"),
            ("default_mpc.dmv_max", "单拍速率上限", "t/h", "缺省单拍 |dmv| 上限（实际以 APC 传入为准）"),
            ("default_mpc.dmv_deadband", "防抖死区", "t/h", "安全走廊核心区内抑制微小抖动"),
            ("default_mpc.horizon_decay", "时域衰减率", "-", "优化窗内指数衰减权重（标准基线 0.030）"),
        ],
    ),
    (
        "damping",
        "阻尼与物理核锚点",
        [
            ("default_mpc.w_move", "速度阻尼 w_move", "-", "按优化窗动态矩阵能量比 ρ 换算（温和积极档 ≈ 2×75ρ）"),
            ("default_mpc.w_accel", "加速度阻尼 w_accel", "-", "抑制动作折返（温和积极档 ≈ 2×8ρ）"),
            ("default_mpc.adapt_move_damping", "自适应阻尼开关", "-", "随燃烧动力学动态矩阵增益实时归一化阻尼"),
            ("default_mpc.adapt_move_min_scale", "自适应下限", "×", "低温慢燃烧最小阻尼缩放系数"),
            ("default_mpc.adapt_move_max_scale", "自适应上限", "×", "高温快燃烧最大阻尼缩放系数"),
            ("default_mpc.adapt_ref_gain_c_per_tph", "参考增益 K_ref", "℃/(t/h)", "尾煤阶跃核静态增益锚点"),
            ("default_mpc.adapt_ref_tau_s", "参考惯性 τ_ref", "s", "尾煤阶跃核时间常数锚点"),
            ("default_mpc.adapt_ref_dead_s", "参考滞后 θ_ref", "s", "尾煤阶跃核纯滞后锚点"),
        ],
    ),
    (
        "corridor",
        "走廊权重与非对称保护",
        [
            ("default_mpc.sp", "默认设定值 SP", "℃", "APC 未传入时的缺省目标温度"),
            ("default_mpc.temp_low", "安全走廊下限", "℃", "防欠温/灭火下边界"),
            ("default_mpc.temp_high", "安全走廊上限", "℃", "防超温结皮上边界"),
            ("default_mpc.mv_low", "默认尾煤下限", "t/h", "APC 未传入时的兜底最小煤量"),
            ("default_mpc.mv_high", "默认尾煤上限", "t/h", "APC 未传入时的兜底最大煤量"),
            ("default_mpc.w_track", "跟踪权重 w_track", "-", "对设定值 SP 的软跟踪权重"),
            ("default_mpc.w_low", "欠温权重 w_low", "-", "低于下限惩罚权重（防灭火优先）"),
            ("default_mpc.w_high", "超温权重 w_high", "-", "高于上限惩罚权重"),
            ("default_mpc.over_huber_delta_c", "超温 Huber 截断", "℃", "截断极端高温尖峰平方爆炸"),
            ("default_mpc.under_huber_delta_c", "欠温 Huber 截断", "℃", "截断极端外推低谷劫持 CVaR"),
            ("default_mpc.risk_beta", "CVaR 温度系数", "-", "平滑控制尾部风险剧本权重"),
            ("default_mpc.risk_weight", "CVaR 风险权重", "-", "多情景风险厌恶比重"),
            ("default_mpc.mean_zone_weight", "期望走廊护栏", "-", "禁止为防小概率超温把主流预期砸穿下限"),
        ],
    ),
    (
        "imc",
        "IMC 滤波与鲁棒增益",
        [
            ("default_mpc.pred_filter_alpha", "IMC 滤波基值", "-", "小偏差下强滤波抑制 5s 相移抖动"),
            ("default_mpc.pred_filter_alpha_max", "IMC 滤波上限", "-", "大热浪突袭时抬升滤波加速响应"),
            ("default_mpc.imc_innov_low_c", "创新低门限", "℃", "创新差 ≤ 该值时保持基值强滤波"),
            ("default_mpc.imc_innov_high_c", "创新高门限", "℃", "创新差 ≥ 该值时拉满至上限"),
            ("default_mpc.robust_gain_scales", "鲁棒增益倍数", "-", "多增益鲁棒情景缩放系数"),
            ("default_mpc.robust_gain_weights", "鲁棒增益权重", "-", "多增益情景加权比例"),
        ],
    ),
]


def _get_nested(data: dict[str, Any], dotted_key: str) -> Any:
    """按点分隔路径读取字典嵌套值，缺失返回 None。"""
    cur: Any = data
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _resolve_site_config_path(site: SiteConfig) -> Path | None:
    """定位子公司对应的 YAML 配置文件（兼容仓库目录与 sa-208 精简部署目录）。"""
    if not site.config_file:
        return None
    name = Path(site.config_file).name
    candidates = [
        _REPO_ROOT / site.config_file,
        Path(__file__).resolve().parent / name,
        Path(__file__).resolve().parent / "configs" / name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _evaluate_site_checks(raw_cfg: dict[str, Any], site: SiteConfig) -> list[dict[str, str]]:
    """按项目红线对单厂配置做自动化合规体检。"""
    checks: list[dict[str, str]] = []
    pred_end = _safe_float(_get_nested(raw_cfg, "default_mpc.pred_end_s"))
    if pred_end is not None and pred_end > 600.0:
        checks.append({"level": "err", "msg": f"优化终点 N2={pred_end:.0f}s > 600s 红线"})
    else:
        checks.append({"level": "ok", "msg": f"N2={pred_end:.0f}s 合规" if pred_end else "N2 未设置"})

    blocks = _get_nested(raw_cfg, "default_mpc.move_block_seconds")
    if isinstance(blocks, list) and blocks:
        total_m = sum(float(x) for x in blocks)
        if total_m > 120.0:
            checks.append({"level": "err", "msg": f"控制时域总长 {total_m:.0f}s 超出短窗红线"})
        else:
            checks.append({"level": "ok", "msg": f"控制时域 {total_m:.0f}s 合规"})

    arch = _get_nested(raw_cfg, "service.model_arch")
    if not arch or str(arch).lower() != "v10_compact":
        checks.append({"level": "warn", "msg": f"当前架构 {arch or 'V9'}，可按 SOP 升级 V10.1"})

    adapt = _get_nested(raw_cfg, "default_mpc.adapt_move_damping")
    if not adapt:
        checks.append({"level": "warn", "msg": "未开启自适应阻尼 (adapt_move_damping)"})

    if site.id != "xingye" and _get_nested(raw_cfg, "default_mpc.w_move") == 75.0:
        checks.append({"level": "warn", "msg": "w_move=75.0 与兴业默认值相同，请核实能量比"})

    return checks


def build_params_matrix(config: PortalConfig) -> dict[str, Any]:
    """解析所有已注册子公司 YAML 配置，生成多厂参数对比矩阵与红线体检结果。"""
    site_configs: dict[str, dict[str, Any]] = {}
    site_meta: list[dict[str, Any]] = []

    for site in config.sites:
        cfg_path = _resolve_site_config_path(site)
        raw: dict[str, Any] = {}
        loaded = False
        if cfg_path is not None:
            try:
                raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                loaded = True
            except Exception as exc:
                logger.warning("读取子公司配置失败 (%s): %s", cfg_path, exc)
        site_configs[site.id] = raw
        checks = _evaluate_site_checks(raw, site) if loaded else [{"level": "warn", "msg": "未找到本地 YAML 快照"}]
        err_cnt = sum(1 for c in checks if c["level"] == "err")
        warn_cnt = sum(1 for c in checks if c["level"] == "warn")
        site_meta.append(
            {
                "id": site.id,
                "name": site.name,
                "full_name": site.full_name,
                "base_url": site.base_url,
                "drill_url": f"/drill/{site.id}/",
                "proxy_drill_url": f"/sites/{site.id}/",
                "config_file": site.config_file,
                "config_loaded": loaded,
                "model_version_hint": site.model_version_hint,
                "o2_mode_hint": site.o2_mode_hint,
                "scale_note": site.scale_note,
                "checks": checks,
                "health_level": "err" if err_cnt > 0 else ("warn" if warn_cnt > 0 else "ok"),
            }
        )

    groups_out: list[dict[str, Any]] = []
    total_params = 0
    diff_params = 0

    for group_id, group_title, fields in _PARAM_SCHEMA:
        rows: list[dict[str, Any]] = []
        for key, label, unit, desc in fields:
            total_params += 1
            values: dict[str, Any] = {}
            norm_set: set[str] = set()
            for site in config.sites:
                val = _get_nested(site_configs[site.id], key)
                # 兜底默认值：仅针对部分隐式字段标注
                if val is None and key == "service.mv_limit_scale" and site_configs[site.id]:
                    val = 1.0
                values[site.id] = val
                # 仅将已成功加载本地 YAML 快照的厂纳入跨厂差异集合，防止缺配置厂导致 100% 误报标黄
                if site_configs[site.id]:
                    norm_set.add(str(val))
            has_diff = len(norm_set) > 1
            if has_diff:
                diff_params += 1
            # 基准值优先取兴业（或第一家），供前端高亮偏差
            ref_val = values.get("xingye") if "xingye" in values else values.get(config.sites[0].id) if config.sites else None
            rows.append(
                {
                    "key": key,
                    "label": label,
                    "unit": unit,
                    "desc": desc,
                    "has_diff": has_diff,
                    "ref_value": ref_val,
                    "values": values,
                }
            )
        groups_out.append({"id": group_id, "title": group_title, "rows": rows})

    return {
        "title": config.title,
        "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "fetch_mode": config.fetch_mode,
        "summary": {
            "site_count": len(config.sites),
            "config_loaded_count": sum(1 for s in site_meta if s["config_loaded"]),
            "total_params": total_params,
            "diff_params": diff_params,
            "warn_sites": sum(1 for s in site_meta if s["health_level"] != "ok"),
            "err_sites": sum(1 for s in site_meta if s["health_level"] == "err"),
        },
        "sites": site_meta,
        "groups": groups_out,
    }

# 允许从聚合页透传到子公司的 GET/POST 路径白名单（禁止 POST /v1/control）
_READ_PROXY_PATHS = {
    "health": "/health",
    "snapshot": "/v1/dashboard/snapshot",
    "step-response": "/v1/step-response",
    "mpc-weights": "/v1/mpc-weights",
}
_TUNING_POST_PATHS = {
    "step-response": "/v1/step-response",
    "mpc-weights": "/v1/mpc-weights",
}


@dataclass(frozen=True)
class SiteConfig:
    """单个子公司 8091 监控服务的注册元数据。"""

    id: str
    name: str
    full_name: str
    base_url: str
    model_version_hint: str = ""
    o2_mode_hint: str = ""
    control_step_s: float = 5.0
    scale_note: str = ""
    config_file: str = ""
    enabled: bool = True


@dataclass(frozen=True)
class PortalConfig:
    """聚合看板全局运行配置。"""

    title: str
    host: str
    port: int
    fetch_mode: str
    refresh_seconds: int
    upstream_timeout_s: float
    cache_ttl_s: float
    allow_tuning: bool
    sites: list[SiteConfig]


def load_portal_config(path: Path) -> PortalConfig:
    """从 YAML 文件加载聚合看板与子公司列表配置。"""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    p = raw.get("portal") or {}
    sites: list[SiteConfig] = []
    for item in raw.get("sites") or []:
        if not item.get("enabled", True):
            continue
        sites.append(
            SiteConfig(
                id=str(item["id"]).strip(),
                name=str(item["name"]).strip(),
                full_name=str(item.get("full_name") or item["name"]).strip(),
                base_url=str(item["base_url"]).rstrip("/"),
                model_version_hint=str(item.get("model_version_hint") or ""),
                o2_mode_hint=str(item.get("o2_mode_hint") or ""),
                control_step_s=float(item.get("control_step_s") or 5.0),
                scale_note=str(item.get("scale_note") or ""),
                config_file=str(item.get("config_file") or ""),
                enabled=bool(item.get("enabled", True)),
            )
        )
    return PortalConfig(
        title=str(p.get("title") or "分解炉尾煤预测控制 · 多厂总控看板"),
        host=str(p.get("host") or "0.0.0.0"),
        port=int(p.get("port") or 8091),
        fetch_mode=str(p.get("fetch_mode") or "direct").lower(),
        refresh_seconds=max(2, int(p.get("refresh_seconds") or 5)),
        upstream_timeout_s=max(0.5, float(p.get("upstream_timeout_s") or 3.0)),
        cache_ttl_s=max(0.0, float(p.get("cache_ttl_s") or 2.0)),
        allow_tuning=bool(p.get("allow_tuning", True)),
        sites=sites,
    )


def _safe_float(val: Any) -> float | None:
    """安全将数值字段转换为 float，缺失或非法值返回 None。"""
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _extract_sparkline(history: Any, max_points: int = 60) -> list[dict[str, float | None]]:
    """从单厂 snapshot.history 中抽样提取轻量 60min 迷你趋势点（温度 PV、SP 与尾煤 MV）。

    兼容不同版本 `history` 字段结构：
    - dict of lists（当前 V9/V10 标准）：`{"timestamps": [...], "decompose_temp": [...], ...}`
    - list of dicts（兼容回退）
    """
    if not history:
        return []

    temp_list: list[Any] = []
    sp_list: list[Any] = []
    mv_list: list[Any] = []

    if isinstance(history, dict):
        # 兼容当前 V9/V10 标准结构 history.series.* 及扁平结构 history.*
        src = history.get("series") if isinstance(history.get("series"), dict) else history
        temp_list = list(src.get("decompose_temp") or [])
        sp_list = list(src.get("decompose_temp_sp") or [])
        mv_list = list(src.get("feed_actual") or src.get("feed_set") or [])
    elif isinstance(history, list):
        for row in history:
            if not isinstance(row, dict):
                continue
            temp_list.append(row.get("decompose_temp"))
            sp_list.append(row.get("decompose_temp_sp"))
            mv_list.append(row.get("feed_actual") if row.get("feed_actual") is not None else row.get("feed_set"))
    else:
        return []

    n = len(temp_list)
    if n == 0:
        return []

    step = max(1, (n + max_points - 1) // max_points)
    indices = list(range(0, n, step))
    if indices[-1] != n - 1:
        indices.append(n - 1)

    points: list[dict[str, float | None]] = []
    for idx in indices:
        points.append(
            {
                "pv": _safe_float(temp_list[idx]),
                "sp": _safe_float(sp_list[idx]) if idx < len(sp_list) else None,
                "mv": _safe_float(mv_list[idx]) if idx < len(mv_list) else None,
            }
        )
    return points


def _classify_kiln_state(pv: float | None, sat_temp: float | None) -> str:
    """按项目通用工艺先验判定开窑运行态：decompose_temp > 800℃ 且 sat_temp > 800℃。"""
    if pv is None:
        return "unknown"
    if pv > 800.0 and (sat_temp is None or sat_temp > 800.0):
        return "running"
    return "shutdown"


def _rewrite_drilldown_html(
    raw_html: str,
    site: SiteConfig,
    all_sites: list[SiteConfig],
) -> str:
    """将单厂原版 dashboard.html 改写为可挂在 `/sites/{site_id}/` 下的内嵌下钻页面。

    仅改写两处：
    1. 将硬编码根路径 `fetch("/v1/...` 重定向至 `fetch("/sites/{site_id}/v1/...`；
    2. 在 `<body>` 起始处注入一条轻量聚合导航条，支持一键返回总览或无缝切换其他子公司。
    """
    prefix = f"/sites/{site.id}/v1/"
    rewritten = raw_html.replace('fetch("/v1/', f'fetch("{prefix}')
    rewritten = rewritten.replace("fetch('/v1/", f"fetch('{prefix}")

    # 导航条按钮 HTML（全部做 HTML 转义防止意外注入）
    tabs = []
    for s in all_sites:
        active_cls = " active" if s.id == site.id else ""
        tabs.append(
            f'<a class="fjl-portal-tab{active_cls}" href="/sites/{html_lib.escape(s.id)}/">'
            f'{html_lib.escape(s.name)}</a>'
        )
    nav_bar = (
        '<style>'
        '.fjl-portal-nav{position:sticky;top:0;z-index:9999;display:flex;flex-wrap:wrap;'
        'align-items:center;justify-content:space-between;gap:10px;padding:7px 14px;'
        'margin:-14px -18px 12px -18px;background:rgba(15,23,42,0.96);'
        'border-bottom:1px solid #334155;backdrop-filter:blur(8px);'
        'font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;'
        'font-size:12px;color:#e2e8f0;}'
        '.fjl-portal-left,.fjl-portal-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap;}'
        '.fjl-portal-back,.fjl-portal-tab,.fjl-portal-ext{display:inline-flex;align-items:center;'
        'padding:4px 10px;border-radius:6px;text-decoration:none;color:#e2e8f0;'
        'background:#1e293b;border:1px solid #334155;transition:border-color .15s,background .15s;}'
        '.fjl-portal-back:hover,.fjl-portal-tab:hover,.fjl-portal-ext:hover{border-color:#38bdf8;color:#fff;}'
        '.fjl-portal-tab.active{background:rgba(56,189,248,0.2);border-color:#38bdf8;color:#fff;font-weight:600;}'
        '.fjl-portal-meta{color:#94a3b8;font-size:11.5px;}'
        '</style>'
        '<div class="fjl-portal-nav">'
        '<div class="fjl-portal-left">'
        '<a class="fjl-portal-back" href="/">← 多厂总览</a>'
        '<span class="fjl-portal-meta">当前下钻：</span>'
        + "".join(tabs)
        + '</div>'
        '<div class="fjl-portal-right">'
        f'<span class="fjl-portal-meta">源地址 {html_lib.escape(site.base_url)}</span>'
        f'<a class="fjl-portal-ext" href="{html_lib.escape(site.base_url)}/" target="_blank" rel="noopener">新标签打开原站 ↗</a>'
        '</div>'
        '</div>'
    )

    body_idx = rewritten.lower().find("<body")
    if body_idx != -1:
        close_idx = rewritten.find(">", body_idx)
        if close_idx != -1:
            rewritten = rewritten[: close_idx + 1] + nav_bar + rewritten[close_idx + 1 :]
    else:
        rewritten = nav_bar + rewritten
    return rewritten


def _build_iframe_drilldown_html(site: SiteConfig, all_sites: list[SiteConfig]) -> str:
    """构建本地直连下钻外壳页：顶部多厂切换导航条 + 下方全屏 iframe 直连目标 RTO。

    优势：
    - 完全由用户浏览器本地直连各厂 8091，不依赖 sa-208 与现场 RTO 网络互通；
    - iframe 嵌入不受 CORS 跨域限制，原汁原味保留目标厂看板全部实时刷新与调参功能。
    """
    tabs = "".join(
        f'<a class="tab{" active" if s.id == site.id else ""}" href="/drill/{html_lib.escape(s.id)}/">'
        f'{html_lib.escape(s.name)}</a>'
        for s in all_sites
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html_lib.escape(site.full_name)} · 分解炉尾煤看板</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #0f172a;
    color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; }}
  .shell {{ display: flex; flex-direction: column; width: 100%; height: 100%; }}
  .nav {{ flex: 0 0 auto; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 7px 14px; background: #1e293b; border-bottom: 1px solid #334155; font-size: 12.5px; }}
  .left, .right {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .tab, .btn {{ display: inline-flex; align-items: center; padding: 4px 10px; border-radius: 6px;
    border: 1px solid #334155; background: #0f172a; color: #e2e8f0; text-decoration: none;
    cursor: pointer; font-size: 12px; transition: border-color .15s, background .15s; }}
  .tab:hover, .btn:hover {{ border-color: #38bdf8; color: #fff; }}
  .tab.active {{ background: rgba(56, 189, 248, 0.22); border-color: #38bdf8; color: #fff; font-weight: 600; }}
  .meta {{ color: #94a3b8; font-size: 11.5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  iframe {{ flex: 1 1 auto; width: 100%; border: 0; background: #0f172a; }}
</style>
</head>
<body>
  <div class="shell">
    <div class="nav">
      <div class="left">
        <a class="tab" href="/">← 多厂总览</a>
        <span style="color:#94a3b8;font-size:12px;">下钻（本地直连）：</span>
        {tabs}
      </div>
      <div class="right">
        <span class="meta">{html_lib.escape(site.base_url)}</span>
        <button class="btn" type="button" onclick="document.getElementById('siteFrame').src = document.getElementById('siteFrame').src;">刷新</button>
        <a class="btn" href="{html_lib.escape(site.base_url)}/" target="_blank" rel="noopener">新标签打开 ↗</a>
      </div>
    </div>
    <iframe id="siteFrame" src="{html_lib.escape(site.base_url)}/" title="{html_lib.escape(site.full_name)}"></iframe>
  </div>
</body>
</html>"""


def _build_offline_drilldown_html(site: SiteConfig, all_sites: list[SiteConfig], err_msg: str) -> str:
    """当目标子公司暂不可达时，返回风格一致的友好诊断页与重试按钮。"""
    tabs = "".join(
        f'<a class="tab{" active" if s.id == site.id else ""}" href="/sites/{html_lib.escape(s.id)}/">'
        f'{html_lib.escape(s.name)}</a>'
        for s in all_sites
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html_lib.escape(site.full_name)} · 暂不可达</title>
<style>
  body {{ margin:0; padding:0; background:#0f172a; color:#e2e8f0;
    font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; }}
  .nav {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px;
    padding:10px 18px; background:#1e293b; border-bottom:1px solid #334155; font-size:12.5px; }}
  .left {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
  .tab, .btn {{ padding:5px 11px; border-radius:6px; border:1px solid #334155; background:#0f172a;
    color:#e2e8f0; text-decoration:none; cursor:pointer; font-size:12.5px; }}
  .tab:hover, .btn:hover {{ border-color:#38bdf8; color:#fff; }}
  .tab.active {{ background:rgba(56,189,248,0.2); border-color:#38bdf8; font-weight:600; }}
  .card {{ max-width:680px; margin:72px auto; padding:28px 32px; background:#1e293b;
    border:1px solid rgba(239,68,68,0.45); border-radius:14px; box-shadow:0 16px 40px rgba(0,0,0,0.35); }}
  h1 {{ margin:0 0 10px; font-size:20px; color:#fca5a5; }}
  p {{ margin:8px 0; color:#cbd5e1; line-height:1.65; font-size:13.5px; }}
  code {{ background:#0f172a; border:1px solid #334155; padding:2px 6px; border-radius:5px; color:#7dd3fc; }}
  .actions {{ margin-top:20px; display:flex; gap:10px; flex-wrap:wrap; }}
  .primary {{ background:rgba(56,189,248,0.2); border-color:#38bdf8; color:#fff; }}
</style>
</head>
<body>
  <div class="nav">
    <div class="left">
      <a class="tab" href="/">← 多厂总览</a>
      {tabs}
    </div>
    <span style="color:#94a3b8;">{html_lib.escape(site.base_url)}</span>
  </div>
  <div class="card">
    <h1>{html_lib.escape(site.full_name)} 8091 看板暂不可达</h1>
    <p>主看板服务器（<code>sa-208</code>）当前无法连接到 <code>{html_lib.escape(site.base_url)}</code>。</p>
    <p>错误信息：<code>{html_lib.escape(err_msg)}</code></p>
    <p>排查建议：确认目标 RTO 的 <code>fjl_pre_controller</code> 服务在线，且 <code>sa-208</code> 至该厂 <code>8091</code> 端口的防火墙/路由或 SSH 转发已放通。</p>
    <div class="actions">
      <button class="btn primary" onclick="location.reload()">重新连接</button>
      <a class="btn" href="/">返回多厂总览</a>
      <a class="btn" href="{html_lib.escape(site.base_url)}/" target="_blank" rel="noopener">尝试浏览器直连原站 ↗</a>
    </div>
  </div>
</body>
</html>"""


class PortalGateway:
    """并发轮询各子公司 8091 只读接口并提供短缓存聚合视图的网关核心类。"""

    def __init__(self, config: PortalConfig) -> None:
        self.config = config
        self.sites_by_id: dict[str, SiteConfig] = {s.id: s for s in config.sites}
        self._executor = ThreadPoolExecutor(max_workers=max(4, len(config.sites)))
        self._cache_lock = threading.Lock()
        self._cached_overview: dict[str, Any] | None = None
        self._cached_at: float = 0.0

    def close(self) -> None:
        """关闭后台线程池资源。"""
        self._executor.shutdown(wait=False)

    def _fetch_one_site(self, site: SiteConfig) -> dict[str, Any]:
        """采集单个子公司的 `/v1/dashboard/snapshot` 并归一化为总览卡片结构。"""
        t0 = time.monotonic()
        url = f"{site.base_url}/v1/dashboard/snapshot"
        try:
            resp = requests.get(url, timeout=self.config.upstream_timeout_s)
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            if resp.status_code != 200:
                return self._error_card(site, f"HTTP {resp.status_code}", latency_ms)
            data = resp.json()
        except requests.Timeout:
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            return self._error_card(site, f"连接超时 (>{self.config.upstream_timeout_s:.1f}s)", latency_ms)
        except Exception as exc:
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            return self._error_card(site, str(exc)[:180], latency_ms)

        health = data.get("health") or {}
        latest = data.get("latest") or {}
        decision = data.get("decision") or {}
        forecast = decision.get("forecast") or {}

        pv = _safe_float(latest.get("decompose_temp"))
        sp = _safe_float(latest.get("decompose_temp_sp"))
        sat_temp = _safe_float(latest.get("sat_temp"))
        mv_actual = _safe_float(latest.get("feed_actual"))
        mv_set = _safe_float(latest.get("feed_set"))
        mv_target = _safe_float(decision.get("mv_target"))
        dmv = _safe_float(decision.get("dmv"))
        alt_fuel = _safe_float(latest.get("alt_fuel"))
        kiln_feed = _safe_float(latest.get("kiln_feed"))
        mv_low = _safe_float(latest.get("mv_low"))
        mv_high = _safe_float(latest.get("mv_high"))
        data_age_s = _safe_float(health.get("core_data_age_s"))
        if data_age_s is None:
            data_age_s = _safe_float(health.get("data_age_s"))

        ready = bool(health.get("ready"))
        stale = bool(decision.get("stale_warning")) or (data_age_s is not None and data_age_s > 30.0)
        kiln_state = _classify_kiln_state(pv, sat_temp)

        # 卡片主状态优先级：unreachable > error > stale > ready/warming
        if not ready:
            status = "warming"
        elif stale:
            status = "warn"
        else:
            status = "online"

        # 提取未来 15min 预测终值或极值区间（兼容不同版本 forecast 结构）
        pred_p50_end = None
        if isinstance(forecast, dict):
            p50_seq = forecast.get("p50") or forecast.get("median") or forecast.get("mean")
            if isinstance(p50_seq, list) and p50_seq:
                pred_p50_end = _safe_float(p50_seq[-1])

        return {
            "id": site.id,
            "name": site.name,
            "full_name": site.full_name,
            "base_url": site.base_url,
            "drill_url": f"/sites/{site.id}/",
            "status": status,
            "reachable": True,
            "ready": ready,
            "stale": stale,
            "kiln_state": kiln_state,
            "latency_ms": latency_ms,
            "error": None,
            "server_time": data.get("server_time"),
            "model_version": health.get("model_version") or site.model_version_hint,
            "model_arch": health.get("model_arch") or "v9",
            "o2_mode": health.get("o2_mode") or site.o2_mode_hint,
            "control_step_s": _safe_float(health.get("control_step_s")) or site.control_step_s,
            "scale_note": site.scale_note,
            "data_age_s": data_age_s,
            "buffer_len": health.get("buffer_len"),
            "required_len": health.get("required_len"),
            "poll_ok_count": health.get("poll_ok_count"),
            "poll_err_count": health.get("poll_err_count"),
            "metrics": {
                "pv": pv,
                "sp": sp,
                "err": round(pv - sp, 2) if (pv is not None and sp is not None) else None,
                "sat_temp": sat_temp,
                "mv_actual": mv_actual,
                "mv_set": mv_set,
                "mv_target": mv_target,
                "dmv": dmv,
                "mv_low": mv_low,
                "mv_high": mv_high,
                "alt_fuel": alt_fuel,
                "kiln_feed": kiln_feed,
                "pred_p50_end": pred_p50_end,
            },
            "sparkline": _extract_sparkline(data.get("history"), max_points=60),
        }

    def _error_card(self, site: SiteConfig, error_msg: str, latency_ms: float) -> dict[str, Any]:
        """构造子公司不可达或异常时的兜底卡片数据。"""
        return {
            "id": site.id,
            "name": site.name,
            "full_name": site.full_name,
            "base_url": site.base_url,
            "drill_url": f"/sites/{site.id}/",
            "status": "offline",
            "reachable": False,
            "ready": False,
            "stale": False,
            "kiln_state": "unknown",
            "latency_ms": latency_ms,
            "error": error_msg,
            "server_time": None,
            "model_version": site.model_version_hint,
            "model_arch": "",
            "o2_mode": site.o2_mode_hint,
            "control_step_s": site.control_step_s,
            "scale_note": site.scale_note,
            "data_age_s": None,
            "buffer_len": None,
            "required_len": None,
            "poll_ok_count": None,
            "poll_err_count": None,
            "metrics": {},
            "sparkline": [],
        }

    def get_overview(self, force_refresh: bool = False) -> dict[str, Any]:
        """并发聚合所有已启用子公司状态，带短 TTL 缓存防止重复风暴。"""
        now = time.monotonic()
        if not force_refresh and self.config.cache_ttl_s > 0:
            with self._cache_lock:
                if self._cached_overview is not None and (now - self._cached_at) < self.config.cache_ttl_s:
                    return self._cached_overview

        futures = [self._executor.submit(self._fetch_one_site, s) for s in self.config.sites]
        sites_data = [f.result() for f in futures]

        online_cnt = sum(1 for s in sites_data if s["reachable"])
        running_cnt = sum(1 for s in sites_data if s["reachable"] and s["kiln_state"] == "running")
        warn_cnt = sum(1 for s in sites_data if s["status"] in ("warn", "warming"))
        offline_cnt = sum(1 for s in sites_data if not s["reachable"])

        payload = {
            "title": self.config.title,
            "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "refresh_seconds": self.config.refresh_seconds,
            "allow_tuning": self.config.allow_tuning,
            "summary": {
                "total": len(sites_data),
                "online": online_cnt,
                "running": running_cnt,
                "warn": warn_cnt,
                "offline": offline_cnt,
            },
            "sites": sites_data,
        }
        with self._cache_lock:
            self._cached_overview = payload
            self._cached_at = now
        return payload

    def proxy_drilldown_page(self, site: SiteConfig) -> tuple[int, str]:
        """拉取目标子公司原生 dashboard.html 并注入多厂返回/切换导航条。"""
        url = f"{site.base_url}/"
        try:
            resp = requests.get(url, timeout=self.config.upstream_timeout_s)
            if resp.status_code != 200:
                return 502, _build_offline_drilldown_html(
                    site, self.config.sites, f"上游返回 HTTP {resp.status_code}"
                )
            resp.encoding = resp.encoding or "utf-8"
            return 200, _rewrite_drilldown_html(resp.text, site, self.config.sites)
        except Exception as exc:
            return 502, _build_offline_drilldown_html(site, self.config.sites, str(exc))

    def proxy_request(
        self,
        site: SiteConfig,
        method: str,
        target_path: str,
        body: bytes | None = None,
        content_type: str | None = None,
    ) -> Response:
        """向目标子公司白名单 API 透传 HTTP 请求。"""
        url = f"{site.base_url}{target_path}"
        headers = {}
        if content_type:
            headers["Content-Type"] = content_type
        try:
            resp = requests.request(
                method=method,
                url=url,
                data=body,
                headers=headers or None,
                timeout=self.config.upstream_timeout_s,
            )
            media_type = resp.headers.get("Content-Type", "application/json").split(";")[0].strip()
            return Response(content=resp.content, status_code=resp.status_code, media_type=media_type)
        except requests.Timeout:
            return JSONResponse(
                {"detail": f"上游超时 ({site.name} {url})"},
                status_code=504,
            )
        except Exception as exc:
            return JSONResponse(
                {"detail": f"上游连接失败 ({site.name}): {exc}"},
                status_code=502,
            )


def create_app(config: PortalConfig) -> Starlette:
    """构建聚合看板 Starlette ASGI 应用。"""
    gateway = PortalGateway(config)

    async def portal_theme_css(_request: Request) -> Response:
        return Response(content=_PORTAL_THEME_CSS_PATH.read_text(encoding="utf-8"), media_type="text/css")

    async def portal_page(_request: Request) -> HTMLResponse:
        return HTMLResponse(content=_PORTAL_HTML_PATH.read_text(encoding="utf-8"))

    async def params_page(_request: Request) -> HTMLResponse:
        html_text = _PORTAL_PARAMS_HTML_PATH.read_text(encoding="utf-8")
        return HTMLResponse(content=html_text)

    async def params_api(_request: Request) -> JSONResponse:
        return JSONResponse(build_params_matrix(config))

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "fjl_portal",
                "site_count": len(config.sites),
                "sites": [s.id for s in config.sites],
                "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )

    async def portal_config(_request: Request) -> JSONResponse:
        """返回前端直连模式所需的子公司注册表（零上游请求，毫秒响应）。"""
        return JSONResponse(
            {
                "title": config.title,
                "fetch_mode": config.fetch_mode,
                "refresh_seconds": config.refresh_seconds,
                "upstream_timeout_s": config.upstream_timeout_s,
                "allow_tuning": config.allow_tuning,
                "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "sites": [
                    {
                        "id": s.id,
                        "name": s.name,
                        "full_name": s.full_name,
                        "base_url": s.base_url,
                        "drill_url": f"/drill/{s.id}/",
                        "proxy_drill_url": f"/sites/{s.id}/",
                        "model_version": s.model_version_hint,
                        "o2_mode": s.o2_mode_hint,
                        "control_step_s": s.control_step_s,
                        "scale_note": s.scale_note,
                    }
                    for s in config.sites
                ],
            }
        )

    async def drill_dashboard(request: Request) -> HTMLResponse:
        """本地浏览器直连 iframe 下钻容器页（不经 sa-208 代理）。"""
        site_id = request.path_params["site_id"]
        site = gateway.sites_by_id.get(site_id)
        if site is None:
            return HTMLResponse(content=f"<h1>未知子公司: {html_lib.escape(site_id)}</h1>", status_code=404)
        return HTMLResponse(content=_build_iframe_drilldown_html(site, config.sites))

    async def overview(request: Request) -> JSONResponse:
        force = request.query_params.get("refresh") in ("1", "true")
        data = await asyncio.to_thread(gateway.get_overview, force)
        return JSONResponse(data)

    async def site_dashboard(request: Request) -> HTMLResponse:
        site_id = request.path_params["site_id"]
        site = gateway.sites_by_id.get(site_id)
        if site is None:
            return HTMLResponse(content=f"<h1>未知子公司: {html_lib.escape(site_id)}</h1>", status_code=404)
        status_code, page_html = await asyncio.to_thread(gateway.proxy_drilldown_page, site)
        return HTMLResponse(content=page_html, status_code=status_code)

    async def site_health(request: Request) -> Response:
        site_id = request.path_params["site_id"]
        site = gateway.sites_by_id.get(site_id)
        if site is None:
            return JSONResponse({"detail": f"未知子公司: {site_id}"}, status_code=404)
        return await asyncio.to_thread(gateway.proxy_request, site, "GET", "/health")

    async def site_v1_proxy(request: Request) -> Response:
        site_id = request.path_params["site_id"]
        subpath = request.path_params["subpath"].strip("/")
        site = gateway.sites_by_id.get(site_id)
        if site is None:
            return JSONResponse({"detail": f"未知子公司: {site_id}"}, status_code=404)

        # 严格映射白名单路径（禁止 /v1/control 等控制写入接口）
        if request.method == "GET":
            target_path = None
            if subpath == "dashboard/snapshot":
                target_path = _READ_PROXY_PATHS["snapshot"]
            elif subpath == "step-response":
                target_path = _READ_PROXY_PATHS["step-response"]
            elif subpath == "mpc-weights":
                target_path = _READ_PROXY_PATHS["mpc-weights"]
            if target_path is None:
                return JSONResponse({"detail": f"不支持的只读代理路径: /v1/{subpath}"}, status_code=404)
            return await asyncio.to_thread(gateway.proxy_request, site, "GET", target_path)

        if request.method == "POST":
            if not config.allow_tuning:
                return JSONResponse({"detail": "当前聚合看板已禁用在线调参透传"}, status_code=403)
            target_path = _TUNING_POST_PATHS.get(subpath)
            if target_path is None:
                return JSONResponse(
                    {"detail": f"安全策略禁止通过聚合看板代理 POST /v1/{subpath}"},
                    status_code=403,
                )
            body = await request.body()
            return await asyncio.to_thread(
                gateway.proxy_request,
                site,
                "POST",
                target_path,
                body,
                request.headers.get("Content-Type", "application/json"),
            )

        return JSONResponse({"detail": "Method Not Allowed"}, status_code=405)

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        try:
            yield
        finally:
            gateway.close()

    return Starlette(
        debug=False,
        lifespan=lifespan,
        routes=[
            Route("/", portal_page, methods=["GET"]),
            Route("/static/portal_theme.css", portal_theme_css, methods=["GET"]),
            Route("/params", params_page, methods=["GET"]),
            Route("/params/", params_page, methods=["GET"]),
            *_build_retrain_routes(),
            Route("/health", health, methods=["GET"]),
            Route("/api/portal/config", portal_config, methods=["GET"]),
            Route("/api/portal/params", params_api, methods=["GET"]),
            Route("/api/portal/overview", overview, methods=["GET"]),
            Route("/drill/{site_id}", drill_dashboard, methods=["GET"]),
            Route("/drill/{site_id}/", drill_dashboard, methods=["GET"]),
            Route("/sites/{site_id}", site_dashboard, methods=["GET"]),
            Route("/sites/{site_id}/", site_dashboard, methods=["GET"]),
            Route("/sites/{site_id}/health", site_health, methods=["GET"]),
            Route("/sites/{site_id}/v1/{subpath:path}", site_v1_proxy, methods=["GET", "POST"]),
        ],
    )


def main() -> None:
    """命令行入口：启动多厂统一聚合看板 HTTP 服务。"""
    parser = argparse.ArgumentParser(description="分解炉尾煤预测控制多厂统一聚合看板服务")
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG_PATH,
        help="聚合看板 YAML 配置文件路径",
    )
    parser.add_argument("--host", type=str, default=None, help="覆盖配置中的监听地址")
    parser.add_argument("--port", type=int, default=None, help="覆盖配置中的监听端口")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_portal_config(args.config)
    host = args.host or cfg.host
    port = args.port or cfg.port
    logger.info("启动多厂聚合看板: http://%s:%d (纳管 %d 家子公司)", host, port, len(cfg.sites))
    app = create_app(cfg)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
