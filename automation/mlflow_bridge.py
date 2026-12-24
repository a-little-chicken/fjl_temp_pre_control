"""MLflow Tracking & Model Registry 轻量 REST 桥接层（零 MLflow SDK 依赖）。

设计原则：
- 仅依赖 Python 标准库与 `requests`，直接调用 MLflow Server 官方 REST API (`/api/2.0/mlflow/...`)；
- 彻底避免在训练环境或看板进程中引入庞大的 `mlflow` Python 依赖树，启动耗时 <5ms，绝不污染 PyTorch/CUDA 环境；
- 强安全红线：单文件 Artifact 上传严格限制 <= 50 MB，从代码层杜绝将 1~2 GB 的 5s 原始宽表误传至 MLflow；
- 强容错降级：当 MLflow Server 暂不可达时捕获异常并返回结构化错误，绝不阻塞主训练或在线看板。
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import quote

import requests

# 默认指向 sa-208 本地 MLflow Server，可通过环境变量覆写
DEFAULT_MLFLOW_URI = "http://127.0.0.1:5000"
# 单产物上传体积硬红线（50 MB），防误传 GB 级 5s 原始 CSV 宽表
MAX_ARTIFACT_BYTES = 50 * 1024 * 1024


def get_mlflow_uri() -> str:
    """读取当前生效的 MLflow Tracking URI。"""
    return os.environ.get("FJL_MLFLOW_URI", DEFAULT_MLFLOW_URI).rstrip("/")


def get_mlflow_public_url(host: str | None = None) -> str:
    """生成浏览器可访问的 MLflow UI 地址（默认 :5000）。"""
    pub = os.environ.get("FJL_MLFLOW_PUBLIC_URL", "").strip()
    if pub:
        return pub.rstrip("/")
    h = (host or "192.168.173.208").strip()
    return f"http://{h}:5000"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class MLflowBridge:
    """面向水泥分解炉 APC 全生命周期的轻量 MLflow REST 客户端。"""

    def __init__(self, tracking_uri: str | None = None, timeout_s: float = 10.0) -> None:
        self.tracking_uri = (tracking_uri or get_mlflow_uri()).rstrip("/")
        self.api_base = f"{self.tracking_uri}/api/2.0/mlflow"
        self.artifacts_base = f"{self.tracking_uri}/api/2.0/mlflow-artifacts/artifacts"
        self.timeout_s = float(timeout_s)
        self._session = requests.Session()

    def _req(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.api_base}{path}"
        resp = self._session.request(
            method,
            url,
            params=params,
            json=json_body,
            timeout=self.timeout_s,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"MLflow API {method} {path} HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json() if resp.text.strip() else {}

    def health(self) -> dict[str, Any]:
        """探测 MLflow Server 连通性。"""
        try:
            resp = self._session.get(f"{self.tracking_uri}/health", timeout=min(3.0, self.timeout_s))
            return {"ok": resp.status_code == 200, "status": resp.status_code, "uri": self.tracking_uri}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:180], "uri": self.tracking_uri}

    # ==================== Experiment & Run ====================

    def ensure_experiment(self, name: str) -> str:
        """获取或创建指定名称的 Experiment，返回 experiment_id。"""
        try:
            data = self._req("GET", "/experiments/get-by-name", params={"experiment_name": name})
            exp = data.get("experiment") or {}
            if exp.get("experiment_id"):
                return str(exp["experiment_id"])
        except RuntimeError as exc:
            if "RESOURCE_DOES_NOT_EXIST" not in str(exc) and "404" not in str(exc):
                raise
        created = self._req("POST", "/experiments/create", json_body={"name": name})
        return str(created["experiment_id"])

    def create_run(
        self,
        experiment_name: str,
        run_name: str,
        tags: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """在指定 Experiment 下创建 Run，返回含 run_id 与 artifact_uri 的字典。"""
        exp_id = self.ensure_experiment(experiment_name)
        tag_list = [{"key": "mlflow.runName", "value": str(run_name)}]
        for k, v in (tags or {}).items():
            if v is not None:
                tag_list.append({"key": str(k), "value": str(v)[:5000]})
        payload = {
            "experiment_id": exp_id,
            "start_time": int(time.time() * 1000),
            "run_name": str(run_name),
            "tags": tag_list,
        }
        data = self._req("POST", "/runs/create", json_body=payload)
        info = (data.get("run") or {}).get("info") or {}
        return {
            "run_id": str(info.get("run_id") or info.get("run_uuid") or ""),
            "experiment_id": exp_id,
            "artifact_uri": str(info.get("artifact_uri") or ""),
        }

    def log_batch(
        self,
        run_id: str,
        *,
        params: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        tags: dict[str, Any] | None = None,
    ) -> None:
        """批量写入 Params / Metrics / Tags，自动过滤 None 与非数值指标。"""
        now_ms = int(time.time() * 1000)
        p_list = [
            {"key": str(k)[:250], "value": str(v)[:500]}
            for k, v in (params or {}).items()
            if v is not None
        ]
        m_list = []
        for k, v in (metrics or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if v == v:  # 排除 NaN
                    m_list.append({"key": str(k)[:250], "value": float(v), "timestamp": now_ms, "step": 0})
        t_list = [
            {"key": str(k)[:250], "value": str(v)[:5000]}
            for k, v in (tags or {}).items()
            if v is not None
        ]
        if not (p_list or m_list or t_list):
            return
        self._req(
            "POST",
            "/runs/log-batch",
            json_body={"run_id": run_id, "params": p_list, "metrics": m_list, "tags": t_list},
        )

    def end_run(self, run_id: str, status: str = "FINISHED") -> None:
        """结束 Run（FINISHED | FAILED | KILLED）。"""
        self._req(
            "POST",
            "/runs/update",
            json_body={
                "run_id": run_id,
                "status": status,
                "end_time": int(time.time() * 1000),
            },
        )

    def set_tag(self, run_id: str, key: str, value: Any) -> None:
        """更新单条 Run Tag。"""
        self._req(
            "POST",
            "/runs/set-tag",
            json_body={"run_id": run_id, "key": str(key), "value": str(value)[:5000]},
        )

    def upload_artifact(
        self,
        experiment_id: str,
        run_id: str,
        local_path: Path,
        artifact_rel_path: str,
    ) -> str:
        """通过 MLflow `--serve-artifacts` HTTP 代理上传轻量产物文件（严格限制 <=50MB 防误传原始宽表）。"""
        if not local_path.is_file():
            raise FileNotFoundError(f"产物文件不存在: {local_path}")
        size_bytes = local_path.stat().st_size
        if size_bytes > MAX_ARTIFACT_BYTES:
            raise ValueError(
                f"拒绝上传超大文件 ({size_bytes / (1024 * 1024):.1f} MB > 50 MB): {local_path.name}。"
                "5s 原始宽表严禁上传至 MLflow Artifacts，仅允许记录路径与末时间戳元数据。"
            )
        rel = artifact_rel_path.lstrip("/")
        # MLflow --serve-artifacts 路径规范：/{experiment_id}/{run_id}/artifacts/{rel}
        encoded_rel = quote(f"{experiment_id}/{run_id}/artifacts/{rel}", safe="/")
        url = f"{self.artifacts_base}/{encoded_rel}"
        with local_path.open("rb") as fp:
            resp = self._session.put(url, data=fp, timeout=max(30.0, self.timeout_s))
        if resp.status_code >= 400:
            raise RuntimeError(f"上传 Artifact 失败 HTTP {resp.status_code}: {resp.text[:240]}")
        return f"mlflow-artifacts:/{experiment_id}/{run_id}/artifacts/{rel}"

    def search_runs(self, experiment_name: str, max_results: int = 20) -> list[dict[str, Any]]:
        """查询指定 Experiment 最近 N 条 Run，整理为扁平字典列表。"""
        try:
            exp_id = self.ensure_experiment(experiment_name)
        except RuntimeError as exc:
            if "RESOURCE_DOES_NOT_EXIST" in str(exc) or "404" in str(exc):
                return []
            raise
        data = self._req(
            "POST",
            "/runs/search",
            json_body={
                "experiment_ids": [exp_id],
                "max_results": int(max_results),
                "order_by": ["attributes.start_time DESC"],
            },
        )
        out: list[dict[str, Any]] = []
        for r in data.get("runs") or []:
            info = r.get("info") or {}
            rdata = r.get("data") or {}
            out.append(
                {
                    "run_id": info.get("run_id"),
                    "run_name": info.get("run_name"),
                    "status": info.get("status"),
                    "start_time": info.get("start_time"),
                    "end_time": info.get("end_time"),
                    "params": {p["key"]: p["value"] for p in (rdata.get("params") or [])},
                    "metrics": {m["key"]: m["value"] for m in (rdata.get("metrics") or [])},
                    "tags": {t["key"]: t["value"] for t in (rdata.get("tags") or [])},
                }
            )
        return out

    # ==================== Model Registry & Aliases ====================

    def ensure_registered_model(self, model_name: str, description: str = "") -> None:
        """确保 Registered Model 存在（幂等）。"""
        try:
            self._req("GET", "/registered-models/get", params={"name": model_name})
            return
        except RuntimeError as exc:
            if "RESOURCE_DOES_NOT_EXIST" not in str(exc) and "404" not in str(exc):
                raise
        self._req(
            "POST",
            "/registered-models/create",
            json_body={"name": model_name, "description": description},
        )

    def register_model_version(
        self,
        model_name: str,
        run_id: str,
        source_uri: str,
        *,
        description: str = "",
        tags: dict[str, Any] | None = None,
    ) -> str:
        """为 Registered Model 注册一个新版本，返回版本号字符串（如 '1', '2'）。"""
        self.ensure_registered_model(model_name)
        tag_list = [{"key": str(k), "value": str(v)[:5000]} for k, v in (tags or {}).items() if v is not None]
        data = self._req(
            "POST",
            "/model-versions/create",
            json_body={
                "name": model_name,
                "source": source_uri,
                "run_id": run_id,
                "description": description,
                "tags": tag_list,
            },
        )
        mv = data.get("model_version") or {}
        return str(mv["version"])

    def set_model_alias(self, model_name: str, alias: str, version: str | int) -> None:
        """设置模型别名（如 champion / challenger / release / rollback）。"""
        self._req(
            "POST",
            "/registered-models/alias",
            json_body={"name": model_name, "alias": str(alias), "version": str(version)},
        )

    def get_model_by_alias(self, model_name: str, alias: str) -> dict[str, Any] | None:
        """按别名获取模型版本详情，不存在时返回 None。"""
        try:
            data = self._req(
                "GET",
                "/registered-models/alias",
                params={"name": model_name, "alias": str(alias)},
            )
            return data.get("model_version")
        except RuntimeError as exc:
            msg = str(exc)
            if "RESOURCE_DOES_NOT_EXIST" in msg or "404" in msg or "not found" in msg.lower():
                return None
            raise

    def list_model_versions(self, model_name: str, max_results: int = 20) -> list[dict[str, Any]]:
        """列出指定 Registered Model 的所有版本及别名映射。"""
        aliases_by_ver: dict[str, list[str]] = {}
        try:
            rm = self._req("GET", "/registered-models/get", params={"name": model_name}).get("registered_model") or {}
            for a in rm.get("aliases") or []:
                ver = str(a.get("version") or "")
                al = str(a.get("alias") or "")
                if ver and al:
                    aliases_by_ver.setdefault(ver, []).append(al)
        except RuntimeError as exc:
            if "RESOURCE_DOES_NOT_EXIST" in str(exc) or "404" in str(exc):
                return []
            raise

        data = self._req(
            "GET",
            "/model-versions/search",
            params={"filter": f"name='{model_name}'", "max_results": int(max_results)},
        )
        out: list[dict[str, Any]] = []
        for mv in data.get("model_versions") or []:
            ver = str(mv.get("version") or "")
            out.append(
                {
                    "version": ver,
                    "run_id": mv.get("run_id"),
                    "source": mv.get("source"),
                    "status": mv.get("status"),
                    "description": mv.get("description") or "",
                    "creation_timestamp": mv.get("creation_timestamp"),
                    "aliases": aliases_by_ver.get(ver, []),
                    "tags": {t["key"]: t["value"] for t in (mv.get("tags") or [])},
                }
            )
        out.sort(key=lambda x: int(x["version"]) if str(x["version"]).isdigit() else 0, reverse=True)
        return out

    # ==================== 高层 APC 业务封装 ====================

    def record_apc_run(
        self,
        *,
        site_id: str,
        run_name: str,
        run_type: str,
        physics: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        extra_params: dict[str, Any] | None = None,
        extra_tags: dict[str, Any] | None = None,
        ckpt_path: Path | None = None,
        extra_artifacts: dict[str, Path] | None = None,
        register_alias: str | None = None,
        model_description: str = "",
    ) -> dict[str, Any]:
        """一站式记录一次 APC 训练/验收/锁模 Run，并可选注册至 Model Registry 打别名。"""
        exp_name = f"fjl/{site_id}"
        model_name = f"calciner-{site_id}"

        tags: dict[str, Any] = {
            "site_id": site_id,
            "run_type": run_type,
        }
        if extra_tags:
            tags.update(extra_tags)

        params: dict[str, Any] = {}
        if physics:
            for k in (
                "source", "o2_mode", "coal_gain", "coal_tau", "coal_dead",
                "af_gain", "af_gain_scale", "af_tau", "af_dead",
                "kernel_order", "enable_kinetics_adapt", "use_global_precursor_ch",
                "aux_lmax_weight", "aux_dp_weight",
            ):
                if physics.get(k) is not None:
                    params[k] = physics[k]
        if extra_params:
            params.update(extra_params)

        run_info = self.create_run(exp_name, run_name, tags=tags)
        run_id = run_info["run_id"]
        exp_id = run_info["experiment_id"]

        ckpt_uri: str | None = None
        if ckpt_path and ckpt_path.is_file():
            params["ckpt_sha256"] = _sha256_file(ckpt_path)[:16]
            params["ckpt_size_kb"] = round(ckpt_path.stat().st_size / 1024.0, 1)
            ckpt_uri = self.upload_artifact(exp_id, run_id, ckpt_path, f"model/{ckpt_path.name}")

        uploaded: dict[str, str] = {}
        if ckpt_uri:
            uploaded["model"] = ckpt_uri
        for rel_name, fpath in (extra_artifacts or {}).items():
            if fpath and fpath.is_file():
                try:
                    uploaded[rel_name] = self.upload_artifact(exp_id, run_id, fpath, rel_name)
                except Exception:
                    # 单个附属产物失败不影响主记录
                    pass

        self.log_batch(run_id, params=params, metrics=metrics, tags=tags)
        self.end_run(run_id, status="FINISHED")

        model_version: str | None = None
        if register_alias and ckpt_uri:
            model_version = self.register_model_version(
                model_name,
                run_id,
                ckpt_uri,
                description=model_description or f"{site_id} {run_name}",
                tags={"run_type": run_type, "site_id": site_id},
            )
            self.set_model_alias(model_name, register_alias, model_version)

        return {
            "ok": True,
            "experiment_name": exp_name,
            "experiment_id": exp_id,
            "run_id": run_id,
            "model_name": model_name,
            "model_version": model_version,
            "alias": register_alias,
            "artifacts": uploaded,
        }

    def get_site_registry_summary(self, site_id: str) -> dict[str, Any]:
        """汇总某子公司的 MLflow Registry 关键别名与最近版本，供看板/MCP 直接展示。"""
        model_name = f"calciner-{site_id}"
        try:
            versions = self.list_model_versions(model_name, max_results=10)
            alias_map: dict[str, str] = {}
            for v in versions:
                for al in v.get("aliases") or []:
                    alias_map[al] = str(v["version"])
            return {
                "ok": True,
                "model_name": model_name,
                "version_count": len(versions),
                "aliases": alias_map,
                "latest_versions": versions[:5],
            }
        except Exception as exc:
            return {"ok": False, "model_name": model_name, "error": str(exc)[:180]}
