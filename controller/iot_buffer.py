"""IIoT 实时批量取数、InfluxDB 60 分钟冷启动回填与线程安全环形历史队列。

交互协议严格对齐 `iiot-platform` skill (`iiot_client.py`)：
1. 实时批量读取：POST `{iot_base_url}/iot/api/measure-point/read/latest`，单次请求批量拉取全部测点；
2. 历史 60min 冷启动回填：按 `device_data_numeric -> iot_data -> data` 顺序查询 InfluxDB
   `SELECT mean("tagValue") ... GROUP BY TIME(15s) fill(previous) TZ('Asia/Shanghai')`；
3. 后台采集线程：每 5s 拉取一次实时点，每 3 拍（15s）做抗野值中位/均值聚合与主温度突变限幅后，
   压入长度为 240 步（60min）的线程安全环形队列，供预测+控制子服务零等待读取。
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Protocol

import numpy as np
import requests
import yaml

logger = logging.getLogger(__name__)

# 模型特征构造所需的全部核心字段（顺序与 exog9 / ladder7 对齐）
LADDER_FIELDS: tuple[str, ...] = (
    "ladder_t1",
    "ladder_t5",
    "ladder_t6",
    "ladder_t7",
    "ladder_t8",
    "ladder_t9",
    "ladder_t10",
)

CORE_FIELDS: tuple[str, ...] = (
    "decompose_temp",
    "feed_actual",
    "feed_set",
    "decompose_temp_sp",
    "kiln_feed",
    "alt_fuel",
    "c5b_valve",
    "sat_temp",
    "kiln_current",
    "decompose_press",
    "ladder_pressure",
    *LADDER_FIELDS,
    "mv_low",
    "mv_high",
)

# 测点物理合理兜底默认值（仅在首次冷启动某协变量缺失时使用，避免 NaN 传播）
FIELD_FALLBACK_DEFAULTS: dict[str, float] = {
    "decompose_temp": 900.0,
    "feed_actual": 10.5,
    "feed_set": 10.5,
    "decompose_temp_sp": 900.0,
    "kiln_feed": 380.0,
    "alt_fuel": 5.0,
    "c5b_valve": 60.0,
    "sat_temp": 1050.0,
    "kiln_current": 500.0,
    "decompose_press": -1000.0,
    "ladder_pressure": -500.0,
    "ladder_t1": 1000.0,
    "ladder_t5": 1150.0,
    "ladder_t6": 1150.0,
    "ladder_t7": 1150.0,
    "ladder_t8": 1150.0,
    "ladder_t9": 1150.0,
    "ladder_t10": 1150.0,
    "mv_low": 2.0,
    "mv_high": 24.0,
}


class LiveDataProvider(Protocol):
    """实时测点与历史回填提供者接口协议（便于无缝切换真实 IIoT 与 Mock 测试源）。"""

    def read_latest_batch(self) -> dict[str, float]:
        """批量读取全部测点的最新实时值 {field_name: value}。"""
        ...

    def fetch_history_60m(self, steps: int = 240, interval_s: int = 15) -> list[dict[str, float]]:
        """拉取过去 60 分钟（steps 步 × interval_s 秒）历史序列，按时间升序返回。"""
        ...


class IIoTDataClient:
    """严格遵循 `iiot-platform` 协议的轻量化批量实时读取与 InfluxDB 60min 历史回填客户端。"""

    def __init__(self, cfg: dict[str, Any]):
        self.iiot_cfg = cfg.get("iiot", {})
        self.tags_cfg: dict[str, dict[str, str]] = cfg.get("tags", {})
        self.base_url = str(self.iiot_cfg.get("iot_base_url", "http://192.168.172.222")).rstrip("/")
        self.read_path = str(self.iiot_cfg.get("read_latest_path", "/iot/api/measure-point/read/latest"))
        self.timeout_s = float(self.iiot_cfg.get("http_timeout_s", 3.0))
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})

        # 预构造单次批量读请求体 & 位号反查表（支持同一 tag 只查一次）
        self._batch_points: list[dict[str, str]] = []
        self._tag_to_fields: dict[str, list[str]] = {}
        for field, spec in self.tags_cfg.items():
            tag = str(spec["tag"]).strip()
            node = str(spec.get("node", "DCS")).strip()
            if tag not in self._tag_to_fields:
                self._tag_to_fields[tag] = []
                self._batch_points.append({"node": node, "measurePoint": tag})
            self._tag_to_fields[tag].append(field)

    def read_latest_batch(self) -> dict[str, float]:
        """单次 HTTP POST 批量读取全部测点最新值（与 `iiot_client.read_mp_value` 完全同源协议）。"""
        url = f"{self.base_url}{self.read_path}"
        resp = self.session.post(url, json={"points": self._batch_points}, timeout=self.timeout_s)
        resp.raise_for_status()
        body = resp.json()
        values: dict[str, float] = {}
        for item in body.get("data", []) or []:
            mp = item.get("measurePoint")
            pts = item.get("data") or []
            if mp in self._tag_to_fields and pts:
                raw_v = pts[0].get("value")
                try:
                    fv = float(raw_v)
                    if np.isfinite(fv):
                        for fname in self._tag_to_fields[mp]:
                            values[fname] = fv
                except (TypeError, ValueError):
                    continue
        return values

    def _resolve_influx_password(self) -> str:
        """优先从环境变量读取 InfluxDB 密码，其次尝试读取 iiot-platform 本地覆盖配置。"""
        inf_cfg = self.iiot_cfg.get("influxdb", {})
        env_key = str(inf_cfg.get("password_env", "INFLUX_PASSWORD"))
        if os.getenv(env_key):
            return str(os.getenv(env_key))
        # 回退尝试读取本地 iiot-platform skill 的 local yaml（若存在）
        skill_local = Path.home() / ".gemini/config/skills/iiot-platform/subsidiary_influxdb_config.local.yaml"
        if skill_local.exists():
            try:
                loc = yaml.safe_load(skill_local.read_text(encoding="utf-8")) or {}
                comp = self.iiot_cfg.get("company")
                sub_pwd = ((loc.get("subsidiaries") or {}).get(comp) or {}).get("password")
                def_pwd = (loc.get("default") or {}).get("password")
                return str(sub_pwd or def_pwd or "")
            except Exception:
                pass
        return ""

    def fetch_history_60m(self, steps: int = 240, interval_s: int = 15) -> list[dict[str, float]]:
        """从子公司 InfluxDB 拉取过去 steps*interval_s 秒的历史数据，完成秒级冷启动回填。"""
        try:
            from influxdb import DataFrameClient
        except ImportError:
            logger.warning("未安装 influxdb 库，跳过历史回填，改为实时逐步采集预热。")
            return []

        inf_cfg = self.iiot_cfg.get("influxdb", {})
        host = inf_cfg.get("host")
        if not host:
            return []

        client = DataFrameClient(
            host=host,
            port=int(inf_cfg.get("port", 8086)),
            username=str(inf_cfg.get("user", "root")),
            password=self._resolve_influx_password(),
            database=str(inf_cfg.get("database", "iot_data")),
            timeout=int(inf_cfg.get("timeout_s", 10)),
        )
        now = datetime.now()
        # 多拉 5 分钟防止头部缺值，再精确截取末尾 steps 步
        start_dt = now - timedelta(seconds=steps * interval_s + 300)
        st = start_dt.strftime("%Y-%m-%d %H:%M:%S")
        et = now.strftime("%Y-%m-%d %H:%M:%S")

        import pandas as pd

        series_map: dict[str, pd.Series] = {}
        for field, spec in self.tags_cfg.items():
            tag = str(spec["tag"]).strip()
            for table_name in ("device_data_numeric", "iot_data", "data"):
                q = (
                    f'SELECT mean("tagValue") FROM "{table_name}" '
                    f"WHERE (\"measurePoint\" = '{tag}' AND \"time\" >= '{st}' AND \"time\" <= '{et}') "
                    f"GROUP BY TIME({interval_s}s) fill(previous) TZ('Asia/Shanghai')"
                )
                try:
                    res = client.query(q)
                except Exception:
                    continue
                if table_name in res and not res[table_name].empty:
                    df = res[table_name]
                    s = df.iloc[:, 0].astype(float).ffill().bfill()
                    series_map[field] = s
                    break

        if "decompose_temp" not in series_map or "feed_actual" not in series_map:
            logger.warning("InfluxDB 历史回填缺少核心测点 decompose_temp/feed_actual，跳过回填。")
            return []

        merged = pd.DataFrame(series_map).sort_index().ffill().bfill()
        if len(merged) == 0:
            return []
        merged = merged.iloc[-steps:]
        records: list[dict[str, float]] = []
        for _, row in merged.iterrows():
            rec = {}
            for k in CORE_FIELDS:
                if k in row and np.isfinite(row[k]):
                    rec[k] = float(row[k])
            records.append(rec)
        return records


class CalcinerHistoryBuffer:
    """线程安全的 60 分钟（默认 720 步 × 5s）分解炉滑动历史缓冲与后台定时采集器。

    多速率高频特性（支持 5s 实时控制 × 15s V9 预测模型）：
    - 每 `poll_seconds` (5s) 拉取 1 拍即刻入队（零整步积攒延迟），维护 `ring_steps = history_steps * stride` (720 步) 队列；
    - 对主温度 `decompose_temp` 实施两级无延迟防野值保护（Hampel 条件 3 拍中位 + 单步 `±max_temp_jump_c` 钳位）：
      正常温变零相位滞后，单拍热电偶尖峰 (如 1500℃) 被近 3 拍中位数 100% 剔除，连续异常被钳位兜底；
    - 导出给 V9 推理时，以当前最新 5s 拍为末端按步长 `stride=3` 等距切片出严格 240 步 × 15s 序列，
      与 V9 训练口径 (`iloc[::3]`) 100% 物理同构且无滞后。
    """

    def __init__(
        self,
        provider: LiveDataProvider,
        history_steps: int = 240,
        poll_seconds: float = 5.0,
        step_seconds: float = 15.0,
        max_temp_jump_c: float = 10.0,
    ):
        self.provider = provider
        self.history_steps = int(history_steps)
        self.poll_seconds = float(poll_seconds)
        self.step_seconds = float(step_seconds)
        # V9 模型步长 (15s) 与采集步长 (5s) 的整数倍比（默认 stride = 3）
        self.model_stride = max(1, int(round(self.step_seconds / max(self.poll_seconds, 0.1))))
        self.ring_steps = self.history_steps * self.model_stride  # 默认 720 步 × 5s = 60 分钟
        self.required_ring_steps = (self.history_steps - 1) * self.model_stride + 1  # 718 步即可切出完整 240 步
        self.max_temp_jump_c = float(max_temp_jump_c)

        self._lock = threading.RLock()
        self._ring: deque[dict[str, float]] = deque(maxlen=self.ring_steps)
        self._raw_temp_recent: deque[float] = deque(maxlen=3)
        self._last_valid: dict[str, float] = dict(FIELD_FALLBACK_DEFAULTS)
        self._last_update_ts: float = 0.0
        self._last_error: str | None = None
        self._poll_ok_count: int = 0
        self._poll_err_count: int = 0

        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def backfill_from_history(self) -> int:
        """启动时调用：尝试从 provider 拉取过去 60min 细粒度 (5s) 历史序列直接填满环形缓冲。"""
        try:
            records = self.provider.fetch_history_60m(
                steps=self.ring_steps,
                interval_s=max(1, int(round(self.poll_seconds))),
            )
        except Exception as exc:
            logger.warning("历史回填失败（将改为实时采集蓄满）: %s", exc)
            return 0

        with self._lock:
            for rec in records:
                clean = self._sanitize_record(rec, check_jump=False)
                self._ring.append(clean)
                self._raw_temp_recent.append(clean["decompose_temp"])
            if records:
                self._last_update_ts = time.time()
            return len(self._ring)

    def _sanitize_record(self, raw: dict[str, float], check_jump: bool = True) -> dict[str, float]:
        """补齐缺失字段、校验有限性，并对主温度执行 Hampel 条件中位 + 单步突变钳位保护。"""
        clean: dict[str, float] = {}
        for k in CORE_FIELDS:
            v = raw.get(k)
            if v is not None and np.isfinite(v):
                fv = float(v)
                if k == "decompose_temp":
                    self._raw_temp_recent.append(fv)
                    if check_jump and len(self._ring) > 0:
                        prev_t = self._last_valid["decompose_temp"]
                        if abs(fv - prev_t) > self.max_temp_jump_c:
                            # 第一道防线：若近 3 拍原始中位数在合理范围内，说明本拍为单拍热电偶毛刺，直接用中位数替换
                            if len(self._raw_temp_recent) >= 3:
                                med3 = float(np.median(list(self._raw_temp_recent)))
                                if abs(med3 - prev_t) <= self.max_temp_jump_c:
                                    fv = med3
                            # 第二道防线：若连续多拍突跳仍超阈值，执行单步突变钳位
                            if abs(fv - prev_t) > self.max_temp_jump_c:
                                fv = prev_t + float(np.clip(fv - prev_t, -self.max_temp_jump_c, self.max_temp_jump_c))
                clean[k] = fv
                self._last_valid[k] = fv
            else:
                clean[k] = self._last_valid[k]
        return clean

    def ingest_sample(self, raw: dict[str, float], force_commit: bool = False) -> bool:
        """写入 1 拍原始实时采样 (5s)，经抗野值清洗后立即入队（零整步等待延迟）。"""
        _ = force_commit  # 保留参数签名向后兼容
        with self._lock:
            self._last_update_ts = time.time()
            clean = self._sanitize_record(raw, check_jump=True)
            self._ring.append(clean)
            return True

    def poll_once(self) -> bool:
        """执行一次实时批量拉取并写入缓冲，返回是否拉取成功。"""
        try:
            raw = self.provider.read_latest_batch()
            if not raw or "decompose_temp" not in raw:
                raise RuntimeError("IoT 返回为空或缺少核心测点 decompose_temp")
            self.ingest_sample(raw)
            with self._lock:
                self._poll_ok_count += 1
                self._last_error = None
            return True
        except Exception as exc:
            with self._lock:
                self._poll_err_count += 1
                self._last_error = str(exc)
            logger.warning("IoT 实时拉取异常: %s", exc)
            return False

    def start_background_polling(self) -> None:
        """启动后台守护采集线程（严格按 poll_seconds 节拍运行）。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()

        def _loop() -> None:
            while not self._stop_evt.is_set():
                t0 = time.monotonic()
                self.poll_once()
                sleep_s = max(0.2, self.poll_seconds - (time.monotonic() - t0))
                self._stop_evt.wait(sleep_s)

        self._thread = threading.Thread(target=_loop, name="iiot-poller", daemon=True)
        self._thread.start()

    def stop_background_polling(self) -> None:
        """停止后台采集线程。"""
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def status(self) -> dict[str, Any]:
        """返回缓冲蓄满进度、数据新鲜度与采集健康状态。"""
        with self._lock:
            n = len(self._ring)
            age_s = (time.time() - self._last_update_ts) if self._last_update_ts > 0 else -1.0
            latest = dict(self._ring[-1]) if n > 0 else None
            return {
                "ready": n >= self.required_ring_steps,
                "buffer_len": n,
                "required_len": self.required_ring_steps,
                "poll_seconds": self.poll_seconds,
                "model_step_seconds": self.step_seconds,
                "data_age_s": round(age_s, 2),
                "poll_ok_count": self._poll_ok_count,
                "poll_err_count": self._poll_err_count,
                "last_error": self._last_error,
                "latest": latest,
            }

    def get_window_arrays(self) -> dict[str, Any] | None:
        """以当前最新 5s 采样为末端，按步长 `model_stride` 等距导出 240 步 × 15s 历史 NumPy 快照。"""
        with self._lock:
            if len(self._ring) < self.required_ring_steps:
                return None
            all_rows = list(self._ring)
            age_s = (time.time() - self._last_update_ts) if self._last_update_ts > 0 else 0.0

        # 精确从末端倒推步长 stride 抽取 history_steps 步：保证 rows[-1] == all_rows[-1] (零延迟)
        rows = all_rows[-self.required_ring_steps :: self.model_stride]
        arrs = {k: np.array([r[k] for r in rows], dtype=np.float32) for k in CORE_FIELDS}
        return {"arrays": arrs, "latest": all_rows[-1], "data_age_s": age_s}
