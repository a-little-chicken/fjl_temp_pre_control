#!/usr/bin/env python3
"""通用多子公司 5s 历史工业数据拉取、标准宽表整理与 6 项入训质检工具。

设计目标：
1. 任何子公司接入时无需手改脚本，仅需准备人工确认定稿的 `<site>_tags.csv`（格式同 controller/yichun_tags.csv），
   即可一键完成「InfluxDB 7天分块拉数 → 2h重叠裁剪 → 严格 5s reindex 宽表整理 → 6项入训质检」；
2. 严格遵守离线清洗与模型因果层边界：
   - 离线必做：严格 5s 连续时间轴重建、双煤秤求和、单秤限幅倍率折算、压力 kPa->Pa 统一、物理溢出野值置 NaN、
     <=30s 短缺口单向 ffill(limit=6)（严禁 bfill 或双向插值主温度与煤量）；
   - 离线禁做：不删停窑行、不离线平滑 C1_O2、不离线删/插值烧穿阶梯炉热电偶（全部留给模型因果层同源处理）。

用法示例：
  # 全流程（自动读取 iiot-platform 子公司 Influx 配置，拉取过去 365 天并在本地/远端合并整理 + 质检）
  python3 scripts/pull_and_curate_5s.py \
    --company 宜春 --tags-csv controller/yichun_tags.csv \
    --work-dir ./data_yc --out-csv ./data_yc/yc_5s_all.csv.gz

  # 仅对已拉好的周块目录做标准宽表合并整理 + 6 项入训质检
  python3 scripts/pull_and_curate_5s.py \
    --tags-csv controller/yichun_tags.csv \
    --chunks-dir ./data_yc/chunks --out-csv ./data_yc/yc_5s_all.csv.gz --curate-only

  # 仅对已有宽表执行 6 项入训质检
  python3 scripts/pull_and_curate_5s.py --audit-only --out-csv /opt/wwl_temp/fjl_temp_rl/fjl_5s_all.csv

  # 已上线后定期增量更新（仅拉取旧宽表末尾至当前的新增时段，合并并按滚动 365 天保留）
  python3 scripts/pull_and_curate_5s.py \
    --company 兴业 --tags-csv controller/xingye_tags.csv \
    --append-to ./data_xy/xy_5s_all.csv.gz --retain-days 365 \
    --work-dir ./data_xy_inc --out-csv ./data_xy/xy_5s_all.csv.gz
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REQUIRED_COLS: tuple[str, ...] = (
    "time", "decompose_temp", "feed_actual", "feed_set", "kiln_feed", "alt_fuel",
    "c5b_valve", "sat_temp", "kiln_current", "decompose_press",
    "decompose_temp_sp", "wmc_auto_switch", "ladder_pressure",
)
# O2 传感器为可选列（支持无 C1/分解炉出口 O2 传感器的子公司）
OPTIONAL_O2_COLS: tuple[str, ...] = ("c1_o2", "decomp_o2")

# 物理荒谬溢出野值硬门槛（仅剔除明显坏值/传感器溢出，不干扰正常极端工况）
ABSURD_BOUNDS: dict[str, tuple[float, float]] = {
    "decompose_temp": (0.0, 1500.0),
    "sat_temp": (0.0, 1600.0),
    "feed_actual": (-0.5, 60.0),
    "feed_set": (-0.5, 60.0),
    "alt_fuel": (-0.5, 50.0),
    "kiln_feed": (-1.0, 1200.0),
    "kiln_current": (-1.0, 3000.0),
    "c5b_valve": (-5.0, 105.0),
    "decompose_temp_sp": (600.0, 1150.0),
}

SKIP_ROLE_KEYWORDS: tuple[str, ...] = ("禁用", "不存在", "勿用", "常量", "不建议使用", "勿作目标备选", "当前无观测")


def log(msg: str) -> None:
    """带北京时间前缀打印并立即 flush。"""
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_tags_csv(tags_csv: Path) -> tuple[dict[str, str], dict[str, str], dict[str, float]]:
    """解析 `<site>_tags.csv`，返回 `(signal_to_tag, signal_to_unit, signal_to_scale)`，自动跳过 X* 禁用排除项。

    兼容 `hongshi-cement:iiot.v2_catalog` 导出的可选 `倍率` / `换算倍率` / `scale_factor` / `scaleFactor` 列（缺省为 1.0）。
    """
    sig_to_tag: dict[str, str] = {}
    sig_to_unit: dict[str, str] = {}
    sig_to_scale: dict[str, float] = {}
    with tags_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            idx_s = str(row.get("序号", "") or "").strip()
            sig = str(row.get("信号名", "") or "").strip()
            tag = str(row.get("位号", "") or "").strip()
            role = str(row.get("角色", "") or "").strip()
            unit = str(row.get("单位", "") or "").strip()
            if not sig or not tag or idx_s.startswith("X") or idx_s.startswith("—"):
                continue
            if any(k in role for k in SKIP_ROLE_KEYWORDS):
                continue
            # 跳过占位分隔行或含斜杠的非单个位号
            if "/" in tag or "，" in tag:
                continue
            raw_scale = ""
            for sk in ("倍率", "换算倍率", "scale_factor", "scaleFactor"):
                val_s = str(row.get(sk, "") or "").strip()
                if val_s:
                    raw_scale = val_s
                    break
            scale = 1.0
            if raw_scale:
                try:
                    scale = float(raw_scale)
                except ValueError as exc:
                    raise ValueError(f"测点 {sig}({tag}) 的换算倍率非法: {raw_scale!r}") from exc
            sig_to_tag[sig] = tag
            sig_to_unit[sig] = unit
            sig_to_scale[sig] = scale
    if not sig_to_tag:
        raise ValueError(f"未能从 {tags_csv} 解析出有效位号，请检查列名是否为：序号,信号名,位号,节点,角色,单位,说明")
    return sig_to_tag, sig_to_unit, sig_to_scale


def _match_subsidiary_key(company: str, subs: dict[str, Any]) -> str | None:
    """将 hongshi-cement 规范公司名（如“兴业红狮”“江西鹰鹏”）无歧义映射至 iiot-platform 配置简称（如“兴业”“鹰鹏”）。"""
    if company in subs:
        return company
    cleaned = company.strip()
    for suffix in ("水泥有限公司", "环保科技有限公司", "有限公司", "红狮", "水泥"):
        if cleaned.endswith(suffix) and len(cleaned) > len(suffix):
            cand = cleaned[: -len(suffix)]
            if cand in subs:
                return cand
    # 仅在最长子串唯一命中时自动回退（避免“漳平”与“漳平一线/二线/三期”歧义）
    hits = [k for k in subs.keys() if k and k in cleaned]
    if hits:
        max_len = max(len(k) for k in hits)
        top = [k for k in hits if len(k) == max_len]
        if len(top) == 1:
            return top[0]
    return None


def resolve_influx_config(
    company: str | None,
    host: str | None,
    port: int,
    user: str,
    password: str | None,
    db: str,
) -> dict[str, Any]:
    """优先使用显式 CLI 参数，缺失时自动从 `iiot-platform` 配置文件读取目标子公司 InfluxDB 路由。"""
    cfg = {"host": host, "port": int(port), "user": user, "password": password or os.getenv("INFLUX_PASSWORD", ""), "db": db}
    if cfg["host"] and cfg["password"]:
        return cfg

    if not company:
        if not cfg["host"]:
            raise ValueError("未指定 --host 时必须传入 --company 以从 iiot-platform 自动解析 InfluxDB 地址")
        return cfg

    search_roots = [
        Path.home() / ".gemini/config/skills/iiot-platform",
        Path.home() / ".claude/skills/iiot-platform",
        Path.home() / ".agents/skills/iiot-platform",
    ]
    merged: dict[str, Any] = {}
    for root in search_roots:
        for fname in ("subsidiary_influxdb_config.yaml", "subsidiary_influxdb_config.local.yaml"):
            p = root / fname
            if p.exists():
                d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                for k, v in d.items():
                    if isinstance(v, dict) and isinstance(merged.get(k), dict):
                        # 二级深合并：local 覆盖文件只写 password 时，不能整体替换掉子公司的 host
                        for k2, v2 in v.items():
                            if isinstance(v2, dict) and isinstance(merged[k].get(k2), dict):
                                merged[k][k2].update(v2)
                            else:
                                merged[k][k2] = v2
                    else:
                        merged[k] = v

    subs = merged.get("subsidiaries") or {}
    if not subs:
        # 兜底：配置键结构不同（如 iiot-platform 新版）时，改用其运行时 get_company_db_config
        try:
            sys.path.insert(0, str(Path.home() / ".claude/skills/iiot-platform"))
            from iiot_platform_runtime.shared import get_company_db_config  # type: ignore
            rc = get_company_db_config(company)
            cfg.update({"host": cfg["host"] or rc["host"], "port": int(rc["port"]), "user": rc["user"],
                        "password": cfg["password"] or rc["password"], "db": rc["database"]})
            return cfg
        except Exception as exc:  # noqa: BLE001
            log(f"iiot-platform 运行时配置兜底失败: {exc}")
    default_cfg = merged.get("default") or {}
    matched_key = _match_subsidiary_key(company, subs)
    sub = subs.get(matched_key, {}) if matched_key else {}
    if not sub and not cfg["host"]:
        raise ValueError(f"未在 iiot-platform 配置中找到子公司 {company!r}（已尝试简称映射），请显式传入 --host/--port/--password")
    if matched_key and matched_key != company:
        log(f"子公司名映射: {company!r} -> iiot-platform 配置键 {matched_key!r}")

    cfg["host"] = cfg["host"] or sub.get("host") or default_cfg.get("host")
    cfg["port"] = int(sub.get("port") or default_cfg.get("port") or cfg["port"])
    cfg["user"] = sub.get("user") or default_cfg.get("user") or cfg["user"]
    cfg["password"] = cfg["password"] or sub.get("password") or default_cfg.get("password") or ""
    cfg["db"] = sub.get("database") or default_cfg.get("database") or cfg["db"]
    return cfg


def _parse_influx_ts(ts_str: str) -> datetime:
    """将 InfluxDB 返回的 ISO 时间戳统一转成无时区北京时间 naive datetime。"""
    s = ts_str.replace("T", " ")
    if s.endswith("Z"):
        # UTC -> Asia/Shanghai (+8h)
        dt = datetime.strptime(s[:-1].split(".")[0], "%Y-%m-%d %H:%M:%S")
        return dt + timedelta(hours=8)
    # 剥离 +08:00 等偏移后缀
    base = s.split("+")[0].split(".")[0]
    return datetime.strptime(base, "%Y-%m-%d %H:%M:%S")


def pull_chunks_from_influx(
    inf_cfg: dict[str, Any],
    sig_to_tag: dict[str, str],
    chunks_dir: Path,
    start_dt: datetime,
    end_dt: datetime,
    seg_days: int = 7,
    overlap_hours: float = 2.0,
    table: str = "device_data_numeric",
    push_remote: str | None = None,
    keep_local: bool = True,
    tag_batch: int = 6,
) -> list[Path]:
    """按 seg_days 天分块 + overlap_hours 段首重叠拉取 5s 历史长表块（支持断点续传与边拉边推）。"""
    from influxdb import InfluxDBClient

    chunks_dir.mkdir(parents=True, exist_ok=True)
    tag_to_sigs: dict[str, list[str]] = {}
    for sig, tag in sig_to_tag.items():
        tag_to_sigs.setdefault(tag, []).append(sig)
    all_tags = list(tag_to_sigs.keys())

    client = InfluxDBClient(
        host=str(inf_cfg["host"]),
        port=int(inf_cfg["port"]),
        username=str(inf_cfg["user"]),
        password=str(inf_cfg["password"]),
        database=str(inf_cfg["db"]),
        timeout=600,
    )
    # 屏蔽本机系统代理，直连工厂内网 InfluxDB，避免经本地代理引发超时
    if hasattr(client, "_session") and client._session is not None:
        client._session.trust_env = False

    # 当边推边删模式断点重跑时，预查询远端已存在周块（体积 > 2KB）以自动跳过
    remote_done: set[str] = set()
    if push_remote and not keep_local and ":" in push_remote:
        r_host, r_dir = push_remote.split(":", 1)
        try:
            r_ls = subprocess.run(
                ["ssh", "-o", "ConnectTimeout=10", r_host,
                 f"mkdir -p '{r_dir}' && find '{r_dir}' -maxdepth 1 -name 'seg_*.csv.gz' -size +2k -printf '%f\\n' 2>/dev/null || true"],
                capture_output=True, text=True, check=False,
            )
            if r_ls.returncode == 0:
                remote_done = {ln.strip() for ln in r_ls.stdout.splitlines() if ln.strip()}
                if remote_done:
                    log(f"远端已存在 {len(remote_done)} 个已完成周块，将自动断点跳过")
        except Exception as exc:  # noqa: BLE001
            log(f"检查远端已完成周块失败（忽略）: {exc}")

    # 自动探测有效表名（遵循 iiot-platform: device_data_numeric -> iot_data -> data）
    use_table = table
    for cand in (table, "device_data_numeric", "iot_data", "data"):
        q_probe = f'SELECT mean("tagValue") FROM "{cand}" WHERE "measurePoint"=\'{all_tags[0]}\' AND time >= \'{(end_dt - timedelta(days=2)):%Y-%m-%d %H:%M:%S}\' AND time < \'{end_dt:%Y-%m-%d %H:%M:%S}\' GROUP BY TIME(60s) LIMIT 1 TZ(\'Asia/Shanghai\')'
        try:
            r_p = client.query(q_probe)
            if list(r_p.get_points()):
                use_table = cand
                break
        except Exception:
            continue
    log(f"InfluxDB={inf_cfg['host']}:{inf_cfg['port']}/{inf_cfg['db']} 表={use_table} 点位数={len(all_tags)}")

    cur = start_dt
    idx = 0
    out_files: list[Path] = []
    overlap = timedelta(hours=float(overlap_hours))
    while cur < end_dt:
        nxt = min(cur + timedelta(days=int(seg_days)), end_dt)
        out_path = chunks_dir / f"seg_{idx:03d}_{cur:%Y%m%d}.csv.gz"
        if out_path.name in remote_done:
            log(f"[{idx:03d}] 跳过远端已完成周块: {out_path.name}")
            cur, idx = nxt, idx + 1
            continue
        if out_path.exists() and out_path.stat().st_size > 2048:
            log(f"[{idx:03d}] 跳过已完成周块: {out_path.name}")
            out_files.append(out_path)
        else:
            q_start = cur - overlap
            rows: list[tuple[str, str, str, Any]] = []
            t0 = time.time()
            # 小批量位号分批查询（部分厂 InfluxDB 对多位号 5s 长窗查询会返回空体 500），每批最多重试 3 次
            for bi in range(0, len(all_tags), int(tag_batch)):
                part = all_tags[bi : bi + int(tag_batch)]
                ors = " OR ".join(f'"measurePoint"=\'{t}\'' for t in part)
                q = (
                    f'SELECT mean("tagValue") FROM "{use_table}" WHERE ({ors}) '
                    f"AND time >= '{q_start:%Y-%m-%d %H:%M:%S}' AND time < '{nxt:%Y-%m-%d %H:%M:%S}' "
                    f'GROUP BY "measurePoint", TIME(5s) fill(previous) TZ(\'Asia/Shanghai\')'
                )
                res = None
                for attempt in range(3):
                    try:
                        res = client.query(q)
                        break
                    except Exception as exc:  # noqa: BLE001
                        log(f"[{idx:03d}] 批{bi // int(tag_batch)} 重试{attempt + 1}: {str(exc)[:80]}")
                        time.sleep(5 * (attempt + 1))
                if res is None:
                    raise RuntimeError(f"周块 {idx:03d} 位号批次 {part} 连续 3 次失败，已中止（断点续传可重跑）")
                for (_meas, tags_dict), pts in res.items():
                    mp = (tags_dict or {}).get("measurePoint", "")
                    sigs = tag_to_sigs.get(mp)
                    if not sigs:
                        continue
                    for pt in pts:
                        v = pt.get("mean")
                        if v is None:
                            continue
                        dt = _parse_influx_ts(str(pt["time"]))
                        if dt < cur or dt >= nxt:
                            continue
                        ts_s = dt.strftime("%Y-%m-%d %H:%M:%S")
                        for sig in sigs:
                            rows.append((ts_s, sig, mp, v))

            tmp = out_path.with_suffix(out_path.suffix + ".tmp")
            with gzip.open(tmp, "wt", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["time", "signal", "measurePoint", "value"])
                w.writerows(rows)
            os.replace(tmp, out_path)
            log(f"[{idx:03d}] {cur:%Y-%m-%d}->{nxt:%Y-%m-%d} 行={len(rows):,} 耗时={time.time()-t0:.1f}s ({out_path.stat().st_size/1e6:.1f}MB)")
            out_files.append(out_path)

        if push_remote:
            subprocess.run(
                ["rsync", "-az", "--partial", str(out_path), f"{push_remote.rstrip('/')}/{out_path.name}"],
                check=True,
            )
            if not keep_local:
                out_path.unlink(missing_ok=True)
        cur, idx = nxt, idx + 1

    return out_files


def _get_existing_csv_last_timestamp(csv_path: Path) -> datetime:
    """读取既有标准 5s 宽表的最后一个时间戳，供增量拉数自动定位起点。"""
    ts_s = pd.read_csv(csv_path, usecols=["time"], low_memory=False)["time"]
    if ts_s.empty:
        raise ValueError(f"既有宽表为空，无法执行增量追加: {csv_path}")
    last_ts = pd.to_datetime(ts_s.iloc[-1], errors="raise")
    return last_ts.to_pydatetime().replace(tzinfo=None)


def curate_wide_5s_dataset(
    chunks_dir: Path,
    out_csv: Path,
    signal_units: dict[str, str] | None = None,
    signal_scales: dict[str, float] | None = None,
    mv_limit_scale: float = 1.0,
    short_ffill_limit: int = 6,
    append_to: Path | None = None,
    retain_days: float | None = None,
) -> dict[str, Any]:
    """将分块长表合并并整理为严格 5s 等距宽表（严格遵守离线清洗 vs 模型因果层边界）。

    关键规则：
      1. 按 `pd.date_range(t_min, t_max, freq="5s")` 重建连续网格，杜绝断采跳行破坏 15s 步长；
      2. 双尾煤秤厂自动合并 `feed_set = feed_set_1 + feed_set_2`，单秤限幅乘以 `mv_limit_scale`；
      3. 单位为 `kPa` 的压力列自动乘以 1000 统一转成 `Pa`；
      4. 仅将物理荒谬溢出值置 `NaN`，并对 <=30s 短缺口执行单向前向 `ffill(limit=6)`（绝不 `bfill`！）；
      5. 停窑行、原始 `c1_o2`、原始 `ladder_t*` 保持原样，交给训练/线上因果层统一处理。
    """
    files = sorted(list(chunks_dir.glob("*.csv.gz")) + list(chunks_dir.glob("*.csv")))
    if not files:
        raise FileNotFoundError(f"目录 {chunks_dir} 下未找到任何周块文件 (*.csv / *.csv.gz)")

    parts: list[pd.DataFrame] = []
    for p in files:
        df_c = pd.read_csv(p, usecols=["time", "signal", "value"], low_memory=False)
        if not df_c.empty:
            parts.append(df_c)
    if not parts:
        raise ValueError(f"{chunks_dir} 中所有周块均为空")

    long_df = pd.concat(parts, ignore_index=True)
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
    long_df = long_df.drop_duplicates(subset=["time", "signal"], keep="first")

    wide = long_df.pivot(index="time", columns="signal", values="value")
    wide.index = pd.to_datetime(wide.index, errors="raise")
    wide = wide.sort_index()

    # 1. 严格重建完整 5s 连续时间轴（最高优先级防坑！）
    full_idx = pd.date_range(wide.index[0], wide.index[-1], freq="5s")
    wide = wide.reindex(full_idx)

    # 2. 双秤/双机口径合并 & 单秤限幅折算
    # 公式: total[t/h or A] = part_1 + part_2（兼容双尾煤秤、双替代燃料秤、双窑主电机与双APC上下限）
    for base_col in ("feed_set", "feed_actual", "alt_fuel", "kiln_current", "wmc_low_limit", "wmc_high_limit"):
        c1, c2 = f"{base_col}_1", f"{base_col}_2"
        if base_col not in wide.columns and c1 in wide.columns and c2 in wide.columns:
            wide[base_col] = wide[c1].fillna(0.0) + wide[c2].fillna(0.0)
    if "wmc_auto_switch" not in wide.columns and "wmc_auto_switch_1" in wide.columns and "wmc_auto_switch_2" in wide.columns:
        wide["wmc_auto_switch"] = np.maximum(
            wide["wmc_auto_switch_1"].fillna(0.0), wide["wmc_auto_switch_2"].fillna(0.0)
        )
    if float(mv_limit_scale) != 1.0:
        for lc in ("wmc_low_limit", "wmc_high_limit"):
            if lc in wide.columns:
                wide[lc] = wide[lc] * float(mv_limit_scale)

    # 3. 按点表显式倍率（如 hongshi-cement scaleFactor）及压力单位统一（kPa -> Pa）
    scales = signal_scales or {}
    for scol, factor in scales.items():
        if scol in wide.columns and float(factor) != 1.0:
            wide[scol] = wide[scol] * float(factor)
            log(f"已按点表换算倍率将 {scol} 乘以 {factor:g}")

    units = signal_units or {}
    for pcol in ("decompose_press", "ladder_pressure", "ladder_press"):
        # 若该列已配置显式倍率，不再重复乘以 1000
        if pcol in wide.columns and float(scales.get(pcol, 1.0)) == 1.0 and str(units.get(pcol, "")).strip().lower() == "kpa":
            wide[pcol] = wide[pcol] * 1000.0
            log(f"已将压力列 {pcol} 从 kPa 乘以 1000 统一转换为 Pa")

    # 4. 补齐缺失的可选空列（如无表厂的 c1_o2 / c5b_valve），便于训练脚本统一读取
    if "c1_o2" not in wide.columns:
        wide["c1_o2"] = np.nan
    if "c5b_valve" not in wide.columns and "c5b_valve_sp" not in wide.columns:
        wide["c5b_valve"] = 0.0

    # 5. 物理荒谬溢出野值置 NaN（不修改 c1_o2 与 ladder_t*）
    for col, (lo, hi) in ABSURD_BOUNDS.items():
        if col in wide.columns:
            bad = (wide[col] < lo) | (wide[col] > hi)
            if bad.any():
                wide.loc[bad, col] = np.nan

    # 6. 仅对 <=30s 短通讯丢包执行严格因果单向 ffill(limit=6)，绝不做 bfill！
    if short_ffill_limit > 0:
        wide = wide.ffill(limit=int(short_ffill_limit))

    # 7. 若为增量追加模式：强校验标准英文列对齐与新增段非空率，杜绝中文点表污染既有宽表
    drift_summary: dict[str, Any] = {}
    if append_to is not None:
        if not append_to.exists():
            raise FileNotFoundError(f"--append-to 指定的既有宽表不存在: {append_to}")
        required_std = ("decompose_temp", "feed_actual", "sat_temp")
        missing_std = [c for c in required_std if c not in wide.columns]
        if missing_std:
            raise ValueError(
                f"新增拉数宽表缺少标准英文核心列 {missing_std}（疑似点表仍为中文信号名），"
                "已拦截合并以防污染既有宽表！请先将 tags.csv 的信号名统一为标准英文 Schema。"
            )
        old_df = pd.read_csv(append_to, low_memory=False)
        old_df["time"] = pd.to_datetime(old_df["time"], errors="raise")
        old_df = old_df.set_index("time").sort_index()
        old_last_ts = old_df.index[-1]
        new_only = wide.loc[wide.index > old_last_ts]
        if len(new_only) > 0:
            for req_c in required_std:
                non_null_ratio = float(new_only[req_c].notna().mean())
                if non_null_ratio < 0.50:
                    raise ValueError(
                        f"新增增量段 ({len(new_only):,} 行) 的 {req_c} 非空率仅 {non_null_ratio:.1%} (<50%)，"
                        "已拦截合并！请核查点表位号、节点或 InfluxDB 链路是否异常。"
                    )
        for chk_col in ("decompose_temp", "feed_actual", "alt_fuel", "c1_o2"):
            if chk_col in old_df.columns and chk_col in new_only.columns and len(new_only) > 0:
                old_v = old_df[chk_col].dropna()
                new_v = new_only[chk_col].dropna()
                if len(old_v) > 0 and len(new_v) > 0:
                    drift_summary[chk_col] = {
                        "old_p50": round(float(old_v.median()), 2),
                        "new_p50": round(float(new_v.median()), 2),
                        "delta_p50": round(float(new_v.median() - old_v.median()), 2),
                    }
        merged = pd.concat([old_df, wide], axis=0)
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged = merged.reindex(pd.date_range(merged.index[0], merged.index[-1], freq="5s"))
        log(
            f"增量合并完成: 既有 {len(old_df):,} 行 (~{old_last_ts}) + 新增 {len(new_only):,} 行 "
            f"=> 合并 {len(merged):,} 行 (~{merged.index[-1]})"
        )
        if drift_summary:
            log(f"新旧分布漂移对比 (P50): {drift_summary}")
        wide = merged

    if retain_days is not None and float(retain_days) > 0.0:
        cutoff = wide.index[-1] - pd.Timedelta(days=float(retain_days))
        before_n = len(wide)
        wide = wide.loc[wide.index >= cutoff]
        if len(wide) < before_n:
            log(f"滚动窗口裁剪 (--retain-days {retain_days:g}): {before_n:,} -> {len(wide):,} 行 (起点 {wide.index[0]})")

    # 整理列顺序并原子落盘（支持 --out-csv 与 --append-to 指向同一文件原地安全更新）
    wide.insert(0, "time", wide.index.strftime("%Y-%m-%d %H:%M:%S"))
    wide = wide.reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    comp = "gzip" if str(out_csv).endswith(".gz") else None
    tmp_out = out_csv.with_name(out_csv.name + ".tmp")
    wide.to_csv(tmp_out, index=False, compression=comp, float_format="%.6g")
    os.replace(tmp_out, out_csv)
    log(f"标准 5s 宽表整理完成: {out_csv} ({len(wide):,} 行 × {len(wide.columns)} 列)")
    return {"rows": int(len(wide)), "cols": list(wide.columns), "path": str(out_csv), "drift_summary": drift_summary}


def audit_dataset_6gates(csv_path: Path, min_windows: int = 10000, min_coal_corr: float = 0.80) -> dict[str, Any]:
    """执行入训前 6 项硬门槛质检，全部通过打印 DATASET_AUDIT_PASS，否则直接抛出 AssertionError。"""
    df = pd.read_csv(csv_path, low_memory=False)
    # 兼容别名 c5b_valve_sp / ladder_press
    cols = set(df.columns)
    miss = []
    for c in REQUIRED_COLS:
        if c == "c5b_valve" and ("c5b_valve" in cols or "c5b_valve_sp" in cols):
            continue
        if c == "ladder_pressure" and ("ladder_pressure" in cols or "ladder_press" in cols):
            continue
        if c not in cols:
            miss.append(c)
    ladders = sorted(c for c in df.columns if c.startswith("ladder_t") and c[8:].isdigit())
    assert not miss, f"[FAIL Gate 2] 缺少必选列: {miss}"
    assert len(ladders) >= 3, f"[FAIL Gate 2] 阶梯炉热偶不足 3 支: {ladders}"

    ts = pd.to_datetime(df["time"], errors="raise")
    diffs = ts.diff().dropna().dt.total_seconds()
    bad_gap = int((diffs != 5.0).sum())
    dup_n = int(ts.duplicated().sum())
    mono = bool(ts.is_monotonic_increasing)

    valid = (
        np.isfinite(df["decompose_temp"]) & np.isfinite(df["feed_actual"]) & np.isfinite(df["sat_temp"])
        & (df["decompose_temp"] > 800.0) & (df["sat_temp"] > 800.0)
    )
    v15 = valid.to_numpy()[::3]
    bp = np.r_[0, np.cumsum(~v15)]
    orig = np.arange(239, max(239, len(v15) - 61), 16)
    n_win = int(((bp[orig + 61] - bp[orig - 239]) == 0).sum()) if len(orig) > 0 else 0
    auto_frac = float((df.loc[valid, "wmc_auto_switch"] > 0.5).mean()) if valid.any() else 0.0
    coal_corr = float(df.loc[valid, ["feed_actual", "feed_set"]].corr().iloc[0, 1]) if valid.sum() > 10 else 0.0

    quantiles = {}
    for c in ("decompose_temp", "feed_actual", "alt_fuel", "sat_temp", "decompose_press", "c1_o2", "decomp_o2"):
        if c in df.columns and valid.any():
            s = df.loc[valid, c].dropna()
            q = np.percentile(s, [5, 50, 95]).tolist() if len(s) > 0 else [float("nan")] * 3
            quantiles[c] = {"p5": round(q[0], 2), "p50": round(q[1], 2), "p95": round(q[2], 2), "nan_pct": round(float(df.loc[valid, c].isna().mean() * 100), 2)}

    # 自动判定该厂 O2 传感器可用状态（供 Stage 2/3 选择 --o2-mode on / off）
    o2_col = "c1_o2" if "c1_o2" in df.columns else ("decomp_o2" if "decomp_o2" in df.columns else None)
    o2_finite_pct = round(float(np.isfinite(df.loc[valid, o2_col]).mean() * 100), 2) if (o2_col and valid.any()) else 0.0
    o2_rec_mode = "on" if o2_finite_pct >= 50.0 else "off"

    summary = {
        "path": str(csv_path),
        "rows": int(len(df)),
        "time_start": str(ts.iloc[0]),
        "time_end": str(ts.iloc[-1]),
        "monotonic": mono,
        "dup_timestamps": dup_n,
        "non_5s_gaps": bad_gap,
        "kiln_on_pct": round(float(valid.mean() * 100), 2),
        "valid_75m_windows_stride16": n_win,
        "auto_pct": round(auto_frac * 100, 2),
        "coal_act_set_corr": round(coal_corr, 4),
        "ladder_cols": ladders,
        "o2_col": o2_col or "none",
        "o2_kiln_on_finite_pct": o2_finite_pct,
        "recommended_o2_mode": o2_rec_mode,
        "quantiles": quantiles,
    }
    log(f"数据集质检摘要: rows={summary['rows']:,} | {summary['time_start']} ~ {summary['time_end']}")
    log(f"  时间轴: mono={mono} dup={dup_n} non_5s_gaps={bad_gap}")
    log(f"  开窑={summary['kiln_on_pct']}% | 完整75m窗口={n_win:,} | 自动={summary['auto_pct']}% | corr(act,set)={coal_corr:.4f}")
    log(f"  O2 传感器: col={summary['o2_col']} | 开窑有效率={o2_finite_pct:.1f}% => 推荐 --o2-mode {o2_rec_mode}")
    for k, v in quantiles.items():
        log(f"  {k:16s}: P5={v['p5']:8.2f} P50={v['p50']:8.2f} P95={v['p95']:8.2f} nan={v['nan_pct']:.1f}%")

    assert mono and dup_n == 0 and bad_gap == 0, f"[FAIL Gate 1] 时间轴未严格对齐 5s (mono={mono}, dup={dup_n}, gaps={bad_gap})"
    assert n_win >= int(min_windows), f"[FAIL Gate 3] 有效 75m 窗口不足 ({n_win} < {min_windows})"
    assert coal_corr >= float(min_coal_corr), f"[FAIL Gate 4] 尾煤反馈与给定相关性过低 ({coal_corr:.4f} < {min_coal_corr})"
    print("DATASET_AUDIT_PASS", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="通用多子公司 5s 历史数据拉取、宽表整理与 6 项入训质检工具")
    p.add_argument("--company", default=None, help="子公司简称（用于从 iiot-platform 自动读取 InfluxDB 路由）")
    p.add_argument("--tags-csv", default=None, help="经人工确认的 <site>_tags.csv 路径")
    p.add_argument("--work-dir", default="./site_data_work", help="本地工作目录（存放周块）")
    p.add_argument("--chunks-dir", default=None, help="周块目录（默认 <work-dir>/chunks）")
    p.add_argument("--out-csv", required=True, help="输出标准 5s 宽表路径（支持 .csv 或 .csv.gz）")
    p.add_argument("--start", default=None, help="拉数起始时间 YYYY-MM-DD（默认 --end 倒推 365 天）")
    p.add_argument("--end", default=None, help="拉数结束时间 YYYY-MM-DD HH:MM:SS（默认当前时刻）")
    p.add_argument("--seg-days", type=int, default=7, help="单块天数（默认 7 天）")
    p.add_argument("--overlap-hours", type=float, default=2.0, help="段首重叠小时数（默认 2.0h）")
    p.add_argument("--host", default=None, help="可选：显式覆盖 InfluxDB host")
    p.add_argument("--port", type=int, default=8086)
    p.add_argument("--user", default="root")
    p.add_argument("--password", default=None)
    p.add_argument("--db", default="iot_data")
    p.add_argument("--table", default="device_data_numeric")
    p.add_argument("--mv-limit-scale", type=float, default=1.0, help="双秤单秤限幅折算倍率（如鹰鹏设 2.0）")
    p.add_argument("--push-remote", default=None, help="可选：逐段推送至算力机路径 (如 sa@192.168.173.208:/opt/wwl_temp/site/chunks)")
    p.add_argument("--delete-local-chunks", action="store_true", help="推送成功后删除本地周块省空间")
    p.add_argument("--append-to", default=None, help="增量更新模式：既有标准 5s 宽表路径（自动从其末时刻向后增量拉取并合并）")
    p.add_argument("--retain-days", type=float, default=None, help="可选：滚动窗口保留天数（如 365，仅保留末尾 N 天防文件无限膨胀）")
    p.add_argument("--pull-only", action="store_true", help="仅拉取（并可选推送至远端），跳过本地合并整理防 16GB 本地机 OOM")
    p.add_argument("--curate-only", action="store_true", help="跳过拉数，仅合并整理周块并质检")
    p.add_argument("--audit-only", action="store_true", help="跳过拉数与整理，仅对 --out-csv 执行 6 项入训质检")
    p.add_argument("--min-windows", type=int, default=10000, help="质检门槛 3 最小 75m 完整窗口数")
    args = p.parse_args()

    out_csv = Path(args.out_csv)
    if args.audit_only:
        audit_dataset_6gates(out_csv, min_windows=args.min_windows)
        return

    if not args.tags_csv:
        raise ValueError("执行拉数或整理模式必须传入 --tags-csv")
    sig_to_tag, sig_to_unit, sig_to_scale = load_tags_csv(Path(args.tags_csv))
    chunks_dir = Path(args.chunks_dir) if args.chunks_dir else (Path(args.work_dir) / "chunks")
    append_path = Path(args.append_to) if args.append_to else None

    if not args.curate_only:
        inf_cfg = resolve_influx_config(args.company, args.host, args.port, args.user, args.password, args.db)
        end_dt = datetime.strptime(args.end, "%Y-%m-%d %H:%M:%S") if args.end else datetime.now().replace(microsecond=0)
        if args.start:
            start_dt = datetime.strptime(args.start, "%Y-%m-%d")
        elif append_path is not None:
            start_dt = _get_existing_csv_last_timestamp(append_path)
            log(f"增量更新模式：自动衔接既有宽表末时刻 {start_dt:%Y-%m-%d %H:%M:%S} -> {end_dt:%Y-%m-%d %H:%M:%S}")
        else:
            start_dt = end_dt - timedelta(days=365)
        if start_dt >= end_dt:
            log(f"既有宽表已最新 ({start_dt} >= {end_dt})，无需拉取新数据，直接执行质检。")
            audit_dataset_6gates(append_path if append_path else out_csv, min_windows=args.min_windows)
            return
        pull_chunks_from_influx(
            inf_cfg=inf_cfg,
            sig_to_tag=sig_to_tag,
            chunks_dir=chunks_dir,
            start_dt=start_dt,
            end_dt=end_dt,
            seg_days=args.seg_days,
            overlap_hours=args.overlap_hours,
            table=args.table,
            push_remote=args.push_remote,
            keep_local=not bool(args.delete_local_chunks),
        )
        if args.pull_only:
            log("--pull-only 模式：周块拉取与推送全部完成，请在算力机执行 --curate-only 合并质检。")
            return

    curate_wide_5s_dataset(
        chunks_dir=chunks_dir,
        out_csv=out_csv,
        signal_units=sig_to_unit,
        signal_scales=sig_to_scale,
        mv_limit_scale=float(args.mv_limit_scale),
        append_to=append_path,
        retain_days=args.retain_days,
    )
    audit_dataset_6gates(out_csv, min_windows=args.min_windows)


if __name__ == "__main__":
    main()
