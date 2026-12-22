#!/usr/bin/env python3
"""崇左汇鑫接入：候选位号双窗（7d/90d）统计体检（epoch 时间戳版，避免时区歧义）。

用法:
  python3 scripts/health_check_hx.py --company 汇鑫 --tags TAG1 TAG2 ...
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pull_and_curate_5s import resolve_influx_config  # noqa: E402

TABLE = "device_data_numeric"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def query_window(client, tags: list[str], start_ns: int, end_ns: int, bucket_s: int, batch: int = 6) -> dict[str, np.ndarray]:
    # 该 InfluxDB 版本批量 OR + GROUP BY "measurePoint" 会丢失位号键，故逐位号查询。
    out: dict[str, list[float]] = {t: [] for t in tags}
    for i, t in enumerate(tags):
        q = (
            f'SELECT mean("tagValue") FROM "{TABLE}" WHERE "measurePoint"=\'{t}\' '
            f'AND time >= {start_ns} AND time < {end_ns} '
            f'GROUP BY TIME({bucket_s}s)'
        )
        pts = []
        for attempt in range(3):
            try:
                pts = list(client.query(q).get_points())
                break
            except Exception as exc:  # noqa: BLE001
                log(f"tag {t} attempt {attempt+1} failed: {repr(exc)[:120]}")
                time.sleep(2)
        for pt in pts:
            v = pt.get("mean")
            if v is not None:
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if not np.isnan(fv):
                    out[t].append(fv)
        if (i + 1) % 10 == 0:
            log(f"{i+1}/{len(tags)} tags done")
    return {t: np.asarray(v, dtype=float) for t, v in out.items()}


def summarize(tag: str, days: int, arr: np.ndarray) -> dict:
    if arr.size == 0:
        return {"tag": tag, "days": days, "n": 0}
    p1, p50, p99 = np.percentile(arr, [1, 50, 99])
    uniq = len(np.unique(np.round(arr, 4)))
    med = float(np.median(arr))
    return {
        "tag": tag, "days": days, "n": int(arr.size),
        "P1": round(float(p1), 3), "P50": round(float(p50), 3), "P99": round(float(p99), 3),
        "min": round(float(arr.min()), 3), "max": round(float(arr.max()), 3),
        "mean": round(float(arr.mean()), 3), "std": round(float(arr.std()), 3),
        "nunique": uniq,
        "frozen_ratio": round(float((arr == med).mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--company", default="汇鑫")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", default="/tmp/hx_health.csv")
    args = ap.parse_args()

    from influxdb import InfluxDBClient
    cfg = resolve_influx_config(args.company, None, 8086, "root", None, "iot_data")
    client = InfluxDBClient(host=cfg["host"], port=cfg["port"], username=cfg["user"],
                            password=cfg["password"], database=cfg["db"], timeout=60000)
    now_ns = time.time_ns()
    rows: list[dict] = []
    for days, bucket in ((7, 60), (90, 300)):
        start_ns = now_ns - days * 86400 * 10**9
        log(f"=== {days}d window, bucket={bucket}s ===")
        data = query_window(client, args.tags, start_ns, now_ns, bucket)
        for t in args.tags:
            rows.append(summarize(t, days, data.get(t, np.asarray([]))))
    # 写 CSV
    import csv
    fields = ["tag", "days", "n", "P1", "P50", "P99", "min", "max", "mean", "std", "nunique", "frozen_ratio"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    # 打印 90d 视图
    print(f"\n{'tag':32s} {'n':>6s} {'P1':>9s} {'P50':>9s} {'P99':>9s} {'min':>9s} {'max':>9s} {'std':>8s} {'uniq':>6s} {'frozen':>7s}")
    for r in rows:
        if r["days"] != 90:
            continue
        if r["n"] == 0:
            print(f"{r['tag']:32s} {0:>6d}   -- NO DATA --")
            continue
        print(f"{r['tag']:32s} {r['n']:>6d} {r['P1']:>9} {r['P50']:>9} {r['P99']:>9} {r['min']:>9} {r['max']:>9} {r['std']:>8} {r['nunique']:>6d} {r['frozen_ratio']:>7}")
    print(f"\nstats written to {args.out}")


if __name__ == "__main__":
    main()
