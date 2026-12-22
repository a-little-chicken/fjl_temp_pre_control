"""崇左汇鑫 kiln_feed 空值段补齐拉数脚本（只读 InfluxDB，输出 time,kiln_feed 两列 15s 网格 gz）。

背景（S1 发现）：`NA_431RS01_SI.VALUE`（原 hx_tags.csv 选用的入窑生料量）在 2026-08-20 15:27 之前
100% 无数据，导致训练段 kiln_feed 92.9% NaN；而 `NA_431RS01_FK.VALUE` 全年 12 个月均有数据
（逐月 count 探测已确认），且在有 SI 的重叠期两路同刻数值几乎相同（差值均值 −0.0001 t/h、
max_abs 0.725、Pearson r = 0.99884）→ 可用 FK 补齐历史空值段，且口径无偏。

用法：
  set -a; . /home/sa/.config/fjl/influx.env; set +a
  python3 scripts/hx_pull_kiln_feed_fk.py --out /opt/wwl_temp/hx_fjl/kiln_feed_fk_gap.csv.gz

输出：两列 `time,kiln_feed`（5s 原始时间轴，按天分段查询后合并），供 hx_merge_kiln_feed_fk.py 回填。
"""

from __future__ import annotations

import argparse
import gzip
import os
import time
from datetime import datetime, timedelta

import pandas as pd
from influxdb import InfluxDBClient

TAG = "NA_431RS01_FK.VALUE"
TABLE = "device_data_numeric"


def pull_window(client: InfluxDBClient, start: datetime, end: datetime, seg_days: int = 7) -> pd.DataFrame:
    """按 seg_days 分段查询 5s 网格均值，避免单次大窗查询超时。"""
    frames = []
    cur = start
    while cur < end:
        nxt = min(cur + timedelta(days=seg_days), end)
        q = (
            f'SELECT mean("tagValue") FROM "{TABLE}" '
            f'WHERE "measurePoint"=\'{TAG}\' '
            f"AND time >= '{cur:%Y-%m-%d %H:%M:%S}' AND time < '{nxt:%Y-%m-%d %H:%M:%S}' "
            "GROUP BY TIME(5s) fill(previous) TZ('Asia/Shanghai')"
        )
        for attempt in range(3):
            try:
                res = client.query(q)
                pts = list(res.get_points())
                break
            except Exception as exc:  # noqa: BLE001
                print(f"[{cur:%Y-%m-%d}] 重试{attempt + 1}: {str(exc)[:90]}", flush=True)
                time.sleep(5 * (attempt + 1))
                pts = []
        else:
            pts = []
        if pts:
            df = pd.DataFrame({"time": [p["time"] for p in pts], "kiln_feed": [p.get("mean") for p in pts]})
            frames.append(df)
        print(f"{cur:%Y-%m-%d} → {nxt:%Y-%m-%d}  行数={len(pts)}", flush=True)
        cur = nxt
    if not frames:
        return pd.DataFrame(columns=["time", "kiln_feed"])
    out = pd.concat(frames, ignore_index=True)
    out["time"] = pd.to_datetime(out["time"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d %H:%M:%S")
    # 去掉 InfluxDB 的 fill(previous) 在真正无数据段注入的 NaN，并去重
    out = out.dropna(subset=["kiln_feed"]).drop_duplicates(subset=["time"]).sort_values("time")
    return out.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="拉取 NA_431RS01_FK.VALUE 以补齐 kiln_feed 历史空值段")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=19111, help="sa-208 上 192.168.111.221:8086 的 SSH 转发端口")
    ap.add_argument("--start", default="2025-12-16 00:00:00")
    ap.add_argument("--end", default="2026-08-22 00:00:00", help="原 SI 首有效时刻 2026-08-20 15:27，留 2 天余量")
    ap.add_argument("--seg-days", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pw = os.getenv("INFLUX_PASSWORD", "")
    client = InfluxDBClient(host=args.host, port=args.port, username="root", password=pw,
                            database="iot_data", timeout=90)
    df = pull_window(client, datetime.strptime(args.start, "%Y-%m-%d %H:%M:%S"),
                     datetime.strptime(args.end, "%Y-%m-%d %H:%M:%S"), args.seg_days)
    print(f"合计有效行数={len(df)} 时间范围={df['time'].iloc[0] if len(df) else None} → {df['time'].iloc[-1] if len(df) else None}")
    with gzip.open(args.out, "wt", encoding="utf-8", newline="") as fh:
        df.to_csv(fh, index=False)
    print("已写出:", args.out)


if __name__ == "__main__":
    main()
