"""核对崇左汇鑫入窑生料量 FK.VALUE 与 SI.VALUE 在重叠期的一致性（只读诊断）。

目的：若要把 kiln_feed 历史空值段（2026-08-20 15:27 之前）用 NA_431RS01_FK.VALUE 补齐，
必须先证明两路在 SI 有数据的重叠期内是同一工程量、同倍率（差值≈0、相关≈1）。
"""

import os

import numpy as np
import pandas as pd
from influxdb import InfluxDBClient


def main() -> None:
    pw = os.getenv("INFLUX_PASSWORD", "")
    client = InfluxDBClient(host="127.0.0.1", port=19111, username="root", password=pw,
                            database="iot_data", timeout=90)
    # 重叠期：SI 在 2026-08-20 之后有数据  → 取 2026-11-20 全天做同刻对照
    start, end = "2026-11-20 06:00:00", "2026-11-20 12:00:00"
    ors = " OR ".join(f'"measurePoint"=\'{t}\'' for t in ("NA_431RS01_SI.VALUE", "NA_431RS01_FK.VALUE"))
    q = (
        'SELECT mean("tagValue") FROM "device_data_numeric" WHERE (' + ors + ') '
        f"AND time >= '{start}' AND time < '{end}' "
        "GROUP BY \"measurePoint\", TIME(5s) fill(previous) TZ('Asia/Shanghai')"
    )
    res = client.query(q)
    cols = {}
    for (_meas, tags), pts in res.items():
        mp = (tags or {}).get("measurePoint", "")
        s = pd.Series({pd.Timestamp(p["time"]).tz_localize(None): p["mean"] for p in pts})
        cols[mp] = s
    a = cols.get("NA_431RS01_SI.VALUE")
    b = cols.get("NA_431RS01_FK.VALUE")
    if a is None or b is None:
        print("缺少位号数据", list(cols.keys()))
        return
    df = pd.concat([a.rename("SI"), b.rename("FK")], axis=1).dropna()
    d = df["FK"] - df["SI"]
    print("同刻对齐样本数:", len(df))
    print("SI mean", round(float(df["SI"].mean()), 2), "FK mean", round(float(df["FK"].mean()), 2))
    print("差值 mean", round(float(d.mean()), 4), "max_abs", round(float(d.abs().max()), 3))
    print("Pearson r:", round(float(np.corrcoef(df["SI"], df["FK"])[0, 1]), 5))


if __name__ == "__main__":
    main()
