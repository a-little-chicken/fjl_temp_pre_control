"""崇左汇鑫入窑生料量两候选位号覆盖探测（只读诊断）。

A) 近 6 天逐日覆盖：确认 NA_431RS01_FK.VALUE 与 NA_431RS01_SI.VALUE 当前是否都在更新；
   若两路都在更新，则 service_config 的 kiln_feed 可继续用 SI，仅历史段需 FK 补齐。
"""

import os

from influxdb import InfluxDBClient

TABLE = "device_data_numeric"


def main() -> None:
    pw = os.getenv("INFLUX_PASSWORD", "")
    client = InfluxDBClient(host="127.0.0.1", port=19111, username="root", password=pw,
                            database="iot_data", timeout=40)
    start, end = "2026-12-16 00:00:00", "2026-12-22 16:00:00"
    for tag in ("NA_431RS01_FK.VALUE", "NA_431RS01_SI.VALUE"):
        ors = '"measurePoint"=\'' + tag + '\''
        q = (
            'SELECT count("tagValue"), mean("tagValue") FROM "' + TABLE + '" '
            f"WHERE ({ors}) AND time >= '{start}' AND time < '{end}' "
            "GROUP BY TIME(1d) fill(none) TZ('Asia/Shanghai')"
        )
        try:
            res = client.query(q)
            pts = [(str(p.get("time"))[:19], p.get("count"),
                    None if p.get("mean") is None else round(p["mean"], 1)) for p in res.get_points()]
            print(tag, flush=True)
            for p in pts:
                print("   ", p, flush=True)
        except Exception as exc:  # noqa: BLE001
            print(tag, "ERR", str(exc)[:120], flush=True)


if __name__ == "__main__":
    main()
