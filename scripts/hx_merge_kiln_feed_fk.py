"""把 NA_431RS01_FK.VALUE 拉出的历史段合入 hx_5s_all.csv.gz，补齐 kiln_feed 空值（只补 NaN，不改原值）。

口径依据：
- SI 位号（原 hx_tags.csv 选用）在 2026-08-20 15:27:35 之前 100% 无数据（2026-08 之后逐月有效）；
- FK 位号全年 12 个月均有数据（逐月 count 探测已确认，含近 6 天逐日仍在更新）；
- 与 SI 重叠期（2026-11-20 同刻 4,320 个 5s 样）两路完全一致：差值均值 −0.0001 t/h、max_abs 0.725、Pearson r = 0.99884
  → 可用 FK 补齐历史空值段，口径无偏；
- 时间戳注意：InfluxDB Python 客户端 get_points 返回的是 UTC（无 tz 后缀），必须 +8h 转为北京时间再对齐宽表格点。

用法：
  python3 scripts/hx_merge_kiln_feed_fk.py \
    --csv /opt/wwl_temp/hx_fjl/hx_5s_all.csv.gz \
    --fk-gz /opt/wwl_temp/hx_fjl/kiln_feed_fk_gap.csv.gz \
    --out /opt/wwl_temp/hx_fjl/hx_5s_all_kf.csv.gz
"""

from __future__ import annotations

import argparse

import pandas as pd

UTC_TO_CST_HOURS = 8


def main() -> None:
    ap = argparse.ArgumentParser(description="用 FK.VALUE 补齐 kiln_feed 历史空值段")
    ap.add_argument("--csv", required=True, help="原标准 5s 宽表 (.csv/.csv.gz)")
    ap.add_argument("--fk-gz", required=True, help="FK 拉数结果 (time,kiln_feed) .csv.gz，time 为 UTC")
    ap.add_argument("--out", required=True, help="输出合并后宽表 (.csv.gz)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, low_memory=False)
    n_before = int(df["kiln_feed"].isna().sum())

    fk = pd.read_csv(args.fk_gz)
    fk["time"] = (pd.to_datetime(fk["time"]) + pd.Timedelta(hours=UTC_TO_CST_HOURS)).dt.strftime("%Y-%m-%d %H:%M:%S")
    df["time"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d %H:%M:%S")

    fk_map = fk.drop_duplicates(subset=["time"]).set_index("time")["kiln_feed"]
    na_mask = df["kiln_feed"].isna()
    fill_vals = df.loc[na_mask, "time"].map(fk_map)
    n_filled = int(fill_vals.notna().sum())
    df.loc[na_mask, "kiln_feed"] = fill_vals.where(fill_vals.notna())

    n_after = int(df["kiln_feed"].isna().sum())
    print(f"原 NaN 数={n_before}  回填成功={n_filled}  回填后仍 NaN={n_after}")
    print(f"kiln_feed 有效值 P50={float(df['kiln_feed'].median()):.1f} t/h  P5={float(df['kiln_feed'].quantile(0.05)):.1f}  P95={float(df['kiln_feed'].quantile(0.95)):.1f}")
    df.to_csv(args.out, index=False, compression="gzip")
    print("已写出:", args.out)


if __name__ == "__main__":
    main()
