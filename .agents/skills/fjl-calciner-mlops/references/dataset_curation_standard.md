# 分解炉预测数据集整理、清洗边界与质检标准

原始周块拉取完毕后，必须严格按本标准整理为可入训的 **标准 5s 宽表（`<site>_5s_all.csv` 或 `.csv.gz`）** 并通过 6 项入训质检，严禁把未经时间轴对齐或口径混杂的原始表直接喂进训练脚本。

---

## 1. 标准 5s 宽表 Schema（精确列名与物理单位）

`model_1116/v10_compact_forecaster.py`（`load_v10_data()`）直接按以下列名读取，整理宽表时必须严格对齐：

### 1.1 必选 13 列 + 可选 O2 传感器列
| 列名 | 含义 | 强制单位 | 整理口径与校验要求 |
|---|---|---|---|
| `time` | 时间戳 | `YYYY-MM-DD HH:MM:SS` | 北京时间（`Asia/Shanghai`），**严格全表等距 5s**、零重复、零倒序 |
| `decompose_temp` | 分解炉出口温度 | ℃ | 主目标列；开窑筛选条件 `> 800℃` |
| `feed_actual` | 尾煤实际总流量 | t/h | 物理反馈坐标系；双秤厂须为**双秤总和** |
| `feed_set` | 尾煤给定总流量 | t/h | 控制器指令坐标系；双秤厂整理为 `feed_set_1 + feed_set_2` |
| `kiln_feed` | 入窑生料投料量 | t/h | 用于稳态热平衡替代率拟合 |
| `alt_fuel` | 替代燃料实际流量 | t/h | 多皮带秤厂合并总和；物理范围 `[0, 40]` |
| `c5b_valve` | 分料阀给定/反馈 | % | 允许别名 `c5b_valve_sp`；无分料阀厂填常值 `0.0` |
| `sat_temp` | 二次风温 | ℃ | 开窑筛选条件 `> 800℃` |
| `kiln_current` | 窑主电机总电流 | A | 双电机窑须为**两台电流之和** |
| `decompose_press` | 分解炉出口压力 | Pa | 若原表为 `kPa`，**必须 ×1000 统一转成 `Pa`** |
| `decompose_temp_sp` | 分解炉温度设定值 | ℃ | 与现场 APC 实际设定一致，合理范围 `[750, 1050]` |
| `wmc_auto_switch` | 尾煤自动投运开关 | 0/1 | 允许含 `0~1` 过渡值，训练侧以 `> 0.5` 判自动 |
| `ladder_pressure` | 阶梯炉顶部负压 | Pa | 允许别名 `ladder_press`；若原表为 `kPa` 须 ×1000 转 `Pa` |
| `c1_o2`（或 `decomp_o2`，**可选**） | C1 / 分解炉出口氧量 | % | **支持有/无 O2 双模式**：有表时保留原始值（含反吹）并自动启用有 O2 模式；若该厂 C1 与分解炉出口均无传感器，可省略该列或填 `NaN`，训练与质检自动识别并切换为无 O2 模式（`--o2-mode off` / `auto`） |

### 1.2 阶梯炉温度列与强烈推荐列
- **阶梯炉温度列（至少 3 支健康偶）**：统一命名为 `ladder_t<数字>`（如 `ladder_t1, ladder_t5..t10` 或 `ladder_t06..t10`），训练侧自动识别全部 `ladder_t*` 列并执行抗断偶中位聚合。
- **APC 尾煤限幅列（强烈推荐）**：`wmc_low_limit`（t/h）、`wmc_high_limit`（t/h）——**双秤厂若原位号为单秤限幅，必须在宽表整理阶段乘以 `mv_limit_scale`（如 `2.0`）折算为总煤量限幅**，与 `feed_actual`/`feed_set` 同口径。
- **扩展参考列（可选保留）**：如 `decomp_o2`、`decomp_co`、`kiln_head_feed` 等可留在宽表中供 EDA 与排障，训练脚本按 `usecols` 自动按需读取，不影响主流程。

---

## 2. 合并与清洗边界铁律（严格防泄漏、训练/线上 100% 同源）

### 2.1 必须在离线宽表整理层完成的 4 件事
1. **严格重建连续 5s 时间轴（最高优先级防坑！）**：
   - 长表转宽表后，**必须**按 `full_idx = pd.date_range(t_min, t_max, freq="5s")` 执行 `df.reindex(full_idx)`。
   - **原因**：`v10_compact_forecaster.py` 通过 `frame.iloc[::3]` 直接按行号步长 3 抽取 15s 序列。若断采时段缺行未补空行，跳行拼接会把停机前后的时间戳强行粘成“假 15s”，严重污染物理卷积核与滑窗真值！
2. **跨厂单位与秤台口径统一**：
   - 双秤求和（`feed_set = feed_set_1 + feed_set_2`）、单秤限幅倍率折算（`wmc_low/high_limit *= 2.0`）、双电机电流求和、压力 `kPa → Pa`。
3. **极端传感器荒谬野值置 `NaN`**：
   - 仅剔除物理不可能的溢出值（如 `decompose_temp < 0 或 > 1500`、`feed_actual < 0 或 > 60`、`alt_fuel < 0 或 > 50`、`sat_temp < 0 或 > 1600`），置为 `NaN`。
4. **短缺口因果前向补齐限制**：
   - 允许对 ≤ 30 秒的瞬时通讯丢包做**单向前向填充** `ffill(limit=6)`；
   - **严禁使用 `bfill()`、线性插值或全局均值填充主目标 `decompose_temp` 与 `feed_actual`**；超过 30 秒的断采长缺口保留 `NaN`，让训练侧 `bad_prefix` 窗口掩码自动跳过。

### 2.2 严禁在离线整理层动手的 3 件事（交给模型因果层统一处理）
1. **严禁删除停窑行**：停窑行必须留在 5s 连续时间轴上，由训练侧 `valid = (decompose_temp > 800) & (sat_temp > 800)` 自动排除，确保任何滑窗内 240+60 步均为连续开窑运行。
2. **严禁离线平滑或手工切除 `C1_O2` 反吹尖峰**：保留原始值，由 `causal_clean_o2_v10` 在训练与线上执行完全一致的严格因果清洗与冻结屏蔽。
3. **严禁离线删除或插值替换烧穿的阶梯炉热偶**：保留原始列与数值（如恒 400℃ 证据），由 `aggregate_healthy_ladder_temps` 统一实时踢除。

---

## 3. 可配置时序切分逻辑与防泄漏隔离标准

**严禁随机打乱（Random Split）！** `model_1116/v10_compact_forecaster.py`（`resolve_time_splits()`）原生提供 **3 种可配置时序切分模式 + 全量锁模模式**，全部满足两条防泄漏铁律：
1. **≥ 60 分钟边界隔离带**（`--buffer-gap-minutes 60`）：
   - `Train`：`t_end < cut_ts`（连同未来 15min 真值严格落在切分点之前）
   - `Dev`：`t_orig >= cut_ts + 60m` 且 `t_end < val_end_ts`（过去 60min 历史输入 0% 跨越训练集）
   - `Blind`：`t_orig >= val_end_ts + 60m` 且 `t_end < blind_end_ts`
   - `Post-Blind`：`t_orig >= blind_end_ts + 60m`
2. **先验与统计量仅在 `Train` 拟合**：`heat_balance_beta`、`af_gain`、`ctrl_params`、`coal_mean/scale` 严格只在 `times < cut_ts` 上标定，严禁偷看验证/盲测集。

### 三种切分模式选型表

| 切分模式（`--split-mode`） | 关键 CLI 参数 | 切分计算逻辑 | 适用场景 |
|---|---|---|---|
| **`auto_ratio`（新子公司默认推荐）** | `--split-ratios 0.70,0.10,0.10,0.10` | 先筛出全部有效开窑 75min 窗口 `origins`，按序位切分 `70/10/10/10%` 反推时间戳，再插 60min 隔离带 | **任意新厂（3~12 个月通用）**，天然免疫中间 10~20 天停窑大修，保证四段均非空 |
| **`auto_days`** | `--dev-days 14 --blind-days 15 --post-blind-days 20` | 从数据实际末尾 `t_max` 倒推日历天数定界（设 `--post-blind-days 0` 可切为 3 段） | 近 2 个月连续无大修、希望按固定周/月日历考卷验收的厂 |
| **`fixed`** | `--train-end ... --val-end ... --blind-end ...` | 严格按指定时间戳切分（未传时兼容兴业基准 `2026-10-01 / 10-15 / 10-30`） | 跨版本公平 A/B 复现（如锁定某次大波动/故障月作为统一考卷） |
| **`--full-train`（上线锁模）** | `--full-train --dev-days 14` | 合并全量窗口训练 10 轮余弦退火锁模末轮；末尾 `dev_days`（若停窑则回退末 10% 窗口）仅作收敛自检 | 评测版通过全部 5 项硬门槛后的最终投产权重 |

> **自动防呆与留痕**：若切分后 `Train` 或 `Dev` 为空（例如新厂误用了默认兴业日期），程序直接 `ValueError` 中止阻止跑废；每次训练实际生效的边界与样本数均自动落盘至 `protocol.json["split_config"]`。短周期厂（3~6 个月）建议同步将 `--window-stride` 从 `16`（4min）密化至 `8`（2min）补足训练窗口量。

---

## 4. 数据集入训前 6 项一键质检脚本

宽表生成后，在 `sa@192.168.173.208` 运行以下质检命令，**6 项全部 PASS 方可启动 Stage 2 训练**：

```bash
python3 -c '
import sys, numpy as np, pandas as pd

path = sys.argv[1]
req = [
    "time", "decompose_temp", "feed_actual", "feed_set", "kiln_feed", "alt_fuel",
    "c5b_valve", "sat_temp", "kiln_current", "decompose_press",
    "decompose_temp_sp", "wmc_auto_switch", "ladder_pressure",
]  # c1_o2 / decomp_o2 为可选列，无表厂自动识别为 --o2-mode off
df = pd.read_csv(path, low_memory=False)
miss = [c for c in req if c not in df.columns]
ladders = sorted(c for c in df.columns if c.startswith("ladder_t") and c[8:].isdigit())
assert not miss, f"缺少必选列: {miss}"
assert len(ladders) >= 3, f"阶梯炉热偶不足 3 支: {ladders}"

ts = pd.to_datetime(df["time"])
diffs = ts.diff().dropna().dt.total_seconds()
bad_gap = int((diffs != 5.0).sum())
dup_n = int(ts.duplicated().sum())
mono = bool(ts.is_monotonic_increasing)

valid = (
    np.isfinite(df["decompose_temp"]) & np.isfinite(df["feed_actual"]) & np.isfinite(df["sat_temp"])
    & (df["decompose_temp"] > 800.0) & (df["sat_temp"] > 800.0)
)
# 按 15s (iloc[::3]) 估算连续 75min (240+60 步) 完整开窑窗口数（stride=16）
v15 = valid.to_numpy()[::3]
bp = np.r_[0, np.cumsum(~v15)]
orig = np.arange(239, len(v15) - 61, 16)
n_win = int(((bp[orig + 61] - bp[orig - 239]) == 0).sum())
auto_frac = float((df.loc[valid, "wmc_auto_switch"] > 0.5).mean())
coal_corr = float(df.loc[valid, ["feed_actual", "feed_set"]].corr().iloc[0, 1])

print(f"文件={path} | 行数={len(df):,} | 范围={ts.iloc[0]} ~ {ts.iloc[-1]}")
print(f"时间轴: monotonic={mono} | dup={dup_n} | non_5s_gaps={bad_gap}")
print(f"开窑有效率={valid.mean()*100:.1f}% | 75m完整窗口数(stride=16)={n_win:,} | 自动占比={auto_frac*100:.1f}%")
print(f"尾煤相关性 corr(act,set)={coal_corr:.4f} | 阶梯炉列({len(ladders)})={ladders}")
print("关键列开窑期分位数(P5/P50/P95):")
for c in ["decompose_temp", "feed_actual", "alt_fuel", "sat_temp", "decompose_press", "c1_o2"]:
    s = df.loc[valid, c].dropna()
    q = np.percentile(s, [5, 50, 95]) if len(s) else [np.nan]*3
    print(f"  {c:18s}: P5={q[0]:8.2f} | P50={q[1]:8.2f} | P95={q[2]:8.2f} | nan={df.loc[valid,c].isna().mean()*100:.1f}%")
assert mono and dup_n == 0 and bad_gap == 0, "时间轴未严格对齐 5s，请先 reindex！"
assert n_win >= 10000 and coal_corr > 0.80, "有效窗口不足或煤量反馈/给定严重失配，请复核点位！"
print("DATASET_AUDIT_PASS")
' /opt/wwl_temp/<site_dir>/<site>_5s_all.csv
```

### 6 项入训绿灯门槛
1. **时间轴严格 5s 等距**：`monotonic == True`、`dup == 0`、`non_5s_gaps == 0`；
2. **Schema 完整**：14 个必选列 + `>= 3` 支 `ladder_t*` 列齐备，压力量纲为 `Pa`、限幅与煤量为总流量口径；
3. **有效窗口充足**：开窑 75min 完整窗口 `>= 10,000`（半年以上建议 `>= 20,000`）；
4. **煤量闭环一致**：开窑期 `corr(feed_actual, feed_set) > 0.85`（过低说明点位错配或单/双秤未对齐）；
5. **自动占比明确**：若全自动占比 `< 10%`，训练时将 `--cl-reg-weight` 降至 `0.0`（纯反事实训练，避免闭环项样本过少）；
6. **分位数物理合理**：`decompose_temp P50` 在 `870~930℃`、`sat_temp P50 > 950℃`、`decompose_press` 为负压 Pa 级、`c1_o2 P50` 在 `1.0~6.0%`（或明确标记为坏表关闭氧量通路）。
