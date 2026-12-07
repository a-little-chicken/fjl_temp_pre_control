# 新子公司测点梳理、IIoT 拉数与人机交互确认手册

推广至新子公司（兴业、鹰鹏、宜春及其他 40+ 子公司）时，按本手册完成**「`hongshi-cement` 查拓扑与已核实点表 → `iiot-platform` 补齐定制点位并读取 InfluxDB 配置 → 双窗体检与人机确认定稿 → 直连 InfluxDB 全年 5s 拉数与质检」**四步闭环。

> **跨 Harness 兼容性说明（三级降级）**：
> - **Tier 1（推荐，已配置 `hongshi-cement` MCP + `iiot-platform`）**：严格按 Step 1 → Step 4 执行；
> - **Tier 2（无 `hongshi-cement` MCP，仅配置 `iiot-platform`）**：跳过 Step 1，直接从 Step 2 使用 `iiot_client.py` 词典/DCS 节点检索 + 人工核对点表；
> - **Tier 3（无 InfluxDB 直连权限，仅配置 `hongshi-cement` MCP）**：可临时用 `iiot.v2_metric_query(interval_seconds=5)` 拉取 7~14 天短窗样本做可行性诊断，但**全年百万行 5s 训练集严禁走 MCP 翻页**（实测单点 7 天 5s 需 ~65s），仍需开通 InfluxDB 直连或导入离线 CSV。

---

## 1. 第一步：通过 `hongshi-cement` MCP 获取产线拓扑、Wiki 点表与已核实核心测点

### 1.1 摸清产线拓扑与历史 Wiki 工艺文档
1. **产线拓扑（确认几条窑、几级预热器）**：调用 `hongshi-cement:run_capability`：
   - `capability: "mes.v2_catalog"`, `input: {"company": "<子公司全称或简称>"}`
   - 关注返回中的「一厂一方案拓扑」（例如兴业：`1#窑·2列6级预热·11台冷却风机`）；若公司名不规范，接口会自动返回标准 `candidates`（含 `use` 规范名与 `id` 简称）。
2. **集团 Wiki 工艺/测点档案检索**：调用 `hongshi-cement:knowledge_search`：
   - `query: "<子公司名> 阶梯炉 分解炉 测点 位号"`
   - 优先核查是否已有现成工艺说明或测点清单（如《阶梯炉替代燃料工艺》《会昌回转窑 IoT 测点体系》）。

### 1.2 从 `iiot.v2_catalog` 一键拉取已核实核心测点（带节点、单位与换算倍率）
调用 `hongshi-cement:run_capability`：
- `capability: "iiot.v2_catalog"`, `input: {"company": "<规范公司名>", "limit": 100, "offset": 0}`（若 `nextPage` 非空则翻页取全，或直接下载返回的 `download.csv` 用 Python 过滤）。
- 按下表将 `hongshi-cement` 标准 `conceptId` 直接映射到本项目的建模逻辑字段，并**务必同步记录 `tag`、`nodeCode`、`unit`、`scaleFactor`、`tierLabel`、`instance`**：

| `hongshi-cement` `conceptId` | 建模逻辑字段名 | 说明与实测注意事项 |
|---|---|---|
| `calciner_outlet_temp` | `decompose_temp` | 分解炉出口温度（主目标，与 `calciner_control_temp` 交叉核对，防止选错控制滤波点） |
| `coal_calciner_feed` | `feed_actual` | 窑尾喂煤实际反馈；**高危**：注意 `nodeCode` 常为计量节点（如兴业 `JXJLCS2`）而非 `dcs` |
| `secondary_air_temp` | `sat_temp` | 二次风温（开窑门禁第二条件 `> 800℃`；同时可记下 `tertiary_air_temp` 作工艺参考） |
| `kiln_main_motor_current` | `kiln_current` | 回转窑主电机电流（双电机窑需核实是否为电流之和） |
| `kiln_feed_rate` | `kiln_feed` | 入窑生料投料量（部分厂未录入标准目录，缺失时转 Step 2 补齐） |
| `calciner_o2` | `calciner_o2` | 分解炉出口氧量（辅助核对；注意与 `c1_o2` 区分位置） |
| `kiln_tail_co` / `c1_outlet_pressure` / `c5_outlet_pressure` | 辅助/参照点 | **注意 `scaleFactor`**（如 `kiln_tail_co` 常见 `scaleFactor=0.0001` 表示 `ppm -> %`） |

> **核实分级处理红线**：`tierLabel` 为 `已核实（点表/现场确认）` 可作为强候选；凡标记为 `代理口径（授权可用）` 或 `歧义待定` 的点位，**必须列入 Step 3 人工确认清单**。

### 1.3 用 `iiot.v2_metric_query` 2 秒粗探近 90 天开停窑日历（可选强烈推荐）
在执行全年 5s 拉数前，可先用小时级聚合作一次低成本摸排：
- `capability: "iiot.v2_metric_query"`, `input: {"company": "<规范公司名>", "metric": "calciner_outlet_temp", "start_time": "<90天前>", "end_time": "<今天>", "interval_seconds": 3600}`
- 借助自带的 `shutdownEvidence`（运行旁证）、`dataStatus` 与 `minValue/maxValue`，快速摸清近 3 个月开窑率、停窑大修起止日期及有效时段，帮助决定 Step 4 的 `--start / --end` 范围。

---

## 2. 第二步：通过 `iiot-platform` 补齐定制/控制点位并读取 InfluxDB 配置

`hongshi-cement` 的 `iiot.v2_catalog` 仅治理标准窑磨概念，以下**定制与控制侧点位必须通过 `iiot-platform` 词典及 IoT 节点补齐**：
- 尾煤给定 `feed_set`（或双秤 `feed_set_1` + `feed_set_2`）
- APC 控温组：`decompose_temp_sp`、`wmc_auto_switch`、`wmc_low_limit`、`wmc_high_limit`
- 替代燃料与分料：`alt_fuel`、`c5b_valve`
- 压力与气体：`decompose_press`、`ladder_pressure`、`c1_o2`、分解炉出口 CO
- 阶梯炉多点测温：`ladder_t1` ~ `ladder_t10`（5~8 支）

### 2.1 读取 `iiot-platform` 的 InfluxDB 路由配置与检索缺口位号
将本机 `iiot-platform` 目录加入 `PYTHONPATH`（常见路径：`~/.gemini/config/skills/iiot-platform` 或 `~/.claude/skills/iiot-platform`）：

```python
import sys
sys.path.insert(0, "/Users/<user>/.gemini/config/skills/iiot-platform")
from iiot_client import (
    list_companies, registry_companies,
    search_points, list_iot_nodes, read_mp_value, get_company_client,
)

site = "兴业"  # iiot-platform 配置简称（如 兴业 / 鹰鹏 / 宜春）
print("InfluxDB 已配置:", site in list_companies(), "词典覆盖:", site in registry_companies())
print("IoT 节点:", list_iot_nodes(company=site))

# 补齐 hongshi-cement 目录未收录的定制/控制/阶梯炉点位
for kw in ["尾煤给定", "喂煤给定", "APC", "WMC", "RTO", "替代燃料", "分料阀",
           "分解炉出口压力", "阶梯炉", "C1", "氧", "O2", "投料", "入窑"]:
    hits = search_points(kw, company=site)
    print(f"[{kw}] -> {len(hits)} 条候选")
```

- **读取 InfluxDB 路由配置**：`scripts/pull_and_curate_5s.py` 会自动读取 `iiot-platform/subsidiary_influxdb_config.yaml`（及 `.local.yaml`）中的 `host / port / user / password / database`，并自动将 `hongshi-cement` 规范名（如 `兴业红狮`、`江西鹰鹏`）映射为 `iiot-platform` 简称（`兴业`、`鹰鹏`）。
- **若 `iiot-platform` 词典未覆盖该公司**：明确向用户汇报“InfluxDB 可连库但本地词典未收录”，保留 Step 1 从 `hongshi-cement` 拿到的主测点，缺口点位由用户提供现场点表或在 IoT `DCS` 节点做关键字回退扫描。
- **双源交叉校验**：将 Step 1（`hongshi-cement`）与 Step 2（`iiot-platform`）同一概念的位号做比对；若两者位号不一致，**不得静默覆盖**，双双拉取 7d/90d 统计并在 Step 3 交人裁决。

---

## 3. 第三步：必选信号双窗体检与强制人机确认闸门（Human-in-the-Loop）

### 3.1 7 天（60s）+ 90 天（300s）双窗统计体检
通过 `iiot-platform` 的 `get_company_client(site)` 直连 InfluxDB（并配合 `read_mp_value(node, tag, company=site)` 抽查实时值），对所有候选位号统一计算：
- `P1 / P50 / P99 / min / max`、去重值个数 `nunique`、冻结/恒值占比、空值占比；
- 同概念多候选之间的皮尔逊相关系数 `r` 与中位差值（区分“等价冗余”与“不同测点”）。

| 逻辑字段名 | 工艺含义 | 标准单位 | 推荐主来源 | 跨厂实踩坑点（必查项） |
|---|---|---|---|---|
| `decompose_temp` | 分解炉出口温度 | ℃ | `hongshi-cement` (`calciner_outlet_temp`) | 开窑主条件 `> 800℃`；警惕“新增分解炉温度”等无关测点（曾见 `r=0.01` 差 `-108℃`） |
| `decompose_press` | 分解炉出口压力 | Pa | `iiot-platform` | 核实单位是 `Pa` 还是 `kPa`；多取压点可能恒差 `~87 Pa` 不可混替 |
| `feed_actual` | 尾煤实际总流量 | t/h | `hongshi-cement` (`coal_calciner_feed`) | **高危**：核实 `nodeCode`（常在计量节点如 `JXJLCS2`，非 `DCS`）；踢除 90 天恒值坏备用点 |
| `feed_set`（或 `feed_set_1`+`feed_set_2`） | 尾煤给定 / APC 输出 | t/h | `iiot-platform` | 区分单秤厂（兴业/宜春）与双秤厂（鹰鹏：`feed_set_1 + feed_set_2` 自动求和） |
| `wmc_low_limit` / `wmc_high_limit` | APC 尾煤上下限 | t/h | `iiot-platform` | **高危**：双秤厂限幅可能为单秤值（需 `--mv-limit-scale 2.0`）；勿与窑头煤限幅混淆 |
| `alt_fuel` | 替代燃料反馈 | t/h | `iiot-platform` | 确认是否多皮带秤；停料期应为 `0` 而非长期冻结 |
| `c5b_valve` | 分料阀给定/反馈 | % | `iiot-platform` | 核实有给定还是仅有反馈（如宜春仅 `AI631DG03GZ01.PV` 反馈，无独立给定） |
| `sat_temp` | 二次风温 / 窑头罩温度 | ℃ | `hongshi-cement` (`secondary_air_temp`) | 开窑条件 `> 800℃`；检查是否存在量程封顶（如 `1320℃` 贴顶） |
| `kiln_current` | 窑主电机电流 | A | `hongshi-cement` (`kiln_main_motor_current`) | 双电机窑必须取**电流之和**，不可与单台电流混用 |
| `kiln_feed` | 入窑生料投料量 | t/h | `hongshi-cement` (`kiln_feed_rate`) + `iiot-platform` | 用于稳态热平衡替代率拟合 `heat_balance_beta` |
| `decompose_temp_sp` | 炉温设定值 SP | ℃ | `iiot-platform` | 核查与 `RTO_Min/Max` 是否存在交叉 |
| `wmc_auto_switch` | 尾煤自动投运开关 | 0/1 | `iiot-platform` | 核查是否含非纯 `0/1` 过渡值（实测应以 `>= 0.5` 判自动） |
| `ladder_pressure` | 阶梯炉顶部负压 | Pa | `iiot-platform` | 超前炉温 30~60s，无阶梯炉厂可核对分解炉中部压力 |
| `ladder_t*` | 阶梯炉各层温度 | ℃ | `iiot-platform` + Wiki 对照 | 支持 5~8 支任意命名（以 `ladder_t` 开头）；标记烧穿恒 400℃ 的坏偶 |
| `c1_o2`（或 `decomp_o2`） | C1 / 分解炉出口氧量（**可选**） | % | `hongshi-cement` (`calciner_o2`) + `iiot-platform` | 优先取健康 C1 出口氧量，次选分解炉出口氧量；**若该厂 C1 与分解炉出口均无 O2 传感器或长期坏表，直接在点表标为无表，训练自动切 `--o2-mode off`（无 O2 纯温度动力学模式）** |

整理输出 `controller/<site>_tags.csv`（参照 `controller/yichun_tags.csv` 格式：列为 `序号,信号名,位号,节点,角色,单位,倍率,说明`，其中 `倍率` 列可选、缺省 `1.0`，用于承接 `hongshi-cement` 的非 `1.0` `scaleFactor`；底部单列 `X1..Xk` 禁用排除项）。

### 3.2 强制人机交互确认闸门（严禁跳过）
**第一次整理某子公司点位时，严禁自行猜点或默认取第一条候选！** 凡存在以下任一疑问，必须整理成简洁的「待确认问题清单」向用户/现场工艺工程师提问并等待答复：
1. **双源冲突或代理口径**：`hongshi-cement` 与 `iiot-platform` 命中不同位号，或 `tierLabel` 标为 `代理口径`/`歧义待定`；
2. **多候选歧义**：同一信号命中 ≥2 个位号且相关性 `< 0.99`（或存在固定偏置）——列出各候选的位号、7d/90d 中位数与差异，请人指定生产主用点；
3. **秤台与限幅倍率**：确认尾煤是单秤还是双秤、`mv_low/mv_high` 是总限幅还是单秤限幅，以及是否存在非 `1.0` 单位换算倍率；
4. **O2 传感器有无与坏表处理**：明确确认该厂 C1 出口与分解炉出口是否装有可用 O2 分析仪（有健康表走 `--o2-mode on`；无表或 90 天冻结/坏表掩码率 `>=40%` 走 `--o2-mode off`），并同步确认阶梯炉冻结/烧穿热偶；
5. **控温目标与工艺特殊项**：确认 `APC_SP` 与 `RTO_Min/Max` 实际联锁点位及该厂独有耦合变量（如头煤、特殊分流互锁阀）。

> **只有用户明确确认 `<site>_tags.csv` 定稿无误后，才进入第四步执行全年拉数！**

---

## 4. 第四步：通过 `iiot-platform` 读取 InfluxDB 配置并执行全年 5s 分块拉数

点表定稿后，统一运行仓库通用工具 `scripts/pull_and_curate_5s.py`（自动从 `iiot-platform` 读取目标子公司 InfluxDB 路由配置、直连拉数、合并 5s 宽表并执行 6 项硬门槛质检）：

```bash
python3 scripts/pull_and_curate_5s.py \
  --company <子公司简称或规范名> \
  --tags-csv controller/<site>_tags.csv \
  --work-dir ./data_<site> \
  --out-csv ./data_<site>/<site>_5s_all.csv.gz \
  --mv-limit-scale 1.0 \
  --push-remote sa@192.168.173.208:/opt/wwl_temp/<site>_fjl/chunks
```

### 底层执行机制与排障规范（脚本已内置，排障时核对）
1. **InfluxQL 标准写法**（自动按 `device_data_numeric` → `iot_data` → `data` 探测表名，严禁把位号当表名）：
   ```sql
   SELECT mean("tagValue") FROM "device_data_numeric"
   WHERE ("measurePoint"='TAG_1' OR "measurePoint"='TAG_2' ...)
     AND time >= 'YYYY-MM-DD HH:MM:SS' AND time < 'YYYY-MM-DD HH:MM:SS'
   GROUP BY "measurePoint", TIME(5s) fill(previous) TZ('Asia/Shanghai')
   ```
2. **工业级防断防爆 5 条铁律**：
   - **7 天/段分块**（`--seg-days 7`）：避免 30+ 点位一次查询触发 InfluxDB 超时或 OOM；
   - **段首重叠 2 小时**（`--overlap-hours 2.0`）：查询 `[cur - 2h, nxt)`，落地后严格裁剪 `[cur, nxt)`，彻底消除 `fill(previous)` 段首断层；
   - **断点续传**：已落地且体积 `> 2 KB` 的周块自动跳过；
   - **边拉边推算力机**：支持 `--push-remote`（配合 `--delete-local-chunks` 省本地磁盘）；
   - **点表倍率与单位统一**：自动应用 `<site>_tags.csv` 中的 `倍率` 列（来自 `hongshi-cement` `scaleFactor`）、`--mv-limit-scale` 与 `kPa -> Pa` 转换；坏偶照拉不离线删改，交给模型因果层统一屏蔽。
3. **强制质检门禁**：脚本结束必须打印 **`DATASET_AUDIT_PASS`**（详细 6 项标准见 [数据集整理与质检标准](./dataset_curation_standard.md)），否则禁止进入 Stage 2 阶跃辨识与 Stage 3 训练。
