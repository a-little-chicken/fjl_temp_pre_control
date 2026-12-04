# 新子公司测点梳理、IIoT 拉数与人机交互确认手册

推广至新子公司（兴业、鹰鹏、宜春及其他 40+ 子公司）时，按本手册完成「数据源定位 → 位号体检 → 人工确认定稿 → 全年 5s 分块拉数」四步闭环。

---

## 1. 第一步：整合 `iiot-platform` 定位数据源与检索候选位号

执行 Python 脚本前，将本机 `iiot-platform` 目录加入 `PYTHONPATH`（常见路径：`~/.gemini/config/skills/iiot-platform` 或 `~/.claude/skills/iiot-platform`）：

```python
import sys
sys.path.insert(0, "/Users/<user>/.gemini/config/skills/iiot-platform")
from iiot_client import (
    list_companies, registry_companies,
    search_points, resolve_measure_point,
    list_iot_nodes, read_mp_value, get_company_client,
)

site = "宜春"  # 替换为目标子公司简称
print("可连库:", site in list_companies(), "词典覆盖:", site in registry_companies())
print("IoT 节点:", list_iot_nodes(company=site))

# 按工艺关键词批量检索候选位号
for kw in ["分解炉出口温度", "分解炉出口压力", "喂煤", "尾煤", "替代燃料", "分料阀",
           "二次风温", "窑头罩", "窑主电机电流", "入窑", "阶梯炉", "氧", "O2", "APC", "RTO"]:
    hits = search_points(kw, company=site)
    print(f"[{kw}] -> {len(hits)} 条候选")
```

- **若词典未覆盖该公司**：明确向用户汇报“InfluxDB 可直连但词典未收录”，请用户提供现场点位清单或允许在 `DCS` 节点做关键字扫描；
- **读取 InfluxDB 路由配置**：从 `iiot-platform/subsidiary_influxdb_config.yaml`（及 `.local.yaml`）查出该公司的 `influxdb.host / port / db` 与 `iot_base_url`，用于后续拉数与上线配置。

---

## 2. 第二步：必选信号清单与 7 天 / 90 天双窗统计体检

对初筛出的全部候选位号，统一拉取 **近 7 天（60s 桶）与近 90 天（300s 桶）** 样本，以及实时单点值（`read_mp_value(node, tag, company=site)`），逐条统计：
- `P1 / P50 / P99 / min / max`、去重值个数 `nunique`、冻结/恒值占比、空值占比；
- 同概念多候选之间的皮尔逊相关系数 `r` 与中位差值（区分“等价冗余”与“不同测点”）。

| 逻辑字段名 | 工艺含义 | 标准单位 | 跨厂实踩坑点（必查项） |
|---|---|---|---|
| `decompose_temp` | 分解炉出口温度 | ℃ | 开窑筛选主条件 `> 800℃`；警惕“新增分解炉温度”等无关测温点（曾见 `r=0.01` 差 `-108℃`） |
| `decompose_press` | 分解炉出口压力 | Pa | 核实单位是 `Pa` 还是 `kPa`；多取压点可能恒差 `~87 Pa` 不可混替 |
| `feed_actual` | 尾煤实际总流量 | t/h | **高危**：核实 `nodeCode`（常在计量节点如 `JXJLCS2`，非 `DCS`）；踢除 90 天恒值坏备用点 |
| `feed_set`（或 `feed_set_1`+`feed_set_2`） | 尾煤给定 / APC 输出 | t/h | 区分单秤厂（兴业/宜春）与双秤厂（鹰鹏：`feed_set_1 + feed_set_2` 自动求和） |
| `wmc_low_limit` / `wmc_high_limit` | APC 尾煤上下限 | t/h | **高危**：双秤厂限幅可能为单秤值（需 `mv_limit_scale: 2.0`）；勿与窑头煤限幅混淆 |
| `alt_fuel` | 替代燃料反馈 | t/h | 确认是否多皮带秤；停料期应为 `0` 而非长期冻结 |
| `c5b_valve` | 分料阀给定/反馈 | % | 核实有给定还是仅有反馈（如宜春仅 `AI631DG03GZ01.PV` 反馈，无独立给定） |
| `sat_temp` | 二次风温 / 窑头罩温度 | ℃ | 开窑条件 `> 800℃`；检查是否存在量程封顶（如 `1320℃` 贴顶） |
| `kiln_current` | 窑主电机电流 | A | 双电机窑必须取**电流之和**，不可与单台电流混用 |
| `kiln_feed` | 入窑生料投料量 | t/h | 用于稳态热平衡替代率拟合 `heat_balance_beta` |
| `decompose_temp_sp` | 炉温设定值 SP | ℃ | 核查与 `RTO_Min/Max` 是否存在交叉 |
| `wmc_auto_switch` | 尾煤自动投运开关 | 0/1 | 核查是否含非纯 `0/1` 过渡值（实测应以 `>= 0.5` 判自动） |
| `ladder_pressure` | 阶梯炉顶部负压 | Pa | 超前炉温 30~60s，无阶梯炉厂可核对分解炉中部压力 |
| `ladder_t*` | 阶梯炉各层温度 | ℃ | 支持 5~8 支任意命名（以 `ladder_t` 开头）；标记烧穿恒 400℃ 的坏偶 |
| `c1_o2` | C1 出口氧量 | % | 驱动 V10.1 燃烧动力学与爆燃前馈；核实实时、InfluxDB 历史与反吹/停运比例 |

整理输出 `controller/<site>_tags.csv`（参照 `controller/yichun_tags.csv` 格式：含序号、信号名、位号、节点、角色、单位、7d/90d 统计与异常批注，底部单列 `X1..Xk` 禁用排除项）。

---

## 3. 第三步：强制人机交互确认闸门（Human-in-the-Loop）

**第一次整理某子公司点位时，严禁跳过本步！** 凡存在以下任一疑问，必须整理成简洁的「待确认问题清单」向用户/现场工艺工程师提问并等待答复：

1. **多候选歧义**：同一信号命中 ≥2 个位号且相关性 `< 0.99`（或有固定偏置）——列出各候选的位号、7d/90d 中位数与差异，请人指定生产主用点；
2. **秤台与限幅倍率**：确认尾煤是单秤还是双秤、`mv_low/mv_high` 是总限幅还是单秤限幅；
3. **坏表/冻结表处理**：列出 90 天冻结或长期负漂/反吹过多的位号（如 `C1_O2`、阶梯炉某支热电偶），确认是否现场已知坏表、是否需要关闭氧量通路；
4. **控温目标与投运点语义**：当同时存在 `APC_SP` 与 `RTO_Min/Max`、或投运开关存在多个近似点位时，确认线上实际联锁点位；
5. **工艺特殊项**：是否存在该厂独有但关键的耦合变量（如宜春头煤、特殊分流互锁阀）。

> **只有用户明确确认 `<site>_tags.csv` 无疑问后，才进入第四步执行全年拉数！**

---

## 4. 第四步：全年 5s 历史数据分块拉取与宽表合并

完整代码范式直接参照仓库内已验证脚本 `scripts/pull_yc_year.py`：

1. **InfluxQL 标准写法**（严禁把位号当表名）：
   ```sql
   SELECT mean("tagValue") FROM "device_data_numeric"
   WHERE ("measurePoint"='TAG_1' OR "measurePoint"='TAG_2' ...)
     AND time >= 'YYYY-MM-DD HH:MM:SS' AND time < 'YYYY-MM-DD HH:MM:SS'
   GROUP BY "measurePoint", TIME(5s) fill(previous) TZ('Asia/Shanghai')
   ```
   > 若该厂 `device_data_numeric` 表不存在，依次回退探测 `iot_data` → `data`。
2. **工业级防断防爆 5 条铁律**：
   - **7 天/段分块**（`SEG_DAYS=7`）：避免 30+ 点位一次查询触发 InfluxDB 读超时或 OOM；
   - **段首重叠 2 小时**（`OVERLAP=2h`）：查询 `[cur - 2h, nxt)`，落地后严格裁剪 `[cur, nxt)`，彻底消除 `fill(previous)` 在段首造成的空值断层；
   - **断点续传**：已落地且体积 `> 2 KB` 的周块直接跳过；
   - **边拉边推算力机**：若 `sa@192.168.173.208` 无法直连子公司内网，则在本地拉取周块 → `gzip` 压缩 → 立即 `rsync` 到 `sa@192.168.173.208:/opt/wwl_temp/<site>_fjl/` 后删本地临时块；
   - **坏偶照拉、训练侧屏蔽**：已发现烧穿/冻结的阶梯炉热电偶仍可随表拉取以保留原始证据，由训练与线上 `aggregate_healthy_ladder_temps` 自动踢除。
3. **宽表合并与入训体检**：
   - 在 `sa-208` 上按统一 5s 时间网格外连接拼成 `<site>_5s_all.csv`；
   - 必须通过 4 项基础体检：`重复时间戳 == 0`、`倒序时间戳 == 0`、开窑（`decompose_temp > 800 & sat_temp > 800`）有效占比合理（一般 `60%~90%`）、核心列无全空。
