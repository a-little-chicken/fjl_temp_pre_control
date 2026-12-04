# 新子公司 / 新窑线接入测点与工艺适配清单

推广至新子公司（兴业、鹰鹏及其他 40+ 子公司）时，按本清单逐项核对，避免跨厂“隐形炸弹”。

## 1. 必选测点与现场常见差异核对表

| 逻辑字段名 | 工艺含义 | 单位 | 跨厂高发坑点与核查方法 |
|---|---|---|---|
| `decompose_temp` | 分解炉出口温度 | ℃ | 确认是否取中控主控热电偶；开窑阈值 `> 800℃` |
| `decompose_press` | 分解炉出口压力 | Pa | 注意部分厂为 kPa（需核查量纲与量级，标准为 Pa，如 `-800 ~ -1200`） |
| `feed_actual` | 尾煤实际总流量 | t/h | **高危坑**：核实 `nodeCode`（常位于计量节点如 `JXJLCS2`，非 `DCS`）；双秤厂需核实是总流量合成点还是分秤点 |
| `feed_set`（或 `feed_set_1` + `feed_set_2`） | 尾煤给定（APC 输出） | t/h | 双秤厂配置 `feed_set_1` 与 `feed_set_2`，`iot_buffer.py` 自动求和为 `feed_set` |
| `mv_low` / `mv_high` | APC 尾煤上下限 | t/h | **高危坑**：双秤厂 APC 限幅可能是单秤值（如鹰鹏），必须设置 `service.mv_limit_scale: 2.0` 与总煤量对齐 |
| `alt_fuel` | 替代燃料实际流量 | t/h | 确认是否含多条皮带秤；停料期应为 `0` 而非 `NaN` |
| `c5b_valve` | 分料阀给定/反馈 | % | 无分料阀或恒定开度时保持 0 波动即可，去漂移特征自动归零 |
| `sat_temp` | 二次风温 | ℃ | 开窑硬条件之一（`> 800℃`），若该厂二次风温表常偏低，需核实真实开窑分界线 |
| `kiln_current` | 窑主电机电流 | A | 核实单电机还是双电机之和 |
| `kiln_feed` | 入窑生料投料量 | t/h | 用于稳态热平衡替代率拟合 `heat_balance_beta` |
| `ladder_pressure` | 阶梯炉负压 | Pa | 超前炉温 30~60s，注意部分厂无阶梯炉时可填分解炉中部负压 |
| `ladder_t*` | 阶梯炉各层温度 | ℃ | 支持任意数量（5~8 支均可），命名以 `ladder_t` 开头即可自动识别并执行健康热偶中位聚合（自动踢除烧穿/冻结表） |
| `c1_o2` | C1 出口氧量 | % | 驱动 V10.1 燃烧动力学与短中期爆燃前馈；**上线前必须核实表计健康度**（见第 2 节） |
| `decompose_temp_sp` | 炉温设定值 SP | ℃ | 优先以 `/v1/control` 实时入参为准，配置位号作为兜底与看板展示 |

## 2. `C1_O2` 气体分析仪健康度三步核查

1. **实时连通性测试**（在目标 RTO 服务器执行）：
   ```bash
   curl -s -X POST http://<IOT_IP>/iot/api/measure-point/read/latest \
     -H 'Content-Type: application/json' \
     -d '{"points":[{"node":"DCS","measurePoint":"<C1_O2_TAG>"}]}'
   ```
   确认 `status == 200`、数值在正常区间（一般 `0.5% ~ 8.0%`）、时间戳为近 5 秒内。
2. **InfluxDB 历史回填核查**：
   确认 `"device_data_numeric"`（或 `"iot_data"`）中按 `"measurePoint" = '<C1_O2_TAG>'` 能查出近 60min 连续序列。
3. **历史掩码率诊断**：
   训练日志会打印 `c1_mask_diag`（如 `train_kiln_on_mask_frac: 0.047`）：
   - `< 15%`：表计健康，**推荐全开 V10.1 动力学与氧量前馈**（`--alpha-o2 0.20 --aux-o2-weight 0.15`）；
   - `15% ~ 40%`：反吹频繁，保持 V10.1 `causal_clean_o2_v10` 自动抗反吹与堵塞自屏蔽；
   - `> 60%` 或现场明确分析仪长期停运/损坏（如鹰鹏）：训练时关闭氧量通路（`--alpha-o2 0.0 --aux-o2-weight 0.0`），避免坏表引入噪声。

## 3. 物理先验与辨识微调指南

- **尾煤名义核**：默认二阶 Erlang（$K_u=15.0\text{ ℃/(t/h)},\ \tau_{u,0}=200\text{ s},\ \theta_{u,0}=30\text{ s}$）。若目标厂炉容显著不同或给煤滞后偏长（如鹰鹏 2# 秤标定为 $K_0=8,\ \tau_0=280\text{ s},\ \theta_0=45\text{ s}$），先运行 `model_1116/identify_kinetics_sp_step.py` 在外生 SP 阶跃事件上复核后再确定名义参数。
- **看板多厂标识**：务必在配置文件中填准：
  ```yaml
  service:
    company: "兴业"      # 可选；未填时自动取 iiot.company
    line_name: ""        # 多窑线子公司可填 "1#窑" / "2#窑"，看板自动显示 "兴业 · 1#窑"
  iiot:
    company: "兴业"
  ```
