---
name: fjl-calciner-mlops
description: >-
  水泥厂分解炉尾煤预测与控制（V10.1~V10.3 TCN + 多速率短窗 MPC）的端到端交付与持续运维防呆 SOP：覆盖新子公司测点梳理与数据拉取、双燃料阶跃响应无偏定标、有/无 O2 及动力学开关双模式训练与调参、五维精度/物理/闭环验收、线上 RTO 零停机部署与回滚、以及上线后的定期增量数据更新与滚动重训。当需要为子公司接入、重训、上线或定期迭代更新分解炉尾煤预测控制服务时触发。
---

# 分解炉尾煤预测控制全生命周期防呆 SOP (`fjl-calciner-mlops`)

> **写给执行 Agent 的核心阅读提示**：本手册采用**逐步防呆协议**编写。每一步均明确标注了 **`执行机器`**、**`标准命令`**、**`通过标志（PASS）`** 与 **`停机确认闸门（STOP）`**。请严格按顺序执行，**严禁跳步、严禁猜测未提供参数、严禁擅自修改核心算法源码**。

- 同步安装到本机其他 Harness：
  ```bash
  bash .agents/skills/fjl-calciner-mlops/scripts/install_skill.sh --all
  ```

---

## 0. 执行 6 条绝对红线与开工变量卡（开工前必读、必填）

### 0.1 绝对红线（违反任一条立即停止并汇报用户）
1. **缺信息就停下来问（STOP-AND-ASK）**：遇到位号歧义、未提供 `RTO_IP`、未确认 APC 调用周期（5s 还是 10s）、未确认单/双煤秤与限幅倍率，**严禁自己猜**，必须列出清单暂停等用户确认。
2. **不见 `PASS` 标志不准进下一步**：每个阶段必须检查命令输出中的明确标志字样（如 `DATASET_AUDIT_PASS`、`DRY_RUN_OK`、`MPC_MP_OK`），未出现即视为失败，先按 [Section 8 故障速查表](#8-高频故障速查表禁止擅自修改核心算法源码) 排查。
3. **严禁跑错机器**：清楚区分 **3 台机器**——
   - **本机（Local）**：查点表、拉 InfluxDB、跑轻量 `pytest`、算阻尼、做验收报告与 `git` 提交；
   - **算力机（`sa-208`：`sa@192.168.173.208`，备选 Tailscale `sa@100.80.232.116`）**：合并海量周块、跑 Stage 2 辨识与 Stage 3 GPU 训练；
   - **现场 RTO 工控机（`root@<RTO_IP>`，目录 `/opt/fjl_pre_controller`）**：只跑备份、干跑校验、`supervisorctl restart` 与线上日志核验，**绝不在 RTO 上训练模型或装 GPU 包**。
4. **对现场 IoT 严格只读不写点**：严禁调用任何写点接口修改现场 DCS/APC 设定值。
5. **严禁跳过备份与双门禁干跑直接重启生产服务**：每次上线必须先 `backup_<YYYYMMDD_HHMM>`，且生产 venv 干跑同时输出 `DRY_RUN_OK` 与 `MPC_MP_OK` 才允许重启。
6. **严禁把大文件与密码提交 `git`**：`git add` 绝不包含 `.pt` 权重、原始 5s `.csv/.csv.gz` 与明文密码（InfluxDB 密码仅通过远端 `supervisord` 环境变量 `INFLUX_PASSWORD` 注入）。

### 0.2 开工变量卡（执行前请先向用户/文档核实并逐项填实，严禁带着 `<...>` 占位符跑命令）

| 变量名 | 含义 | 填写示例（宜春范式） | 确定阶段 |
|---|---|---|---|
| `COMPANY` | 子公司简称（须匹配 `iiot-platform` 配置） | `宜春` | 开工前 |
| `SITE` | 英文简写（用于文件名与配置名） | `yc`（兴业 `xy` / 永州 `yz` / 鹰鹏 `yp`） | 开工前 |
| `SITE_DIR` | 算力机 `sa-208` 工作目录名 | `yc_fjl_2026` | Stage 1 |
| `RTO_IP` | 现场 RTO 工控机内网 IP | `192.168.99.131` | Stage 5 前 |
| `CONTROL_DT_S` | 现场 APC 实际调用周期（仅 `5.0` 或 `10.0`） | `10.0`（兴业/永州为 `5.0`） | Stage 1 确认 |
| `MV_LIMIT_SCALE` | 尾煤限幅倍率（单秤/总量限幅 `1.0`；双秤单秤限幅 `2.0`） | `1.0`（鹰鹏为 `2.0`） | Stage 1 确认 |
| `TEMP_LOW_MARGIN_C` | 下限附加裕度（APC 已传窄下限如 890℃ 填 `0.0`，否则 `3.0`） | `0.0` | Stage 1 确认 |
| `K_U / TAU_U / DEAD_U` | 锁定的尾煤二阶核参数（℃/(t/h) / s / s） | `6.2 / 310 / 45` | Stage 2 确认 |
| `K_AF / TAU_AF / DEAD_AF` | 锁定的替代燃料核参数（无替燃填 `0.0 / 260 / 180`） | `2.5 / 340 / 240` | Stage 2 确认 |
| `O2_MODE` | 氧量模式（`on` 或 `off`） | `off` | Stage 2 确认 |
| `KINETICS_FLAG` | 动力学开关（`kinetics_supported=false` 填 `--disable-kinetics`，否则留空） | `--disable-kinetics` | Stage 2 确认 |
| `MODEL_PROFILE` | 架构档位（`V10.1` 或 `V10.3`，按 Stage 3 决策树选定） | `V10.3` | Stage 3 确认 |

### 0.3 五道强制停机确认闸门（到点必须停下来向用户汇报并等回复）
- **闸门 1（Stage 1 末尾）**：点位清单 `controller/<SITE>_tags.csv` 初稿生成后，**停下来**请用户逐项确认歧义位号、秤台口径、O2 可用性及 APC 周期（5s/10s），获批后才拉全年数据。
- **闸门 2（Stage 2 末尾）**：辨识出 6 个物理核参数、`O2_MODE` 与 `KINETICS_FLAG` 后，**停下来**附诊断图请用户确认，获批后才跑 GPU 训练。
- **闸门 3（Stage 3 末尾）**：评测版跑完并生成标准 4 项验收报告后，**停下来**请用户决定“继续调参”还是“启动 `--full-train` 锁模”。
- **闸门 4（Stage 4 末尾）**：五维硬门槛有任何 1 项未过（一票否决），**必须停下来**汇报失败项，严禁带病上线。
- **闸门 5（Stage 5 重启前）**：远端备份完成且干跑输出 `DRY_RUN_OK + MPC_MP_OK` 后，向用户确认生产窗口再执行 `supervisorctl restart`（或按用户已授权指令直接重启）。

### 0.4 `sa-208` 原生 `dsh` 执行模式与防内耗铁律（高效率执行必读）

> 若当前 Agent 运行在算力机 `sa-208 (192.168.173.208)` 的 `dsh` 环境中，**直接本机执行，无需 `ssh sa-208`**，并严格遵守以下 4 条防内耗铁律（避免重复读源码、手写上百次临时脚本或多次上下文压缩失忆）：

1. **锁定唯一权威代码真源**：`sa-208` 上唯一权威算法与验收代码根目录为 **`/opt/wwl_temp/fjl_v10_compact`**（其中训练入口为 `model_1116/v10_compact_forecaster.py`，验收入口为 `controller/eval_v10_acceptance.py`，拉数入口为 `/opt/wwl_temp/fjl_portal/scripts/pull_and_curate_5s.py`）。**严禁再去 `yz_fjl_2026 / yc_fjl_2026` 等单厂历史目录做 `md5sum` 比对或反复 `sed/grep` 同一脚本源码。**
2. **强制维护单厂状态卡 `<SITE_DIR>/site_manifest.json`**（防上下文压缩失忆）：每完成一个 Stage，必须把点表路径、宽表路径、6 个物理核参数、训练命令与验收指标写入 `<SITE_DIR>/site_manifest.json`；任何上下文压缩后仅需 `read` 这一份文件即可 100% 接续。
3. **优先调用 `fjl-mlops` MCP 原子工具，严禁 `sleep` 死等轮询**：
   - 新厂建模（Stage 1~4）：优先使用 `fjl_audit_dataset`、`fjl_run_step_id`、`fjl_run_train_and_eval`、`fjl_calc_mpc_damping`；
   - 已上线厂周度运维（Stage 6）：必须使用 `fjl_trigger_retrain` / `fjl_pull_incremental`（宿主机异步后台执行并秒返 `run_id`），**严禁在 `bash` 里同步执行 `retrain_runner.py` 或写 `sleep 240; tail` 轮询**。
4. **四大主力脚本精确 CLI 契约速查表（禁止浪费步数跑 `--help` 或 `grep add_argument`）**：

| 脚本 | 必传/易错参数 | 硬门禁 / 环境要求 |
|---|---|---|
| `scripts/pull_and_curate_5s.py` | `--tags-csv`（**必须为标准英文信号名**）、`--out-csv`、增量加 `--append-to <旧表> --retain-days 365` | 合并前自动校验标准英文核心列与新增段非空率 `>=50%`，输出 `DATASET_AUDIT_PASS` |
| `model_1116/identify_plant_step_response.py` | `--csv <宽表> --out-dir <目录>` | 输出 `step_response_id.json` 与四联诊断图 |
| `model_1116/v10_compact_forecaster.py` | **`--output <目录>`**（注意不是 `--out-dir`）、`--csv`、`--o2-mode`、`--coal-gain/--coal-tau/--coal-dead`、`--af-gain/--af-tau/--af-dead`、V10.2 加 `--use-global-precursors --aux-lmax-weight 0.15 --aux-dp-weight 0.15`、锁模加 `--full-train` | 自动挑空闲显存最大 GPU；`batch_size` 显存紧张时降为 `128` |
| `controller/eval_v10_acceptance.py` | `--ckpt`、`--champion-ckpt`、`--pk-days 14`、`--cl-hours 2.0`（周度快评）或 `6.0`（首次上线）、`--csv`、`--out-dir` | **必须设 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`** 防 CPU 延迟虚高；`blind==0` / 突发 `NaN` / `CPU P50>20ms` 一票否决 |

---

## 1. 全生命周期工作流全貌与快速路由

### 1.1 端到端工作流拓扑图（三机边界 + 五道停机闸门 + 三条闭环回路）

```mermaid
flowchart TB
    classDef local fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a
    classDef gpu fill:#ede9fe,stroke:#7c3aed,stroke-width:1.5px,color:#4c1d95
    classDef rto fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d
    classDef stop fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d
    classDef pass fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f

    START["开工准备: 填实 Section 0.2 变量卡 (严禁留空占位符)"]:::local

    subgraph SG1["Stage 1: 测点梳理、人机确认与全年 5s 数据拉取"]
        direction TB
        S1A["[本机] 双源查点(hongshi-cement + iiot-platform) + 7d/90d 体检 -> tags.csv"]:::local
        G1{"🛑 闸门 1: 人工确认点表、秤台倍率、O2 与 APC 周期(5s/10s)"}:::stop
        S1B["[本机拉数 -> sa-208 合并] pull_and_curate_5s.py -> 5s 宽表"]:::local
        P1["PASS: DATASET_AUDIT_PASS (0 断层, >=10,000 窗)"]:::pass
        S1A --> G1 --> S1B --> P1
    end

    subgraph SG2["Stage 2: 双燃料阶跃响应无偏辨识与开关定标"]
        direction TB
        S2A["[sa-208] 四路综合辨识 identify_plant_step_response.py"]:::gpu
        S2B["[本机/sa-208] 按 JSON 规则定标: K/tau/dead, kinetics_supported, o2_mode (+ 偏相关裁决)"]:::gpu
        G2{"🛑 闸门 2: 工艺确认 6 核参数、--o2-mode 与 --disable-kinetics"}:::stop
        S2A --> S2B --> G2
    end

    subgraph SG3["Stage 3 & 4: 评测训练、五维验收与 Full 锁模"]
        direction TB
        S3A["[本机 + sa-208] 同步源码 + pytest 全绿 + 按 std(T) 选 V10.1 或 V10.3"]:::gpu
        S3B["[sa-208] 防泄漏切分评测版训练 (auto_ratio 70/10/10/10 + 60m 隔离带)"]:::gpu
        S4A["[本机] eval_v10_acceptance.py 五维体检 (精度/物理/突发回放/短窗闭环/APC契约)"]:::local
        G4{"🛑 闸门 3 & 4: 五维全绿灯且人工确认晋级 Full?"}:::stop
        S3C["[sa-208] 100% 继承参数执行 --full-train 全量锁模 -> best.pt (~550KB)"]:::gpu
        S3A --> S3B --> S4A --> G4
        G4 -.->|"任一项未过: 单因子 Tuning 回退"| S3B
        G4 -->|"全绿灯批准"| S3C
    end

    subgraph SG5["Stage 5: 零停机生产部署、实时验收与 10 秒回滚"]
        direction TB
        S5A["[本机] calc_mpc_damping.py 算准短窗阻尼 -> service_config_{site}.yaml"]:::local
        S5B["[现场 RTO] 完整备份 backup_{YYYYMMDD} + 上传代码/权重/配置"]:::rto
        S5C["[现场 RTO] 生产 venv 强制干跑校验"]:::rto
        P5["PASS: DRY_RUN_OK + MPC_MP_OK (严守 P=600s, M=90~100s)"]:::pass
        G5{"🛑 闸门 5: 确认生产窗口 -> supervisorctl restart"}:::stop
        S5D["[现场 RTO] 6 条线上绿灯验收 (/health, trace, 看板, 阶跃热调)"]:::rto
        RB["[现场 RTO] 紧急 10 秒一键回滚至 backup_{YYYYMMDD}"]:::stop
        S5A --> S5B --> S5C --> P5 --> G5 --> S5D
        S5D -.->|"发现异常"| RB
    end

    subgraph SG6["Stage 6: 线上漂移监测与 30~60 天滚动重训闭环"]
        direction TB
        S6A["[现场 RTO + 本机] 监控 |imc_off| / innov_rms_c 漂移或大修换煤事件"]:::rto
        S6B["[本机] --append-to --retain-days 365 增量更新数据集"]:::local
        S6C["[本机] 冠军 vs 挑战者 14 天同卷公平 PK (eval_v10_acceptance.py)"]:::local
        P6{"判定: PROMOTE_CHALLENGER?"}:::pass
        S6A --> S6B --> S6C --> P6
    end

    START --> S1A
    P1 --> S2A
    G2 --> S3A
    S3C --> S5A
    S5D -->|"稳定投运 30~60 天 / 漂移触发"| S6A
    P6 -.->|"HOLD_CHAMPION: 维持现役不动"| S6A
    P6 -.->|"PROMOTE_CHALLENGER: 全量锁模热切"| S3C
```

### 1.2 六阶段「输入 → 机器 → 脚本 → 产出 → 放行门禁」一页总览表

| 阶段 | 核心输入 | 执行机器 | 主力脚本 / 工具 | 关键产出物 | 放行门禁（未见标志严禁推进） |
|---|---|---|---|---|---|
| **Stage 1 数据** | 子公司名、IIoT/InfluxDB 路由 | 本机拉数 → `sa-208` 合并 | `hongshi-cement` / `iiot-platform` + `scripts/pull_and_curate_5s.py` | `controller/<SITE>_tags.csv`、`<SITE>_5s_all.csv.gz` | 🛑 闸门 1 人工定稿点表 + **`DATASET_AUDIT_PASS`** |
| **Stage 2 辨识** | 5s 标准宽表 | `sa-208` | `model_1116/identify_plant_step_response.py`（+ `identify_gmm_iv_yichun.py`） | `step_response_id.json`、四联图、6 个核参数 + 开关 | 🛑 闸门 2 工艺确认 `K/tau/dead`、`O2_MODE`、`KINETICS_FLAG` |
| **Stage 3 训练** | 5s 宽表 + 锁定物理核 | `sa-208`（GPU） | `model_1116/v10_compact_forecaster.py`（V10.1 或 V10.3） | 评测版 & Full 锁模 `best.pt`、`all_splits_metrics.json`、`protocol.json` | 远端 `pytest` 全绿 + 4 个产物齐备 |
| **Stage 4 验收** | 评测版 `best.pt` + 5s 宽表 | 本机（CPU） | `controller/eval_v10_acceptance.py` + `pytest` | `v10_acceptance_summary.json`、`v10_acceptance_report.png` + 4 项报告 | 🛑 闸门 3 & 4：五维硬门槛全绿灯、零 `NaN`、CPU `P50<20ms` |
| **Stage 5 部署** | Full `best.pt` + 物理核 + `dt_s` | 本机配表 → 现场 RTO | `scripts/calc_mpc_damping.py` + `supervisorctl` | `service_config_<SITE>.yaml`、远端 `backup_*`、线上 `:8091` | **`MPC_DAMPING_CALC_OK`** + **`DRY_RUN_OK`** + **`MPC_MP_OK`** + 🛑 闸门 5 + 6 条线上绿灯 |
| **Stage 6 运维** | 线上 `control_trace.jsonl` + 旧宽表 | 现场 RTO + 本机 + `sa-208` | `pull_and_curate_5s.py --append-to` + `eval_v10_acceptance.py --champion-ckpt` | 滚动 365 天宽表、同卷 PK 报告 | 仅 **`PROMOTE_CHALLENGER`** 准许晋级热切（否则 `HOLD_CHAMPION`） |

### 1.3 快速路由：按任务场景选择入口

| 场景 | 起点 | 必读参考文档 |
|---|---|---|
| **A. 新子公司 / 新窑线首次接入** | **Stage 1 → Stage 2 → Stage 3 → Stage 4 → Stage 5** | [测点与拉数手册](./references/subsidiary_onboarding_checklist.md)、[数据集整理标准](./references/dataset_curation_standard.md)、[双燃料阶跃响应辨识手册](./references/step_response_identification.md) |
| **B. 已有子公司调参迭代 / 重训 Full** | 核实变量卡后从 **Stage 3** 开始 | [模型调参（Tuning）与标准精度报告规范](./references/tuning_and_reporting_playbook.md) |
| **C. 验收评估与硬门槛复核** | 执行 **Stage 4** 五维体检 | [五维精度与物理验收硬门槛](./references/verification_gates_and_metrics.md) |
| **D. 锁模权重上线 / 紧急 10 秒回滚** | 核验 Stage 4 全绿灯后执行 **Stage 5** | [生产部署、验证与 10 秒回滚手册](./references/production_deploy_runbook.md) |
| **E. 上线后定期增量更新与滚动重训** | 执行 **Stage 6** | [定期数据更新、漂移监测与滚动重训手册](./references/periodic_retraining_runbook.md) |

---

## 2. Stage 1：测点梳理、人机确认、拉数与数据集质检

详细点表格式模板（含单/双秤、冷偶与 `X1` 禁用行写法）见 [测点梳理手册](./references/subsidiary_onboarding_checklist.md) 与 [数据集质检标准](./references/dataset_curation_standard.md)。

### Step 1.1 双源定位点位（执行机器：本机）
按如下固定顺序执行，**不要跳过第一步直接盲搜**：
1. **若当前环境已配 `hongshi-cement` MCP**：依次调用 `mes.v2_catalog`（摸清几条窑）→ `knowledge_search`（查 Wiki 阶梯炉/窑点表）→ `iiot.v2_catalog`（拉取已核实核心测点 `decompose_temp / feed_actual / sat_temp / kiln_current / kiln_feed / calciner_o2`，记录 `tag / nodeCode / unit / scaleFactor / tierLabel`）→ `iiot.v2_metric_query(interval_seconds=3600)` 粗探近 90 天开停窑日历。
2. **用 `iiot-platform` 补齐定制/控制点位**：检索 `feed_set`（或双秤 `feed_set_1/2`）、`wmc_low_limit / wmc_high_limit`、`decompose_temp_sp`、`wmc_auto_switch`、`alt_fuel`、`c5b_valve`、`decompose_press`、`ladder_pressure`、`ladder_t*`、`c1_o2`。
3. **双窗统计体检**：对全部候选点拉取 **7 天（60s）+ 90 天（300s）** 统计（`P1/P50/P99/冻结率/空值率` 及多候选相关系数 `r`），按 [测点梳理手册 3.1 节样例](./references/subsidiary_onboarding_checklist.md) 输出 `controller/<SITE>_tags.csv`。

### Step 1.2 🛑 闸门 1：人机确认（必须暂停）
只要存在任意一项：多候选 `r < 0.99`、双源位号冲突、`tierLabel` 为代理/歧义、单/双秤或 `MV_LIMIT_SCALE` 不明确、压力 `Pa/kPa` 单位待定、坏偶/坏氧表、或 `CONTROL_DT_S`（5s/10s）与 `TEMP_LOW_MARGIN_C` 未确认，**立即暂停并把待确认表发给用户**，直到用户确认定稿 `controller/<SITE>_tags.csv`。

### Step 1.3 全年 5s 拉数、合并与 6 项质检（执行机器：本机拉数 → `sa-208` 合并防 OOM）
- **标准命令（本机执行，严禁通过 MCP 翻页拉全年 5s）**：
  ```bash
  python3 scripts/pull_and_curate_5s.py \
    --company <COMPANY> --tags-csv controller/<SITE>_tags.csv \
    --work-dir ./data_<SITE> --out-csv ./data_<SITE>/<SITE>_5s_all.csv.gz \
    --mv-limit-scale <MV_LIMIT_SCALE> \
    --push-remote sa@192.168.173.208:/opt/wwl_temp/<SITE_DIR>/chunks
  ```
  > 若本机内存 ≤ 16 GB，合并 53 个周块易 OOM：在拉完周块并推送到 `sa-208` 后，登录 `sa-208` 运行 `--curate-only` 合并质检：
  > ```bash
  > ssh sa@192.168.173.208 "cd /opt/wwl_temp/fjl_v10_compact && python3 scripts/pull_and_curate_5s.py \
  >   --tags-csv /opt/wwl_temp/<SITE_DIR>/<SITE>_tags.csv \
  >   --work-dir /opt/wwl_temp/<SITE_DIR> --out-csv /opt/wwl_temp/<SITE_DIR>/<SITE>_5s_all.csv.gz \
  >   --mv-limit-scale <MV_LIMIT_SCALE> --curate-only"
  > ```
- **通过标志（PASS）**：控制台必须打印 **`DATASET_AUDIT_PASS`**，且 `non_5s_gaps == 0`、`dup == 0`、75m 开窑完整窗口 `>= 10,000`、`corr(feed_actual, feed_set) > 0.85`。未打印 `DATASET_AUDIT_PASS` 严禁进入 Stage 2。

---

## 3. Stage 2：双燃料阶跃响应无偏辨识与物理开关定标（新厂必做）

**严禁把兴业默认核（`15 / 200s / 30s`、`260s / 180s`）照搬到新厂！** 完整读取规则与 JSON 字段解释见 [双燃料阶跃响应辨识手册](./references/step_response_identification.md)。

### Step 2.1 运行四路综合辨识（执行机器：`sa-208`）
```bash
ssh sa@192.168.173.208 "cd /opt/wwl_temp/fjl_v10_compact && PYTHONPATH=. python3 identify_plant_step_response.py \
  --csv /opt/wwl_temp/<SITE_DIR>/<SITE>_5s_all.csv.gz \
  --output /opt/wwl_temp/<SITE_DIR>/step_id_out"
```

### Step 2.2 按精确 `if/else` 规则读取 `step_response_id.json`（禁止拍脑袋）
拉回 `step_response_id.json` 和 `step_response_id_demo.png`，严格按以下 4 条规则填表：

1. **判定动力学开关 `KINETICS_FLAG`**（读 `sp_step_kinetics.kinetics_supported`）：
   - `IF sp_step_kinetics.kinetics_supported == true` → 留空（允许默认 `--alpha-temp 0.20`）；
   - `ELSE`（`false` 或事件数 `< 30`，如宜春实测 `fast_3m_dt=2.83 < slow_3m_dt=3.10`）→ **强制填 `KINETICS_FLAG="--disable-kinetics"`**！
2. **判定氧量模式 `O2_MODE`**（读 `thermo_prior.recommended_o2_mode` 与 `thermo_prior.c1_o2_mask_frac`）：
   - `IF 现场确认无表/坏表 OR c1_o2_mask_frac >= 0.40 OR recommended_o2_mode == "off"` → 填 **`O2_MODE="off"`**；
   - `ELSE` → 先填 `on`，但若 Stage 3 评测发现开 O2 拖累盲测 RMSE（如宜春氧表噪大），果断改回 `off`。
3. **判定替代燃料核 `K_AF / TAU_AF / DEAD_AF`**（读 `altfuel_outages`）：
   - `IF altfuel_outages.has_alt_fuel == false OR af_on_pct < 1.0` → 无替燃，训练传 `--af-gain-scale 0.0`；
   - `ELSE IF altfuel_outages.available == true`（如宜春 88 次突停拟合 `RMSE=0.19℃`）→ 采纳 `altfuel_outages.rec_af_tau` 与 `rec_af_dead`，`K_AF` 初值取 `min(k_af_event, 0.55 * |β2| * K_u)`（高波动皮带称噪大厂可显式传 `--af-gain 2.5~4.0`）。
4. **判定尾煤核 `K_U / TAU_U / DEAD_U`（严防 SP-IV 虚抬）**：
   - 先看 `recommended.coal_gain / coal_tau / coal_dead`、`manual_coal_steps` 与 `stripping_grid_scan`；
   - **严禁单用 SP-GMM-IV 拍板 $K_u$**：若同时运行了 `identify_gmm_iv_yichun.py`，**必须检查第一阶段 $F > 20$**（$F \le 20$ 为弱工具，结果直接作废，如宜春 $F=3.0\sim 7.4$ 推爆至 `22.0`）；
   - **当手动阶跃与剥离扫描分歧 `> 25%` 时**（如宜春手动 `6.24` vs 扫描 `10.1`），必须按 [辨识手册 Tier 3](./references/step_response_identification.md) 在独立高波动段跑条件偏相关检验 $\operatorname{pcorr}(\Delta_{\text{fut5m}} d_{\text{cal}}, \Delta_{\text{past5m}} u \mid \Delta v_{\text{c5b}}, \Delta T_{\text{lad,max}}, \Delta af) \to 0$，选偏相关最接近 `0`（`<= 0.08`）的 $(K_u, \tau_{u0}, \theta_{u0})$。

### Step 2.3 🛑 闸门 2：工艺确认（必须暂停）
把最终 6 个物理核参数、`O2_MODE`、`KINETICS_FLAG` 及 `step_response_id_demo.png` 发给用户确认后，再进入 Stage 3。

---

## 4. Stage 3：模型架构选型、训练、Tuning 与精度报告

### Step 3.1 同步代码并跑通单元测试（执行机器：本机 + `sa-208`）
```bash
# 1) 本机回归（必须 100% 通过）
PYTHONPATH=.:model_1116 python3 -m pytest -q \
  model_1116/test_v10_compact.py controller/test_controller.py controller/test_service.py

# 2) 同步最新源码至 sa-208 并验证远端单测
ssh sa@192.168.173.208 "mkdir -p /opt/wwl_temp/fjl_v10_compact"
scp model_1116/{v10_compact_forecaster.py,control_forecast.py,loss_and_metrics.py,identify_plant_step_response.py,identify_gmm_iv_yichun.py,test_v10_compact.py} \
    sa@192.168.173.208:/opt/wwl_temp/fjl_v10_compact/
ssh sa@192.168.173.208 "cd /opt/wwl_temp/fjl_v10_compact && PYTHONPATH=. python3 -m pytest -q test_v10_compact.py"
```
- **通过标志（PASS）**：本机与 `sa-208` 均零 `FAILED`；接着在 `sa-208` 运行 `nvidia-smi` 挑选空闲显存 `> 6 GB` 的 GPU（`cuda:0` 或 `cuda:1`）。

### Step 3.2 `if/else` 架构档位选择（V10.1 vs V10.3）
查看宽表开窑期 `decompose_temp` 波动烈度（在 Stage 1 质检输出查看 `P95 - P5` 或开窑标准差 `std`）：
- **`IF 开窑 std(T) < 22℃ 且 (P95 - P5) < 85℃`**（常规平稳/中波动厂，如兴业、永州）→ 选 **`MODEL_PROFILE = V10.1`**；
- **`ELSE`**（高波动强周期大浪窑，开窑 `std(T) >= 22℃` 或峰谷跨度 `>= 100℃`，如宜春）→ 选 **`MODEL_PROFILE = V10.3`**（宜春 `E0_K62_base` 推荐范式）。
- *关于 V10.4（`--use-inflight-fusion`）*：默认**不开启**（宜春 12-10 盲测证伪，仅作高阶 A/B 实验开关）。

### Step 3.3 评测版防泄漏训练（执行机器：`sa-208`，推荐 `nohup` 防 SSH 断连）
- **分支 A：V10.1 标准评测命令**（常规厂，`O2_MODE=on` 时保留 `--alpha-o2 0.20 --aux-o2-weight 0.15`，`off` 时脚本自动屏蔽）：
  ```bash
  ssh sa@192.168.173.208 "cd /opt/wwl_temp/fjl_v10_compact && PYTHONPATH=. PYTHONUNBUFFERED=1 nohup python3 -u v10_compact_forecaster.py \
    --csv /opt/wwl_temp/<SITE_DIR>/<SITE>_5s_all.csv.gz \
    --output /opt/wwl_temp/<SITE_DIR>/run_<SITE>_v10_1_eval \
    --device cuda:0 \
    --split-mode auto_ratio --split-ratios 0.70,0.10,0.10,0.10 --buffer-gap-minutes 60 \
    --o2-mode <O2_MODE> <KINETICS_FLAG> \
    --coal-gain <K_U> --coal-tau <TAU_U> --coal-dead <DEAD_U> \
    --af-gain-scale 0.55 --af-tau <TAU_AF> --af-dead <DEAD_AF> \
    --epochs 12 --lr 1e-3 --batch-size 256 --workers 4 \
    --kernel-order 2 --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
    --aux-o2-weight 0.15 --cl-reg-weight 0.80 \
    > /opt/wwl_temp/<SITE_DIR>/train_eval.log 2>&1 &"
  ```
- **分支 B：V10.3 高波动大浪厂评测命令（宜春 `E0_K62_base` 范式）**：
  ```bash
  ssh sa@192.168.173.208 "cd /opt/wwl_temp/fjl_v10_compact && PYTHONPATH=. PYTHONUNBUFFERED=1 nohup python3 -u v10_compact_forecaster.py \
    --csv /opt/wwl_temp/<SITE_DIR>/<SITE>_5s_all.csv.gz \
    --output /opt/wwl_temp/<SITE_DIR>/run_<SITE>_v10_3_eval \
    --device cuda:0 \
    --split-mode auto_ratio --split-ratios 0.70,0.10,0.10,0.10 --buffer-gap-minutes 60 \
    --o2-mode <O2_MODE> <KINETICS_FLAG> \
    --coal-gain <K_U> --coal-tau <TAU_U> --coal-dead <DEAD_U> \
    --af-gain <K_AF> --af-tau <TAU_AF> --af-dead <DEAD_AF> \
    --use-global-precursors --use-kinematic-amp --use-amp-scale-gate \
    --aux-lmax-weight 0.25 --aux-dp-weight 0.15 --p10-bottom-boost 1.5 \
    --recency-halflife-days 45 --vol-boost 1.5 --mean-loss-weight 0.35 --route-nll-weight 0.10 \
    --epochs 12 --lr 1e-3 --batch-size 256 --workers 4 --kernel-order 2 --cl-reg-weight 0.20 \
    > /opt/wwl_temp/<SITE_DIR>/train_eval.log 2>&1 &"
  ```
- **如何确认训练完成（PASS）**：`tail -n 20 /opt/wwl_temp/<SITE_DIR>/train_eval.log` 看到输出结束，且目标目录存在 `best.pt`、`all_splits_metrics.json`、`protocol.json`、`history.csv` 四个文件。

### Step 3.4 拉回评测产物并一键出报告（执行机器：本机）
```bash
mkdir -p model_1116/run_<SITE>_eval
scp sa@192.168.173.208:/opt/wwl_temp/<SITE_DIR>/run_<SITE>_v10_*_eval/{best.pt,all_splits_metrics.json,protocol.json,history.csv} \
    model_1116/run_<SITE>_eval/

PYTHONPATH=.:model_1116 python3 controller/eval_v10_acceptance.py \
  --ckpt model_1116/run_<SITE>_eval/best.pt \
  --csv ./data_<SITE>/<SITE>_5s_all.csv.gz \
  --out-dir model_1116/run_<SITE>_eval
```
- 必须按 [调参与标准精度报告规范](./references/tuning_and_reporting_playbook.md) 第 3 节模板向用户输出完整 **4 项验收报告**（三段精度 + 残余偏相关、三项物理体检、突发回放 + CPU 延迟、6h 多对象短窗闭环压测与四联图）。
- **高频 Tuning 速查（按症状查表，每次只改 1~2 个因子）**：
  - 氧表噪大或掩码率 `>=40%` → `--o2-mode off`；
  - `kinetics_supported == false` → 必加 `--disable-kinetics`；
  - `free_w_rmse` 偏高 / 低温假在途偏高 / 过粘旧控 → 下调 `--cl-reg-weight` 至 `0.0~0.20` 并复核 $K_u$；
  - 波峰压扁 / 低温漏报 → 从 V10.1 切至 V10.3 分支 B；
  - 数据不足 6 个月或过拟合 → 加 `--window-stride 8`、`--lr 5e-4`。

### Step 3.5 🛑 闸门 3 → 全量锁模版训练（`--full-train`）
**仅当评测版通过 Stage 4 全部硬门槛并获用户批准后**，执行全量锁模。
> **防呆铁律（100% 参数继承）**：全量锁模命令相对刚才获批的评测命令**只允许改 3 处**：① 删除 `--split-mode ... --split-ratios ... --buffer-gap-minutes ...`，换成 `--full-train`；② `--output` 改名为 `run_<SITE>_v10_<1|3>_full_<YYYYMMDD>`；③ `--epochs` 设 `10`（V10.1）或 `12`（V10.3）。**其余所有物理核、O2、动力学与特征开关必须逐字照抄！**

- **分支 A：V10.1 Full 锁模命令（`sa-208`）**：
  ```bash
  ssh sa@192.168.173.208 "cd /opt/wwl_temp/fjl_v10_compact && PYTHONPATH=. PYTHONUNBUFFERED=1 nohup python3 -u v10_compact_forecaster.py \
    --csv /opt/wwl_temp/<SITE_DIR>/<SITE>_5s_all.csv.gz \
    --output /opt/wwl_temp/<SITE_DIR>/run_<SITE>_v10_1_full_<YYYYMMDD> \
    --device cuda:0 --full-train \
    --o2-mode <O2_MODE> <KINETICS_FLAG> \
    --coal-gain <K_U> --coal-tau <TAU_U> --coal-dead <DEAD_U> \
    --af-gain-scale 0.55 --af-tau <TAU_AF> --af-dead <DEAD_AF> \
    --epochs 10 --lr 1e-3 --batch-size 256 --workers 4 \
    --kernel-order 2 --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
    --aux-o2-weight 0.15 --cl-reg-weight 0.80 \
    > /opt/wwl_temp/<SITE_DIR>/train_full.log 2>&1 &"
  ```
- **分支 B：V10.3 Full 锁模命令（宜春范式，`sa-208`）**：
  ```bash
  ssh sa@192.168.173.208 "cd /opt/wwl_temp/fjl_v10_compact && PYTHONPATH=. PYTHONUNBUFFERED=1 nohup python3 -u v10_compact_forecaster.py \
    --csv /opt/wwl_temp/<SITE_DIR>/<SITE>_5s_all.csv.gz \
    --output /opt/wwl_temp/<SITE_DIR>/run_<SITE>_v10_3_full_<YYYYMMDD> \
    --device cuda:0 --full-train \
    --o2-mode <O2_MODE> <KINETICS_FLAG> \
    --coal-gain <K_U> --coal-tau <TAU_U> --coal-dead <DEAD_U> \
    --af-gain <K_AF> --af-tau <TAU_AF> --af-dead <DEAD_AF> \
    --use-global-precursors --use-kinematic-amp --use-amp-scale-gate \
    --aux-lmax-weight 0.25 --aux-dp-weight 0.15 --p10-bottom-boost 1.5 \
    --recency-halflife-days 45 --vol-boost 1.5 --mean-loss-weight 0.35 --route-nll-weight 0.10 \
    --epochs 12 --lr 1e-3 --batch-size 256 --workers 4 --kernel-order 2 --cl-reg-weight 0.20 \
    > /opt/wwl_temp/<SITE_DIR>/train_full.log 2>&1 &"
  ```
- 锁模完成后拉回 `{best.pt, all_splits_metrics.json, protocol.json}` 至本机 `model_1116/run_<SITE>_v10_<1|3>_full_<YYYYMMDD>/`，复核 `all_splits_metrics.json["physics_audit"]` 三项全为 `true`。

---

## 5. Stage 4：五维精度与物理硬门槛验收（🛑 闸门 4：一票否决制）

详细标杆与公式见 [五维精度与物理验收硬门槛](./references/verification_gates_and_metrics.md)，上线前必须 **5 项全绿灯**：
1. **三段样本外离线精度 + 无偏审计**：不劣于现役冠军、`nan_count == 0`、`scenario_prob_entropy > 1.30`；高波动厂叠加盲测残余相关 `|r_du5| < 0.10` 与低温无假在途爆表；
2. **三项虚拟物理阶跃体检（`V10_PhysicsAudit`）**：
   - `coal_kinetics_check`：`dead_15s_zero == true`、`monotone_ok == true`、`superposition_max_err_c < 1e-4`、`kinetics_order_ok == true`（`--disable-kinetics` 时 $\tau_{\text{fast}}=\tau_{\text{norm}}=\tau_{\text{slow}}$ 同样通过）；
   - `altfuel_stop_check`：`pass_altfuel_drop_sign == true`（无替燃厂除外）；
   - `o2_step_check`：有 O2 模式 `pass_short_term_sign == true`；无 O2 模式 `o2_invariance_ok == true`（`< 1e-5℃` 零泄露）；
3. **近期真实突发工况回放 + 纯 CPU 延迟**：同向合理且 `P50 < 20 ms`、`P95 < 35 ms`；
4. **6h 强波动多对象短窗闭环 MPC 压测**：基于**该厂真实辨识核**构造失配对象组，在 `P=600s, M=90~100s` 短窗下零发散、硬限幅零违背（`< 1e-4`）且正向抑振；
5. **端到端服务与 APC 契约回归**：`pytest` 全绿，且 `/v1/control` JSON 经 `controller/script_file_fjl_control.py::main()` 返回 `mpc_valid == 1`。

---

## 6. Stage 5：零停机生产部署、实时验收与 10 秒回滚

完整首次建环境（含无外网 CentOS 7.6 克隆 venv）、`supervisord` 配置、实时核验与回滚命令见 [生产部署、验证与 10 秒回滚手册](./references/production_deploy_runbook.md)。

### Step 5.1 一键算准短窗 MPC 阻尼并生成生产配置（执行机器：本机）
**严禁手算或直接照抄兴业 `w_move=75 / w_accel=8`！** 直接运行 Skill 内置防呆脚本，自动按全平台 $P/M$ 短窗红线算准该厂 `default_mpc` 片段：
```bash
python3 .agents/skills/fjl-calciner-mlops/scripts/calc_mpc_damping.py \
  --dt <CONTROL_DT_S> --coal-gain <K_U> --coal-tau <TAU_U> --coal-dead <DEAD_U>
```
- **通过标志（PASS）**：输出 **`MPC_DAMPING_CALC_OK`**。将输出的 `service:` 与 `default_mpc:` 片段原样填入 `controller/service_config_<SITE>.yaml`，并核对：
  - `service.model_arch: "v10_compact"`、`service.model_checkpoint` 指向新 `best.pt`、`service.mv_limit_scale: <MV_LIMIT_SCALE>`；
  - `default_mpc.temp_low_margin_c: <TEMP_LOW_MARGIN_C>`（APC 已传窄下限如宜春 `890℃` 填 `0.0`）；
  - `default_mpc.adapt_move_damping: true`（`adapt_ref_*` 自动从 `best.pt["config"]` 同步）；
  - **绝对禁止修改的红线值**：`pred_end_s: 600.0`、`horizon_decay: 0.030`、5s 厂 `move_block_seconds: [5.0, 15.0, 30.0, 40.0]` / 10s 厂 `[10.0, 20.0, 30.0, 40.0]`、`w_low: 14.0`、`w_high: 11.0`、`under_huber_delta_c: 25.0`、`risk_weight: 0.15`。

### Step 5.2 远端备份 → 同步代码与权重 → 强制双门禁干跑（执行机器：本机 SSH 至现场 RTO）
严格按 [生产部署手册 第 2~4 节](./references/production_deploy_runbook.md) 依次执行：
1. 完整备份现役 `controller/` 核心文件及 `model_1116/{control_forecast.py,v10_compact_forecaster.py}` 至 `/opt/fjl_pre_controller/backup_<YYYYMMDD_HHMM>/`；
2. `scp` 同步 `model_1116/*.py`、锁模权重目录与 `controller/{service.py,mpc_controller.py,iot_buffer.py,dashboard.html,script_file_fjl_control.py}` 及 `service_config_<SITE>.yaml`（覆写为远端 `service_config.yaml`）；
3. **在生产 venv 内执行强制干跑**，**通过标志（PASS）**：必须同时打印 **`DRY_RUN_OK`** 与 **`MPC_MP_OK`**！

### Step 5.3 🛑 闸门 5 → 平滑重启、6 条绿灯验收与归档
1. 执行 `supervisorctl restart fjl_pre_controller`，等待 `12s` 完成 InfluxDB 60min 回填；
2. 逐项核对 [生产部署手册 第 5 节](./references/production_deploy_runbook.md) 的 **6 条绿灯标准**（`RUNNING`、`ready: true`、`poll_err_count: 0`、`missing_critical_tags: []`、`stale: false`、`infer_ms < 25`、看板 PV/MV 同步图与 `⚙ 阶跃参数` 面板正常）；若任一异常，**立即执行第 6 节 10 秒回滚**；
3. 本机 `git status` 确认无 `.pt` / 大 CSV / 密码后，仅提交代码、YAML/CSV 配置与轻量验收报告（`.json / .csv / .png / .md`）。

---

## 7. Stage 6：上线后定期增量更新、漂移监测与滚动重训

完整命令与防偏规则见 [定期滚动重训手册](./references/periodic_retraining_runbook.md)：
1. **触发节拍**：每 **30~60 天**（或大修稳定 14 天后）；若近 7 天开窑 `|imc_off|` 中位数 `> 12℃` 或 `innov_rms_c` 恶化 `> 25%` 立即提前触发。
2. **增量拉数（本机）**：
   ```bash
   python3 scripts/pull_and_curate_5s.py \
     --company <COMPANY> --tags-csv controller/<SITE>_tags.csv \
     --append-to ./data_<SITE>/<SITE>_5s_all.csv.gz --retain-days 365 \
     --work-dir ./data_<SITE>_inc --out-csv ./data_<SITE>/<SITE>_5s_all.csv.gz \
     --mv-limit-scale <MV_LIMIT_SCALE>
   ```
3. **防“已上线 MPC 闭环偏置”铁律**：查训练日志 `ctrl_params["val_du_corr"]`——`< 0.70` 须降 `--cl-reg-weight` 至 `0.20~0.40`，`< 0.45` 须置 `0.0`；滚动重训推荐加因果 `--recency-halflife-days 45 --vol-boost 1.5`。
4. **冠军 vs 挑战者同卷 PK（本机）**：
   ```bash
   PYTHONPATH=.:model_1116 python3 controller/eval_v10_acceptance.py \
     --ckpt model_1116/<challenger_eval>/best.pt \
     --champion-ckpt model_1116/<prod_champion>/best.pt \
     --pk-days 14 --csv ./data_<SITE>/<SITE>_5s_all.csv.gz \
     --out-dir model_1116/<challenger_eval>
   ```
   - **通过标志（PASS）**：仅当判定 **`PROMOTE_CHALLENGER`** 且五维全绿灯，才锁模走 Stage 5（若变更物理核，必须重跑 `calc_mpc_damping.py` 更新 `w_move / w_accel`）；判定 **`HOLD_CHAMPION`** 则保持现役不动。

---

## 8. 高频故障速查表（禁止擅自修改核心算法源码）

| 报错 / 异常现象 | 根因 | 唯一标准修法 |
|---|---|---|
| 拉数报 `InfluxDBServerError: b''` | 子公司库单次 `OR` 位号过多 | 确认使用最新版 `scripts/pull_and_curate_5s.py`（已内置 `tag_batch=6` + 3 次重试），勿手写单次全点查询 |
| 本地合并周块进程被 `Killed` | 本机 16 GB 内存透视上亿长表行 OOM | 传 `--push-remote` 推周块至 `sa-208`（50 GB RAM），在 `sa-208` 跑 `--curate-only` |
| 训练前报 `ValueError: Train 或 Dev 为空` | 新厂误用默认兴业 `fixed` 切分日期 | 必传 `--split-mode auto_ratio --split-ratios 0.70,0.10,0.10,0.10` |
| `sa-208` 报 `CUDA out of memory` | 选了别人占用的 GPU 或 batch 过大 | 先 `nvidia-smi` 换空闲卡，或把 `--batch-size 256` 降至 `128` |
| 远端干跑报 `ModuleNotFoundError: control_forecast` | 首次部署只拷了 `v10_compact_forecaster.py` 或缺 `PYTHONPATH` | 同步 `model_1116/*.py` 全量脚本，并带 `PYTHONPATH=$APP_DIR:$APP_DIR/model_1116` |
| 干跑报 `assert 450 <= pred_end_s <= 600` 或 `M 红线` 失败 | YAML 违反 $P/M$ 短窗红线 | 重跑 `calc_mpc_damping.py` 覆写 `default_mpc`，严禁删改干跑断言 |
| `/health` 显示 `missing_critical_tags` 非空或 `stale: true` | `tags:` 位号/节点拼错或 O2 表未删 | 对照 `<SITE>_tags.csv` 检查 `node`（区分 `dcs` 与计量节点）；`o2_mode=off` 厂删除 `tags.c1_o2` |
| 线上 `control_trace.jsonl` 中 `tau_s` 恒定不变、`r_scale == 1.0` | 该厂锁模时传了 `--disable-kinetics`（如宜春） | **完全正常**，不要误报故障 |
