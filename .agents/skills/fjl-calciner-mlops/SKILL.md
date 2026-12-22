---
name: fjl-calciner-mlops
description: >-
  水泥厂分解炉尾煤预测与控制（V10.1~V10.3 TCN + 5s/10s 多速率短窗鲁棒 MPC）的通用全生命周期交付与自动化运维 SOP：
  覆盖新窑线测点梳理与数据质检、双燃料阶跃无偏辨识、有/无 O2 与动力学双模式训练、五维一票否决验收、
  生产零停机部署与 10 秒回滚，以及基于 dsh + fjl-mlops MCP 的周度增量重训与劣化自动归因闭环。
---

# 分解炉尾煤预测与控制通用 MLOps SOP (`fjl-calciner-mlops`)

> **面向执行 Agent 的总纲**：本规范采用 **「顶层状态机抽象 × 底层确定性契约」** 分层设计。
> 凡存在 `fjl-mlops` MCP 工具的步骤，**必须优先调用 MCP 异步原子工具**；仅在无 MCP 时降级使用标准 CLI。**严禁跳步、严禁跨厂照抄物理核或阻尼、严禁在对话中用 `sleep` 死等轮询。**

---

## 0. 通用执行协议与环境自适应

### 0.1 运行拓扑自适应（禁止硬编码 `ssh`）
开工第一步先判断当前执行宿主机：
- **`NATIVE_GPU_HOST`（当前就在 GPU 算力机，如 `sa-208` / `dsh` 原生环境）**：直接本机执行，**无需 `ssh`**；锁定唯一权威代码根目录 `$CODE_ROOT=/opt/wwl_temp/fjl_v10_compact`，拉数脚本 `$PULL_SCRIPT=/opt/wwl_temp/fjl_portal/scripts/pull_and_curate_5s.py`。**严禁去其他子公司历史目录做 `md5sum` 比对或反复 `sed/grep` 同一脚本源码。**
- **`REMOTE_ORCHESTRATOR`（本地电脑编排）**：本机查点表、轻量回归测试、审阅报告与 `git` 提交；海量合并、阶跃辨识与 GPU 训练委托给算力机 `$CODE_ROOT`。
- **现场工控机（`RTO`）**：仅执行备份、生产 venv 干跑校验、`supervisorctl restart` 与线上只读巡检，**严禁在 RTO 训练模型**。

### 0.2 六条绝对红线
1. **缺信息必停（STOP-AND-ASK）**：点位歧义、单/双秤倍率、`CONTROL_DT_S`（5s/10s）、`RTO_IP` 未确认前，严禁猜测。
2. **不见 `PASS` 不推进**：每阶段必须核验明确通过标志（`DATASET_AUDIT_PASS`、`V10_PhysicsAudit 3/3`、`MPC_DAMPING_CALC_OK`、`DRY_RUN_OK`、`MPC_MP_OK`）。
3. **对现场 IoT 严格只读**：严禁调用任何写点接口修改现场 DCS/APC 设定值。
4. **严禁跨厂串核与跨代错配**：新厂必须逐厂辨识物理核；周度重训必须从现役 `best.pt["config"]` 自动继承全部物理核与 V10.2/V10.3 架构开关。
5. **严禁无备份与无双门禁重启生产**：上线必须先 `backup_<YYYYMMDD_HHMM>`，且生产 venv 干跑同时输出 `DRY_RUN_OK + MPC_MP_OK`。
6. **仓库洁净与凭据安全**：严禁将 `.pt` 权重、原始 5s `.csv/.csv.gz` 与明文密码提交 `git`；InfluxDB 密码仅通过宿主机受保护环境文件（如 `~/.config/fjl/influx.env`）按厂注入 `INFLUX_PASSWORD_<SITE>`。

### 0.3 五道强制停机确认闸门（`STOP`）
| 闸门 | 触发节点 | 必须向用户呈现的确认物 |
|---|---|---|
| **G1** | Stage 1 点表初稿后 | 歧义位号、秤台与限幅倍率、`O2` 可用性、APC 周期（5s/10s） |
| **G2** | Stage 2 辨识完成后 | 6 个物理核参数、`O2_MODE`、`KINETICS_FLAG` 与诊断四联图 |
| **G3** | Stage 3 评测版完成后 | 离线三段 + 物理审计 + 突发回放 + 闭环压测报告，确认继续调参或锁模 |
| **G4** | Stage 4 五维验收后 | 任一硬门槛未过即一票否决，严禁带病上线 |
| **G5** | Stage 5 重启生产前 | 远端备份路径 + `DRY_RUN_OK` + `MPC_MP_OK` 双证，确认生产窗口 |

---

## 1. 统一状态契约：`site_manifest.json`（防长会话失忆）

每完成一个 Stage，**必须**将最新事实写入 `<SITE_DIR>/site_manifest.json`。发生上下文压缩或重开会话时，仅需读取该文件即可 100% 恢复进度，禁止重复扫目录和重读源码。

```json
{
  "site_id": "hx",
  "company": "崇左汇鑫",
  "site_dir": "/opt/wwl_temp/hx_fjl",
  "tags_csv": "/opt/wwl_temp/hx_fjl/controller/hx_tags.csv",
  "csv_path": "/opt/wwl_temp/hx_fjl/hx_5s_all.csv.gz",
  "control_dt_s": 5.0,
  "mv_limit_scale": 1.0,
  "temp_low_margin_c": 3.0,
  "rto_host": "root@<RTO_IP>",
  "physics": {
    "coal_gain": 8.0, "coal_tau": 260.0, "coal_dead": 45.0,
    "af_gain": 3.0, "af_tau": 300.0, "af_dead": 180.0,
    "o2_mode": "off", "disable_kinetics": false, "kernel_order": 2
  },
  "model_profile": "V10.1",
  "use_global_precursors": false,
  "stage_status": { "S1": "done", "S2": "done", "S3": "running", "S4": "pending", "S5": "pending" },
  "last_run_dir": "/opt/wwl_temp/hx_fjl/run_hx_v10_1_eval",
  "champion_ckpt": null
}
```

---

## 2. 两条通用业务路由

```mermaid
flowchart LR
  A["路径 A：新厂首次接入"] --> S1["S1 测点与质检"] --> S2["S2 阶跃辨识"] --> S3["S3 训练与锁模"] --> S4["S4 五维验收"] --> S5["S5 零停机上线"]
  B["路径 B：已上线厂周度/漂移运维"] --> S6["S6 增量拼接 → 核继承 → 训练 → 同卷PK → 归因 → T5人工确认"]
  S6 -->|"PROMOTE + 人工批准 → T6锁模打包"| S5
  S6 -->|"HOLD / 否决"| KEEP["维持现役不动"]
```

---

## 3. Stage 1 ~ 6 标准化执行卡片

### Stage 1：测点梳理、人机确认与数据质检
- **输入契约**：子公司简称、IIoT/InfluxDB 路由。
- **执行协议**：
  1. 双源定位点位：优先查 `hongshi-cement`（拓扑/Wiki/已核实核心点），再用 `iiot-platform` 补齐控制点位（`feed_set / wmc_low_limit / wmc_high_limit / wmc_auto_switch / decompose_temp_sp / alt_fuel / ladder_t* / c1_o2`），做 7d/90d 体检并输出标准英文信号名 `<SITE>_tags.csv`（详见 [测点梳理手册](./references/subsidiary_onboarding_checklist.md)）。
  2. **🛑 过闸门 G1** 后拉取全年 5s 周块并合并质检；
  3. **首选 MCP**：`fjl_audit_dataset(csv_path, site_dir)`；**降级 CLI**：
     ```bash
     python3 $PULL_SCRIPT --tags-csv <tags_csv> --out-csv <out_csv> --work-dir <work_dir> --mv-limit-scale <scale>
     ```
- **硬 PASS 门禁**：控制台打印 **`DATASET_AUDIT_PASS`**，且 `non_5s_gaps == 0`、`dup == 0`、开窑 75m 完整窗口 `>= 10,000`、`corr(feed_actual, feed_set) > 0.85`；增量模式额外要求标准英文核心列齐全且**新增段非空率 `>= 50%`**。

---

### Stage 2：双燃料阶跃响应无偏辨识与开关定标（新厂必做）
- **输入契约**：通过 Stage 1 的标准 5s 宽表。
- **执行协议**：
  - **首选 MCP**：`fjl_run_step_id(site_dir, csv_path)`（异步后台执行并记录 PID 至 `site_manifest.json`）。
  - **降级 CLI**：`PYTHONPATH=$CODE_ROOT:$CODE_ROOT/model_1116 python3 $CODE_ROOT/model_1116/identify_plant_step_response.py --csv <csv_path> --out-dir <site_dir>/step_id_out`
- **精确 `if/else` 定标规则**（读 `step_response_id.json`，详见 [阶跃辨识手册](./references/step_response_identification.md)）：
  1. **动力学开关**：`IF sp_step_kinetics.kinetics_supported == true` → 启用自适应；`ELSE`（或有效事件 `< 30`）→ 强制 `--disable-kinetics`。
  2. **氧量模式**：`IF 无表/坏表 OR c1_o2_mask_frac >= 0.40 OR recommended_o2_mode == "off"` → `o2_mode="off"`；`ELSE` → 先 `on`（若盲测劣化改回 `off`）。
  3. **替代燃料核**：`IF has_alt_fuel == false OR af_on_pct < 1.0` → `--af-gain-scale 0.0`；`ELSE` 采用 `rec_af_tau / rec_af_dead`，`af_gain` 取 `min(k_af_event, 0.55*|β2|*K_u)`。
  4. **尾煤核防虚抬**：严禁单用 SP-GMM-IV 拍板 $K_u$（第一阶段 $F \le 20$ 直接作废）；当手动阶跃与剥离扫描分歧 `> 25%` 时，在高波动段以条件偏相关 $\operatorname{pcorr}(\Delta_{\text{fut5m}} d_{\text{cal}}, \Delta_{\text{past5m}} u \mid \Delta v_{\text{c5b}}, \Delta T_{\text{lad,max}}, \Delta af) \to 0$（`<= 0.08`）裁决。
- **🛑 过闸门 G2**：写实 `site_manifest.json["physics"]` 并附诊断图请工艺确认。

---

### Stage 3：架构选型、评测训练与全量锁模
- **架构档位 `if/else`**：
  - `IF 开窑 std(T) < 22℃ AND (P95 - P5) < 85℃` → **`V10.1`**（常规厂）；
  - `ELSE`（强波动大浪窑）→ **`V10.3`**（开启 `--use-global-precursors --use-kinematic-amp --use-amp-scale-gate --aux-lmax-weight 0.25 --aux-dp-weight 0.15 --p10-bottom-boost 1.5 --recency-halflife-days 45 --vol-boost 1.5 --mean-loss-weight 0.35 --route-nll-weight 0.10`）。
- **执行协议**：
  - **首选 MCP**：`fjl_run_train_and_eval(site_dir, csv_path, run_name, coal_gain, coal_tau, coal_dead, ...)`（自动挑选空闲显存最大 GPU、动态降 `batch_size` 防 OOM，训练完自动串联单线程 Stage 4 验收）。
  - **降级 CLI**：
    ```bash
    PYTHONPATH=$CODE_ROOT:$CODE_ROOT/model_1116 python3 -u $CODE_ROOT/model_1116/v10_compact_forecaster.py \
      --csv <csv_path> --output <out_dir> --split-mode auto_ratio --split-ratios 0.70,0.10,0.10,0.10 \
      --o2-mode <on|off> --coal-gain <K_U> --coal-tau <TAU_U> --coal-dead <DEAD_U> \
      --af-tau <TAU_AF> --af-dead <DEAD_AF> --kernel-order 2 --epochs 12
    ```
    > **注意**：输出目录参数必须是 **`--output`**（不是 `--out-dir`）；全量锁模（**🛑 过闸门 G3 后**）仅将切分参数替换为 `--full-train --dev-days 14`，其余物理核与架构开关必须 **100% 逐字继承**。调参手册见 [tuning_and_reporting_playbook.md](./references/tuning_and_reporting_playbook.md)。

---

### Stage 4：五维硬门槛验收（🛑 闸门 G4 · 一票否决）
- **降级 CLI**（若未通过 `fjl_run_train_and_eval` 自动串联）：
  ```bash
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH=$CODE_ROOT:$CODE_ROOT/model_1116 python3 $CODE_ROOT/controller/eval_v10_acceptance.py \
    --ckpt <challenger_best.pt> [--champion-ckpt <prod_best.pt> --pk-days 14] \
    --cl-hours <2.0|6.0> --csv <csv_path> --out-dir <out_dir>
  ```
- **五维一票否决硬门槛**（详见 [verification_gates_and_metrics.md](./references/verification_gates_and_metrics.md)）：
  1. **离线无偏与样本完整**：`blind` 有效窗数 `> 0`、`nan_count == 0`、`scenario_prob_entropy > 1.30`；
  2. **三项物理阶跃体检（`V10_PhysicsAudit 3/3`）**：煤核单调与动力学序正确、替燃突停符号正确、无 O2 模式零泄露（`< 1e-5℃`）；
  3. **突发回放 + 单线程 CPU 延迟**：回放无 `NaN` 且方向合理，**`CPU P50 < 20 ms`**、`P95 < 35 ms`；
  4. **短窗多对象闭环压测（`Nominal / FastHarsh / SlowLow`）**：基于该厂真实核构造失配对象，硬限幅零违背（`< 1e-4`）、无震荡发散；
  5. **服务与 APC 契约回归**：`pytest` 全绿且 `script_file_fjl_control.py` 返回 `mpc_valid == 1`。

---

### Stage 5：零停机生产部署、实时验收与 10 秒回滚
- **Step 5.1 阻尼算子（禁止手算或照抄他厂）**：
  - **首选 MCP**：`fjl_calc_mpc_damping(coal_gain, coal_tau, coal_dead, control_dt_s)`；
  - **降级 CLI**：`python3 .agents/skills/fjl-calciner-mlops/scripts/calc_mpc_damping.py --dt <dt> --coal-gain <K> --coal-tau <tau> --coal-dead <dead>` → 必须输出 **`MPC_DAMPING_CALC_OK`**。
- **Step 5.2 远端备份 + 干跑 + 🛑 闸门 G5**：按 [production_deploy_runbook.md](./references/production_deploy_runbook.md) 备份现役至 `backup_<YYYYMMDD_HHMM>` → 同步代码/权重/配置 → 生产 venv 干跑同时输出 **`DRY_RUN_OK`** + **`MPC_MP_OK`** → 获批后 `supervisorctl restart fjl_pre_controller` 并核验 6 条线上绿灯；任一异常 10 秒一键回滚。

---

### Stage 6：已上线厂周度自动运维与劣化归因闭环
- **统一运行底座**：`sa-208` 上由 `systemd --user` 周度错峰 timer（或漂移提前触发：近 7 天 `|imc_off|` 中位数 `> 12℃` 或 `innov_rms_c` 恶化 `> 25%`）驱动 `automation/retrain_runner.py`，看板入口 `http://<sa-208>:8091/retrain/` 与 `dsh` 插件「APC 自动化运维」共享唯一状态机。
- **首选 MCP 工具链**（严禁在 `bash` 同步跑长脚本）：
  - 巡检与台账：`fjl_list_retrain_status`、`fjl_get_accuracy_history`、`fjl_check_influx_relay`、`fjl_get_run_log`；
  - 异步执行与中止：`fjl_pull_incremental`（独立拉数不污染主状态）、`fjl_trigger_retrain(site_id, mode="full")`、`fjl_cancel_run`；
  - 人工审批与 T6 锁模：`fjl_record_review_decision(site_id, action="approve|hold|skip", reason)`、`fjl_trigger_release_build(site_id)`。
- **流水线自动防呆机制（T1 → T6）**：
  - **T1**：增量拉数拼接（自动校验英文列与新增段非空率 `>=50%`，1 小时内免重拉）→ **T2**：读现役 `best.pt["config"]` 自动继承全部物理核与 V10.2/V10.3 开关，并按 `val_du_corr`（`>=0.70 → 0.60`，`[0.45,0.70) → 0.25`，`<0.45 → 0.0`）设定 `cl_reg_weight` → **T3**：阻塞式 GPU 排队锁 + 自动选空闲卡训练 → **T4**：单线程同卷 PK（`--cl-hours 2.0`）+ 五维一票否决 + **T4.5 自动劣化归因卡片** → **T5**：人工确认 → **T6**：`--full-train` 全量锁模并生成含 SHA256 与部署指令的 `release_bundle/`。详见 [periodic_retraining_runbook.md](./references/periodic_retraining_runbook.md)。

---

## 4. 不可逾越的物理与控制红线总表

| 维度 | 硬红线值 | 违背后果 |
|---|---|---|
| **优化预测时域 $P$** | `pred_end_s = 600.0`（10min），`horizon_decay = 0.030` | 拉长至 900s 会放大尾端预测噪音并引入相位滞后 |
| **短控制时域 $M$** | 总长 `90~100s`（5s 厂 `[5,15,30,40]`；10s 厂 `[10,20,30,40]`） | 拉长至 `180~270s` 会破坏多速率短窗稳健性 |
| **阻尼跨厂换算** | 按优化窗动态矩阵能量比 $\rho$ 换算（温和积极档 $2\times 75\rho,\ 2\times 8\rho$） | 照抄他厂阻尼会导致欠阻尼画龙或过阻尼推不动 |
| **增量数据质量** | 标准英文核心列齐全 + 新增段非空率 `>= 50%` | 中文列错配会静默拼接全 `NaN` 尾部导致假阳性 PK |
| **晋级一票否决** | `blind > 0`、`NaN == 0`、`CPU P50 < 20ms`、`d_free <= +0.20℃`、`d_cl_fh <= +0.50℃` | 放行退化或未吃到新数据的劣质挑战者上线 |

---

## 5. 高频故障速查与深度参考索引

| 报错 / 异常 | 根因 | 唯一标准修法 |
|---|---|---|
| 增量合并报“缺少标准英文核心列”或“新增段非空率 `<50%`” | 点表仍用中文信号名或位号/节点失效 | 将 `tags.csv` 统一为标准英文 Schema 并核查 `node` 与 InfluxDB 转发端口 |
| `v10_compact_forecaster.py` 报 `unrecognized arguments: --out-dir` | 参数名写错 | 统一使用 **`--output`** |
| `CUDA out of memory` | 选了高占卡或 `batch_size` 过大 | 使用自动选卡工具或改选空闲显存最大卡并将 `--batch-size` 降至 `128` |
| `CPU P50 > 20ms`（如 `200ms+`） | 多核 OpenMP 线程争抢 | 评测前强制注入 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` |
| 验收四联图中文变成方块 `□□□` | Linux 缺 CJK 字体注册 | 确认使用最新版 `eval_v10_acceptance.py`（已内置 `_configure_cjk_font()`） |
| `/health` 报 `missing_critical_tags` 或 `stale: true` | YAML 点位/节点拼错或无表厂残留 `c1_o2` | 对照 `<SITE>_tags.csv` 核对 `node`；`o2_mode=off` 厂删除 `tags.c1_o2` |

- **深度参考文档（单厂案例与数学细节已统一下沉至此）**：
  - [测点梳理手册](./references/subsidiary_onboarding_checklist.md) · [数据集质检标准](./references/dataset_curation_standard.md) · [双燃料阶跃辨识手册](./references/step_response_identification.md)
  - [调参与精度报告规范](./references/tuning_and_reporting_playbook.md) · [五维硬门槛细则](./references/verification_gates_and_metrics.md) · [生产部署与 10 秒回滚手册](./references/production_deploy_runbook.md) · [周度增量与滚动重训手册](./references/periodic_retraining_runbook.md)
