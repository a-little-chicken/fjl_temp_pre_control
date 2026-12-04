---
name: fjl-calciner-mlops
description: >-
  水泥厂分解炉尾煤预测与控制（V10.1 TCN + 5s MPC）的端到端交付 SOP：覆盖新子公司测点梳理与数据拉取、模型训练与调参、精度及物理验收、以及线上 RTO 部署与回滚。当需要为子公司接入、重训或上线分解炉尾煤预测控制服务时触发。
---

# 分解炉尾煤预测控制全生命周期 SOP (`fjl-calciner-mlops`)

本 Skill 规范「测点核对与拉数 → 模型训练与 Tuning → 精度/物理验收汇报 → 生产备份、干跑、热切换与回滚」全流程，采用纯 Shell/Python/YAML 工作流，无特定 Agent 工具依赖，原生适配 Antigravity、Claude Code、Codex、Cursor、Gemini CLI、OpenCode。

- 同步安装到其他 Harness：
  ```bash
  bash .agents/skills/fjl-calciner-mlops/scripts/install_skill.sh --all
  ```
- **默认生产技术栈（V10.1 极简方案，不再回退至 686K Transformer）**：
  - 预测模型：`model_1116/v10_compact_forecaster.py`（`73K` 参数，`~509 KB` 权重，二阶 Erlang 双燃料状态自适应物理核 + 10 维光滑基 `K=5` 多情景 + 单标量非负 `C1_O2` 爆燃前馈）
  - 控制器：`controller/mpc_controller.py`（5s 多速率 Move Blocking + 双侧 Huber 走廊 + 动态矩阵自适应阻尼 `adapt_move_damping: true`）
  - 在线服务：`controller/service.py`（`model_arch: "v10_compact"` 自动从 `best.pt["config"]` 还原参数）

---

## 1. 快速路由：按场景选择入口

| 场景 | 起点 | 必读参考文档 |
|---|---|---|
| **A. 新子公司 / 新窑线首次接入** | 从 **Stage 1** 开始（必须过「人工点位确认」+「数据集质检」两道闸门） | [测点梳理、IIoT 拉数与人机确认手册](./references/subsidiary_onboarding_checklist.md)、[数据集整理与质检标准](./references/dataset_curation_standard.md) |
| **B. 已有子公司调参迭代 / 重训 Full** | 从 **Stage 2** 开始（先标准切分 Tuning 并输出报告，再 `--full-train`） | [模型调参（Tuning）与标准精度报告规范](./references/tuning_and_reporting_playbook.md) |
| **C. 验收评估与硬门槛复核** | 执行 **Stage 3** 五维一票否决体检 | [五维精度与物理验收硬门槛](./references/verification_gates_and_metrics.md) |
| **D. 锁模权重热更新上线 / 紧急回滚** | 核验 Stage 3 绿灯后执行 **Stage 4** | [生产部署、验证与 10 秒回滚手册](./references/production_deploy_runbook.md) |

---

## 2. Stage 1：测点梳理、人机确认与全年 5s 数据拉取

详细脚本范式、字段核查表与排查规则见 [测点梳理、IIoT 拉数与人机确认手册](./references/subsidiary_onboarding_checklist.md)。

### 2.1 整合 `iiot-platform` 定位数据源与候选位号
1. 先查阅 `iiot-platform` 资产（`subsidiary_influxdb_config.yaml` + `measure_points_registry.json` + `iiot_client.py`）：
   - 确认目标子公司是否已配 InfluxDB / IoT 路由（`list_companies()`）及词典覆盖状态（`registry_companies()`）；
   - 通过 `search_points()` / `resolve_measure_point()` / `list_iot_nodes()` 检索 15+ 核心工艺信号的候选位号，并用 `read_mp_value()` 实测实时值与 `nodeCode`（注意 `feed_actual`/`alt_fuel` 常位于计量节点而非 `DCS`）；
   - 若词典未覆盖，明确告知用户“可连库但缺词典”，请现场直接提供位号表或仅在 `DCS` 节点辅助搜索。
2. 对所有候选位号执行 **7 天 + 90 天双窗统计体检**（`P1 / P50 / P99 / min / max / 唯一值数 / 冻结占比 / 同类点相关系数 r`），整理为 `controller/<site>_tags.csv`（参照 `controller/yichun_tags.csv` 范式，含推荐位号、禁用排除项 `X1..Xk` 与异常批注）。

### 2.2 强制闸门：首次点位人机交互确认（Human-in-the-Loop）
**首次为新子公司整理点位时，严禁模型自行猜测或默认取第一个候选！** 必须向用户/现场工程师展示 `<site>_tags.csv` 并逐条确认所有存疑点位，包括但不限于：
- **多候选/歧义点**：如多个分解炉温度偶相关性低、两个压力取压点存在恒定压差、`SP` 与 `RTO Min/Max` 交叉时以谁为准；
- **秤台与量纲**：单尾煤秤 vs 双尾煤秤（是否需 `feed_set_1 + feed_set_2` 及 `mv_limit_scale: 2.0`）、主电机单台还是双台电流之和、压力单位 `Pa` vs `kPa`、CO `%` vs `ppm`；
- **表计异常与冻结**：疑似常量/烧穿的阶梯炉热电偶、二次风温饱和封顶、`wmc_auto_switch` 非纯 `0/1` 过渡值、`C1_O2` 分析仪是否健康或长期失效。

> **硬约束：存在任何未澄清的疑问点位时，必须暂停并与人交互确认，获得明确答复定稿 `<site>_tags.csv` 后，方可开始拉数！**

### 2.3 全年 5s 数据分块拉取与宽表合并（参考 `scripts/pull_yc_year.py`）
1. **分块策略**：以最新有效时间为终点倒推 365 天，按 **7 天/段（`SEG_DAYS=7`）+ 向前重叠 2 小时（`OVERLAP=2h`）** 查询 `device_data_numeric`（按 `mean("tagValue") GROUP BY "measurePoint", TIME(5s) fill(previous) TZ('Asia/Shanghai')`），落地后按 `[cur, nxt)` 闭开裁剪消除段首缺口。
2. **网络与磁盘策略**：若算力机无子公司内网路由，则在本地逐段拉取 → `gzip` 压缩 → `rsync` 推至 `sa@192.168.173.208` 后立即删除本地中转（支持断点续传）。

### 2.4 数据集整理标准与入训前 6 项质检（必须输出 `DATASET_AUDIT_PASS`）
拉数合并后，必须严格按 [数据集整理与质检标准](./references/dataset_curation_standard.md) 完成标准化整理并通过一键质检脚本，**未通过质检禁止进入 Stage 2 训练**：
1. **标准 Schema 与时间轴重建**：对齐 14 个必选列名与 `ladder_t*` 列；按 `pd.date_range(start, end, freq="5s")` **严格 `reindex` 补齐 5s 连续网格**（杜绝断采跳行破坏 15s 步长）；统一单位与秤台口径（双秤 `feed_set_1+feed_set_2`、单秤限幅乘 `mv_limit_scale`、双电机电流求和、压力 `kPa→Pa`）。
2. **清洗边界铁律（防泄漏 + 训练/线上同源）**：
   - **离线必做**：仅将物理不可能的传感器溢出错值置 `NaN`；短丢包（`≤30s`）仅限单向前向 `ffill(limit=6)`，**严禁对主温度/煤量做 `bfill` 或双向插值**；
   - **离线禁做**：**不删停窑行**（由训练侧 `decompose_temp > 800 & sat_temp > 800` 过滤）、**不离线平滑 `C1_O2`**（交由 `causal_clean_o2_v10`）、**不离线删/插值烧穿阶梯炉偶**（交由 `aggregate_healthy_ladder_temps`）。
3. **防泄漏时间切分**：严格按时间顺序切分 `Train / Dev / Blind / Post-Blind`（相邻边界强制留出 **≥ 60 分钟隔离带**，避开停窑大修段，每验证段 ≥ 1,500 窗口；短周期厂按 `70/10/10/10%` 并密化 `--window-stride 8`）。
4. **运行一键 6 项质检**：确认 `non_5s_gaps == 0`、`dup == 0`、完整 75min 开窑窗口 `>= 10,000`、`corr(feed_actual, feed_set) > 0.85`、各列分位数物理合理并打印 `DATASET_AUDIT_PASS`。

---

## 3. Stage 2：模型训练、调参（Tuning）与精度报告输出

所有重度 GPU 训练在算力服务器 **`sa@192.168.173.208`**（`sa-208`，内网主地址；Tailscale 备选 `sa@100.80.232.116` / `sa@100.64.0.11`）执行；简单单测、回放与绘报告可在本地 CPU 执行。

### 3.1 训练前必跑单元测试
```bash
PYTHONPATH=.:model_1116 python3 -m pytest -v \
  model_1116/test_v10_compact.py \
  controller/test_controller.py \
  controller/test_service.py
```

### 3.2 新厂先验辨识 + 标准切分基线训练
1. **新厂物理先验辨识（可选但强烈推荐）**：运行 `model_1116/identify_kinetics_sp_step.py` 在外生 SP 阶跃事件上核验该厂尾煤 $(K_u, \tau_{u,0}, \theta_{u,0})$ 量级（如兴业 `15 / 200s / 30s`，鹰鹏 `8 / 280s / 45s`）。
2. **标准防泄漏切分基线（评测版，支持三种可配置时序切分）**：
   - **新子公司默认首选 `--split-mode auto_ratio`**（按有效开窑窗口序位切分 `70/10/10/10%`，天然避开停窑大修空窗）；
   - **需按日历天数倒推**用 `--split-mode auto_days --dev-days 14 --blind-days 15 --post-blind-days 20`；
   - **复现历史基准或锁定特定月份考卷**用 `--split-mode fixed --train-end ... --val-end ... --blind-end ...`（不传日期时默认兴业基准 `2026-10-01 / 10-15 / 10-30`，若切出空验证集会自动报错防呆）；
   - 所有模式均强制执行 **≥ 60 分钟防泄漏隔离带**（`--buffer-gap-minutes 60`），且热平衡先验/控制器标定/均值方差**严格只在 `Train` 段拟合**，实际边界自动写入 `protocol.json["split_config"]`。
   ```bash
   PYTHONUNBUFFERED=1 python3 -u model_1116/v10_compact_forecaster.py \
     --csv /opt/wwl_temp/<site_dir>/<site>_5s_all.csv \
     --output /opt/wwl_temp/<site_dir>/run_<site>_v10_1_eval \
     --device cuda:0 \
     --split-mode auto_ratio --split-ratios 0.70,0.10,0.10,0.10 --buffer-gap-minutes 60 \
     --epochs 12 --lr 1e-3 --batch-size 256 --workers 4 \
     --kernel-order 2 --af-gain-scale 0.55 \
     --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
     --aux-o2-weight 0.15 --cl-reg-weight 0.80
   ```
   - 产出：`best.pt`、`all_splits_metrics.json`、`protocol.json`（含 `split_config`）、`history.csv`。

### 3.3 诊断驱动调参（Tuning）与必交精度报告
详见 [模型调参（Tuning）与标准精度报告规范](./references/tuning_and_reporting_playbook.md)。每次评测版训练完成后**必须按标准模板向用户输出完整精度与物理体检报告**，再决定是否调参或锁模：
- **必交 4 项结果**：
  1. **三段样本外精度总表**（`Dev / Blind / Post-Blind` + 全窗口加权：`cl_w_rmse`、`cl_auto_w_rmse`、`cl_rmse_15m`、`free_w_rmse`、`map_scenario_rmse_c`、`scenario_prob_entropy`、煤量 `|Δ²u|`、`nan_count`，与基线/上轮并排对比）；
  2. **三项虚拟物理阶跃体检结果**（`coal_kinetics_check` / `altfuel_stop_check` / `o2_step_check` PASS/FAIL 及具体数值）；
  3. **真实突发工况回放 + 纯 CPU P50/P95 延迟**；
  4. **6h 强波动闭环 MPC 压测表**（`Nominal / FastHarsh / SlowLow`）+ 四联验收图 `acceptance_report.png`。
- **高频 Tuning 速查**（双卡可并行跑 A/B 对照）：
  - `C1_O2` 坏表/掩码率 `> 40%` → 置 `--alpha-o2 0.0 --aux-o2-weight 0.0`；
  - `free_w_rmse` 偏高 / 闭环过粘旧控 → 下调 `--cl-reg-weight`（`0.80 → 0.40/0.0`）；
  - 替代燃料皮带称噪大或断料预警偏弱 → 调 `--af-gain-scale`（`0.35 ~ 0.75`）；
  - 数据不足半年或样本偏少 → 密化 `--window-stride 8`，过拟合早反弹则降 `--epochs` / `--lr`；
  - 闭环压测出现超温/欠温偏置 → **保持模型无偏，改调 MPC** `w_low / w_high / w_move`。

### 3.4 全量锁模版训练（`--full-train`）
**仅当评测版通过 Stage 3 全部硬门槛且精度报告获确认后**，执行全量锁模（吃满全部最新数据）：
```bash
PYTHONUNBUFFERED=1 python3 -u model_1116/v10_compact_forecaster.py \
  --csv /opt/wwl_temp/<site_dir>/<site>_5s_all.csv \
  --output /opt/wwl_temp/<site_dir>/run_<site>_v10_1_full_<YYYYMMDD> \
  --device cuda:0 \
  --epochs 10 --lr 1e-3 --batch-size 256 --workers 4 \
  --kernel-order 2 --af-gain-scale 0.55 \
  --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
  --aux-o2-weight 0.15 --cl-reg-weight 0.80 \
  --full-train
```
锁模后同样核验 `V10_PhysicsAudit` 全绿 + 最近真实未见停料/波动回放 + 纯 CPU 延迟。

---

## 4. Stage 3：五维精度与物理硬门槛验收（一票否决制）

详细数值标杆与公式见 [五维精度与物理验收硬门槛](./references/verification_gates_and_metrics.md)，上线前必须全部通过：
1. **三段样本外离线精度**不劣于现役冠军、`nan_count == 0`、`scenario_prob_entropy > 1.30`；
2. **三项虚拟物理阶跃体检**（尾煤动力学单调/零代数环/叠加误差 `<1e-4℃`、替代燃料断料降温、`C1_O2` 爆燃/燃尽符号）；
3. **近期真实突发工况回放**同向合理且纯 CPU 推理 `P50 < 20 ms`；
4. **6h 强波动三对象闭环 MPC 压测**零发散、硬限幅零违背、`FastHarsh` 下 `adapt_move_damping=True` 有效抑振；
5. **端到端服务与 APC 脚本契约回归**：`pytest` 全绿，且 `/v1/control` JSON 经 `controller/script_file_fjl_control.py::main()` 返回 `mpc_valid == 1`。

---

## 5. Stage 4：零停机生产部署、实时验收与回滚

完整命令与排障手册见 [生产部署、验证与 10 秒回滚手册](./references/production_deploy_runbook.md)，严禁跳过备份与干跑：
1. **更新子公司配置**：在 `controller/service_config_<site>.yaml` 设置 `service.model_arch: "v10_compact"`、`service.model_checkpoint`、`iiot.company`（多窑线加 `service.line_name`）、已核验的 `tags:` 与 `default_mpc.adapt_move_damping: true`。
2. **远端完整备份现役文件**至 `/opt/fjl_pre_controller/backup_<YYYYMMDD>/`。
3. **同步代码、509 KB 权重与配置，并在生产 venv 内干跑（Dry-Run）**确认 `DRY_RUN_OK`。
4. **`supervisorctl restart fjl_pre_controller` 平滑重启**，等待 `10~15s` 完成 60min InfluxDB 回填，核查 `/health`、`logs/control_trace.jsonl` 与 `http://<RTO_IP>:8091/dashboard` 顶部子公司徽章及实时曲线。
5. **归档提交**：仅提交代码、配置与轻量报告（`.json / .csv / .png`，严禁提交 `.pt` 与大 CSV）至 `git`。
