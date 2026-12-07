---
name: fjl-calciner-mlops
description: >-
  水泥厂分解炉尾煤预测与控制（V10.1 TCN + 5s MPC）的端到端交付与持续运维 SOP：覆盖新子公司测点梳理与数据拉取、双燃料阶跃响应辨识、有/无 O2 双模式训练与调参、精度及物理验收、线上 RTO 部署与回滚、以及上线后的定期增量数据更新与模型滚动重训。当需要为子公司接入、重训、上线或定期迭代更新分解炉尾煤预测控制服务时触发。
---

# 分解炉尾煤预测控制全生命周期 SOP (`fjl-calciner-mlops`)

本 Skill 规范「测点核对与数据集整理 → 双燃料阶跃响应获取 → 模型训练与 Tuning → 五维精度/物理验收汇报 → 生产备份、干跑、热切换与回滚 → 线上漂移监测、定期增量更新与滚动重训」六阶段闭环，采用纯 Shell/Python/YAML 工作流，原生适配 Antigravity、Claude Code、Codex、Cursor、Gemini CLI、OpenCode。

- 同步安装到其他 Harness：
  ```bash
  bash .agents/skills/fjl-calciner-mlops/scripts/install_skill.sh --all
  ```
- **默认生产技术栈（V10.1 极简方案，不再回退至 686K Transformer）**：
  - 预测模型：`model_1116/v10_compact_forecaster.py`（`73K` 参数，`~509 KB` 权重，二阶 Erlang 双燃料状态自适应物理核 + 10 维光滑基 `K=5` 多情景；**原生支持「有 O2 传感器 / 无 O2 传感器」双模式** `--o2-mode auto|on|off`，有表厂自动启用 C1/分解炉出口 O2 燃烧动力学与单标量爆燃前馈，无表厂自动切为纯温度 Arrhenius 动力学且零 O2 参数泄露）
  - 控制器：`controller/mpc_controller.py`（5s 多速率 Move Blocking + 双侧 Huber 走廊 + 动态矩阵自适应阻尼 `adapt_move_damping: true`）
  - 在线服务：`controller/service.py`（`model_arch: "v10_compact"` 自动从 `best.pt["config"]` 还原物理核、`use_o2_sensor` 采集模式与 MPC 参考锚点）

---

## 1. 快速路由：按场景选择入口

| 场景 | 起点 | 必读参考文档 |
|---|---|---|
| **A. 新子公司 / 新窑线首次接入** | 从 **Stage 1 → Stage 2** 开始（过「点位确认 + 数据质检 + 阶跃响应辨识」三道前置闸门） | [测点与拉数手册](./references/subsidiary_onboarding_checklist.md)、[数据集整理标准](./references/dataset_curation_standard.md)、[双燃料阶跃响应获取手册](./references/step_response_identification.md) |
| **B. 已有子公司调参迭代 / 重训 Full** | 复用已定标阶跃核，从 **Stage 3** 开始（先标准切分 Tuning 并输出报告，再 `--full-train`） | [模型调参（Tuning）与标准精度报告规范](./references/tuning_and_reporting_playbook.md) |
| **C. 验收评估与硬门槛复核** | 执行 **Stage 4** 五维一票否决体检 | [五维精度与物理验收硬门槛](./references/verification_gates_and_metrics.md) |
| **D. 锁模权重热更新上线 / 紧急回滚** | 核验 Stage 4 绿灯后执行 **Stage 5** | [生产部署、验证与 10 秒回滚手册](./references/production_deploy_runbook.md) |
| **E. 已上线定期更新数据与滚动重训** | 执行 **Stage 6**（漂移体检 → 增量拉数 → 冠军/挑战者同卷 PK → 达标热切） | [定期数据更新、漂移监测与滚动重训手册](./references/periodic_retraining_runbook.md) |

---

## 2. Stage 1：测点梳理、人机确认、拉数与数据集质检

详细操作见 [测点梳理、IIoT 拉数与人机确认手册](./references/subsidiary_onboarding_checklist.md) 与 [数据集整理与质检标准](./references/dataset_curation_standard.md)。

### 2.1 双源协同定位点位与数据源（`hongshi-cement` 查点表 + `iiot-platform` 读配置拉数）
| 分工阶段 | 主力工具 | 具体职责与跨 Harness 降级策略 |
|---|---|---|
| **① 产线拓扑 & 核心点位获取** | **`hongshi-cement` MCP**（优先） | 调用 `mes.v2_catalog`、`knowledge_search`、`iiot.v2_catalog` 获取工厂窑线拓扑、Wiki 阶梯炉/窑点表，以及**已核实**核心主测点的 `tag / nodeCode / unit / scaleFactor / instance`（如分解炉出口温、尾煤反馈、二次风温、窑电流、氧量等）；并用 `iiot.v2_metric_query(interval_seconds=3600)` 2 秒粗探近 90 天开停窑日历（含 `shutdownEvidence`）。<br>*无 MCP 的 Harness 自动降级为直接走 `iiot-platform` 词典检索。* |
| **② 定制/控制点位补齐** | **`iiot-platform`** | 补齐 `hongshi-cement` 标准目录未收录的定制与控制点位（尾煤给定 `feed_set`、`APC_WMC_*` 设定/投运/上下限、替代燃料 `alt_fuel`、分料阀 `c5b_valve`、阶梯炉负压及 `ladder_t1~t10`、分解炉出口压力/CO、`C1_O2`），并与 `hongshi-cement` 点表交叉校验。 |
| **③ InfluxDB 配置读取 & 5s 全量拉数** | **`iiot-platform` + `scripts/pull_and_curate_5s.py`** | 从 `iiot-platform` 的 `subsidiary_influxdb_config.yaml`（及 `.local.yaml`）读取目标子公司 InfluxDB 连接配置（脚本自动将“兴业红狮/江西鹰鹏”映射为“兴业/鹰鹏”），直连子公司 InfluxDB 执行 7 天分块 5s 全量拉数（严禁通过 MCP 串行翻页拉全年百万行 5s 数据）。 |

完成双源点位汇总后，对全部候选点拉取 **7 天（60s）+ 90 天（300s）双窗统计** 与实时值核验，输出 `controller/<site>_tags.csv`（参照 `controller/yichun_tags.csv`，含推荐位号、节点、单位、可选 `倍率` 列、禁用项 `X1..Xk` 与异常批注）。

### 2.2 强制闸门：首次点位人机交互确认（Human-in-the-Loop）
**首次整理点位严禁自行猜点或默认取第一条候选！** 凡存在 `hongshi-cement` 标为“代理口径/歧义待定”、多候选相关性 `< 0.99`、单/双煤秤与限幅倍率（如 `mv_limit_scale: 2.0`）、压力 `Pa/kPa` 或 `scaleFactor` 单位换算、冻结/烧穿热偶、`SP` 与 `RTO Min/Max` 交叉或 `C1_O2` 坏表，**必须暂停并向现场/用户逐条确认定稿 `<site>_tags.csv` 后方可拉数**。

### 2.3 全年 5s 分块拉取、标准化宽表整理与 6 项质检（一键 CLI，必须输出 `DATASET_AUDIT_PASS`）
确认 `<site>_tags.csv` 定稿后，直接运行仓库通用工具 `scripts/pull_and_curate_5s.py`（自动读取 `iiot-platform` 的 InfluxDB 配置、7 天分块 + 2h 重叠裁剪、严格 `pd.date_range(..., freq="5s")` 重建连续网格、自动应用点表 `倍率`/双秤求和/`kPa→Pa` 统一、≤30s 单向 `ffill` 并自动执行 6 项入训质检）：
```bash
python3 scripts/pull_and_curate_5s.py \
  --company <子公司简称> --tags-csv controller/<site>_tags.csv \
  --work-dir ./data_<site> --out-csv ./data_<site>/<site>_5s_all.csv.gz \
  --mv-limit-scale 1.0 \
  --push-remote sa@192.168.173.208:/opt/wwl_temp/<site>_fjl/chunks
```
- 双尾煤秤单秤限幅厂（如鹰鹏）传 `--mv-limit-scale 2.0`；
- 已有周块或已有宽表时，可用 `--curate-only` 或 `--audit-only` 单独执行整理与质检（详细标准见 [数据集整理与质检标准](./references/dataset_curation_standard.md)）；
- 必须确认 `non_5s_gaps == 0`、`dup == 0`、完整 75m 开窑窗口 `>= 10,000`、`corr(feed_actual, feed_set) > 0.85` 并打印 **`DATASET_AUDIT_PASS`**。

---

## 3. Stage 2：尾煤与替代燃料阶跃响应获取与先验定标（新厂必做）

**严禁把兴业默认核（`15 / 200s / 30s`、`260s / 180s`）直接硬套到未知规模的新子公司！** 详细算法见 [尾煤与替代燃料阶跃响应获取与辨识手册](./references/step_response_identification.md)。

1. **一键运行四路双燃料辨识 CLI**（零硬编码日期，自动仅在训练集前 70% 开窑数据上运行，同时覆盖热力学投料量反比先验 + 手动段开环阶跃拟合 + 连续高波动段剥离网格扫描 + 替代燃料突停对齐 + SP 阶跃高低氧温动力学检验）：
   ```bash
   PYTHONPATH=.:model_1116 python3 model_1116/identify_plant_step_response.py \
     --csv /opt/wwl_temp/<site_dir>/<site>_5s_all.csv.gz \
     --output /opt/wwl_temp/<site_dir>/step_id_out
   ```
   - 产出：`step_response_id.json`、`step_response_id_demo.png`（四联中文诊断图）及直接可复用的 `--coal-gain / --coal-tau / --coal-dead / --af-gain-scale / --af-tau / --af-dead` CLI 参数串。
2. **结合现场先验人工确认**：优先与该厂既有 APC/DMC 传递函数或现场开环小幅阶跃试验（`±0.5~1.0 t/h` 维持 15~20m）交叉印证，将最终锁定的 6 个物理参数汇报工艺工程师确认后进入 Stage 3。

---

## 4. Stage 3：模型训练、调参（Tuning）与精度报告输出

所有重度 GPU 训练在算力服务器 **`sa@192.168.173.208`**（`sa-208`，内网主地址；Tailscale 备选 `sa@100.80.232.116` / `sa@100.64.0.11`）执行；简单单测、回放与绘报告可在本地 CPU 执行。

### 4.1 同步代码至 `sa-208` 并跑通本地与远端单元测试
```bash
# 1) 本地回归（41+ 单元测试必须 100% 通过）
PYTHONPATH=.:model_1116 python3 -m pytest -v \
  model_1116/test_v10_compact.py controller/test_controller.py controller/test_service.py

# 2) 同步最新模型依赖至算力机工作区并验证远端导入无误
ssh sa@192.168.173.208 "mkdir -p /opt/wwl_temp/fjl_v10_compact"
scp model_1116/{v10_compact_forecaster.py,control_forecast.py,loss_and_metrics.py,identify_plant_step_response.py,test_v10_compact.py} \
    sa@192.168.173.208:/opt/wwl_temp/fjl_v10_compact/
ssh sa@192.168.173.208 "cd /opt/wwl_temp/fjl_v10_compact && PYTHONPATH=. python3 -m pytest -q test_v10_compact.py"
```

### 4.2 标准防泄漏切分基线训练（评测版，可配置时序切分）
- **新子公司默认首选 `--split-mode auto_ratio`**（按有效开窑窗口序位切 `70/10/10/10%`，天然避开停窑大修空窗）；
- **按日历天数倒推**用 `--split-mode auto_days --dev-days 14 --blind-days 15 --post-blind-days 20`；
- **复现历史基准或锁定特定月份考卷**用 `--split-mode fixed --train-end ... --val-end ... --blind-end ...`（不传日期默认兴业基准，空验证集自动报错防呆）；
- 所有模式强制 **≥ 60 分钟防泄漏隔离带**（`--buffer-gap-minutes 60`），热平衡/旧控标定/煤量统计量严格只在 `Train` 拟合，实际切分写入 `protocol.json["split_config"]`。
```bash
ssh sa@192.168.173.208 "cd /opt/wwl_temp/fjl_v10_compact && PYTHONPATH=. PYTHONUNBUFFERED=1 python3 -u v10_compact_forecaster.py \
  --csv /opt/wwl_temp/<site_dir>/<site>_5s_all.csv.gz \
  --output /opt/wwl_temp/<site_dir>/run_<site>_v10_1_eval \
  --device cuda:0 \
  --split-mode auto_ratio --split-ratios 0.70,0.10,0.10,0.10 --buffer-gap-minutes 60 \
  --o2-mode auto \
  --coal-gain <K_u> --coal-tau <tau_u0> --coal-dead <theta_u0> \
  --af-gain-scale 0.55 --af-tau <tau_af0> --af-dead <theta_af0> \
  --epochs 12 --lr 1e-3 --batch-size 256 --workers 4 \
  --kernel-order 2 --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
  --aux-o2-weight 0.15 --cl-reg-weight 0.80"
```
- 产出：`best.pt`、`all_splits_metrics.json`、`protocol.json`、`history.csv`。

### 4.3 一键闭环验收报告与诊断驱动调参（Tuning）
评测版拉回本地后，**直接运行仓库通用验收 CLI**，一键生成三段汇总 + 突发事件回放 + 纯 CPU 延迟 + 6h 三对象闭环 MPC 压测 + 四联中文验收图：
```bash
PYTHONPATH=.:model_1116 python3 controller/eval_v10_acceptance.py \
  --ckpt model_1116/<run_eval>/best.pt \
  --csv /path/to/<site>_5s_all.csv.gz \
  --out-dir model_1116/<run_eval> \
  --baseline-metrics model_1116/<baseline_run>/all_splits_metrics.json
```
详见 [模型调参（Tuning）与标准精度报告规范](./references/tuning_and_reporting_playbook.md)。每次评测版训练完成后**必须按模板向用户输出 4 项完整验收结果**，再拍板继续 Tuning 或进入 Full 锁模：
1. **三段样本外精度总表**（`Dev / Blind / Post-Blind` + 加权汇总：`cl_w_rmse`、`cl_auto_w_rmse`、`cl_rmse_15m`、`free_w_rmse`、`map_scenario_rmse_c`、`scenario_prob_entropy`、`|Δ²u|`、`nan_count`）；
2. **三项虚拟物理阶跃体检结果**（`coal_kinetics_check` / `altfuel_stop_check` / `o2_step_check`）；
3. **近期真实突发工况回放 + 纯 CPU P50/P95 延迟**；
4. **6h 强波动三对象闭环 MPC 压测表**（`Nominal / FastHarsh / SlowLow`）+ 四联验收图 `v10_acceptance_report.png`。

**高频 Tuning 速查**：无 C1/分解炉 O2 传感器或坏表掩码率 `>=40%` → 传 `--o2-mode off`（或默认 `--o2-mode auto` 自动切为无 O2 纯温度动力学模式，自动关闭 `alpha_o2`、爆燃前馈与辅助 O2 头）；`free_w_rmse` 偏高/过粘旧控 → 下调 `--cl-reg-weight`；替代燃料皮带称噪大/预警弱 → 调 `--af-gain-scale (0.35~0.75)`；短周期厂样本偏少 → `--window-stride 8`；闭环走廊偏置 → 保持模型无偏，改调 MPC `w_low / w_high / w_move`。

### 4.4 全量锁模版训练（`--full-train`）
**仅当评测版通过 Stage 4 全部硬门槛且精度报告获确认后**，带同一组已验证的物理核、`--o2-mode` 与超参执行全量锁模：
```bash
ssh sa@192.168.173.208 "cd /opt/wwl_temp/fjl_v10_compact && PYTHONPATH=. PYTHONUNBUFFERED=1 python3 -u v10_compact_forecaster.py \
  --csv /opt/wwl_temp/<site_dir>/<site>_5s_all.csv.gz \
  --output /opt/wwl_temp/<site_dir>/run_<site>_v10_1_full_<YYYYMMDD> \
  --device cuda:0 \
  --o2-mode <on|off> \
  --coal-gain <K_u> --coal-tau <tau_u0> --coal-dead <theta_u0> \
  --af-gain-scale 0.55 --af-tau <tau_af0> --af-dead <theta_af0> \
  --epochs 10 --lr 1e-3 --batch-size 256 --workers 4 \
  --kernel-order 2 --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
  --aux-o2-weight 0.15 --cl-reg-weight 0.80 \
  --full-train"
```

---

## 5. Stage 4：五维精度与物理硬门槛验收（一票否决制）

详细数值标杆与公式见 [五维精度与物理验收硬门槛](./references/verification_gates_and_metrics.md)，上线前必须全部通过：
1. **三段样本外离线精度**不劣于现役冠军、`nan_count == 0`、`scenario_prob_entropy > 1.30`；
2. **三项虚拟物理阶跃体检**（尾煤动力学单调/零代数环/叠加误差 `<1e-4℃`、替代燃料断料降温；有 O2 模式验 `C1_O2` 爆燃/燃尽符号，无 O2 模式验 O2 扰动零泄露不变性 `max_diff < 1e-5℃`）；
3. **近期真实突发工况回放**同向合理且纯 CPU 推理 `P50 < 20 ms`；
4. **6h 强波动三对象闭环 MPC 压测**零发散、硬限幅零违背、`FastHarsh` 下 `adapt_move_damping=True` 有效抑振；
5. **端到端服务与 APC 脚本契约回归**：`pytest` 全绿，且 `/v1/control` JSON 经 `controller/script_file_fjl_control.py::main()` 返回 `mpc_valid == 1`。

---

## 6. Stage 5：零停机生产部署、实时验收与回滚

完整命令与排障手册见 [生产部署、验证与 10 秒回滚手册](./references/production_deploy_runbook.md)，严禁跳过备份与干跑：
1. **更新子公司配置**：在 `controller/service_config_<site>.yaml` 设置 `service.model_arch: "v10_compact"`、`service.model_checkpoint`、`iiot.company`（多窑线加 `service.line_name`）、已核验 `tags:` 与 `default_mpc.adapt_move_damping: true`（MPC 参考基准 `adapt_ref_*` 自动从权重 `config` 同步，无需手工重复填写）。
2. **远端完整备份现役文件**至 `/opt/fjl_pre_controller/backup_<YYYYMMDD>/`。
3. **同步代码、509 KB 权重与配置，并在生产 venv 内干跑（Dry-Run）**确认 `DRY_RUN_OK`。
4. **`supervisorctl restart fjl_pre_controller` 平滑重启**，等待 `10~15s` 完成 60min InfluxDB 回填，核查 `/health`、`logs/control_trace.jsonl` 与 `http://<RTO_IP>:8091/dashboard` 顶部子公司徽章及实时曲线。
5. **归档提交**：仅提交代码、配置与轻量报告（`.json / .csv / .png`，严禁提交 `.pt` 与大 CSV）至 `git`。

---

## 7. Stage 6：已上线后的定期数据集更新、漂移监测与滚动重训

详细触发阈值、控制论防偏规则与完整命令见 [定期数据更新、漂移监测与滚动重训手册](./references/periodic_retraining_runbook.md)。

1. **触发条件**：每 **30~60 天**（或大修开窑稳定 14 天后）定期执行；若线上连续 7 天 `|imc_off|` 中位数 `> 12℃`、`innov_rms_c` 较基线恶化 `> 25%`，或发生换煤/破碎机变更/O2 探头变更，立即提前触发。
2. **增量拉数与滚动 365 天维护**（不重拉全年，自动衔接既有宽表末尾并输出新旧 P50 漂移）：
   ```bash
   python3 scripts/pull_and_curate_5s.py \
     --company <子公司简称> --tags-csv controller/<site>_tags.csv \
     --append-to ./data_<site>/<site>_5s_all.csv.gz --retain-days 365 \
     --work-dir ./data_<site>_inc --out-csv ./data_<site>/<site>_5s_all.csv.gz
   ```
3. **防“已上线 MPC 闭环偏置”重训规则**：
   - 若发生大修/换煤/破碎机变更，先重跑 Stage 2 `identify_plant_step_response.py` 复核 6 个物理核参数与 `--o2-mode`；
   - 检查训练日志 `ctrl_params["val_du_corr"]`：一旦线上长期跑 V10.1 MPC 导致旧线性控拟合度下降（`< 0.70`），**必须下调 `--cl-reg-weight` 至 `0.0 ~ 0.30`**（主损失反事实自由轨迹 `l_es` 天然控制器无关，切忌用错误旧控闭环拉歪模型）。
4. **冠军 vs 挑战者同卷公平 PK（禁止跨考卷盲目覆盖）**：
   ```bash
   PYTHONPATH=.:model_1116 python3 controller/eval_v10_acceptance.py \
     --ckpt model_1116/<challenger_eval>/best.pt \
     --champion-ckpt model_1116/<prod_champion>/best.pt \
     --pk-days 14 --csv /path/to/<site>_5s_all.csv.gz \
     --out-dir model_1116/<challenger_eval>
   ```
   - 仅当同卷 PK 判定 **`PROMOTE_CHALLENGER`** 且 Stage 4 五维硬门槛全绿灯，才用最新全量数据 `--full-train` 锁模并走 Stage 5 零停机热切换；若判定 **`HOLD_CHAMPION`**，保持现役生产模型不动。
