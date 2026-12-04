---
name: fjl-calciner-mlops
description: >-
  水泥厂分解炉尾煤预测与控制（V10.1 TCN + 5s MPC）的端到端交付 SOP：覆盖新子公司测点梳理与数据拉取、双燃料阶跃响应辨识、模型训练与调参、精度及物理验收、以及线上 RTO 部署与回滚。当需要为子公司接入、重训或上线分解炉尾煤预测控制服务时触发。
---

# 分解炉尾煤预测控制全生命周期 SOP (`fjl-calciner-mlops`)

本 Skill 规范「测点核对与数据集整理 → 双燃料阶跃响应获取 → 模型训练与 Tuning → 五维精度/物理验收汇报 → 生产备份、干跑、热切换与回滚」五阶段闭环，采用纯 Shell/Python/YAML 工作流，原生适配 Antigravity、Claude Code、Codex、Cursor、Gemini CLI、OpenCode。

- 同步安装到其他 Harness：
  ```bash
  bash .agents/skills/fjl-calciner-mlops/scripts/install_skill.sh --all
  ```
- **默认生产技术栈（V10.1 极简方案，不再回退至 686K Transformer）**：
  - 预测模型：`model_1116/v10_compact_forecaster.py`（`73K` 参数，`~509 KB` 权重，二阶 Erlang 双燃料状态自适应物理核 + 10 维光滑基 `K=5` 多情景 + 单标量非负 `C1_O2` 爆燃前馈）
  - 控制器：`controller/mpc_controller.py`（5s 多速率 Move Blocking + 双侧 Huber 走廊 + 动态矩阵自适应阻尼 `adapt_move_damping: true`）
  - 在线服务：`controller/service.py`（`model_arch: "v10_compact"` 自动从 `best.pt["config"]` 还原物理核与 MPC 参考锚点）

---

## 1. 快速路由：按场景选择入口

| 场景 | 起点 | 必读参考文档 |
|---|---|---|
| **A. 新子公司 / 新窑线首次接入** | 从 **Stage 1 → Stage 2** 开始（过「点位确认 + 数据质检 + 阶跃响应辨识」三道前置闸门） | [测点与拉数手册](./references/subsidiary_onboarding_checklist.md)、[数据集整理标准](./references/dataset_curation_standard.md)、[双燃料阶跃响应获取手册](./references/step_response_identification.md) |
| **B. 已有子公司调参迭代 / 重训 Full** | 复用已定标阶跃核，从 **Stage 3** 开始（先标准切分 Tuning 并输出报告，再 `--full-train`） | [模型调参（Tuning）与标准精度报告规范](./references/tuning_and_reporting_playbook.md) |
| **C. 验收评估与硬门槛复核** | 执行 **Stage 4** 五维一票否决体检 | [五维精度与物理验收硬门槛](./references/verification_gates_and_metrics.md) |
| **D. 锁模权重热更新上线 / 紧急回滚** | 核验 Stage 4 绿灯后执行 **Stage 5** | [生产部署、验证与 10 秒回滚手册](./references/production_deploy_runbook.md) |

---

## 2. Stage 1：测点梳理、人机确认、拉数与数据集质检

详细操作见 [测点梳理、IIoT 拉数与人机确认手册](./references/subsidiary_onboarding_checklist.md) 与 [数据集整理与质检标准](./references/dataset_curation_standard.md)。

### 2.1 整合 `iiot-platform` 定位数据源与双窗体检
1. 通过 `iiot-platform`（`subsidiary_influxdb_config.yaml` + `measure_points_registry.json` + `iiot_client.py`）确认目标厂 InfluxDB / IoT 路由与词典覆盖状态，检索 15+ 核心工艺信号候选位号并实测实时值与 `nodeCode`（注意 `feed_actual`/`alt_fuel` 常在计量节点而非 `DCS`）。
2. 对全部候选点拉取 **7 天（60s）+ 90 天（300s）双窗统计**，输出 `controller/<site>_tags.csv`（参照 `controller/yichun_tags.csv`，含推荐位号、禁用项 `X1..Xk` 与异常批注）。

### 2.2 强制闸门：首次点位人机交互确认（Human-in-the-Loop）
**首次整理点位严禁自行猜点或默认取第一条候选！** 凡存在多候选歧义、单/双煤秤与限幅倍率（如 `mv_limit_scale: 2.0`）、压力 `Pa/kPa` 或 CO `%/ppm` 单位歧义、冻结/烧穿热偶、`SP` 与 `RTO Min/Max` 交叉或 `C1_O2` 坏表，**必须暂停并向现场/用户逐条确认定稿 `<site>_tags.csv` 后方可拉数**。

### 2.3 全年 5s 分块拉取与数据集标准化质检（必须输出 `DATASET_AUDIT_PASS`）
1. 参照 `scripts/pull_yc_year.py`：按 **7 天/段 + 段首重叠 2 小时（`[cur, nxt)` 闭开裁剪）** 查询 `device_data_numeric`，本地 `gzip` 后 `rsync` 推至 `sa@192.168.173.208` 并合并宽表。
2. 严格按 [数据集整理与质检标准](./references/dataset_curation_standard.md) 整理并执行一键 6 项质检：
   - 对齐 14 个必选列名 + `ladder_t*` 列，按 `pd.date_range(..., freq="5s")` **严格 `reindex` 补齐连续网格**（防止跳行破坏 15s 步长），统一双秤/双电机/Pa 口径；
   - **清洗边界**：仅将物理溢出野值置 `NaN`、≤30s 丢包单向 `ffill(limit=6)`（严禁 `bfill` 主温度与煤量）；**不删停窑行、不离线平滑 `C1_O2`、不离线删坏阶梯炉偶**；
   - 确认 `non_5s_gaps == 0`、`dup == 0`、完整 75m 开窑窗口 `>= 10,000`、`corr(feed_actual, feed_set) > 0.85` 并打印 **`DATASET_AUDIT_PASS`**。

---

## 3. Stage 2：尾煤与替代燃料阶跃响应获取与先验定标（新厂必做）

**严禁把兴业默认核（`15 / 200s / 30s`、`260s / 180s`）直接硬套到未知规模的新子公司！** 详细算法与可执行脚本见 [尾煤与替代燃料阶跃响应获取与辨识手册](./references/step_response_identification.md)。

1. **尾煤二阶 Erlang 阶跃响应 $(K_u,\ \tau_{u,0},\ \theta_{u,0})$ 四级交叉获取**：
   - **Tier 1（金标准）**：优先调阅该厂既有 APC/DMC 项目传递函数，或现场开环小幅阶跃试验（`±0.5~1.0 t/h` 维持 15~20m），或提取双秤厂「手动秤独立阶跃」事件（如鹰鹏 2# 手动秤直接得 `K=8, τ=280s, θ=45s`）；
   - **Tier 2（历史因果辨识）**：提取历史手动段（`wmc_auto_switch < 0.5`）开环阶跃拟合 + 运行 `model_1116/identify_kinetics_sp_step.py` 做全自动段外生 SP 阶跃 IV 检验（注意防操作员反应式调 SP 导致的上限过拟合）；
   - **Tier 3（热力学锚定 + 剥离平滑扫描）**：按窑投料量反比初估合理区间 $K_{u,\text{est}} \approx 15 \times (400 / \overline{F}_{\text{kiln}})$，并在连续高波动段网格扫描前端剥离残差 $d_{\text{cal}}$ 的 `15m_diff_std` 与过剥离锯齿；
   - **Tier 4（人工确认锁定）**：汇总辨识结果给工艺工程师确认，锁定 `--coal-gain`、`--coal-tau`、`--coal-dead`。
2. **替代燃料二阶 Erlang 阶跃响应 $(K_{\text{af}},\ \tau_{\text{af},0},\ \theta_{\text{af},0})$ 三步标定**：
   - 无替代燃料厂直接置 `--af-gain-scale 0.0` 自动关闭替代燃料核；
   - 稳态增益由 `Train` 段热平衡替代率 $|\beta_2|$ 与该厂实际 $K_u$ 按能量守恒自动推导：$K_{\text{af}} = |\beta_2| \cdot K_u \cdot \text{af\_gain\_scale}$（也可用 `--af-gain` 显式覆盖）；
   - 用手册中的**历史断料/突停事件对齐脚本**（扣除尾煤救火温升后露出纯断料降温曲线）拟合纯滞后 `--af-dead`（直喷约 `45~90s`，经阶梯炉约 `120~240s`）与时间常数 `--af-tau`（约 `180~340s`）。

---

## 4. Stage 3：模型训练、调参（Tuning）与精度报告输出

所有重度 GPU 训练在算力服务器 **`sa@192.168.173.208`**（`sa-208`，内网主地址；Tailscale 备选 `sa@100.80.232.116` / `sa@100.64.0.11`）执行；简单单测、回放与绘报告可在本地 CPU 执行。

### 4.1 训练前必跑单元测试
```bash
PYTHONPATH=.:model_1116 python3 -m pytest -v \
  model_1116/test_v10_compact.py \
  controller/test_controller.py \
  controller/test_service.py
```

### 4.2 标准防泄漏切分基线训练（评测版，可配置时序切分）
- **新子公司默认首选 `--split-mode auto_ratio`**（按有效开窑窗口序位切 `70/10/10/10%`，天然避开停窑大修空窗）；
- **按日历天数倒推**用 `--split-mode auto_days --dev-days 14 --blind-days 15 --post-blind-days 20`；
- **复现历史基准或锁定特定月份考卷**用 `--split-mode fixed --train-end ... --val-end ... --blind-end ...`（不传日期默认兴业基准，空验证集自动报错防呆）；
- 所有模式强制 **≥ 60 分钟防泄漏隔离带**（`--buffer-gap-minutes 60`），热平衡/旧控标定/煤量统计量严格只在 `Train` 拟合，实际切分写入 `protocol.json["split_config"]`。
```bash
PYTHONUNBUFFERED=1 python3 -u model_1116/v10_compact_forecaster.py \
  --csv /opt/wwl_temp/<site_dir>/<site>_5s_all.csv \
  --output /opt/wwl_temp/<site_dir>/run_<site>_v10_1_eval \
  --device cuda:0 \
  --split-mode auto_ratio --split-ratios 0.70,0.10,0.10,0.10 --buffer-gap-minutes 60 \
  --coal-gain <K_u> --coal-tau <tau_u0> --coal-dead <theta_u0> \
  --af-gain-scale 0.55 --af-tau <tau_af0> --af-dead <theta_af0> \
  --epochs 12 --lr 1e-3 --batch-size 256 --workers 4 \
  --kernel-order 2 --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
  --aux-o2-weight 0.15 --cl-reg-weight 0.80
```
- 产出：`best.pt`、`all_splits_metrics.json`、`protocol.json`、`history.csv`。

### 4.3 诊断驱动调参（Tuning）与必交精度报告
详见 [模型调参（Tuning）与标准精度报告规范](./references/tuning_and_reporting_playbook.md)。每次评测版训练完成后**必须按模板向用户输出 4 项完整验收结果**，再拍板继续 Tuning 或进入 Full 锁模：
1. **三段样本外精度总表**（`Dev / Blind / Post-Blind` + 加权汇总：`cl_w_rmse`、`cl_auto_w_rmse`、`cl_rmse_15m`、`free_w_rmse`、`map_scenario_rmse_c`、`scenario_prob_entropy`、`|Δ²u|`、`nan_count`）；
2. **三项虚拟物理阶跃体检结果**（`coal_kinetics_check` / `altfuel_stop_check` / `o2_step_check`）；
3. **近期真实突发工况回放 + 纯 CPU P50/P95 延迟**；
4. **6h 强波动三对象闭环 MPC 压测表**（`Nominal / FastHarsh / SlowLow`）+ 四联验收图 `acceptance_report.png`。

**高频 Tuning 速查**：`C1_O2` 坏表/掩码率 `>40%` → `--alpha-o2 0.0 --aux-o2-weight 0.0`；`free_w_rmse` 偏高/过粘旧控 → 下调 `--cl-reg-weight`；替代燃料皮带称噪大/预警弱 → 调 `--af-gain-scale (0.35~0.75)`；短周期厂样本偏少 → `--window-stride 8`；闭环走廊偏置 → 保持模型无偏，改调 MPC `w_low / w_high / w_move`。

### 4.4 全量锁模版训练（`--full-train`）
**仅当评测版通过 Stage 4 全部硬门槛且精度报告获确认后**，带同一组已验证的物理核与超参执行全量锁模：
```bash
PYTHONUNBUFFERED=1 python3 -u model_1116/v10_compact_forecaster.py \
  --csv /opt/wwl_temp/<site_dir>/<site>_5s_all.csv \
  --output /opt/wwl_temp/<site_dir>/run_<site>_v10_1_full_<YYYYMMDD> \
  --device cuda:0 \
  --coal-gain <K_u> --coal-tau <tau_u0> --coal-dead <theta_u0> \
  --af-gain-scale 0.55 --af-tau <tau_af0> --af-dead <theta_af0> \
  --epochs 10 --lr 1e-3 --batch-size 256 --workers 4 \
  --kernel-order 2 --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
  --aux-o2-weight 0.15 --cl-reg-weight 0.80 \
  --full-train
```

---

## 5. Stage 4：五维精度与物理硬门槛验收（一票否决制）

详细数值标杆与公式见 [五维精度与物理验收硬门槛](./references/verification_gates_and_metrics.md)，上线前必须全部通过：
1. **三段样本外离线精度**不劣于现役冠军、`nan_count == 0`、`scenario_prob_entropy > 1.30`；
2. **三项虚拟物理阶跃体检**（尾煤动力学单调/零代数环/叠加误差 `<1e-4℃`、替代燃料断料降温、`C1_O2` 爆燃/燃尽符号）；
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
