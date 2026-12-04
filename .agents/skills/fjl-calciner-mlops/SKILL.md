---
name: fjl-calciner-mlops
description: >-
  水泥厂分解炉尾煤预测模型（V10.1 73K 双燃料燃烧动力学 TCN + 光滑基多情景 + 5s 自适应阻尼 Robust MPC）的端到端训练、多维度精度与物理验收、以及零停机生产部署标准作业流程（SOP）。
  当用户要求：为新子公司/新窑线拉数并训练分解炉温度预测模型、重训全量锁模权重（Full）、验证预测精度/物理阶跃体检/6h 闭环 MPC 压测、更新生产配置或部署/回滚 RTO 线上预测控制服务时触发。
  采用跨 Harness 通用规范编写（纯 Shell/Python/YAML 工作流，无特定 Agent 工具依赖），原生适配 Antigravity、Claude Code、Codex、Cursor、Gemini CLI、OpenCode。
---

# 分解炉尾煤预测控制全生命周期 SOP (`fjl-calciner-mlops`)

本 Skill 定义从「历史数据体检 → 模型训练（评测版 + 全量版）→ 五维硬门槛验收 → 线上备份、干跑、热切换与回滚」的完整工业闭环。

## 0. 跨 Harness 适配约定

- 本 Skill **不绑定任何特定 Agent 工具名**，全部步骤通过标准本地/SSH Shell、Python、pytest、YAML 与 HTTP `curl` 执行。
- 如需将本 Skill 同步到其他 Harness（Claude Code / Codex / Cursor / Gemini CLI / Antigravity），执行：
  ```bash
  bash .agents/skills/fjl-calciner-mlops/scripts/install_skill.sh --all
  ```
- **核心架构约束（默认使用 V10.1 极简方案，不再回退至 686K Transformer）**：
  - 预测模型：`model_1116/v10_compact_forecaster.py`（`CompactTCNScenarioForecaster`，`~73K` 参数，`~509 KB` 权重，二阶 Erlang 状态自适应双燃料物理核 + 10 维光滑基 `K=5` 多情景 + 单标量非负 `C1_O2` 爆燃前馈）
  - 控制器：`controller/mpc_controller.py`（5s 多速率平滑 Move Blocking + 双侧 Huber 走廊 + 动态矩阵增益自适应阻尼 `adapt_move_damping: true`）
  - 在线服务：`controller/service.py`（`model_arch: "v10_compact"` 自动从 `best.pt["config"]` 还原参数，零 `model_meta` 手工漂移）

---

## 1. 快速路由：按场景选择入口

| 场景 | 起点 | 必读参考文档 |
|---|---|---|
| **A. 新子公司 / 新窑线从零接入** | 从 Stage 1 开始，逐项完成测点核对与标定 | [新子公司测点与工艺适配清单](./references/subsidiary_onboarding_checklist.md) |
| **B. 已有子公司模型迭代 / 吃入最新数据重训 Full** | 从 Stage 2 开始（先标准切分 A/B，再 `--full-train`） | [五维精度与物理验收硬门槛](./references/verification_gates_and_metrics.md) |
| **C. 已有锁模权重直接热更新线上 / 回滚** | 核验 Stage 3 体检绿灯后直接执行 Stage 4 | [生产部署、验证与 10 秒回滚手册](./references/production_deploy_runbook.md) |

---

## 2. Stage 1：数据拉取、开窑筛选与位号体检

1. **拉取/对齐 5s 历史总表**（若为新子公司，优先用 `iiot-platform` 协议按周导出并合并）：
   - 必须保证时间戳严格等距 5s、零重复、零倒序。
   - **开窑硬筛选条件**：`decompose_temp > 800.0` AND `sat_temp > 800.0`（停窑与烘窑期严禁进入训练集）。
2. **核对四类高危现场差异**（详见 [新子公司测点与工艺适配清单](./references/subsidiary_onboarding_checklist.md)）：
   - 尾煤给煤秤：单秤 vs 双秤（如鹰鹏需 `feed_set_1 + feed_set_2` 与 `mv_limit_scale: 2.0`）；
   - `nodeCode`：确认实际节点名（如兴业 `feed_actual`/`alt_fuel` 在 `JXJLCS2`，其余在 `DCS`），**必须用现场 `/iot/api/measure-point/read/latest` 实测非空且时效 `<5s`**；
   - 阶梯炉热电偶：统计健康支数与烧穿上限（5~8 支均可，`aggregate_healthy_ladder_temps` 自动抗断偶）；
   - `C1_O2` 氧量分析仪：检查是否在线、是否有压缩空气反吹与长期冻结；**若全段彻底损坏/无表**，在训练参数中置 `--alpha-o2 0.0 --aux-o2-weight 0.0`（或使用无气版配置），切勿喂入坏表假数。
3. **验证 InfluxDB 60min 冷启动回填**：实测 `device_data_numeric` 中所有配置位号（含 `c1_o2`）均可按 `"measurePoint"` 查出连续序列。

---

## 3. Stage 2：模型训练（先评测版 → 后 Full 锁模版）

所有重度 GPU 训练在算力服务器（如 `sa-208`，`sa@100.80.232.116`）执行；简单单测与推理回放可在本地 CPU 执行。

### 3.1 本地与远端单元测试（训练前必跑）
```bash
PYTHONPATH=.:model_1116 python3 -m pytest -v \
  model_1116/test_v10_compact.py \
  controller/test_controller.py \
  controller/test_service.py
```
**硬门槛**：必须 100% 通过（验证零代数环、前后端同源恒等式 `<5e-4℃`、燃烧动力学单调性、O2 反吹切除/燃尽放行、自适应阻尼与 APC 脚本契约）。

### 3.2 第一轮：严格防泄漏标准切分评测版（用于 A/B 对比与选型）
```bash
PYTHONUNBUFFERED=1 python3 -u model_1116/v10_compact_forecaster.py \
  --csv /path/to/<site>_5s_all.csv \
  --output /path/to/run_<site>_v10_1_eval \
  --device cuda:0 \
  --epochs 12 --lr 1e-3 --batch-size 256 --workers 4 \
  --kernel-order 2 --af-gain-scale 0.55 \
  --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
  --aux-o2-weight 0.15 --cl-reg-weight 0.80
```
- 产出：`best.pt`（按 Dev 早停）、`all_splits_metrics.json`（Dev / Blind / Post-Blind 三段全指标 + `physics_audit`）、`protocol.json`、`history.csv`。
- **只有评测版通过 Stage 3 全部硬门槛后，才允许进入 3.3 全量锁模！**

### 3.3 第二轮：生产投产全量锁模版（`--full-train`）
```bash
PYTHONUNBUFFERED=1 python3 -u model_1116/v10_compact_forecaster.py \
  --csv /path/to/<site>_5s_all.csv \
  --output /path/to/run_<site>_v10_1_full_<YYYYMMDD> \
  --device cuda:0 \
  --epochs 10 --lr 1e-3 --batch-size 256 --workers 4 \
  --kernel-order 2 --af-gain-scale 0.55 \
  --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
  --aux-o2-weight 0.15 --cl-reg-weight 0.80 \
  --full-train
```
- `--full-train` 合并全部历史与近期有效数据，跑满 10 轮余弦退火后锁模末轮权重，并自动在近 14 天切片上做收敛自检与三项物理体检。

---

## 4. Stage 3：五维精度与物理硬门槛验收（一票否决制）

在把权重拷上生产服务器前，**逐项核对以下 5 道闸门**（详细公式与基准线见 [五维精度与物理验收硬门槛](./references/verification_gates_and_metrics.md)）：

1. **三段样本外离线精度**：16,911 窗口（或目标厂等口径三段）加权 `cl_w_rmse`、`cl_rmse_15m`、`free_w_rmse`、`map_scenario_rmse_c` 不劣于现役基线，且 `nan_count == 0`、`scenario_prob_entropy > 1.3`（无情景坍缩）。
2. **三项虚拟物理阶跃体检（`V10_PhysicsAudit`）**：
   - `coal_kinetics_check`：`dead_15s_zero == true`、`monotone_ok == true`、`kinetics_order_ok == true`、`superposition_max_err_c < 1e-4`；
   - `altfuel_stop_check`：`pass_altfuel_drop_sign == true`（断料 2m/5m 给出明确负向降温预警）；
   - `o2_step_check`：若接入 `c1_o2`，确认短中期 `plunge` 升温 / `surge` 降温方向正确（目标 `pass_short_term_sign == true`）。
3. **突发工况实测回放 + 纯 CPU 延迟**：截取该厂近期真实断料或大波动片段回放，确认自由/闭环预警方向与幅值物理合理，且纯 CPU 推理 P50 `< 20 ms`。
4. **6h 强波动闭环 Robust MPC 失配压测**：在 `Nominal / FastHarsh (+33%增益快惯性) / SlowLow (-33%增益慢惯性)` 三组对象上，验证闭环零发散、煤量硬限幅零违背、`adapt_move_damping=True` 在 `FastHarsh` 有效抑振。
5. **端到端服务与 APC 脚本契约单测**：将待上线 `best.pt` 与新 YAML 配置注入 `controller/service.py` 跑通 `pytest`，并把 `/v1/control` JSON 直接喂入 `controller/script_file_fjl_control.py::main()`，确认返回 `mpc_valid == 1`。

---

## 5. Stage 4：零停机生产部署、实时验收与回滚

完整命令与排障清单见 [生产部署、验证与 10 秒回滚手册](./references/production_deploy_runbook.md)。严格按以下 5 步执行，**禁止跳过备份与干跑**：

1. **配置子公司标识与参数**：在 `controller/service_config_<site>.yaml` 中明确设置：
   - `service.model_arch: "v10_compact"`、`service.model_checkpoint: "model_1116/<dir>/best.pt"`
   - `iiot.company: "<子公司简称>"`（可选 `service.line_name: "1#窑"`，看板标题、高亮徽章与浏览器标签页自动渲染 `[兴业]` / `[鹰鹏]`）
   - `tags.c1_o2`（如表计健康）与 `default_mpc.adapt_move_damping: true`
2. **远端完整备份现役文件**：将现役 `service.py`、`mpc_controller.py`、`iot_buffer.py`、`dashboard.html`、`service_config.yaml`、`control_forecast.py` 备份至 `/opt/fjl_pre_controller/backup_<YYYYMMDD>/`。
3. **同步文件并在生产 venv 内干跑（Dry-Run）**：用生产 Python 环境直接实例化 `V9ControlEngine(cfg)`，确认输出 `DRY_RUN_OK`、`model_arch == v10_compact`、`active_fields` 含全部所需位号，**零报错后再重启**。
4. **平滑重启与实时闭环验收**：
   - `supervisorctl restart fjl_pre_controller`
   - 等待 `10~15s` 让 InfluxDB 60min 冷启动回填完成，核查：
     - `GET /health`：`ready: true`、`company` 正确、`model_arch: "v10_compact"`、`poll_err_count: 0`、`missing_critical_tags: []`；
     - `tail -n 5 logs/control_trace.jsonl`：`stale: false`、`miss: []`、`tau_s` 与 `r_scale` 随工况合理波动、`c1_o2` 数值合理、`ms < 50ms`；
     - 打开 `http://<RTO_IP>:8091/dashboard` 肉眼核验顶部子公司徽章、5 条情景曲线与未来决策轨。
5. **收尾归档**：将本轮代码、配置与轻量指标报告（`.json / .csv / .png`，**严禁提交 `.pt` 与 GB 级 CSV**）提交 `git` 并推送。
