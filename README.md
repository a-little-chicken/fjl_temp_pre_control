# 水泥窑分解炉尾煤预测与控制标准化系统（V10.1 TCN + 5s 多速率鲁棒 MPC）

本项目是一套面向多子公司、多窑线标准化部署的水泥窑分解炉尾煤温度预测与控制平台。系统以 **V10.1 极简双燃料物理核 TCN（`~73K` 参数，`~509 KB` 权重，原生支持有/无 O2 传感器双模式）** 与 **5s 高频多速率 SLSQP 鲁棒 MPC** 为核心，输入过去 60 分钟分解炉运行数据，实时输出未来 15 分钟 `K=5` 多情景概率温度轨迹、分位数风险带与最优尾煤目标值，以轻量级 HTTP 子服务（纯 CPU 端到端 `10~15 ms`）无缝对接现场既有 APC 平台（对 IoT 严格只读不写点）。

> **核心文档导航**：
> - **端到端交付与持续运维 SOP（6 阶段闭环）**：[fjl-calciner-mlops/SKILL.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/SKILL.md)
> - **项目工程宪章、通用物理机理与开发规范**：[AGENTS.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/AGENTS.md)
> - **控制器算法详述与 HTTP 子服务专项说明**：[controller/README.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/README.md)
> - **历史演进归档（V8 / V9 探索设计说明）**：[V9算法设计说明.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v9/V9算法设计说明.md) ｜ [V8算法设计说明.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v8/V8算法设计说明.md)

---

## 一、标准化系统架构（V10.1 双燃料物理预测 + 5s 多速率 MPC）

### 1.1 在线运行数据流

```mermaid
flowchart LR
    Influx["InfluxDB 历史库<br/>启动秒级回填 720 步 x 5s"] -->|"冷启动 60min"| Buf
    IoT["IIoT 实时接口<br/>每 5s 批量只读采点"] -->|"Hampel 抗毛刺入队"| Buf["CalcinerHistoryBuffer<br/>720 步 x 5s 环形队列"]
    Buf -->|"锚定最新拍切出 240 步 x 15s"| V10["V10.1 双燃料物理预测器<br/>73K TCN + 光滑基 K=5 多情景 (~7ms CPU)"]
    APC["既有 APC 平台<br/>每 5s 调用 POST /v1/control"] --> MPC["5s 多速率 SLSQP 鲁棒 MPC<br/>Move Blocking + 双侧 Huber + 自适应阻尼"]
    V10 -->|"K=5 自由剧本 + 实时阶跃核 S_u"| MPC
    MPC -->|"mv_target / dmv / 15min 预测"| Guard["APC 校验节点<br/>script_file_fjl_control.py"]
    MPC -.->|"只读快照 + 在线阶跃热调"| UI["实时监控看板<br/>GET /dashboard & /v1/step-response"]
```

### 1.2 核心架构升级（V10.1 默认生产栈）

模型严格遵循控制导向物理二分结构：

$$\hat{y}(t+h) - T(t) = \underbrace{\Delta \hat{T}_{\text{free}}(t+h)}_{\text{在途余热 + 纯热值自由扰动响应}} + \underbrace{\Delta \hat{T}_{\text{forced}}(t+h \mid \Delta u)}_{\text{尾煤强迫响应}}$$

1. **预测层 — [CompactTCNScenarioForecaster](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/v10_compact_forecaster.py)（`73K` 参数，`~509 KB`，不再回退 686K Transformer）**：
   - **二阶 Erlang 双燃料状态自适应物理核**：尾煤（可控 MV）与替代燃料（可测强扰动 DV）采用长度 `120 步 × 15s`（30min）的二阶 Erlang S 型脉冲核，彻底消除 15min 截断放大，使前端历史剥离、后端在途余热与未来强迫响应 100% 物理同源；
   - **有/无 O2 传感器双模式（`--o2-mode auto|on|off`）**：
     - **有 O2 模式**（`73,072` 参数）：启用抗反吹 `causal_clean_o2_v10`、Arrhenius 温度+氧量燃烧动力学自适应 $\tau_u(s_0),\,\theta_u(s_0)$、单标量爆燃前馈与训练期 `aux_o2_head`；
     - **无 O2 模式**（`72,351` 参数）：自动关闭氧量通路与爆燃前馈，切为纯温度 Arrhenius 动力学且满足零 O2 泄露不变性（`max_diff < 1e-5℃`），在线服务免配 O2 点位、零缺测告警；
   - **因果扩张 TCN + 10 维光滑基 `K=5` 多情景**：5 层因果深度可分离扩张 TCN（`D=64, d=(1,2,4,12,36)`）投影至 10 维光滑基，从数学空间根除 `30s/60s` 高频锯齿；以控制器无关反事实自由演进直训（Energy Score）为主损，叠加可选全自动闭环正则。
2. **控制层 — [V9ScenarioMPCController](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py)（5s 高频多速率 · 严格硬约束 SLSQP）**：
   - **5s 控制拍 × 15s 模型网格（多速率零重训）**：预测视野 15min 供看板预警，优化有效窗聚焦 `N1`（死区屏蔽，如 `45s/60s`）至 `N2=600s`；采用 4 节点 `Move Blocking [5, 15, 30, 40]s`（90s 控制时域）与时间尺度不变权重换算；
   - **双侧 Huber 非对称安全走廊 + 多情景 CVaR + SLSQP 硬约束**：全时域零穿墙违背，兼具防欠温优先与极端尖峰截断；
   - **动态矩阵自适应阻尼 + 跨厂阻尼标定**：在线随实时燃烧动力学自动调节 `adapt_move_damping`（低温慢燃不保守、高温快燃防过冲），新厂基础阻尼按优化窗动态矩阵能量比 $\rho = \|A_{\text{site}}\|_Q^2 / \|A_{\text{兴业}}\|_Q^2$ 换算。

---

## 二、多子公司部署矩阵与落地状态

| 子公司 | 模型版本 | O2 模式 | 尾煤秤 / 限幅口径 | 尾煤核 $(K_u / \tau_{u0} / \theta_{u0})$ | 替燃核 $(K_{\text{af}} / \tau_{\text{af0}} / \theta_{\text{af0}})$ | 配置与点表 | 当前状态 |
|---|---|---|---|---|---|---|---|
| **兴业** | `V10.1 Full (73K)` | `on` (`C1_O2`) | 单秤 (`scale=1.0`) | `15.0 / 200s / 30s` | `scale=0.55 / 260s / 180s` | [service_config.yaml](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config.yaml) | 已上线 RTO (`192.168.172.224:8091`) |
| **永州** | `V10.1 Full (72K)` | `off`（纯温度） | 双秤求和 / 总量限幅 (`1.0`) | `6.7 / 310s / 60s` | `4.45 / 340s / 240s` | [service_config_yz.yaml](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config_yz.yaml) / [yongzhou_tags.csv](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/yongzhou_tags.csv) | 已锁模 (`yz_v10_1_full_k67_20261207`) 并完成生产配置 |
| **鹰鹏** | `V9 Full (26ch)` | `off`（无气体） | 双秤 / 单秤限幅 (`scale=2.0`) | `8.0 / 280s / 45s` | — | [service_config_yp.yaml](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config_yp.yaml) | 已上线 RTO (`192.168.165.16:8091`)，后续可按 SOP 升 V10.1 |
| **宜春** | 待建模 | 待定（`C1_O2` 可用） | 单秤 | 待辨识 | 待辨识 | [yichun_tags.csv](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/yichun_tags.csv) | 已完成测点梳理与数据体检 |

---

## 三、仓库分层目录结构

### 1. 现役生产主干（V10.1 预测 + 5s MPC 子服务）

| 文件 / 目录 | 职责 |
|---|---|
| [model_1116/v10_compact_forecaster.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/v10_compact_forecaster.py) | V10.1 主模型：双燃料二阶 Erlang 物理核、有/无 O2 双模式、轻量因果 TCN、可配置时序切分与虚拟物理体检 |
| [controller/mpc_controller.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py) | 5s 多速率鲁棒 MPC 求解器（Move Blocking、双侧 Huber 走廊、SLSQP 硬约束、自适应创新 IMC、动态矩阵自适应阻尼） |
| [controller/iot_buffer.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/iot_buffer.py) | IIoT 5s 只读批量采集、InfluxDB 60min 冷启动回填、双秤自动求和、`mv_limit_scale` 与 Hampel 抗野值队列 |
| [controller/service.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service.py) | `Starlette + Uvicorn` 极简 HTTP 子服务（含 `v10_compact` 自动还原、`GET/POST /v1/step-response` 热调与轮转轨迹日志） |
| [controller/dashboard.html](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/dashboard.html) | 零 CDN 依赖实时看板（子公司与 O2 徽章、60min 历史 + 15min 多情景预测 + 90s 决策、`⚙ 阶跃参数` 热调面板） |
| [controller/apc_client.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/apc_client.py) | 零第三方依赖（兼容 Python 3.7+）APC 调用客户端、异常安全降级与 5s 影子测试 CLI |
| [controller/script_file_fjl_control.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/script_file_fjl_control.py) | iAPC 平台标准校验节点脚本（校验响应/陈旧/限幅/速率，异常时无扰切回旧控） |
| `controller/service_config*.yaml` & `*_tags.csv` | 多子公司生产配置与定稿点表（[兴业](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config.yaml)、[永州](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config_yz.yaml)、[鹰鹏](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config_yp.yaml)、[宜春点表](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/yichun_tags.csv)） |

### 2. 标准化交付 CLI 与 MLOps Skill 资产

| 文件 / 目录 | 职责 |
|---|---|
| [scripts/pull_and_curate_5s.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/scripts/pull_and_curate_5s.py) | Stage 1 & 6 通用工具：自动读取 `iiot-platform` 配置直连 InfluxDB 分块拉数、增量追加、宽表标准化与 6 项入训质检 |
| [model_1116/identify_plant_step_response.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/identify_plant_step_response.py) | Stage 2 通用工具：零硬编码四路双燃料阶跃响应辨识（热力学先验 + 手动开环 + 剥离网格扫描 + 替燃突停对齐） |
| [controller/eval_v10_acceptance.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/eval_v10_acceptance.py) | Stage 4 & 6 通用工具：一键输出三段指标汇总、突发停料回放、纯 CPU 延迟、6h 三对象闭环压测及冠军/挑战者同卷 PK |
| [controller/plant_simulator.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/plant_simulator.py) | 基于能量守恒线性叠加的反事实闭环仿真器与失配对象压测套件（`Nominal / FastHarsh / SlowLow`） |
| [.agents/skills/fjl-calciner-mlops/](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/SKILL.md) | 跨 Harness 标准化 6 阶段 MLOps Skill（含 6 份专题操作手册与跨平台安装脚本） |

### 3. 单元测试套件与历史演进归档

- **核心生产单元测试（57 项）**：[model_1116/test_v10_compact.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/test_v10_compact.py)（10）、[controller/test_controller.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/test_controller.py)（25）、[controller/test_service.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/test_service.py)（9）、[controller/test_apc_client.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/test_apc_client.py)（13）。
- **基础库与 V8/V9 兼容层**：[model_1116/control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/control_forecast.py)、[model_1116/loss_and_metrics.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/loss_and_metrics.py)、[model_1116/test_control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/test_control_forecast.py)（17 项兼容单测）；其余 `exp_route_*.py`、`train_v9_fusion.py`、`sa208_control_forecast_v*`、`analysis/` 为历史研发与专题诊断归档。

---

## 四、六阶段标准化交付与运维快速开始

完整闸门、排障规则与工艺核验清单见 [fjl-calciner-mlops/SKILL.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/SKILL.md)。

### 0. 运行单元测试（本地回归）

```bash
# 核心生产回归（57 项）
PYTHONPATH=.:model_1116 python3 -m pytest -v \
  model_1116/test_v10_compact.py \
  controller/test_controller.py \
  controller/test_service.py \
  controller/test_apc_client.py

# 全仓回归（含 V8/V9 兼容套件，共 74 项）
PYTHONPATH=.:model_1116 python3 -m pytest -v \
  model_1116/test_v10_compact.py \
  model_1116/test_control_forecast.py \
  controller/test_controller.py \
  controller/test_service.py \
  controller/test_apc_client.py
```

### Stage 1：点位定稿、全年 5s 拉数与 6 项质检

完成双源查点与人机确认定稿 `controller/<site>_tags.csv` 后，运行统一拉数质检 CLI（必须打印 `DATASET_AUDIT_PASS`）：

```bash
python3 scripts/pull_and_curate_5s.py \
  --company <子公司简称> \
  --tags-csv controller/<site>_tags.csv \
  --work-dir ./data_<site> \
  --out-csv ./data_<site>/<site>_5s_all.csv.gz \
  --mv-limit-scale 1.0 \
  --push-remote sa@192.168.173.208:/opt/wwl_temp/<site>_fjl/chunks
```

### Stage 2：双燃料阶跃响应一键辨识（新厂必做）

```bash
PYTHONPATH=.:model_1116 python3 model_1116/identify_plant_step_response.py \
  --csv /opt/wwl_temp/<site>_fjl/<site>_5s_all.csv.gz \
  --output /opt/wwl_temp/<site>_fjl/step_id_out
```

输出 `step_response_id.json`、四联诊断图 `step_response_id_demo.png` 及可直接传入训练的物理核 CLI 参数（与现场工艺确认后锁定）。

### Stage 3：防泄漏评测训练与全量锁模（`sa-208` GPU）

```bash
# 1) 标准防泄漏切分评测版（新厂推荐 --split-mode auto_ratio，自动 >=60min 防泄漏隔离）
PYTHONPATH=.:model_1116 python3 -u model_1116/v10_compact_forecaster.py \
  --csv /opt/wwl_temp/<site>_fjl/<site>_5s_all.csv.gz \
  --output /opt/wwl_temp/<site>_fjl/run_<site>_v10_1_eval \
  --device cuda:0 \
  --split-mode auto_ratio --split-ratios 0.70,0.10,0.10,0.10 --buffer-gap-minutes 60 \
  --o2-mode auto \
  --coal-gain <K_u> --coal-tau <tau_u0> --coal-dead <theta_u0> \
  --af-gain-scale 0.55 --af-tau <tau_af0> --af-dead <theta_af0> \
  --epochs 12 --lr 1e-3 --batch-size 256 --workers 4 \
  --kernel-order 2 --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
  --aux-o2-weight 0.15 --cl-reg-weight 0.80

# 2) 通过 Stage 4 五维硬门槛后，用同组物理核与超参执行全量锁模 (--full-train)
PYTHONPATH=.:model_1116 python3 -u model_1116/v10_compact_forecaster.py \
  --csv /opt/wwl_temp/<site>_fjl/<site>_5s_all.csv.gz \
  --output /opt/wwl_temp/<site>_fjl/run_<site>_v10_1_full_<YYYYMMDD> \
  --device cuda:0 --o2-mode <on|off> \
  --coal-gain <K_u> --coal-tau <tau_u0> --coal-dead <theta_u0> \
  --af-gain-scale 0.55 --af-tau <tau_af0> --af-dead <theta_af0> \
  --epochs 10 --lr 1e-3 --batch-size 256 --workers 4 \
  --kernel-order 2 --alpha-temp 0.20 --alpha-o2 0.20 --gamma-dead 0.45 \
  --aux-o2-weight 0.15 --cl-reg-weight 0.80 --full-train
```

### Stage 4：一键五维工程与闭环压测验收

```bash
PYTHONPATH=.:model_1116 python3 controller/eval_v10_acceptance.py \
  --ckpt model_1116/<run_eval>/best.pt \
  --csv /path/to/<site>_5s_all.csv.gz \
  --out-dir model_1116/<run_eval> \
  --baseline-metrics model_1116/<baseline_run>/all_splits_metrics.json
```

### Stage 5 & 6：零停机热切换、定期增量更新与冠军/挑战者 PK

- **零停机部署与 10 秒回滚**：完整备份、生产 venv 干跑校验 `DRY_RUN_OK`、`supervisorctl restart fjl_pre_controller` 与一键回滚详见 [production_deploy_runbook.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/references/production_deploy_runbook.md)。
- **定期增量拉数与同卷公平 PK**（详见 [periodic_retraining_runbook.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/references/periodic_retraining_runbook.md)）：

```bash
# 增量衔接拉取并维持滚动 365 天宽表
python3 scripts/pull_and_curate_5s.py \
  --company <子公司简称> --tags-csv controller/<site>_tags.csv \
  --append-to ./data_<site>/<site>_5s_all.csv.gz --retain-days 365 \
  --work-dir ./data_<site>_inc --out-csv ./data_<site>/<site>_5s_all.csv.gz

# 冠军 vs 挑战者近 14 天同卷 PK（仅 PROMOTE_CHALLENGER 方可晋级）
PYTHONPATH=.:model_1116 python3 controller/eval_v10_acceptance.py \
  --ckpt model_1116/<challenger_eval>/best.pt \
  --champion-ckpt model_1116/<prod_champion>/best.pt \
  --pk-days 14 --csv /path/to/<site>_5s_all.csv.gz \
  --out-dir model_1116/<challenger_eval>
```

---

## 五、核心性能标杆（兴业 16,911 未见窗口同卷实测）

基于兴业三段样本外考卷（`Dev 3,302` + `Blind 5,265` + `Post-Blind Nov 8,344`，合计 **16,911 个未见窗口**，见 [verification_gates_and_metrics.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/references/verification_gates_and_metrics.md) 与 [sa208_v10_1_hybrid/all_splits_metrics.json](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_v10_1_hybrid/all_splits_metrics.json)）：

| 验收维度 / 指标 | V9 历史基线 (`686K` Transformer) | **V10.1 生产标杆 (`73K` Compact TCN)** | 关键收益 |
|---|---:|---:|---|
| 参数量 / 权重体积 | `686K` / `~2.8 MB` | **`73K` / `~509 KB`** | 体量缩减约 `10×`，极简防过拟合 |
| 16,911 窗口加权 `cl_w_rmse` | `25.230 ℃` | **`25.188 ℃`** | 小模型反超大模型闭环综合精度 |
| 16,911 窗口加权 `cl_rmse_15m` | `28.142 ℃` | **`27.696 ℃`** | +15min 远期预测显著提升 |
| 16,911 窗口加权 `free_w_rmse`（MPC 真实输入） | `46.99 ℃` | **`38.074 ℃`** | 反事实自由演进误差直降 **`8.9 ℃`** |
| 16,911 窗口加权 `map_scenario_rmse_c` | `28.20 ℃` | **`25.341 ℃`** | 最可能单剧本精度提升 **`2.9 ℃`** |
| `scenario_prob_entropy`（满分 `1.609`） | — | **`1.591 ~ 1.593`** | 多情景路由均衡，零坍缩 |
| Dev 闭环煤量二阶加速度 `\|Δ²u\|` | `0.0195 t/h` | **`0.0157 t/h`** | 给煤机平滑度提升 **`20%`** |
| 纯 CPU 单步推理延迟 (`P50`) | `~12 ms` | **`~7.2 ms`** | 端到端预测+SLSQP 控制 `10~15 ms` |
| 物理体检 (`V10_PhysicsAudit`) | — | **全项通过（`nan_count = 0`）** | 零代数环、叠加误差 `< 1e-4℃`、双模式无泄露 |

> 注：早期 `V8.2`（单点确定性大波动锁模基线）与 `V9` 完整历史评测对比见 [sa208_control_forecast_v9/V9算法设计说明.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v9/V9算法设计说明.md)。

---

## 六、HTTP 预测控制子服务、实时看板与 APC 接入

### 1. 本地 / RTO 启动服务

```bash
# 按目标子公司配置文件启动（线上 RTO 默认监听 8091，由 Supervisor 托管）
INFLUX_PASSWORD="<现场InfluxDB密码>" \
PYTHONPATH=.:model_1116 python3 controller/service.py \
  --config controller/service_config.yaml --port 8091
```

### 2. HTTP API 路由一览（共 8 条）

| 方法与路径 | 功能说明 |
|---|---|
| `GET /`、`GET /dashboard` | 实时可视化监控看板（零 CDN 依赖，只读轮询，展示顶部子公司/O2 徽章、60min 输入、15min 多情景预测、90s 决策与 `⚙ 阶跃参数` 面板） |
| `GET /health` | 健康探活：返回 `ready`、`company / site_label`、`model_arch`、`o2_mode`、队列步数与缺测告警 |
| `GET /v1/buffer/latest` | 查看后台队列最新一拍已清洗测点（用于现场核对位号与数值） |
| `GET /v1/dashboard/snapshot` | 看板内部只读数据快照（不推进 IMC 控制状态） |
| `GET /v1/step-response` | 查询当前生效的双燃料阶跃响应参数及 0~15min 阶跃曲线 |
| `POST /v1/step-response` | 在线热调双燃料物理核 $(K_u, \tau_{u0}, \theta_{u0}, \alpha_T, K_{\text{af}}, \tau_{\text{af0}}, \theta_{\text{af0}}, N_1)$，支持预览、一键还原默认与同步持久化 YAML |
| `POST /v1/control` | APC 平台每 5s 核心调用接口：传入实时限幅/设定/速率约束（未传项自动回退 IoT 或 YAML 默认值），返回最优 `mv_target`、`dmv` 与 15min 预测诊断 |

### 3. 联调探测与调用示例

```bash
# 1) 使用零依赖客户端做单次联调探测
python3 controller/apc_client.py --url http://<RTO_IP>:8091 --once --reset-state

# 2) 健康探活与冷启动状态检查
curl -s http://<RTO_IP>:8091/health

# 3) 查看最新一拍已清洗测点
curl -s http://<RTO_IP>:8091/v1/buffer/latest

# 4) 预测 + 控制计算（空对象 {} 即全走 IoT 实时限幅与 YAML 默认配置）
curl -s -X POST http://<RTO_IP>:8091/v1/control \
  -H "Content-Type: application/json" \
  -d '{
    "mv_low": 4.0,
    "mv_high": 18.0,
    "dmv_max": 0.30,
    "temp_low": 880.0,
    "temp_high": 930.0,
    "sp": 900.0
  }'
```
