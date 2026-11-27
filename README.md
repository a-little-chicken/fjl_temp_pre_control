# 分解炉尾煤温度控制导向轨迹预测系统（V8.2 / V9）

本项目面向水泥窑分解炉尾煤温度控制场景，输入过去 60 分钟（240 步 × 15s）分解炉出口温度、尾煤流量与外生工况测点，输出未来 15 分钟（60 步 × 15s）的温度预测轨迹、多情景概率分布及非交叉分位数风险带 `(P10, P50, P90)`，支持独立评估任意候选控制动作 `Δu` 的因果强迫响应。

> 完整数学原理、物理机理与真实工况联动验证请参见：**[V9算法设计说明.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v9/V9算法设计说明.md)**（早期 V8 架构说明见 [V8算法设计说明.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v8/V8算法设计说明.md)）；**多情景鲁棒前瞻控制器与 HTTP 子服务专项说明见 [controller/README.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/README.md)**；项目背景与测点定义见 [AGENTS.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/AGENTS.md)。

---

## 一、双轨核心架构（V8.2 单点基线 / V9 扰动观测器 + 多情景）

![V8 网络结构示意图](./model_1116/sa208_control_forecast_v8/v8_architecture.png)

模型统一遵循控制导向物理二分结构：

$$\hat{y}(t+h) - T(t) = \underbrace{\Delta \hat{T}_{\text{free}}(t+h)}_{\text{自由扰动响应}} + \underbrace{\Delta \hat{T}_{\text{forced}}(t+h \mid \Delta u)}_{\text{尾煤强迫响应}}$$

### 1. V8.2（单点确定性大波动锁模基线）
- **多变量因果特征 (`C_temp=5, C_coal=5, C_exog=26, state_extra=5`)**：抗断偶阶梯炉健康中位聚合、120 步因果滚动热平衡基线、`880~930℃` 重点工艺区间；
- **12-基状态自适应 FOPDT 强迫响应 (`StateAdaptiveCoalFOPDT`)**：`dead_time ∈ {15s, 30s, 45s, 60s} × tau ∈ {110s, 200s, 300s}` 正交基凸融合；
- **17-周期匹配谐波银行 + 空洞残差解码器 + EM 闭环 GMM-IV**。

### 2. V9（第一性原理升级：热力学扰动观测器 + K=5 多情景概率轨迹）
- **因果热力学扰动观测器 (`CausalThermalDisturbanceObserver`)**：按能量守恒物理先验（$K_0=15.0\text{℃/(t/h)}, \tau_0=200\text{s}, \theta_0=30\text{s}$）在历史 60min 实时剥离尾煤强迫响应，进入控制器无关的**纯热扰动空间**（实测 5~20min 自相关从原始温度的 `0.109 / 0.058` 跃升至 `0.643 / 0.422`），并在纯扰动空间执行 17-周期匹配谐波外推；
- **1min 细粒度 TCN-Transformer + `K=5` 多情景概率轨迹 (`RouteCMultiScenarioForecaster`)**：用 Winner-Takes-All（最佳情景拉满振幅拟合）+ 条件概率交叉熵校准破解确定性回归的“条件均值塌缩”，输出 5 条物理一致闭环情景轨迹与真实风险包络；
- **动态 APC 限幅闭环对齐**：接入现场 `wmc_low_limit / wmc_high_limit` 动态上下限，并仅在全自动样本上对齐闭环煤量轨迹，免疫手动干预梯度污染。

---

## 二、核心工程文件结构

| 文件 / 目录 | 职责 |
|---|---|
| [model_1116/control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/control_forecast.py) | V8 核心编码器、12-基 FOPDT 强迫响应、17-周期匹配谐波解码器与因果特征工程 |
| [model_1116/loss_and_metrics.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/loss_and_metrics.py) | 极简正交 `V8TrajectoryLoss`、Pinball 分位数损失、条件 GMM-IV、动态限幅 `DMC+PID` 闭环仿真 |
| [model_1116/train_control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/train_control_forecast.py) | V8.x EM 交替闭环训练流水线与统一数据/评估协议 (`load_data` / `evaluate`) |
| [model_1116/exp_route_a_disturb_observer.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/exp_route_a_disturb_observer.py) | 路线 A：因果热力学扰动观测器（含 Step B 12-基脉冲核反哺接口）与纯扰动空间预测 |
| [model_1116/exp_route_b_coupled_ssm.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/exp_route_b_coupled_ssm.py) | 路线 B：多变量耦合热工状态空间（联合演化 `[ΔT_fjl, ΔT_ladder, ΔT_sat, ΔP_fjl]`） |
| [model_1116/exp_route_c_multi_scenario.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/exp_route_c_multi_scenario.py) | 路线 C / V9 主干：扰动观测器 + `K=5` 多情景概率轨迹生成器 |
| [model_1116/train_v9_fusion.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/train_v9_fusion.py) | V9 训练、Step B 反哺与 `--blind-only` 一次性盲测脚本 |
| [model_1116/eval_100_samples_paired.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/eval_100_samples_paired.py) | **标准 100 样本配对肉眼评估模板脚本**（Dashboard 首页 + 2 样本/页高清卡片 PDF） |
| [model_1116/test_control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/test_control_forecast.py) | 单元测试套件（16 项测试覆盖 FOPDT、动态限幅、特征因果性、V8.3 损失梯度、闭环与 IV 恢复） |
| [model_1116/deploy_v9_predictor.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/deploy_v9_predictor.py) | 零 CSV 依赖 V9 独立推理封装（`V9OnlinePredictor`）与上线前一键物理/平滑度/CPU 延迟体检脚本 |
| [model_1116/sa208_control_forecast_v8_2/](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v8_2/) | **V8.2 锁模归档**（单点确定性大波动远期基线） |
| [model_1116/sa208_control_forecast_v9/](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v9/) | **V9 评估锁模归档**（Dev/Blind 基准与 [100 样本配对 PDF](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v9/100样本肉眼评估/100_samples_paired.pdf)） |
| [model_1116/sa208_control_forecast_v9_full_20261126/](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v9_full_20261126/) | **V9 100% 全量上线生产权重**（覆盖 `2025-10-31 ~ 2026-11-26 09:30`，112,794 窗口，已接入 `controller/service_config.yaml`） |
| [controller/plant_simulator.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/plant_simulator.py) | 基于能量守恒叠加原理的反事实闭环仿真器、7 组对象失配压力测试与闭环 KPI 计算 |
| [controller/mpc_controller.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py) | V9 多情景鲁棒 MPC（默认 `M2_Robust_IMC_V2`：双模型增益包络 + IMC 滤波 + 非对称防欠温区 + 动态限幅/`dmv` 上限） |
| [controller/iot_buffer.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/iot_buffer.py) | 按 `iiot-platform` 协议自动批量读取实时测点、InfluxDB 60min 冷启动回填与 5s→15s 抗野值环形历史队列 |
| [controller/service_config.yaml](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config.yaml) | 子服务测点映射表、IIoT/InfluxDB 连接地址、模型标定常量与默认 MPC 权重配置 |
| [controller/service.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service.py) | 对接现有 APC 平台的极简 HTTP 预测+控制子服务（`GET /` 实时看板、`GET /health`、`GET /v1/buffer/latest`、`GET /v1/dashboard/snapshot`、`POST /v1/control`） |
| [controller/dashboard.html](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/dashboard.html) | 零外部 CDN 依赖的实时可视化监控看板（呈现 60min 输入曲线、未来 15min 多情景预测与 90s 完整 MPC 决策曲线） |
| [controller/apc_client.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/apc_client.py) | 纯 Python 标准库（零依赖，兼容 Python 3.7+）APC 平台调用客户端、安全降级与 5s 影子运行 CLI |
| [controller/script_file_fjl_control.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/script_file_fjl_control.py) | iAPC 平台尾煤控制建议校验节点脚本（校验响应一致性/限幅并输出 `mv_target` 与 `mpc_valid`） |
| [controller/test_apc_client.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/test_apc_client.py) | APC 调用客户端离线单元测试（校验超时降级、手自动无扰切入与响应边界校验） |
| [controller/eval_results_v2/闭环仿真验证报告.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/eval_results_v2/闭环仿真验证报告.md) | 6h Dev / 6h Blind 反事实闭环仿真与 14 项失配压力测试验证报告 |

---

## 三、快速开始

### 1. 运行单元测试（本地）

```bash
cd model_1116
python3 -m pytest -v test_control_forecast.py
```

### 2. 训练 V9 模型与一次性盲测（`sa-208` 服务器）

```bash
# 训练（Dev 验证）
python3 model_1116/exp_route_c_multi_scenario.py \
  --csv /opt/wwl_temp/fjl_temp_rl/fjl_5s_all.csv \
  --output model_1116/sa208_control_forecast_v9 \
  --device cuda:0 --epochs 12

# 锁模后运行一次性 Blind Test
python3 model_1116/train_v9_fusion.py \
  --csv /opt/wwl_temp/fjl_temp_rl/fjl_5s_all.csv \
  --output model_1116/sa208_control_forecast_v9 \
  --device cuda:0 --blind-only
```

### 3. 生成标准 100 样本配对肉眼评估报告

```bash
cd model_1116
python3 eval_100_samples_paired.py \
  --base-npz sa208_control_forecast_v8_2/validation_predictions.npz \
  --base-name V8.2 \
  --cand-npz sa208_control_forecast_v9/validation_predictions.npz \
  --cand-name V9 \
  --ref-csv sa208_control_forecast_v8_2/100样本肉眼评估/100_samples_metrics.csv \
  --out-dir sa208_control_forecast_v9/100样本肉眼评估
```

---

## 四、V8.2 vs V9 全量指标对比（Dev & Blind Test）

### 1. Dev 验证集（`2026-10-01 ~ 10-15`，3,302 窗口）

| 模型 | CL w_rmse | Skill vs MR | 全自动 w_rmse | 3m / 5m / 15m RMSE | Pearson r | 30s 拐点命中 | 100 样本胜负 / 均值 / 中位数 | Best-of-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V8.2** | `21.982 ℃` | `+0.1876` | `19.477 ℃` | `16.01 / 21.18 / 24.38` | `0.4607` | `38.49%` | `44:56` (`16.94 / 14.76℃`) | — |
| **V9（平滑定型）** | **`21.486 ℃`** | **`+0.2239`** | **`18.782 ℃`** | **`14.88 / 19.83 / 24.12`** | **`0.4819`** | **`41.93%`** | **`56:44` (`16.16 / 12.79℃`)** | **`13.72 ℃`** |

### 2. Blind Test 零触碰盲测集（`2026-10-15 ~ 10-30`，5,265 强周期波动窗口）

| 模型 | CL w_rmse | Skill vs MR | 全自动 w_rmse | Pearson r | 30s 拐点命中 | `body_p2p` | P10–P90 覆盖 | Best-of-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V8.2** | **`26.797 ℃`** | **`+0.2471`** | **`24.697 ℃`** | **`0.5617`** | `41.50%` | **`0.7448`** | `74.38%` | — |
| **V9（平滑定型）** | `28.369 ℃` | `+0.1562` | `25.589 ℃` | `0.5453` | **`41.82%`** | `0.6042` *(MAP `0.745`)* | `74.14%` | **`16.87 ℃`** |

### 3. 工程选型结论
- **单点确定性轨迹 + 极端大波动远期（10~15m）**：**V8.2** 振幅更饱满（`body_p2p = 0.745`），在极端周期大波动 Blind Test 上的单条期望点误差仍保持最优（`26.797℃`）；
- **控制导向短中期预警 + 多情景 Robust/Stochastic MPC**：**V9（平滑定型）**在常规与全自动工况 Dev 全面领先（全自动 `18.78℃`、5m `19.83℃`、100 样本 `56:44` / 均值 `16.16℃` / 中位数 `12.79℃` / `P10–P90` 精准覆盖 `80.2%`），去除了 `60s/30s` 静态锯齿后闭环尾煤平滑度超越 V8.2（`|Δ²u| = 0.019 t/h`），且 `K=5` 条情景覆盖误差低至 `13.72℃`（Dev）/ `16.87℃`（Blind），可直接对接多情景前瞻 MPC。

---

## 五、预测 + 控制极简 HTTP 子服务（5s 高频多速率 · 严格硬约束 SLSQP）

基于锁模 V9 模型与 `M2_Robust_IMC_V3_5s` 多情景鲁棒控制器（完整算法机理、6h 5s 闭环验证与 API 规格详见 **[controller/README.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/README.md)**），项目提供了免历史数组入参的后台预测控制子服务：

- **5s 控制周期 × 15s 预测模型（多速率零重训）**：守护线程每 `5s` 批量读取 IIoT 实时点，经 Hampel 条件 3 拍中位 + `±10℃` 突变钳位即时写入 `720 步 × 5s`（60min）滑动队列，启动时从 InfluxDB 秒级回填；推理时锚定最新 5s 拍切出 240 步 × 15s 特征喂给 V9，控制器原生按 `dt_s = 5s`、屏蔽前 `45s` 纯滞后死区（$N_1$）并用 **SLSQP 严格线性不等式硬约束**求解（全时域零穿墙）。
- **单次纯 CPU 耗时约 8ms**：无需 GPU，`POST /v1/control` 仅需传入极简实时配置项（`dmv_max` 默认 `0.30 t/h per 5s`，未传项自动取 IoT 实时点位或 [service_config.yaml](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config.yaml) 默认值），对 IoT 严格只读不写点。

### 1. 启动服务与运行测试

```bash
# 运行全量单元测试（预测模型 16 + 控制器 20 + HTTP 子服务 3 + APC 客户端测试）
python3 -m pytest -v controller/test_controller.py controller/test_service.py controller/test_apc_client.py model_1116/test_control_forecast.py

# 启动预测 + 控制 HTTP 子服务（兴业-RTO 线上实际使用 8091 端口避让已有服务，由 Supervisor 托管）
python3 controller/service.py --config controller/service_config.yaml --port 8091
```

### 2. APC 平台接入与调用示例（每 5s 调用一次）

- **线上地址**：`http://192.168.172.224:8091`（Supervisor 配置 `/etc/supervisor/conf.d/fjl_pre_controller.ini`，部署目录 `/opt/fjl_pre_controller/`）
- **实时可视化监控看板**：浏览器直接打开 `http://192.168.172.224:8091/`（或 `/dashboard`，只读不干扰控制状态），实时同屏查看输入曲线、未来 15min 多情景预测与未来 90s 决策曲线。
- **Python 调用脚本**：直接部署 [controller/apc_client.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/apc_client.py)（零第三方依赖）或使用 [controller/script_file_fjl_control.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/script_file_fjl_control.py) 作为 iAPC 节点校验：

```bash
# 单次联调探测（从 APC 节点直接测试线上服务）
python3 controller/apc_client.py --url http://192.168.172.224:8091 --once --reset-state

# 1) 健康探活与冷启动队列状态
curl -s http://192.168.172.224:8091/health

# 2) 查看后台队列最新一拍已清洗测点（用于现场核对点位）
curl -s http://192.168.172.224:8091/v1/buffer/latest

# 3) 预测 + 控制计算（仅传实时配置项，也可直接传 {} 全走默认/IoT 实时限幅）
curl -s -X POST http://192.168.172.224:8091/v1/control \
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
