# 分解炉尾煤温度控制导向轨迹预测系统（V8）

本项目面向水泥窑分解炉尾煤温度控制场景，输入过去 60 分钟（240 步 × 15s）分解炉出口温度、尾煤流量与外生工况测点，输出未来 15 分钟（60 步 × 15s）的温度预测轨迹及非交叉分位数风险带 `(P10, P50, P90)`，支持独立评估任意候选控制动作 `Δu` 的因果强迫响应。

> 完整数学原理与公式推导请参见：[V8算法设计说明.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v8/V8算法设计说明.md)，项目背景与测点定义见 [AGENTS.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/AGENTS.md)。

---

## 一、V8 核心架构

![V8 网络结构示意图](./model_1116/sa208_control_forecast_v8/v8_architecture.png)

模型遵循控制导向物理二分结构：

$$\hat{y}(t+h) - T(t) = \underbrace{\Delta \hat{T}_{\text{free}}(t+h)}_{\text{自由扰动响应}} + \underbrace{\Delta \hat{T}_{\text{forced}}(t+h \mid \Delta u)}_{\text{尾煤强迫响应}}$$

1. **多变量因果特征工程 (`C_temp=5, C_coal=5, C_exog=26, state_extra=5`)**
   - 严格因果、工作点平移不变；对阶梯炉 8 支易烧穿热电偶执行超限/冻结鲁棒中位聚合；稳态热平衡拟合剔除分料阀共线混淆。
2. **联合多变量 Patch 编码器 (`JointMultiVarPatchEncoder`)**
   - 将温度、尾煤与外生热量/压力通道在 2 分钟 Patch 尺度上联合投影并经 3 层 Transformer Encoder 编码。
3. **6-基函数状态自适应 FOPDT 强迫响应 (`StateAdaptiveCoalFOPDT`)**
   - 基于固定物理滞后-时间常数基函数库（`dead_steps ∈ {1, 2}`，`tau ∈ {110s, 180s, 270s}`）做凸权重融合，稳态增益 $K_t \in [10, 20]\,\text{℃}/(\text{t/h})$ 由上下文与工况状态自适应调度，保证严格线性叠加性、零输入零响应与防塌缩正则。
4. **条件 FFT 波动先验与边界复制空洞解码器 (`FourierDilatedConvDecoder`)**
   - 对历史 60 分钟温度做 OLS 线性去趋势后提取 10–30 分钟主周期谐波外推先验（仅在收敛衰减时激活阻尼）；采用 `padding_mode="replicate"` 消除边界零填充跳变，并输出非交叉 `(P10, P50, P90)` 分位数风险带。
5. **闭环对齐与因果辨识 (`ConditionalGMMIVLoss` + `simulate_known_closed_loop_rollout_torch`)**
   - 通过 `SP` 设定值阶跃事件作为工具变量进行条件 GMM 闭环辨识，并在 Stage 2 联合可微 `0.5*PID + 0.5*DMC` 闭环滚动微调自由响应，消除“直接代真煤”与“闭环内生性”导致的系统性偏差。

---

## 二、核心工程文件结构

| 文件 | 职责 |
|---|---|
| [model_1116/control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/control_forecast.py) | V8 纯净版特征工程、编码器、FOPDT 强迫响应、FFT+空洞解码器、主模型与归档权重加载 (`load_v8_state_dict`) |
| [model_1116/loss_and_metrics.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/loss_and_metrics.py) | `V8TrajectoryLoss`、Pinball 分位数损失、条件 GMM 工具变量损失、`DMC+PID` 标定与 Torch/NumPy 闭环仿真及 KPI 评估 |
| [model_1116/train_control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/train_control_forecast.py) | V8 两阶段训练流水线（Stage 1 因果先验与 GMM-IV 辨识 -> Stage 2 可微闭环联合微调）及盲测评估 |
| [model_1116/test_control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/test_control_forecast.py) | V8 单元测试套件（15 项测试覆盖 FOPDT、特征因果性、解码器、闭环滚动与 IV 恢复） |
| [model_1116/sample_visual_review.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sample_visual_review.py) | 样本级多轨迹可视化对比与 PDF 报告生成 |
| [model_1116/sa208_control_forecast_v8/](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v8/) | V8 锁定模型权重 (`best.pt`)、协议 (`protocol.json`)、验证/盲测指标与肉眼评估报告 |

---

## 三、快速开始

### 1. 运行单元测试（本地）

```bash
cd model_1116
python3 -m pytest -v test_control_forecast.py
```

### 2. 训练与盲测评估（`sa-208` 服务器）

```bash
python3 model_1116/train_control_forecast.py \
  --csv /opt/wwl_temp/fjl_temp_rl/fjl_5s_all.csv \
  --output model_1116/sa208_control_forecast_v8_2 \
  --eval-blind-test
```

---

## 四、V8.2 最新锁定模型关键指标（闭环仿真验证）

数据源：`sa208_control_forecast_v8_2`（[validation_metrics.json](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v8_2/validation_metrics.json)、[blind_metrics.json](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v8_2/blind_metrics.json)）。

| 数据集 | 样本数 | V8.2 加权 RMSE | MR 基线 RMSE | Skill Score | Pearson r | 端点方向准确率 | P10–P90 覆盖率 |
|---|---|---|---|---|---|---|---|
| **Dev 验证集** | 3,302 | **21.982 ℃** | 24.388 ℃ | **+0.1876** | **0.4607** | 75.63% | 76.06% (交叉率 0.0%) |
| **Blind 盲测集** | 5,265 | **26.797 ℃** | 30.883 ℃ | **+0.2471** | **0.5617** | **74.56%** | 74.38% (交叉率 0.0%) |
