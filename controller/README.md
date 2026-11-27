# 分解炉尾煤多情景鲁棒前瞻控制器与 HTTP 子服务（`controller/`）

本模块基于锁模 **V9 预测模型**（[RouteCMultiScenarioForecaster](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/exp_route_c_multi_scenario.py#L55-L257)，权重 [best.pt](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/sa208_control_forecast_v9/best.pt)），构建了一套面向水泥窑分解炉尾煤温度控制的**5s 高频多速率、严格硬约束、多情景鲁棒前瞻控制器（`M2_Robust_IMC_V3_5s`）**及**极简 HTTP 预测+控制子服务**。

- **定位清晰**：本服务作为现有 APC 平台（`http://192.168.172.222/iapc`）的**轻量级计算子服务**运行，不重复造 DCS 联锁/HMI/手自动切换轮子，对现场 IoT **严格只读不写点**。
- **5s 控制周期 × 15s 预测模型（多速率零重训）**：后台守护线程按 `iiot-platform` 协议每 `5s` 采集并即时维护 `720 步 × 5s`（60 分钟）抗野值滑动队列；APC 平台每 `5s` 调用 `POST /v1/control` 只需透传极简实时配置项（尾煤上下限、温度安全边际、`dmv` 上限、设定值等），纯 CPU 约 **`8 ms`** 返回最优目标煤量 `mv_target`、本拍增量 `dmv` 与未来 15 分钟多情景温度风险预测。

---

## 一、系统架构与模块清单

### 1.1 在线运行数据流

```mermaid
flowchart LR
    Influx["InfluxDB (192.168.172.221:8086)<br/>启动秒级回填 720 步×5s (60min)"] -->|一次性冷启动| Buf
    IoT["IIoT 实时接口 (192.168.172.222)<br/>POST /iot/api/measure-point/read/latest"] -->|每 5s 批量只读即时入队| Buf["CalcinerHistoryBuffer<br/>Hampel 条件 3 拍中位 + ±10℃ 钳位<br/>720 步×5s 线程安全滑动队列"]
    Buf -->|"锚定最新拍等距切出 240 步×15s"| V9["V9 锁模推理 (~4ms CPU)<br/>扰动观测器 + K=5 自由温变剧本<br/>+ 实时阶跃响应 s[1..60]"]
    APC["现有 APC 平台 (每 5s 调用)"] -->|"POST /v1/control<br/>(mv_low/high, dmv_max, temp_low/high, sp)"| MPC["V9ScenarioMPCController<br/>V3_5s: N1=45s 死区屏蔽 + 5s 多速率<br/>+ SLSQP 严格线性硬约束 (~2~4ms CPU)"]
    V9 --> MPC
    MPC -->|"mv_target, dmv, 15min 预测与风险诊断"| APC
```

### 1.2 目录文件索引

| 文件 | 核心类 / 函数 | 职责说明 |
|---|---|---|
| [mpc_controller.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py) | `MPCConfig`、`build_dynamic_matrix`、`BaselinePIDDMCController`、`V9ScenarioMPCController` | M1/M2/M3 三类前瞻 MPC 凸优化求解器、双模型增益鲁棒包络、IMC 前馈滤波、防抖死区与旧 PID+DMC 基准控制器 |
| [plant_simulator.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/plant_simulator.py) | `PlantSpec`、`default_mismatch_suite`、`CounterfactualCalcinerPlant`、`compute_closed_loop_kpi` | 基于能量守恒线性叠加的反事实闭环仿真器、7 组被控对象失配压力测试套件与工业闭环 KPI 统计 |
| [iot_buffer.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/iot_buffer.py) | `IIoTDataClient`、`CalcinerHistoryBuffer` | `iiot-platform` 协议实时单次批量读点、InfluxDB 60min 冷启动回填、5s→15s 抗野值中位聚合与主温度突变钳位 |
| [service.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service.py) | `ControlRequest`、`V9ControlEngine`、`create_app` | 基于 `Starlette + Pydantic + Uvicorn` 的轻量级 HTTP 子服务（`GET /` 实时看板、`GET /health`、`GET /v1/buffer/latest`、`GET /v1/dashboard/snapshot`、`POST /v1/control`） |
| [dashboard.html](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/dashboard.html) | — | 零外部 CDN 依赖的实时输入/预测/决策可视化监控看板页面（只读轮询 `/v1/dashboard/snapshot`） |
| [apc_client.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/apc_client.py) | `FjlPreControlClient`、`call_fjl_mpc` | 纯标准库（零依赖，兼容 Python 3.7+）APC 平台调用客户端、安全降级与 5s 影子测试 CLI |
| [script_file_fjl_control.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/script_file_fjl_control.py) | `_validated_target`、`main` | iAPC 平台尾煤控制建议校验节点脚本（校验响应与限幅，输出 `mv_target` 与 `mpc_valid`） |
| [service_config.yaml](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config.yaml) | — | 兴业子公司 IIoT/InfluxDB 地址、20 个 DCS 测点映射、V9 标定常数与 `M2_Robust_IMC_V2` 默认参数 |
| [eval_closed_loop.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/eval_closed_loop.py) | `run_segment_evaluation`、`run_mismatch_stress_test` | Dev/Blind 6 小时真实大波动段反事实闭环评测与 14 组失配压力测试脚本 |
| [plot_closed_loop_report.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/plot_closed_loop_report.py) | — | 读取仿真 `.npz` 轨迹生成中文高清多子图联动对比图 |
| [test_controller.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/test_controller.py) | 20 项单元测试 | 覆盖仿真器物理恒等式、解析梯度有限差分校验、非对称防欠温方向、多情景对冲隐性风险、IMC 抑抖与动态限幅/`du_max` 硬约束 |
| [test_service.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/test_service.py) | 3 项端到端测试 | 覆盖 5s→15s 抗 1500℃ 热电偶毛刺与 ±20℃ 钳位、预热未就绪保护、冷启动满队列 `/v1/control` 实时覆盖配置与 400/422 校验 |
| [test_apc_client.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/test_apc_client.py) | APC 客户端单元测试 | 覆盖客户端异常降级、手自动无扰切入、限幅与 `dmv` 一致性校验 |
| [eval_results_v2/闭环仿真验证报告.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/eval_results_v2/闭环仿真验证报告.md) | — | 完整 V2 闭环验证归档报告、原始 JSON 指标与高清联动图 |

---

## 二、控制算法原理与数学规格（`M2_Robust_IMC_V2`）

### 2.1 一句话定义与代码锚定

在每个 15s 采样拍 $t_0$，控制器接收 V9 模型给出的 **$K=5$ 条“假设尾煤从现在起保持不动”的未来自由温变剧本** $\Delta \hat{\mathbf{T}}_{\text{free}}^{(m)} \in \mathbb{R}^{P}$ 及其条件概率 $\pi_m$，以及当前工况下的**单位阶跃响应** $s \in \mathbb{R}^{P}$，在严格服从动态 APC 煤量上下限 `[mv_low, mv_high]` 和单步速率约束 `|Δu| ≤ du_max` 的前提下，求解未来 $M=6$ 步（1.5 分钟）的最优增量序列 $\Delta \mathbf{u} = [\Delta u_0, \dots, \Delta u_{M-1}]^\top$，并按滚动时域原则**仅下发首步 $\Delta u_0$**。

- 核心实现：[V9ScenarioMPCController](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py#L174-L536)
- 动态矩阵构造：[build_dynamic_matrix](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py#L85-L99)
- 单情景代价与解析梯度：[_scenario_cost_and_grad](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py#L202-L268)
- 多情景平滑 CVaR 融合：[_combine_scenarios_risk](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py#L270-L312)

### 2.2 预测-控制线性叠加模型与下三角动态矩阵

连续时间下，尾煤流量 $u(t)$ 对分解炉出口温度 $T(t)$ 的局部强迫通道近似为一阶加纯滞后（FOPDT）热力学过程：

$$G_{\text{coal}}(s) = \frac{K}{\tau s + 1} e^{-\theta s}, \quad K \approx 15.0\ \text{℃/(t/h)},\ \tau \approx 200\ \text{s},\ \theta \approx 30\ \text{s}$$

在采样周期 $\Delta t = 15\ \text{s}$ 下，V9 模型已根据当前负荷与风温工况实时给出状态自适应单位阶跃响应 $s[0 \dots H-1]$（单位 $\text{℃/(t/h)}$，其中 $H=60$ 对应 15 分钟）。取优化预测时域 $P=40$（10 分钟，完整覆盖尾煤滞后与主热惯性响应窗）、控制时域 $M=6$（1.5 分钟），由杜哈梅线性叠加原理构造 DMC 同源的下三角动态矩阵 $A \in \mathbb{R}^{P \times M}$：

$$A_{i, j} = \begin{cases} s[i - j], & i \ge j \\ 0, & i < j \end{cases}, \qquad \hat{\mathbf{T}}^{(m)}(\Delta \mathbf{u}) = \mathbf{T}_{\text{free}}^{(m)} + A\,\Delta\mathbf{u}$$

其中 $\mathbf{T}_{\text{free}}^{(m)} \in \mathbb{R}^{P}$ 为经 IMC 前馈滤波对齐后的第 $m$ 条自由温度轨迹（绝对温度 ℃）。**物理优势**：将神经网络预测与凸优化彻底解耦——神经网络只负责刻画复杂的替代燃料/生料周期扰动与非线性热工工况，控制动作寻优保持为**全局严格凸光滑优化问题**，不存在局部极小值，且支持毫秒级解析梯度收敛。

### 2.3 非对称工艺安全走廊、DMC 最小预测时域 $N_1$ 与严格硬约束 SLSQP 求解

针对水泥分解炉“**欠温易致生料分解率骤降/结皮/灭火，危害显著大于短时轻度超温**”的工艺特性，单条情景 $m$ 下的目标函数如下（见 [_scenario_cost_and_grad](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py#L276-L362)）：

$$J_{\text{base}}^{(m)}(\Delta \mathbf{u}) = \underbrace{\frac{w_{\text{track}}}{P}\sum_{i=0}^{P-1} q_i \left(\hat{T}_i^{(m)} - \text{SP}_i\right)^2}_{\text{设定值二次追踪 } L_{\text{track}}} + \underbrace{\frac{1}{M}\left(w_{\text{move,eff}}\|\Delta\mathbf{u}\|_2^2 + w_{\text{accel,eff}}\|D\Delta\mathbf{u}\|_2^2\right)}_{\text{时间尺度不变煤量阻尼与加速度平滑 } L_{\text{move}}}$$

$$J_{\text{zone}}^{(m)}(\Delta \mathbf{u}) = \frac{1}{P}\sum_{i=0}^{P-1} q_i \Big(w_{\text{high}}\big[\max(0, \hat{T}_i^{(m)} - T_{\text{high}})\big]^2 + w_{\text{low}}\big[\max(0, T_{\text{low}} - \hat{T}_i^{(m)})\big]^2\Big)$$

**严格硬约束优化问题（`SLSQP` 序列二次规划，零外点罚、零穿墙误差）**：

$$\min_{\Delta \mathbf{u} \in \mathbb{R}^{M}} \; J_{\text{tot}}(\Delta \mathbf{u}) \quad \text{s.t.} \quad \begin{cases} -\Delta u_{\max} \le \Delta u_k \le \Delta u_{\max}, & k = 0, \dots, M-1 \\ u_{\min}^{\text{eff}}[k] \le u(t_0) + \sum_{j=0}^{k}\Delta u_j \le u_{\max}^{\text{eff}}[k], & k = 0, \dots, M-1 \end{cases}$$

其中各项核心设计（均精确对齐 [mpc_controller.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py)）：
1. **DMC 最小预测时域死区屏蔽 $N_1$**（[build_horizon_weights](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py#L126-L148)）：
   $$q_{\text{raw}}[i] = \mathbb{I}(t_i > t_{N_1}) \cdot \exp\big(-\lambda_s (t_i - t_{N_1})\big), \quad t_{N_1} = 45\ \text{s},\ \lambda_s = \frac{0.025}{15}\ \text{s}^{-1}$$
   直接屏蔽前 `0~45s` 尾煤纯滞后不可控死区（`15s` 下前 3 步、`5s` 下前 9 步权重为 `0`），**彻底杜绝不可控瞬时尖峰污染多情景 CVaR 风险权重**，并归一化 $\text{mean}(q)=1.0$ 保持损失量级不变。
2. **原生 `5s` 高频多速率时间尺度不变性换算**（记尺度比 $r = \Delta t_{\text{model}} / \Delta t_c = 15 / 5 = 3$）：
   - **网格重采样**：[resample_horizon_series](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py#L94-L123) 将 V9 的 15s 阶跃响应与 5 条自由剧本重采样到 5s 网格（预测时域 $P = 120$ 步 = 600s，控制时域 $M = 18$ 步 = 90s）；
   - **阻尼权重不变性**：$w_{\text{move,eff}} = w_{\text{move}} \cdot r^2$、$w_{\text{accel,eff}} = w_{\text{accel}} \cdot r^2$，保证同样物理爬坡速率（t/h/min）在 5s 与 15s 下的代价完全一致，避免提频导致控制器变暴躁；
   - **IMC 滤波时间常数不变性**：$\alpha_{\text{eff}} = 1 - (1 - \alpha_{\text{ref}})^{1/r}$（5s 下 $\alpha_{\text{eff}} \approx 0.234$，连续 3 拍累积平滑度严格等价于 15s 的 $0.55$）；
   - **双模型包络前移时长不变性**：`A_fast` 前移 `lead_steps = round(15 / dt_s) = 3` 步（同样超前 15s）。
3. **严格线性不等式硬约束 `SLSQP` + 异常初态可行包络**（[mpc_controller.py#L521-L654](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py#L521-L654)）：
   - 相比外点二次罚 + `L-BFGS-B`（撞墙时 Hessian 条件数恶化 `100~1000×`，导致 `0.03 t/h` 穿墙误差与首步动作被拖慢近半），`SLSQP` 直接携带精确线性不等式矩阵 $L\Delta\mathbf{u}$ 与解析雅可比，**全时域 `0..M-1` 硬约束违背量 `< 1e-9`**，撞墙单步求解提速 **11~13 倍**；
   - 当手切自动或操作员突改限幅导致当前煤量已在走廊外时，动态构造可行包络 $u_{\min}^{\text{eff}}[k] = \min(u_{\min}, u(t_0) + (k+1)\Delta u_{\max})$ 与 $u_{\max}^{\text{eff}}[k] = \max(u_{\max}, u(t_0) - (k+1)\Delta u_{\max})$，保证约束多面体**永不无解**且以满速拉回走廊。

### 2.4 多情景平滑 Entropic/CVaR 风险融合与模式对比

如果只优化 5 条剧本的期望均值（M1），当“30% 概率暴跌至 850℃ + 70% 概率温和升至 915℃”时，期望曲线仍落在安全走廊内，控制器会“误以为平安无事”而错失提前补煤时机。为此，M2 在期望代价之上叠加了对越界风险的平滑 Entropic/CVaR 项（[_combine_scenarios_risk](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py#L270-L312)）：

$$J_{\text{tot}}(\Delta \mathbf{u}) = \underbrace{\sum_{m=1}^{K} \pi_m \Big(J_{\text{base}}^{(m)} + J_{\text{zone}}^{(m)}\Big)}_{\text{概率期望代价 } L_{\text{exp}}} + \rho \cdot \underbrace{\frac{1}{\beta}\ln\left(\sum_{m=1}^{K} \pi_m \exp\big(\beta J_{\text{zone}}^{(m)}\big)\right)}_{\text{平滑最坏剧本风险 } L_{\text{cvar}}}$$

其对各情景越界代价的解析权重恰好是 Softmax：$\frac{\partial L_{\text{cvar}}}{\partial J_{\text{zone}}^{(m)}} = \text{softmax}_m(\ln \pi_m + \beta J_{\text{zone}}^{(m)})$（默认 $\beta = 0.015, \rho = 0.35$）。一旦任一剧本出现大幅欠温/超温苗头，其指数权重迅速放大，驱动控制器提前 2~3 分钟对冲尾部风险。

| 模式 | 代码配置 `mode` | 优化变量维度 | 优化结构特点 | 6h 闭环实测与选型结论 |
|---|---|---|---|---|
| **M1（单轨期望）** | `"expectation"` | $M = 6$ | 先将 5 条剧本加权平均成 1 条期望轨迹再求解 | 忽略分布方差，双侧对冲隐性欠温能力弱于 M2 |
| **M2（单序列多情景，默认）** | `"scenario"` | $M = 6$ | 共享一条动作序列 $\Delta\mathbf{u}$ 同时约束 5 条剧本 + CVaR 尾部风险 | **Dev & Blind 全核心指标最优**，求解极快（~1ms），**选定为默认上线模式** |
| **M3（两阶段情景树）** | `"twostage"` | $b + K(M-b) = 18$ | 前 `branch_step=3` 步共享，后续允许按 5 条剧本分叉补偿 | 因允许“未来再救火”易使当下首步偏软，综合稳态指标略逊于 M2，保留用于科研对照 |

### 2.5 V2 工业级鲁棒三项核心升级（为什么必须这样设计）

在 V1 消融实验中，单模型多情景 MPC 暴露出两大经典控制论隐患：**（1）当现场真实煤质热值升高（对象增益 $+30\%$）时相位裕度不足，导致超调加剧**；**（2）15s 滚动神经网络推理自带轻微逐拍抖动，引发给煤机高频翻转（48.5 次/h）**。V2 从第一性原理引入三项机制彻底根治（见 [compute_action](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py#L345-L398) 与 [#L497-L499](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py#L497-L499)）：

| 机制 | 数学实现与代码参数 | 物理 / 控制论机理 | 如果不这样做的反面后果 |
|---|---|---|---|
| **① 双模型增益鲁棒包络** | 目标函数加权求和两个动态矩阵：$0.65\,J(1.0 A) + 0.35\,J(1.28 A_{\text{fast}})$，其中 $A_{\text{fast}}$ 还将阶跃响应前移 1 步（模拟更快更敏锐对象） | 多模型鲁棒 MPC（Multi-Model Robust MPC）：强制控制器在标称对象与“增益 $+28\%$ 且滞后缩短 15s”的苛刻对象下同时保持阻尼裕度 | 遇到高热值煤或快响应工况时，单模型控制动作过猛引发高增益过冲（V1 在 `K19.5` 失配下 `Temp Std` 劣化至 `35.92℃`，劣于旧控 `33.53℃`） |
| **② IMC 前馈一阶低通对齐滤波** | 先将上一拍预测左移 1 步，叠加上一拍已执行煤量的物理响应并锚定当前实测偏差 $\Delta T_{\text{imc}} = T(t_0) - \hat{T}_{\text{prev}}(t_0)$，再融合：$\mathbf{T}_{\text{free}} = \alpha \mathbf{T}_{\text{free}}^{\text{raw}} + (1-\alpha)\mathbf{T}_{\text{free}}^{\text{aligned}}$（$\alpha = 0.55$） | 内模控制（IMC）无静差滤波：在完全保留模型超前预警相位与零稳态偏差的同时，滤除神经预测器逐拍高频毛刺 | 15s 步间预测微跳直接转化为煤量高频正负翻转，V1 翻转达 `48.5 次/h`，大幅加速给煤机变频器与螺旋机械磨损 |
| **③ 核心安全区防抖死区** | 当 $T(t_0) \in [T_{\text{low}}+5,\ T_{\text{high}}-5]$（默认 `885~925℃`）且 $\|\Delta u_0^*\| < 0.03\ \text{t/h}$ 时，令 $\Delta u_0 = 0$ | 工艺死区抑制：在远离越界风险的安全腹地忽略无意义的微调 | 平稳工况下煤量出现 `±0.02 t/h` 无效锯齿微动，干扰窑炉燃烧平衡 |

---

## 三、反事实闭环仿真与 14 组失配压力测试实测

### 3.1 反事实闭环仿真原理与保真度自检

基于 [CounterfactualCalcinerPlant](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/plant_simulator.py#L66-L145)，利用能量守恒线性叠加原理，在**100% 保留现场真实非平稳大幅热浪**（无需捏造扰动分布）的前提下计算新控制轨迹的反事实温度：

$$\delta u(t) = u_{\text{sim}}(t) - u_{\text{true}}(t), \qquad \delta T(t+1) = (1 - \alpha_p)\,\delta T(t) + \alpha_p K_p\,\delta u(t - \theta_p), \qquad T_{\text{sim}}(t+1) = T_{\text{true}}(t+1) + \delta T(t+1) + \eta_{\text{meas}}$$

其中 $\alpha_p = 1 - e^{-\Delta t / \tau_p}$。先将现场标定旧控制器 (`0.5*PID + 0.5*DMC`) 放入仿真器连续自由闭环接管 **6 小时（1,440 步零人工纠偏）**做物理保真度自检：
- **Dev 6h**（`2026-10-04 14:30 ~ 20:30`）：仿真与现场真实温度相关系数 **`r = 0.9542`**（`Std 33.95℃` vs 真实 `32.56℃`，RMSE `11.07℃`）；
- **Blind 6h**（`2026-10-24 21:10 ~ 03:10`）：仿真与现场真实温度相关系数 **`r = 0.9459`**（`Std 42.69℃` vs 真实 `41.27℃`，RMSE `14.13℃`）。

### 3.2 标称对象 6 小时全自动大波动段闭环 KPI 对比

数据来源：[closed_loop_summary.json](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/eval_results_v2/closed_loop_summary.json)

| 时段 / 控制器 | `Temp Std` (℃) | `SP RMSE` (℃) | `880~930℃ 合格率` | `>930℃ 超温` | `<880℃ 欠温` | `Max / Min` (℃) | `\|Δu\|` (t/h) | 煤量翻转 (/h) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev 6h** `Real_History`（现场实测） | `32.56` | `33.31` | `54.9%` | `21.6%` | `23.5%` | `1021.3 / 848.2` | `0.376` | `34.3` |
| **Dev 6h** `Sim_Old_PID_DMC` | `33.95` | `35.83` | `55.6%` | `24.7%` | `19.7%` | `1022.4 / 854.9` | `0.359` | `20.0` |
| **Dev 6h** `M1_Expectation_MPC` (V2底座) | `30.73` | `33.29` | `66.1%` | `23.8%` | `10.1%` | `1021.5 / 863.4` | `0.371` | `24.3` |
| **Dev 6h** `M2_Scenario_V1` (单模型对照) | `33.71` | `37.37` | `62.6%` | `27.3%` | `10.1%` | `1028.3 / 857.3` | `0.394` | `48.5` |
| **Dev 6h** **`M2_Robust_IMC_V2`** | **`30.15`** | **`32.83`** | **`69.1%`** | **`23.7%`** | **`7.2%`** | **`1018.0 / 863.1`** | `0.395` | **`28.7`** |
| **Blind 6h** `Real_History`（现场实测） | `41.27` | `43.79` | `40.6%` | `40.1%` | `19.3%` | `1045.9 / 857.6` | `0.385` | `71.0` |
| **Blind 6h** `Sim_Old_PID_DMC` | `42.69` | `44.35` | `35.9%` | `38.3%` | `25.8%` | `1024.7 / 840.5` | `0.300` | `18.0` |
| **Blind 6h** `M1_Expectation_MPC` (V2底座) | `37.10` | `39.42` | `43.6%` | `37.6%` | `18.8%` | `1016.8 / 837.8` | `0.369` | `25.8` |
| **Blind 6h** `M2_Scenario_V1` (单模型对照) | `39.29` | `41.48` | `39.8%` | `38.9%` | `21.3%` | `1021.8 / 828.8` | `0.405` | `42.7` |
| **Blind 6h** **`M2_Robust_IMC_V2`** | **`36.74`** | **`39.02`** | **`44.8%`** | **`37.3%`** | **`17.9%`** | **`1017.0 / 831.4`** | `0.374` | **`29.2`** |

### 3.3 真实工况多子图联动可视化

![Dev 6h 闭环联动对比](./eval_results_v2/dev_volatile_6h_compare.png)

![Blind 6h 闭环联动对比](./eval_results_v2/blind_volatile_6h_compare.png)

**关键图面现象**：
1. **提前 2~3 分钟控煤削峰**：Blind 段 `0.8h~3.8h` 中，绿色 `M2` 尾煤曲线在每轮热浪来袭前约 `2~3 min` 主动提前降煤，将 `3.2h~3.7h` 连续三个冲向 `950~965℃` 的大峰压回 `930℃` 附近；
2. **`880℃` 欠温气垫效应**：Dev 段 `0.2h~4.3h` 中，旧控多次砸穿 `880℃` 跌至 `855~870℃`，`M2` 依托 V9 下行剧本提前补煤将谷底托在 `880℃` 附近，欠温时间占比从 `19.7%` 直降至 **`7.2%`（降幅 `-63%`）**；
3. **煤量翻转显著低于现场**：`28.7 / 29.2 次/h` 远低于现场实测（`34.3 / 71.0 次/h`）；
4. **物理限幅边界**：Dev `5.0~5.8h` 与 Blind `4.0~5.9h` 残余的 `>980℃` 尖峰期间，子图 2 可见尾煤均已触底动态下限（`2.0~3.5 t/h`）物理饱和，已逼近单靠尾煤可实现的物理极限。

### 3.4 14 组被控对象失配压力测试汇总

![Dev + Blind 14 组被控对象失配鲁棒性对比](./eval_results_v2/mismatch_robustness_compare.png)

| 被控对象失配工况 | Dev `Old Std` | Dev **`V2 Std`** (`<880℃`) | Blind `Old Std` | Blind **`V2 Std`** (`<880℃`) |
|---|---:|---:|---:|---:|
| 标称 `K15 / T200 / D30` | `33.95` | **`30.15`** (`7.2%`) | `42.69` | **`36.74`** (`17.9%`) |
| 高增益 `K19.5 (+30%)` | `33.53` | **`31.70`** (`8.6%`) | `42.84` | **`38.50`** (`19.4%`) |
| 低增益 `K11.5 (-23%)` | `34.19` | **`29.66`** (`6.8%`) | `42.59` | **`36.26`** (`15.8%`) |
| 长滞后 `D60s (2×)` | `35.35` | **`30.29`** (`8.1%`) | `43.44` | **`36.42`** (`17.9%`) |
| 慢惯性 `T300 / D45` | `35.43` | **`28.97`** (`7.1%`) | `43.47` | **`34.29`** (`15.8%`) |
| 快高增益 `K18 / T140 / D15` | `32.12` | `32.35` (**`8.3%`** vs `18.6%`) | `42.34` | **`40.98`** (`21.0%`) |
| 执行器滞后 15s + 1.5℃ 噪声 | `34.65` | **`31.60`** (`15.6%`) | `42.84` | **`36.40`** (`19.4%`) |

> **鲁棒性结论**：14 组极端压力测试 **0 例发散/振荡**，**`13/14` 组 `Temp Std` 严格优于旧 PID+DMC**，**`14/14` 组 `<880℃` 欠温风险全面低于旧控**；在长滞后与慢惯性工况下优势扩大至 **`-5.0 ~ -9.2℃`**。

### 3.5 V3 升级实测：统一 5s 物理对象消融（死区屏蔽 $N_1=45\text{s}$ + `5s` 提频 + `SLSQP` 硬约束）

在完全相同的 `dt_s = 5.0s` 反事实物理对象上（每段 4,320 步 × 5s = 6 小时，数据来源 [closed_loop_5s_ab_summary.json](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/eval_results_v3_5s/closed_loop_5s_ab_summary.json)），四组配置全部呈现单调正向增益：

| 时段 / 控制器配置（均为 `SLSQP` 严格硬约束） | `Temp Std` (℃) | `SP RMSE` (℃) | `880~930℃ 合格率` | `>930℃ 超温` | `<880℃ 欠温` | `15s` 煤量翻转 (/h) | `5s` 煤量翻转 (/h) | `P99` 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev 6h** `Real_History_5s`（现场实测） | `32.55` | `33.30` | `55.1%` | `21.5%` | `23.4%` | `34.3` | — | — |
| **Dev 6h** `M2_15s_N1_0`（15s 无死区屏蔽） | `30.55` | `33.28` | `68.7%` | `23.9%` | `7.4%` | `29.4` | `30.0` | `31.7 ms` |
| **Dev 6h** `M2_15s_N1_45s`（+45s 死区屏蔽） | `30.42` | `33.22` | `69.0%` | `24.0%` | `7.0%` | `29.4` | `29.7` | `31.1 ms` |
| **Dev 6h** `M2_5s_N1_45s`（5s, `du=0.27`） | `30.04` | `32.77` | `70.0%` | `23.5%` | `6.5%` | `28.4` | `30.4` | `72.8 ms` |
| **Dev 6h** **`M2_5s_N1_45s_du030`**（**默认上线**） | **`29.15`** | **`31.62`** | **`71.3%`** | **`22.5%`** | **`6.2%`** | **`27.7`** | **`29.4`** | `76.0 ms` |
| **Blind 6h** `Real_History_5s`（现场实测） | `41.27` | `43.79` | `40.7%` | `39.9%` | `19.4%` | `71.0` | — | — |
| **Blind 6h** `M2_15s_N1_0`（15s 无死区屏蔽） | `37.38` | `39.61` | `44.8%` | `37.4%` | `17.8%` | `28.2` | `28.5` | `41.1 ms` |
| **Blind 6h** `M2_15s_N1_45s`（+45s 死区屏蔽） | `37.34` | `39.67` | `45.0%` | `37.6%` | `17.5%` | `28.2` | `28.2` | `42.5 ms` |
| **Blind 6h** `M2_5s_N1_45s`（5s, `du=0.27`） | `37.01` | `39.49` | `46.8%` | `37.6%` | `15.6%` | `24.7` | `28.5` | `82.2 ms` |
| **Blind 6h** **`M2_5s_N1_45s_du030`**（**默认上线**） | **`36.15`** | **`38.65`** | **`49.1%`** | **`36.9%`** | **`14.0%`** | **`23.5`** | **`25.9`** | `84.5 ms` |

![Dev 6h 5s vs 15s 闭环对比](./eval_results_v3_5s/dev_volatile_6h_5s_vs_15s.png)

![Blind 6h 5s vs 15s 闭环对比](./eval_results_v3_5s/blind_volatile_6h_5s_vs_15s.png)

> **关键发现**：
> 1. **`5s` 提频 + `N1=45s` + `SLSQP` 全面突破**：对比 `15s` V2 基线，Dev 6h `Temp Std` 再降 `-1.40℃`（至 `29.15℃`）、合格率升至 **`71.3%`**；Blind 6h `Temp Std` 再降 `-1.23℃`（至 **`36.15℃`**，较现场实测直降 **`-5.12℃`**）、合格率跃升 `+4.3%` 至 **`49.1%`**、`<880℃` 欠温压至 **`14.0%`**；
> 2. **`SLSQP` 严格硬约束消除撞墙伪抖动**：在 Blind 6h 频繁撞上下限的极端段上，将 `L-BFGS-B + 外点罚` 替换为 `SLSQP` 严格线性硬约束后，`5s` 煤量翻转次数从 `36.2/h` 骤降至 **`25.9/h`（下降 28.5%）**，单步 `P99` 耗时从 `125.2 ms` 降至 **`84.5 ms`（下降 32.5%）**。

---

## 四、极简 HTTP 预测+控制子服务部署与接入指南

### 4.1 后台自动取数与抗野值保护机制

实现位于 [iot_buffer.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/iot_buffer.py)：
1. **秒级冷启动回填（InfluxDB）**：服务启动时，按 `device_data_numeric → iot_data → data` 表优先级执行 `SELECT mean("tagValue") ... GROUP BY TIME(5s) fill(previous) TZ('Asia/Shanghai')`，拉取过去 60 分钟（**720 步 × 5s**）细粒度数据直接填满滑动缓冲，无需等待 1 小时预热。
   - 密码安全机制：YAML 中不存放明文密码，优先读取环境变量 `INFLUX_PASSWORD`，未设置时自动回退尝试读取 `~/.gemini/config/skills/iiot-platform/subsidiary_influxdb_config.local.yaml`。
2. **后台 5s 实时批量轮询与即时入队（IIoT）**：守护线程每 `5s` 调用一次 `POST http://192.168.172.222/iot/api/measure-point/read/latest`（单次 HTTP 请求批量读取全部 20 个测点，免 Token），**清洗后立即入队（零整步积攒延迟）**；推理时以当前最新 5s 采样为末端按步长 3 等距切出严格 240 步 × 15s 序列，与 V9 训练口径（`iloc[::3]`）100% 物理同构。
3. **三道零延迟抗野值屏障**：
   - **Hampel 条件 3 拍中位防尖峰**：正常温变（`≤10℃/5s`）直通零相位延迟；一旦单拍出现热电偶尖峰毛刺（如突跳 1500℃），立即用近 3 拍中位数 100% 剔除；
   - **主温度单步突变钳位**：连续多拍突跳仍超阈值时，强制限制单拍 `5s` 最大变化 `±10℃`；
   - **缺值沿用（Hold-Last）与断偶免疫**：次要测点偶发通讯抖动自动沿用上一拍有效值；阶梯炉 7 支高温热电偶（`t1, t5~t10`）由 V9 内部的 `aggregate_healthy_ladder_temps` 自动剔除烧穿/卡死测点。

### 4.2 配置文件与测点核对

配置文件位于 [service_config.yaml](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config.yaml)，核心配置分四块：
- `service`：监听地址/端口（默认 `0.0.0.0:8090`）、推理设备（默认 `cpu`，端到端 ~5ms）、`best.pt` 路径、采样周期（`5s/15s/240`）、陈旧告警阈值（`60s`）；
- `model_meta`：与 V9 锁模权重严格绑定的归一化常量（零 CSV 依赖，禁止随意修改）；
- `iiot` & `tags`：兴业子公司 IIoT 与 InfluxDB 地址及 20 个 DCS 测点映射表；
- `default_mpc`：`M2_Robust_IMC_V2` 默认权重与边界。

> **现场上线前必查点**：[service_config.yaml#L60-L62](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config.yaml#L60-L62) 中 `APC_WMC_SP.VALUE`、`APC_WMC_MVL.VALUE`、`APC_WMC_MVH.VALUE` 的 `node` 默认设为 `DCS`。若现场这 3 个点挂在 `APC` 或其他节点名下，修改对应 `node` 字段，或每次调用 `/v1/control` 时由 APC 平台直接通过 `sp / mv_low / mv_high` 参数传入（**请求传参优先级最高**）。

### 4.3 启动与测试命令

```bash
# 1. 运行全量单元测试（预测模型 16 + 控制器 17 + HTTP 子服务 3 = 共 36 项）
python3 -m pytest -v controller/test_controller.py controller/test_service.py model_1116/test_control_forecast.py

# 2. 启动 HTTP 预测 + 控制子服务（可选设置 INFLUX_PASSWORD 以启用 60min 冷启动回填）
export INFLUX_PASSWORD="your_influx_password"
python3 controller/service.py --config controller/service_config.yaml --port 8090

# 如内网暂不连接 InfluxDB，可加 --no-backfill 仅靠实时采集蓄满
python3 controller/service.py --config controller/service_config.yaml --port 8090 --no-backfill

# 3. 复现 6h Dev/Blind 闭环仿真与 14 组失配评测（推荐在 sa-208 上执行）
python3 controller/eval_closed_loop.py \
  --csv /opt/wwl_temp/fjl_temp_rl/fjl_5s_all.csv \
  --ckpt model_1116/sa208_control_forecast_v9/best.pt \
  --out-dir controller/eval_results_v2
```

---

## 五、HTTP API 接口规范

### 5.1 `GET /health` —— 健康探活与预热状态

```bash
curl -s http://127.0.0.1:8090/health
```

返回示例：
```json
{
  "status": "ok",
  "model_version": "V9_smooth_M2_Robust_IMC_V2",
  "device": "cpu",
  "ready": true,
  "buffer_len": 240,
  "required_len": 240,
  "data_age_s": 3.12,
  "poll_ok_count": 482,
  "poll_err_count": 0,
  "last_error": null
}
```

### 5.2 `GET /v1/buffer/latest` —— 实时点位联调核对

用于现场上线前只读核对 20 个测点的实时采集与清洗结果是否与 DCS 画面一致：

```bash
curl -s http://127.0.0.1:8090/v1/buffer/latest
```

### 5.3 `POST /v1/control` —— 执行一次预测与前瞻控制求解

#### 入参规格（[ControlRequest](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service.py#L63-L79)）

全部字段**均为可选**，甚至可传空体 `{}` 或不传 Body。参数生效优先级：**本次请求传入 > IoT 实时读取点位 > `service_config.yaml` 默认值**。

| 字段 | 类型 | 单位 | 默认 / 回退来源 | 说明 |
|---|---|---|---|---|
| `mv_low` | `float \| null` | `t/h` | IoT `APC_WMC_MVL` → `2.0` | 尾煤下限（SLSQP 全时域严格硬约束） |
| `mv_high` | `float \| null` | `t/h` | IoT `APC_WMC_MVH` → `24.0` | 尾煤上限（SLSQP 全时域严格硬约束） |
| `dmv_max` | `float \| null` | `t/h` | `0.30`（必须 `> 0`） | 单控制拍 (`5s`) 最大允许变化幅值 `\|dmv\|` 上限（等效 15s ~0.90 t/h） |
| `temp_low` | `float \| null` | `℃` | `880.0` | 分解炉温度安全下边际（越界重罚防欠温/灭火） |
| `temp_high` | `float \| null` | `℃` | `930.0` | 分解炉温度安全上边际 |
| `sp` | `float \| null` | `℃` | IoT `APC_WMC_SP` → `900.0` | 分解炉温度设定值 SP |
| `mv_current` | `float \| null` | `t/h` | 队列最新 `feed_actual` | 可选：指定本拍增量起点基准煤量（如 APC 内部当前给定） |
| `w_low` | `float \| null` | — | `12.0` | 欠温越界惩罚权重（可选热调） |
| `w_high` | `float \| null` | — | `8.0` | 超温越界惩罚权重（可选热调） |
| `w_move` | `float \| null` | — | `220.0` | 煤量增量阻尼权重 R（15s 基准标定，5s 自动按 $r^2$ 尺度换算） |
| `dmv_deadband` | `float \| null` | `t/h` | `0.01` | 安全走廊核心区单拍 (`5s`) 防抖死区（可选热调） |
| `pred_start_s` | `float \| null` | `s` | `45.0` | DMC 最小预测时域死区屏蔽秒数 $N_1$（屏蔽前 45s 不可控死区） |
| `reset_state` | `bool` | — | `false` | 现场从“手动切自动”首拍建议置 `true`，清空 IMC 滤波与热启动缓存实现无扰切入 |

#### 调用示例

```bash
curl -s -X POST http://127.0.0.1:8090/v1/control \
  -H "Content-Type: application/json" \
  -d '{
    "mv_low": 4.0,
    "mv_high": 18.0,
    "dmv_max": 0.6,
    "temp_low": 880.0,
    "temp_high": 930.0,
    "sp": 900.0,
    "reset_state": false
  }'
```

#### 正常响应示例（HTTP `200`）

```json
{
  "ok": true,
  "ready": true,
  "stale_warning": false,
  "mv_current": 10.5,
  "mv_target": 10.1245,
  "dmv": -0.3755,
  "applied_config": {
    "mv_low": 4.0,
    "mv_high": 18.0,
    "dmv_max": 0.6,
    "temp_low": 880.0,
    "temp_high": 930.0,
    "sp": 900.0
  },
  "forecast": {
    "horizon_seconds": [15, 30, "...", 900],
    "temp_pred_c": [918.4, 919.1, "... (共60步)"],
    "temp_q10_c": [909.2, 908.5, "... (共60步)"],
    "temp_q90_c": [927.8, 929.4, "... (共60步)"],
    "scenarios_summary": [
      {"id": 0, "prob": 0.2814, "max_c": 938.2, "min_c": 904.1},
      {"id": 1, "prob": 0.2105, "max_c": 925.6, "min_c": 891.0},
      {"id": 2, "prob": 0.1932, "max_c": 946.5, "min_c": 910.4},
      {"id": 3, "prob": 0.1780, "max_c": 916.2, "min_c": 878.9},
      {"id": 4, "prob": 0.1369, "max_c": 929.4, "min_c": 896.8}
    ]
  },
  "diagnostics": {
    "current_temp_c": 918.2,
    "sp_c": 900.0,
    "max_free_risk_c": 952.8,
    "min_free_risk_c": 884.1,
    "healthy_ladder_count": 7,
    "buffer_len": 240,
    "data_age_s": 2.41,
    "infer_ms": 3.85,
    "qp_ms": 0.92,
    "total_ms": 5.14
  }
}
```

#### 异常与保护状态码约定

| 场景 | HTTP 状态码 | 行为与 APC 平台建议动作 |
|---|---|---|
| 队列未蓄满 240 步（预热中） | `200`（`ok: false, ready: false`） | 不出控；APC 平台维持旧控制器运行，待 `ready == true` 后再切入 |
| 数据超时（`data_age_s > 60s`） | `200`（`stale_warning: true`） | 提示 IIoT 采数中断，APC 平台可据此触发告警或无扰切回旧控 |
| `mv_low > mv_high` / `temp_low >= temp_high` / 非法 JSON | `400` | 返回明确中文错误 `detail`，APC 保持原输出 |
| 参数类型或范围非法（如 `dmv_max <= 0`） | `422` | Pydantic 校验拦截，返回字段级错误明细 |

---

## 六、现场投运与在线调参速查表

| 现场需求 / 观察现象 | 建议调整参数 | 调整方向与物理效果 |
|---|---|---|
| **初期影子/试投运想偏保守** | `dmv_max`、`w_move` | 先收紧 `dmv_max = 0.35 ~ 0.50`、提高 `w_move = 300 ~ 400`，观察 24 小时后再放开至 `0.60 ~ 0.80` |
| **替代燃料热值骤降，想更死守欠温底线** | `temp_low`、`w_low` | 抬高 `temp_low`（如 `885℃`）或加大 `w_low`（如 `16.0 ~ 20.0`），更早触发欠温防线补煤 |
| **平稳工况仍觉得给煤机动作偏多** | `dmv_deadband`、`w_move` | 适当放大 `dmv_deadband = 0.05 ~ 0.08`，并调高 `w_move` |
| **APC 手动切自动 / 长时间停窑复产** | `reset_state` | 首拍传 `"reset_state": true`，清零 IMC 滤波与热启动记忆，杜绝历史残余偏差引发切入跳变 |
| **阶梯炉频繁换偶/断偶** | 无需人工干预 | 内置 `aggregate_healthy_ladder_temps` 自动剔除异常测点，通过 `diagnostics.healthy_ladder_count` 监控剩余健康支数 |
