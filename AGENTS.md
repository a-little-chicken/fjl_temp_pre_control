# 项目定位与目标

本项目为**面向水泥窑多子公司、多窑线的分解炉尾煤预测与控制标准化部署平台**。在替代燃料热值波动与阶梯炉放热不稳定的工况下，系统通过物理驱动的多情景轨迹预测模型与 5s 高频多速率鲁棒 MPC，预估未来 15 分钟分解炉出口温度演变，并提前平滑调节尾煤动作，使分解炉温度稳定运行在工艺安全走廊内。

- **标准输入输出规格**：
  - 采集与特征输入：后台 5s 实时批量采集（启动时从 InfluxDB 秒级回填），维护过去 **60 分钟**（`720 步 × 5s`，推理时锚定最新拍等距切出 `240 步 × 15s`）的分解炉出口温度、尾煤设定/反馈、替代燃料、外生工况测点及可选氧量（`C1_O2` / `decomp_o2`）；
  - 预测与控制输出：输出未来 **15 分钟**（`60 步 × 15s` / 5s 展开 `180 步`）的 `K=5` 多情景概率温度轨迹、分位数风险带与状态自适应双燃料阶跃响应，经 5s 滚动时域 SLSQP 鲁棒 MPC 计算本拍目标煤量 `mv_target` 与单步增量 `dmv`，作为轻量级 HTTP 计算子服务对接现场既有 APC 平台（对 IoT 严格只读不写点）。

---

# 用户背景与核心诉求

- **身份与能力背景**：水泥厂智能化工程师，熟悉现场工艺与 APC/DMC 控制逻辑，但缺乏深度学习算法工程开发经验，直接阅读深度学习代码较为吃力。
- **核心学习诉求**：每次解释算法、指标、Loss、训练流程或方案设计时，必须讲清**严格的技术实现原理**（数学公式 + 控制论/热工物理机理），不要停留在表面“大白话”。
- **代码可读性诉求**：逐个类与函数写清中文 docstring 与行内注释，关键计算逻辑必须附带 `# 公式: ...` 备注，标明张量维度与物理单位。

---

# 标准化生产技术栈与权威 SOP 路由

## 1. 默认生产技术栈（V10.1 + 5s 多速率鲁棒 MPC）

- **预测模型（不再回退至 686K Transformer）**：[model_1116/v10_compact_forecaster.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/v10_compact_forecaster.py)（`CompactTCNScenarioForecaster`，`~73K` 参数，`~509 KB` 权重）：
  - **二阶 Erlang 双燃料状态自适应物理核**：尾煤（MV）与替代燃料（DV）同源 `120 步 × 15s`（30min）无截断物理核，前后端 100% 物理一致；
  - **原生支持「有 O2 / 无 O2」双模式**（`--o2-mode auto|on|off`）：有表厂（`73,072` 参数）自动启用温度 + 氧量燃烧动力学与单标量爆燃前馈；无表厂（`72,351` 参数）自动切为纯温度 Arrhenius 动力学且零 O2 参数泄露；
  - **轻量因果 TCN + 10 维光滑基 `K=5` 多情景**：从函数空间根除 `30s/60s` 高频锯齿，支持反事实自由演进直训（Energy Score）与可选全自动闭环正则。
- **控制器**：[controller/mpc_controller.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/mpc_controller.py)（5s 多速率 Move Blocking + DMC 死区屏蔽 $N_1$ + 双侧 Huber 非对称走廊 + SLSQP 严格硬约束 + 自适应创新门限 IMC + 动态矩阵自适应阻尼 `adapt_move_damping: true`）。
- **在线 HTTP 子服务与看板**：[controller/service.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service.py)、[controller/iot_buffer.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/iot_buffer.py)、[controller/dashboard.html](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/dashboard.html)（`model_arch: "v10_compact"` 自动从 `best.pt["config"]` 还原物理核、`use_o2_sensor` 与 MPC 参考锚点；支持 `/v1/step-response` 在线热调阶跃核并持久化 YAML；默认单线程 CPU 推理防 OpenMP 争抢）。

## 2. 端到端交付与运维唯一权威 SOP

凡涉及**新子公司接入、测点核对、数据拉取与质检、双燃料阶跃辨识、模型训练与调参、五维验收汇报、零停机部署与回滚、线上漂移监测与定期滚动重训**，必须先阅读并严格遵循项目内置 Skill：

- 权威总手册：[fjl-calciner-mlops/SKILL.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/SKILL.md)
- 配套专题参考文档：
  - Stage 1 测点与质检：[subsidiary_onboarding_checklist.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/references/subsidiary_onboarding_checklist.md)、[dataset_curation_standard.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/references/dataset_curation_standard.md)
  - Stage 2 阶跃响应辨识：[step_response_identification.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/references/step_response_identification.md)
  - Stage 3 训练与调参：[tuning_and_reporting_playbook.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/references/tuning_and_reporting_playbook.md)
  - Stage 4 五维硬门槛验收：[verification_gates_and_metrics.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/references/verification_gates_and_metrics.md)
  - Stage 5 部署与 10 秒回滚：[production_deploy_runbook.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/references/production_deploy_runbook.md)
  - Stage 6 定期增量重训：[periodic_retraining_runbook.md](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/.agents/skills/fjl-calciner-mlops/references/periodic_retraining_runbook.md)
- **双源查点与拉数分工**：优先用 `hongshi-cement` MCP 查产线拓扑、Wiki 点表与已核实核心测点，用 `iiot-platform` 补齐定制/控制点位并读取 InfluxDB 路由配置，由 [scripts/pull_and_curate_5s.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/scripts/pull_and_curate_5s.py) 直连子公司 InfluxDB 执行 7 天分块 5s 拉数与质检（严禁通过 MCP 串行翻页拉全年百万行 5s 数据）。

---

# 基础设施与多厂交付台账

## 1. 算力与部署基础设施规范

- **统一 GPU 训练算力机（`sa-208`）**：主地址 `sa@192.168.173.208`（Tailscale 备选 `sa@100.80.232.116` / `sa@100.64.0.11`）。简单单测、验收绘报告与轻量分析在本地 CPU 执行；重度 GPU 训练与海量 5s 宽表合并统一在 `sa-208` 执行（数据与训练产出规范路径：`/opt/wwl_temp/<site>_fjl/`，V10.1 代码工作区：`/opt/wwl_temp/fjl_v10_compact/`）。
- **现场 RTO 统一部署约定**：
  - 安装根目录：`/opt/fjl_pre_controller/`（含 `venv/`、`controller/`、`model_1116/`、`logs/`）；
  - 进程托管：`supervisord` 服务名 `fjl_pre_controller`，默认监听 `:8091`，通过环境变量 `INFLUX_PASSWORD` 注入 InfluxDB 密码（严禁在仓库明文存放）；
  - APC 侧标准校验节点：[controller/script_file_fjl_control.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/script_file_fjl_control.py)（通讯异常或校验失败时毫秒级无扰切回旧控）。

## 2. 已接入子公司配置注册表

各子公司的具体位号、IIoT/InfluxDB 地址、物理核与 MPC 阻尼均**唯一收敛在对应配置文件与点表中**，禁止在通用代码中硬编码单厂参数：

| 子公司 | 模型版本 | O2 模式 | 尾煤秤 / 限幅口径 | 尾煤核 $(K_u / \tau_{u0} / \theta_{u0})$ | 配置文件 / 点表 | 现场部署与状态 |
|---|---|---|---|---|---|---|
| **兴业** | `V10.1 Full (73K)` | `on` (`C1_O2`) | 单秤 (`scale=1.0`) | `15.0 / 200s / 30s` | [service_config.yaml](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config.yaml) | 已上线 RTO (`root@192.168.172.224:8091`) |
| **永州** | `V10.1 Full (72K)` | `off`（纯温度） | 双秤求和 / 总量限幅 (`1.0`) | `6.7 / 310s / 60s` | [service_config_yz.yaml](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config_yz.yaml) / [yongzhou_tags.csv](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/yongzhou_tags.csv) | 已锁模 (`yz_v10_1_full_k67_20261207`) 并完成配置 |
| **鹰鹏** | `V9 Full (26ch)` | `off`（无气体） | 双秤 / 单秤限幅 (`scale=2.0`) | `8.0 / 280s / 45s` | [service_config_yp.yaml](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/service_config_yp.yaml) | 已上线 RTO (`root@192.168.165.16:8091`)，后续可按 SOP 升级 V10.1 |
| **宜春** | 待建模 | 待定（`C1_O2` 可用） | 单秤 | 待辨识 | [yichun_tags.csv](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/yichun_tags.csv) | 已完成测点梳理与质量体检 |

---

# 通用工艺物理机理与标准测点 Schema

## 1. 平台标准逻辑字段 Schema

所有子公司经 `<site>_tags.csv` 与 `scripts/pull_and_curate_5s.py` 清洗对齐后，统一进入以下标准 5s 宽表字段（具体 DCS 位号与 `nodeCode` 查各厂配置）：

| 标准逻辑字段 | 工艺含义 | 角色 | 标准单位 | 多厂适配说明 |
|---|---|---|---|---|
| `decompose_temp` | 分解炉出口温度 | 核心被控量 (CV) | ℃ | 开窑判据核心测点 |
| `feed_set` | 尾煤给定 / 历史控制器输出 | 操纵量 (MV) | t/h | 双秤厂配置 `feed_set_1 + feed_set_2` 自动求和 |
| `feed_actual` | 尾煤实际流量反馈 | 物理核驱动输入 | t/h | 双秤厂配置 `feed_actual_1 + feed_actual_2` 自动求和；注意 `nodeCode` 常为计量节点 |
| `alt_fuel` | 替代燃料实际流量 | 可测强扰动 (DV) | t/h | 无替代燃料厂传 `--af-gain-scale 0.0` 自动屏蔽 |
| `c1_o2` / `decomp_o2` | C1 出口 / 分解炉出口氧量 | 可选燃烧态协变量 | % | 有表厂启用抗反吹清洗与爆燃前馈；无表或坏表厂 `--o2-mode off` 零泄露隔离 |
| `decompose_press` | 分解炉出口压力 | 外生协变量 | Pa | 统一换算为 `Pa`（`kPa` 乘 `1000`） |
| `c5b_valve` | C5B 分料阀给定/反馈 | 外生协变量 | % | 核实该厂是给定还是仅反馈 |
| `sat_temp` | 二次风温（窑头罩温度） | 外生协变量 + 开窑判据 | ℃ | 与 `decompose_temp` 共同界定开窑态 |
| `kiln_current` | 窑主电机电流 | 外生协变量 | A | 双驱动厂须确认总电流口径避免与单台混用 |
| `kiln_feed` | 入窑生料投料量 | 热平衡与规模先验 | t/h | 用于热平衡回归与 $K_u$ 跨规模能量守恒初估 |
| `ladder_pressure` | 阶梯炉顶部负压 | 外生协变量 | Pa | 统一换算为 `Pa` |
| `ladder_t1~t10` | 阶梯炉高温区热电偶 | 外生协变量（健康聚合） | ℃ | 仅纳入高温区健康偶；烧穿/冻结偶须标为禁用，低温层改名 `ladder_cold_*` |
| `decompose_temp_sp` | 分解炉温度设定值 | 闭环/MPC 参考 | ℃ | 线上优先取 `/v1/control` 入参，缺省取 IoT/YAML |
| `wmc_low_limit` / `wmc_high_limit` | 尾煤 APC 下限 / 上限 | 动态硬约束 | t/h | 单秤限幅厂须配 `mv_limit_scale: 2.0`，总量限幅厂保持 `1.0` |
| `wmc_auto_switch` | 尾煤投运开关 | 全自动掩码 | 0/1 | 存在过渡小数时统一按 `>= 0.5` 判自动 |

## 2. 水泥窑通用物理与工艺先验

- **开窑筛选条件**：`decompose_temp > 800℃ AND sat_temp > 800℃`，不满足筛选条件的停窑/烘窑数据不纳入训练。
- **15~30 分钟周期波动机理**：替代燃料破碎均化不足、热值大幅波动及阶梯炉燃尽起伏，会在分解炉出口引入显著的 15~30 分钟低频热负荷周期波动，是前瞻预测与抑振控制的核心立足点。
- **分料阀热量分配机理**：分料阀调整生料粉在“直入分解炉”与“经阶梯炉再入分解炉”间的分流比例；其本身不额外提供冷热量，仅起热量分配作用（开大通常对分解炉温度呈负向、关小对阶梯炉温度呈负向）。
- **阶梯炉热电偶易烧穿**：高温热电偶存在量程封顶、漂移与频繁烧穿更换现象，模型与数据层必须采用抗断偶健康聚合，严禁单点硬依赖。
- **跨规模窑型物理核差异**：不同日产规模（2500 / 5000 / 10000 t/d）、煤种与阶梯炉配置下，尾煤增益 $K_u$ 与投料量近似成反比（$K_{u,\text{est}} \approx 15.0 \times 400 / \overline{F}_{\text{kiln}}$），时间常数 $\tau_{u0}$ 与纯滞后 $\theta_{u0}$ 差异可达 2~3 倍，必须逐厂辨识。

---

# 标准化部署与多厂开发红线（Guardrails）

1. **首次点位必须过人机确认闸门**：严禁猜点或默认取搜索第一条；凡存在多候选相关性 `< 0.99`、双秤合并、单/总量限幅倍率、单位换算、烧穿热偶或坏氧表，必须先与现场/用户定稿 `<site>_tags.csv` 再拉数。
2. **严禁跨厂硬套物理核与 MPC 阻尼**：严禁把兴业默认物理核（`15/200s/30s`）与阻尼（`w_move=75, w_accel=8`）照搬至新厂；必须先运行 [model_1116/identify_plant_step_response.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/identify_plant_step_response.py) 四路综合辨识并确认，新厂 MPC 基础阻尼须按优化窗动态矩阵能量比 $\rho = \|A_{\text{site}}\|_Q^2 / \|A_{\text{兴业}}\|_Q^2$ 换算（温和积极档 $w_{\text{move}} \approx 2 \times 75 \rho,\ w_{\text{accel}} \approx 2 \times 8 \rho$）。
3. **严禁单用 SP 阶跃 IV 拍板 $K_u$**：操作员常在炉温高时降 SP、低时升 SP（负内生相关），单路 SP 阶跃 IV 会将 $K_u$ 虚抬 2~2.5 倍并破坏前端扰动剥离；必须结合热力学先验、手动开环阶跃与剥离平滑度扫描四路交叉定标。
4. **五维硬门槛一票否决 + 零停机上线纪律**：任何模型上线前必须运行 [controller/eval_v10_acceptance.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/controller/eval_v10_acceptance.py) 与全量 `pytest` 通过五维验收；生产更新严禁跳过远端 `backup_<YYYYMMDD>` 与生产 venv `DRY_RUN_OK` 干跑。
5. **仓库清洁与安全红线**：严禁将明文密码、大体积 `.pt` 权重与原始 5s CSV 提交至 `git`；仅提交代码、YAML/CSV 配置、Skill 文档与轻量验收报告（`.json / .csv / .png / .md`）。

---

# 交互与开发规范

## 1. 通用工作流程（PDCA 与工程纪律）

- **中文交互**：所有对话、代码注释、文档报告与配图均使用中文；完成报告或可视化文件后，必须明确提示报告文件路径并附上可点击链接。
- **工程整洁**：尽量在既有文件中修改重构，保持条理清晰，本项目相关文件统一留存在本仓库目录内（避免在根目录或临时目录散落脚本）。
- **计划书粒度**：生成的计划书必须足够详细（精确到文件路径、函数签名、数学公式与验证标准），确保由高级模型制定计划、低级模型直接按计划实现开发。
- **PDCA 闭环迭代**：严格按照「Plan（规划）→ Do（开发）→ Check（验证与肉眼/指标评估）→ Act（总结问题与重新规划）」推进工作，每轮有效迭代提交一次 `git`。
- **思考视角**：坚持从**第一性原理**（热力学能量守恒、传热滞后、控制论反馈与因果辨识）和**全局视角**出发分析问题。

## 2. 技术论述粒度与结构规范（解释原理/指标/Loss/训练流程/物理结论时必须严格执行）

凡涉及解释模型结构、信号变换、物理建模、指标结论、Loss 设计或训练流程时，**禁止只谈抽象概念、大段纯文字堆砌或仅丢出统计数字（如单纯罗列 ACF/RMSE）**，必须按以下五段式结构展开：

1. **① 一句话定义 + 代码锚定**：
   - 先用现场工艺与控制语言给出一句话精准定义（说清物理含义，例如“假设尾煤不动时，外部热源会把温度推高多少℃”）；
   - 必须附上对应的精确文件路径、类名/函数名与行号链接（例如 `model_1116/v10_compact_forecaster.py`、`controller/mpc_controller.py` 或历史参考 `model_1116/exp_route_a_disturb_observer.py#L60-L133`），做到言之有物。
2. **② 完整模型规格（数学公式 + 离散实现 + 物理/控制机理）**：
   - 不能笼统说“做了 FOPDT 滤波”或“用了物理模型”，必须同时给出：**连续时间传递函数/微分方程**、**当前采样周期（15s / 5s）下的离散递推或卷积公式**（变量符号与代码一致）、以及每个关键参数（$K, \tau, \theta$ 等）的**具体数值与工艺来源**；
   - 若存在“固定物理先验”与“可学习自适应模块”并存，必须明确划清二者的职责边界，并从热工传热或控制论（如闭环负反馈、内生性混杂、杜哈梅线性叠加卷积、时滞惯性）解释“**为什么这样设计**”。
3. **③ 真实工况多子图联动示例（Show, Don't Just Tell）**：
   - 凡涉及信号剥离、滤波变换、滞后超前、闭环耦合或重大物理结论，**优先截取一段典型真实运行数据（如 2~3 小时全自动大幅波动段）绘制共享时间轴的多层联动曲线**（原始测点 → 控制动作 → 中间物理量 → 变换结果同图叠加）；
   - 在正文中逐层指认图上可见的具体现象与时间点（如具体波峰提前分钟数、反相拉扯关系），让结论“肉眼可见”。
4. **④ 对比拆解 + 假设检验与反面后果**：
   - 遇到易混淆概念（如 `cl_w_rmse` vs `free_w_rmse` vs `map_scenario_rmse_c`、有 O2 vs 无 O2 模式、原始温度 vs 纯热扰动）时，优先用 **Markdown 对比表**列清「计算方式或输入差异 / 冻结与更新对象 / 物理含义与局限」；
   - 用**假设检验视角**把结论讲透（例如：“如果周期是旧控制器自激产生的，剥离后曲线应当变平；但实测反而露出饱满波峰，从而证伪自激假说”），并明确说明“**如果不这样做会产生什么后果**”。
5. **⑤ 实测数值与控制落脚点**：
   - 结合当前项目的实测数据、样本案例或参数量级说明实际工程效果（如峰谷幅值、相关性、误差变化、提前预警时间、物理边界是否撞墙）；
   - 最终必须落脚到**对未来在线尾煤控制器（DMC/MPC）的实际影响**（例如“替换旧控制器后规律是否依然成立”“能提前几分钟给出前馈预警”）。
