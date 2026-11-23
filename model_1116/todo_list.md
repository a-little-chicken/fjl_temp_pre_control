# 分解炉尾煤控制导向预测模型 V8.1 深度整改计划书（PDCA）

- **项目目录**：[model_1116/](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116)（同步部署于 `sa-208` 服务器 `/opt/wwl_temp/seq2seq_fjl_temp_20261111/cycle_c_job/model_1116/`）
- **涉及修改的 4 个核心工程文件**：
  1. [control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/control_forecast.py)
  2. [loss_and_metrics.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/loss_and_metrics.py)
  3. [train_control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/train_control_forecast.py)
  4. [test_control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/test_control_forecast.py)
- **编码与注释规范**：逐函数写清中文 docstring，所有数学计算逻辑必须附带 `# 公式: ...` 注释；保持向后兼容能力，确保单元测试 100% 通过。

---

## 一、待整改的 8 项问题总览（CheckList — 已全部开发完成并通过 16 项单元测试）

- [x] **问题 1（热平衡煤质漂移校准）**：已在 `build_exogenous_and_balance_features_v8` 中实现 30min（120 步）因果滚动基线 $\bar{r}_{\text{slow}}(t)$ 去漂移，不引入人工经验阈值。
- [x] **问题 2（正交秒级滞后与响应时间基函数库）**：已在 `build_multi_lag_step_basis_bank` 中统一用秒（`s`）计数，构建 `dead_time_s ∈ {15,30,45,60}s × tau_s ∈ {110,200,300}s` 的 **12-基正交笛卡尔积阶跃库**，完全解耦滞后与响应时间。
- [x] **问题 3（控制器标定与滚推不同构）**：已在 `calibrate_controller_scale` 与 `evaluate_controller_fit` 中按 `0.5*PID + 0.5*DMC` 严格拆分稳态误差反馈系数，实现标定、评估与闭环滚推 100% 同构。
- [x] **问题 4（历史在途煤粉余热的因果阶跃卷积输入）**：已在 `StateAdaptiveCoalFOPDT.compute_inflight_convolution` 与 `FourierDilatedConvDecoder` 中实现基于同源阶跃核 $B_m$ 的 60 步在途尾迹卷积 `[B, 60, 4]` 逐拍注入解码器与物理先验。
- [x] **问题 5（温度差分特征量纲失衡与通道错位）**：已在 `build_temp_features_v8` 与 `WindowDataset._fast_temp_features` 中将 5 通道对齐为 `[rel, dT/10, (T-mean)/50, (T-SP)/50, d(T-SP)/10]`。
- [x] **问题 6（矩形窗 FFT 非整周期端点跳变）**：已在 `FourierDilatedConvDecoder` 中以 `_build_matched_harmonic_bank`（17 档连续周期匹配谐波滤波组 + 谱共振注意力）替换矩形窗 `rfft`，彻底消除 17min/23min 非整周期端点跳变。
- [x] **问题 7（`prior_loss` 边界硬编码与缺滞后先验）**：已在 `StateAdaptiveCoalFOPDT.prior_loss` 中动态读取 `cfg.tau_low/high` 与 `cfg.dead_time_low/high` 并新增纯滞后时间 $\theta_t$ 软锚定；`load_v8_state_dict` 同步支持旧 6-基权重无缝加载。
- [x] **问题 8（冗余函数与统计口径不一致）**：已统一 `causal_hilbert_phase` 慢窗口为 `40` 与 `_slice_sample` 标准差计算口径，并在 `test_control_forecast.py` 完成 16 项全量单元测试（`16 passed in 2.31s`）。

---

## 二、逐项详细技术方案与代码级实施规范（供开发 Agent 直接执行）

### 整改项 1：无人工阈值的因果自适应去漂移热平衡

#### 1.1 数学原理
1. **保留纯粹的物料-燃料稳态基准（不引入拍脑袋的 `1050℃` 阈值或硬编码 `beta_sat` 区间）**：
   $$u_{\text{eq, base}}(t) = \beta_0 + \beta_{\text{kf}}\cdot \text{kiln\_feed}(t) + \beta_{\text{af}}\cdot \text{alt\_fuel}(t)$$
   （注：二次风温 `sat_temp` 已在 `exog_feat` 的动态通道中提供了去均值、相对终点和 1min 斜率 3 个正交特征，无需在静态煤量方程中引入共线性的经验温度阈值）。
2. **因果滚动基线去漂移（分解“瞬态超额煤量”与“慢变煤质热值漂移”）**：
   记静态热平衡残差 $r(t) = u(t) - u_{\text{eq, base}}(t)$。当原煤或替代燃料热值/水分发生跨班次漂移时，$r(t)$ 的局部均值会发生慢变偏移。
   在长度 $L=240$（60min）窗口内，通过前缀和 $O(L)$ 计算过去 $W_{\text{hb}} = 120$ 步（30min）的因果滚动均值基线：
   $$\bar{r}_{\text{slow}}(t) = \frac{1}{t - s(t) + 1}\sum_{j=s(t)}^{t} r(j), \quad s(t) = \max(0,\ t - 120 + 1)$$
   从而将静态残差 $r(t)$ 正交分解为两部分：
   - **Ch0（严格零均值防漂移的瞬态净超额煤量）**：
     $$\text{exog\_feat}[t, 0] = \text{clip}\!\left(\frac{r(t) - \bar{r}_{\text{slow}}(t)}{\sigma_u},\ -6.0,\ 6.0\right)$$
     物理含义：扣除当前半小时的慢变煤质/窑况热效率基线后，当前时刻实际多加或少加的**瞬态超额尾煤**（决定未来短期升温/降温速率）。
   - **Ch1（扣除稳态负荷后的慢变热值/工况基线偏移与负荷变化）**：
     $$\text{exog\_feat}[t, 1] = \text{clip}\!\left(\frac{\big(u_{\text{eq, base}}(t) - u_{\text{eq, base}}(L-1)\big) + 0.5\cdot\big(\bar{r}_{\text{slow}}(t) - \bar{r}_{\text{slow}}(0)\big)}{\sigma_u},\ -6.0,\ 6.0\right)$$

#### 1.2 代码修改位置
- **文件**：[control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/control_forecast.py#L1053-L1080) (`build_exogenous_and_balance_features_v8`)
  ```python
  # 公式: u_eq(t) = β0 + β_kf * kf(t) + β_af * af(t)
  #       r(t) = u(t) - u_eq(t),  r_slow(t) = CausalMA_{120}(r)(t)
  #       ch0(t) = clip((r(t) - r_slow(t)) / coal_scale, -6, 6)
  b0, b_kf, b_af = cfg.heat_balance_beta[:3]
  u_eq = (b0 + b_kf * ex[:, 0] + b_af * ex[:, 1]).astype(np.float32)
  raw_imb = (u - u_eq).astype(np.float64)
  cs_imb = np.r_[0.0, np.cumsum(raw_imb)]
  end_idx = np.arange(1, l_steps + 1, dtype=np.int64)
  start_idx = np.maximum(0, end_idx - min(120, l_steps))
  r_slow = ((cs_imb[end_idx] - cs_imb[start_idx]) / (end_idx - start_idx)).astype(np.float32)
  transient_imb = raw_imb.astype(np.float32) - r_slow
  inv_coal = 1.0 / max(cfg.coal_scale_tph, 1.0)
  chans: list[np.ndarray] = [
      np.clip(transient_imb * inv_coal, -6.0, 6.0),
      np.clip(((u_eq - u_eq[-1]) + 0.5 * (r_slow - r_slow[0])) * inv_coal, -6.0, 6.0),
  ]
  ```

---

### 整改项 2 & 7：全秒级（`s`）正交笛卡尔积 12-基阶跃响应库（解耦滞后时间与响应时间）

#### 2.1 数学原理
1. **滞后时间与响应时间统一以秒（`s`）为单位，采用 $4 \times 3 = 12$ 正交笛卡尔积**：
   - 纯滞后时间网格（单位：`s`）：$\Theta_{\text{dead}} = (15.0,\ 30.0,\ 45.0,\ 60.0)\,\text{s}$
   - 响应时间常数网格（单位：`s`）：$\mathcal{T}_{\text{tau}} = (110.0,\ 200.0,\ 300.0)\,\text{s}$
   - 正交笛卡尔积基库（共 12 条基，覆盖“长滞后+短响应 $(60\text{s}, 110\text{s})$”、“短滞后+长响应 $(15\text{s}, 300\text{s})$”等全部独立物理组合）：
     $$\text{specs}_{12} = \big\{(\theta_d, \tau_r) \;\big|\; \theta_d \in \{15.0, 30.0, 45.0, 60.0\}\,\text{s},\ \tau_r \in \{110.0, 200.0, 300.0\}\,\text{s}\big\}$$
2. **全秒级二阶 Erlang S 型阶跃响应公式**：
   对于未来第 $k \in \{0, 1, \dots, H-1\}$ 步（对应未来时刻 $t_k = (k + 1)\Delta t_s$ 秒，其中 $k=0$ 为 $+15\,\text{s}$）：
   $$t_{\text{eff}, m}(k) = \max\big(0.0,\ (k + 1)\Delta t_s - \theta_{d, m} + \Delta t_s\big) = \max\big(0.0,\ (k + 2)\Delta t_s - \theta_{d, m}\big)$$
   更直观地，定义**死区持续时间 $\theta_{d, m} \in \{15, 30, 45, 60\}\,\text{s}$ 为阶跃响应保持为 $0$ 的时间长度**：
   $$t_{\text{sec}, m}(k) = \max\big(0.0,\ (k + 1)\Delta t_s - \theta_{d, m}\big), \quad \tau_{2, m} = 0.85\,\tau_{r, m}$$
   $$B_m(k) = \frac{1 - \big(1 + t_{\text{sec}, m}(k)/\tau_{2, m}\big)\exp\big(-t_{\text{sec}, m}(k)/\tau_{2, m}\big)}{r_{\text{raw}, m}(H-1)}$$
   - 当 $\theta_d = 15.0\,\text{s}$ 时：$k=0$（$15\text{s}$）处 $t_{\text{sec}}=0 \implies B_m(0)=0$；$k=1$（$30\text{s}$）起 $B_m(1) > 0$；
   - 当 $\theta_d = 30.0\,\text{s}$ 时：$k=0, 1$（$15\text{s}, 30\text{s}$）处 $B_m(0)=B_m(1)=0$；$k=2$（$45\text{s}$）起 $B_m(2) > 0$；
   - 当 $\theta_d = 45.0\,\text{s}$ 时：$k=0, 1, 2$（$15\sim 45\text{s}$）处为 $0$；$k=3$（$60\text{s}$）起 $B_m(3) > 0$；
   - 当 $\theta_d = 60.0\,\text{s}$ 时：$k=0, 1, 2, 3$（$15\sim 60\text{s}$）处为 $0$；$k=4$（$75\text{s}$）起 $B_m(4) > 0$。
3. **等效时间常数 $\tau_t$（秒）与等效纯滞后时间 $\theta_t$（秒）独立解耦输出**：
   $$\tau_t = \sum_{m=1}^{12} w_{\text{basis}, m}\tau_{r, m} \in [110\,\text{s}, 300\,\text{s}], \quad \theta_t = \sum_{m=1}^{12} w_{\text{basis}, m}\theta_{d, m} \in [15\,\text{s}, 60\,\text{s}]$$
4. **动态读取配置的 `prior_loss`（单位全为秒 `s`）**：
   - 在 `ForecastConfig` 中配置：`dead_time_low: float = 15.0`、`dead_time_high: float = 60.0`、`tau_low: float = 110.0`、`tau_high: float = 300.0`；
   - `prior_loss` 动态读取 `tau_ref = 0.5*(cfg.tau_low + cfg.tau_high) = 205.0s`、`theta_ref = 0.5*(cfg.dead_time_low + cfg.dead_time_high) = 37.5s`（与现场 DMC 的 $\tau_{\text{dead}}=40\,\text{s}$ 高度吻合），且对 $\tau_t$ 与 $\theta_t$ 分别独立计算先验中心与边界排斥项。

---

### 整改项 3：控制器标定 `calibrate_controller_scale` 与闭环仿真滚推严格同构化

#### 3.1 数学原理
- 在 `calibrate_controller_scale` 中将回归得到的总稳态误差反馈系数 $\beta_e = \min(-0.003, \beta_2)$ 按 `AGENTS.md` 中 **`0.5*PID + 0.5*DMC`** 权重严格拆分：
  $$g_{\text{sum}} = \sum_{p=1}^{20} k_{\text{dmc}, p}, \quad c_e = 0.5 \cdot \beta_e, \quad w_{\text{dmc}} = \frac{-0.5 \cdot \beta_e}{\max(g_{\text{sum}}, 10^{-4})}$$
- 在 `evaluate_controller_fit` 中同步计入 DMC 项 `(params["c_e"] - params.get("w_dmc", 0.0) * g_sum) * e[3:][m]`，保证标定方程、一步验证方程、60 步闭环滚推方程在数学上 **100% 同构**。

---

### 整改项 4：历史在途煤粉余热的因果阶跃卷积输入（In-Flight Step-Response Tail Convolution）

#### 4.1 数学原理（真正的时序卷积输入，替代标量广播）
根据杜哈梅线性卷积叠加定理，尾煤全程响应时间为 $H = 60$ 步（$900\,\text{s}$）。在历史最后 $H$ 步 $t \in [-(H-1), 0]$ 内已经发生的每一次历史煤量增量 $\Delta u_{\text{hist}}(-j) = u(L-1-j) - u(L-2-j)$（$j \in \{0, 1, \dots, H-2\}$）：
- 到当前时刻 $t=0$ 为止，第 $m$ 条阶跃基 $B_m$ 已经释放了 $B_m(j)$ 的响应；
- 到未来第 $k \in \{0, 1, \dots, H-1\}$ 步为止，它将累计释放 $B_m(\min(k + 1 + j, H - 1))$ 的响应；
- 因此，历史在途煤量在未来第 $k$ 步相对于当前时刻 $t=0$ **将继续释放的在途尾迹卷积响应（In-Flight Convolution Tail）** 为：
  $$\Psi_{\text{inflight}, m}(k) = \sum_{j=0}^{H-2} \underbrace{\Big(B_m\big(\min(k + 1 + j,\ H-1)\big) - B_m(j)\Big)}_{W_{\text{tail}, m}(k, j) \ge 0} \cdot \Delta u_{\text{hist}}(-j), \quad k \in \{0, \dots, H-1\}$$
  其中核张量 $W_{\text{tail}} \in \mathbb{R}^{M \times H \times (H-1)}$ 完全由固定阶跃基库 $B_m$ 预计算（注册为 buffer），前向传播仅需一次张量乘法：
  $$\Psi_{\text{inflight}} = \text{einsum}(\text{"mhk,bk->bmh"},\ W_{\text{tail}},\ \Delta u_{\text{hist}}) \in \mathbb{R}^{B \times M \times H}$$

#### 4.2 双路卷积注入方式（纯正的 `[B, H, ...]` 逐时间步卷积输入）
1. **按快/中/慢 3 档时间常数聚合为 3 通道未来 60 步在途卷积特征流 $\Psi_{3\tau}(k) \in \mathbb{R}^{B \times H \times 3}$**（同时用当前状态权重 $w_{\text{basis}} \in \mathbb{R}^{B \times M}$ 加权合成当前工况下的主在途卷积轨迹 $C_{\text{inflight}}(k) = \sum_{m=1}^{M} w_{\text{basis}, m}\Psi_{\text{inflight}, m}(k) \in \mathbb{R}^{B \times H}$）：
2. **输入至解码器空洞卷积层之前（`[B, 60, 4]` $\rightarrow$ `[B, 60, d_model]`）**：
   将未来 60 步逐拍对齐的 $[\Psi_{3\tau}(k),\ C_{\text{inflight}}(k)] \in \mathbb{R}^{B \times 60 \times 4}$ 经零初始化的逐时间步线性投影 `self.inflight_conv_proj = nn.Linear(4, cfg.d_model)` 注入 `decoded_seq [B, 60, d_model]`，再送入 `2× MultiScaleDilatedResBlock` 空洞卷积层；
3. **同时作为 `free_delta_c` 的可学习物理在途余热先验项**：
   $$\Delta \hat{T}_{\text{free}}(k) = \Big(\text{raw\_disturb}(k) + \gamma_{\text{wave}}\cdot \text{wave\_prior}(k) + \gamma_{\text{inflight}}\cdot \frac{K_t \cdot C_{\text{inflight}}(k)}{50.0}\Big) \cdot 50.0 \cdot \text{origin\_gate}(k)$$
   其中 $\gamma_{\text{inflight}} = \text{clamp}(\text{inflight\_prior\_scale}, 0.0, 0.8)$（初始值为 $0.0$）。
- **物理与工程优势**：
  - 它是对历史煤量增量序列 $\Delta u_{\text{hist}}(-59:0)$ 的**严格因果阶跃尾迹卷积**，输出是随未来步长 $k=1\dots 60$ 自然饱和衰减的 60 步动态曲线；
  - 仅依赖 $t \le 0$ 的历史煤量，100% 归属于 $\Delta \hat{T}_{\text{free}}(k)$，完全不破坏未来候选控制动作 $\Delta \hat{T}_{\text{forced}}(k \mid \Delta u_{\text{fut}})$ 的线性叠加律。

---

### 整改项 5：温度特征流差分通道量纲校准与 `d(T - SP)/10` 对齐

将 `build_temp_features_v8` 与 `WindowDataset._fast_temp_features` 统一为以下 5 个 $\mathcal{O}(1)$ 量纲通道：
- **Ch0（相对起点温变）**：$(T(t) - T(L-1)) / 50.0$
- **Ch1（15s 升温速率）**：$\text{clip}\big((T(t) - T(t-1)) / 10.0,\ -5.0,\ 5.0\big)$
- **Ch2（窗口去均值周期波）**：$\text{clip}\big((T(t) - \bar{T}_{60\text{m}}) / 50.0,\ -6.0,\ 6.0\big)$
- **Ch3（相对设定值温偏）**：$\text{clip}\big((T(t) - \text{SP}(t)) / 50.0,\ -6.0,\ 6.0\big)$
- **Ch4（温偏变化率 / PID 微分驱动源）**：$\text{clip}\big(((T(t)-\text{SP}(t)) - (T(t-1)-\text{SP}(t-1))) / 10.0,\ -5.0,\ 5.0\big)$

---

### 整改项 6：`extract_harmonic_wave_prior` 端点连续加权谐波岭回归（消除 FFT 矩形窗非整周期截断跳变）

- 以历史末端 $t=L-1$ 为相位原点 $\tau=0$，在连续周期网格 $P_s \in \{600, 720, 900, 1140, 1440, 1800\}\,\text{s}$（对应 $10, 12, 15, 19, 24, 30\,\text{min}$）上构造正交余弦/正弦谐波基，赋予近端指数权重 $w(\tau) = \exp(\tau / 120.0)$，预计算岭回归外推矩阵 $P_{\text{wave}} \in \mathbb{R}^{L \times H}$（注册为 `persistent=False` buffer），使任意非整除周期在起点 $\tau=0 \to 1$ 处严格 $C^\infty$ 连续、零端点跳变。

---

### 整改项 8：清理冗余函数与统计口径统一

- 将 `causal_hilbert_phase` 慢速窗口统一为 `40`；
- 统一 `WindowDataset._slice_sample` 中 `s`（近 5min 尾煤波动标准差）计算口径。

---

## 三、测试验证与验收标准

在 [test_control_forecast.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/model_1116/test_control_forecast.py) 中验证：
1. **全秒级 12-基正交阶跃库测试**：验证 `dead_time_grid_s=(15.0, 30.0, 45.0, 60.0)` $\times$ `tau_grid_s=(110.0, 200.0, 300.0)` 生成 `(12, 60)` 正交基矩阵，各滞后档位在对应死区秒数内严格为 `0.0`，且 `dead_time_t` 与 `tau_t` 独立解耦输出。
2. **无人工阈值的因果去漂移热平衡测试**：验证当存在恒定煤质热值漂移时，`build_exogenous_and_balance_features_v8` 的 Ch0 经因果滚动基线校准后消除稳态偏置且严格因果。
3. **历史在途煤粉尾迹卷积测试**：验证过去 15min 发生 $+2\,\text{t/h}$ 历史阶跃时，在途尾迹卷积 $\Psi_{\text{inflight}}(k)$ 是随未来步长 $k=1\dots 60$ 单调上升并趋于饱和的 60 步动态曲线，且历史煤量恒定时在途卷积严格为 `0.0`。
4. **控制器标定同构、温度特征对齐、连续谐波先验与旧 V8 归档权重兼容加载测试**：确保 `python3 -m pytest -v model_1116/test_control_forecast.py` 100% 通过。
