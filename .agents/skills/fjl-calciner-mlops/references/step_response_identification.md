# 尾煤与替代燃料阶跃响应获取与辨识手册

V10.1 的前端纯热值剥离、后端在途余热、以及 5s MPC 动态矩阵全部锚定在**双燃料二阶 Erlang 阶跃响应**之上：
$$G_u(s) = \frac{K_u}{(1 + 0.85\,\tau_{u,0}\,s)^2} e^{-\theta_{u,0} s}, \qquad G_{\text{af}}(s) = \frac{K_{\text{af}}}{(1 + 0.85\,\tau_{\text{af},0}\,s)^2} e^{-\theta_{\text{af},0} s}$$
不同规模水泥窑（2500 / 5000 / 10000 t/d）、不同煤种及有无阶梯炉，上述 6 个物理参数差异可达 **2~3 倍**。新子公司在启动模型训练前，必须按本手册逐级获取并锁定双燃料阶跃响应参数，**禁止盲目照搬兴业默认值（`15 / 200 / 30`、`260 / 180`）**。

---

## 一、尾煤阶跃响应 $(K_u,\ \tau_{u,0},\ \theta_{u,0})$ 获取（四级交叉印证）

按因果置信度从高到低依次推进，**至少用两级独立方法交叉印证**后定标：

### Tier 1（首选金标准）：既有 APC/DMC 模型参数 或 现场人工小幅阶跃试验
1. **调阅既有 APC/DMC 项目配置**：优先向现场索取原有 `iapc` / DMC 控制器中「尾煤 → 分解炉出口温度」的辨识传递函数 $(K,\ T,\ \tau)$ 作为第一手强先验（例如兴业原有 DMC 为 $K=20, T=300, \theta=40$，现场综合响应 $K_u \approx 15, \tau_u \approx 200\text{s}, \theta_u \approx 30\text{s}$）。
2. **现场开环小幅阶跃试验**（工况平稳时做 2~3 组即可，耗时 <1 小时）：
   - 尾煤切手动，保持投料量、替代燃料与分料阀平稳，施加 `±0.5 ~ ±1.0 t/h` 阶跃并维持 `15~20 min`；
   - 直接读取：温度开始明显拐头时刻 = 纯滞后 $\theta_{u,0}$；达到稳态温升 $63\%$ / $95\%$ 的时间折算二阶时间常数 $\tau_{u,0}$；稳态温变比值 $\Delta T_\infty / \Delta u = K_u$。
3. **双煤秤手动秤天然开环事件（鹰鹏实测范式）**：若该厂存在「1# 自动秤 + 2# 手动秤」，历史数据中操作员调节手动秤时的煤量阶跃**天然无闭环反馈混杂**，可直接无偏拟合 $(K_u, \tau_{u,0}, \theta_{u,0})$（鹰鹏即据此锁定 `K=8.0, tau=280s, dead=45s`）。

### Tier 2：历史数据因果辨识（手动段开环阶跃 + 全自动段外生 SP 阶跃工具变量）
若现场暂无法做开环试验，直接从已清洗的 5s 宽表 `<site>_5s_all.csv` 做两路离线辨识：

1. **① 历史手动段（`wmc_auto_switch < 0.5`）煤量阶跃事件拟合**：
   - 筛选开窑且切手动的连续片段中，满足「事件前 10min 煤量平稳（`std < 0.25 t/h`）、替代燃料未大幅跳变（`|Δaf| < 1.5 t/h`）、1min 内尾煤阶跃 `|Δu| >= 0.8 t/h` 且维持 ≥ 10min」的事件；
   - 对齐事件起点 $t=0$，用二阶 Erlang 曲线最小二乘拟合 $\Delta T(t) / \Delta u$，提取中位 $(K_u, \tau_{u,0}, \theta_{u,0})$。
2. **② 全自动段外生 SP 阶跃 IV/GMM 辨识**（直接复用仓库脚本）：
   ```bash
   python3 model_1116/identify_kinetics_sp_step.py \
     --csv /opt/wwl_temp/<site_dir>/<site>_5s_all.csv \
     --output /opt/wwl_temp/<site_dir>/sp_id_out
   ```
   - 该脚本自动抽取严格外生 `decompose_temp_sp` 阶跃事件，用 `ΔSP` 作为工具变量绕开闭环负反馈混杂，输出：
     - 一阶 FOPDT vs 二阶 Erlang 拟合误差对比（确认阶数）；
     - 高氧高温 vs 低氧低温分组 3m/5m 温升曲线（验证燃烧动力学方向）；
   - **必须规避的闭环陷阱（兴业实测教训）**：全自动段操作员常在炉温偏高时降 SP、偏低时升 SP（`corr(ΔSP, T0) ≈ -0.25`），无约束 GMM-IV 容易把 $K_u$ 和 $\theta_u$ 推撞上限。因此 **严禁盲信无约束 IV 拟合点估计**，必须结合 Tier 3 物理锚定交叉约束！

### Tier 3：第一性原理热力学估算 + 前端剥离残差网格扫描（物理护栏）
1. **按窑规模 / 投料量反比初估 $K_u$ 合理区间**：
   - 5000 t/d 标杆窑（$\overline{F}_{\text{kiln}} \approx 400\text{ t/h}$）：$K_u \approx 12 \sim 16\text{ ℃/(t/h)}$，$\tau_{u,0} \approx 180 \sim 240\text{ s}$，$\theta_{u,0} \approx 25 \sim 45\text{ s}$；
   - 跨规模能量守恒缩放公式：
     $$K_{u,\text{est}} \approx 15.0 \times \frac{400}{\overline{F}_{\text{kiln}}}$$
     （例：2500 t/d 窑 $F\approx 200 \Rightarrow K_u \approx 22\sim 28$；10000 t/d 窑 $F\approx 750 \Rightarrow K_u \approx 7\sim 10$）。
2. **前端剥离残差平滑度扫描（Open-Loop Stripping Scan）**：
   - 在 `Train` 段选取 5~10 段连续 24~72 小时全自动大幅波动段，在物理合理网格 $K_u \in [0.6 K_{\text{est}}, 1.4 K_{\text{est}}]$、$\tau_u \in [140, 320]\text{s}$、$\theta_u \in [15, 60]\text{s}$ 上计算剥离后纯扰动：
     $$d_{\text{cal}}(t) = T(t) - (h_u * u)(t)\cdot K_u - (h_{\text{af}} * u_{\text{af}})(t)\cdot K_{\text{af}}$$
   - 观察指标：正确参数应使 $d_{\text{cal}}$ 的 15m 差分标准差 `15m_diff_std` 最小、高频锯齿最平滑、且与 `u(t)` 的高频瞬时负相关归零（过大的 $K_u$ 会导致“过剥离”，使 $d_{\text{cal}}$ 出现与煤量严格反相的虚假锯齿）。

### Tier 4：现场工艺人工确认闸门
将 Tier 1~3 交叉印证结果整理成一页摘要（含剥离前后对比曲线）与现场工艺工程师确认，最终锁定训练参数：
`--coal-gain <K_u> --coal-tau <tau_u0> --coal-dead <theta_u0>`。

---

## 二、替代燃料阶跃响应 $(K_{\text{af}},\ \tau_{\text{af},0},\ \theta_{\text{af},0})$ 获取（三步联合标定）

> **特例**：若目标厂无替代燃料（`alt_fuel` 全年恒 0 或投运占比 `< 1%`），直接传 `--af-gain-scale 0.0` 自动关闭替代燃料核，跳过本节。

### 第 1 步：稳态热平衡替代率自动定标 $K_{\text{af}}$
- 在 `Train` 段开窑数据上拟合稳态热平衡回归（`fit_steady_state_heat_balance()` 已内置）：
  $$u_{\text{coal}} \approx \beta_0 + \beta_1 F_{\text{kiln}} + \beta_2 u_{\text{af}}$$
  其中 $|\beta_2|$ 即物理替代率（1 t/h 替代燃料稳态折合多少 t/h 尾煤，兴业为 `0.675`，鹰鹏为 `0.569`）；
- 由能量守恒，替代燃料稳态增益 $K_{\text{af,ss}} = |\beta_2| \cdot K_u$，短期在途折算增益：
  $$K_{\text{af}} = \text{clip}\!\big(|\beta_2| \cdot K_u \cdot \text{af\_gain\_scale},\; 1.5,\; 0.9 K_u\big)$$
  （`--af-gain-scale` 默认 `0.55`，兼顾皮带秤高频计量噪声与真实断料预警；若已实测出精确短中期增益，也可用 `--af-gain <val>` 显式覆盖）。

### 第 2 步：历史断料 / 突停事件对齐辨识 $\theta_{\text{af},0}$ 与 $\tau_{\text{af},0}$
因为替代燃料皮带秤在平稳期噪声大，**获取 $\theta_{\text{af}}$ 与 $\tau_{\text{af}}$ 最精准的方法是历史突停事件集合对齐**（在 `sa-208` 上运行以下脚本即可完成）：

```bash
python3 -c '
import sys, numpy as np, pandas as pd
from v10_compact_forecaster import _build_fopdt_step_np

csv_path, k_u, tau_u, dead_u = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
df = pd.read_csv(csv_path, usecols=["time","decompose_temp","feed_actual","alt_fuel","sat_temp"]).iloc[::3].reset_index(drop=True)
t = df["decompose_temp"].to_numpy(np.float64)
u = df["feed_actual"].to_numpy(np.float64)
af = df["alt_fuel"].to_numpy(np.float64)
valid = (t > 800) & (df["sat_temp"].to_numpy(np.float64) > 800)

# 1) 检索历史替代燃料突停事件：前 5m 均值 >8 t/h，事件后 2m 内跌至 <1.5 t/h 且维持 >=10m
events = []
i = 120
while i < len(af) - 80:
    if valid[i-40:i+60].all() and np.mean(af[i-20:i]) > 8.0 and np.max(af[i+8:i+48]) < 1.5:
        events.append(i)
        i += 80
    else:
        i += 1
print(f"检出严格替代燃料突停事件数: {len(events)}")
if not events:
    sys.exit(0)

# 2) 用已定标的尾煤二阶 Erlang 核扣除救火加煤贡献，露出纯替代燃料断料降温曲线
_, h_u = _build_fopdt_step_np(120, 15.0, tau_u, dead_u, order=2)
t_u_all = np.convolve(u - u[0], h_u, mode="full")[:len(u)] * k_u
curves = []
for idx in events:
    af_drop = float(np.mean(af[idx-20:idx]) - np.mean(af[idx+8:idx+48]))
    # 扣除尾煤救火温升后的纯断料单位降温曲线 (℃ per 1 t/h af drop)
    dt_pure = ((t[idx:idx+60] - t[idx]) - (t_u_all[idx:idx+60] - t_u_all[idx])) / max(af_drop, 1.0)
    curves.append(dt_pure)
med = np.median(np.vstack(curves), axis=0)

# 3) 网格搜索最优 (af_dead, af_tau, k_af)
best = (1e9, 0, 0, 0)
for d_af in (45, 60, 90, 120, 150, 180, 210, 240):
    for t_af in (160, 200, 240, 260, 300, 360):
        s_af, _ = _build_fopdt_step_np(60, 15.0, t_af, d_af, order=2)
        k_hat = float(np.clip(-np.dot(med, s_af) / max(np.dot(s_af, s_af), 1e-6), 1.0, 20.0))
        rmse = float(np.sqrt(np.mean((med + k_hat * s_af) ** 2)))
        if rmse < best[0]:
            best = (rmse, d_af, t_af, k_hat)
print(f"最优替代燃料二阶核拟合: af_dead={best[1]}s, af_tau={best[2]}s, k_af_event={best[3]:.2f} ℃/(t/h), RMSE={best[0]:.3f}")
for m in (1, 2, 3, 5, 10, 15):
    print(f"  +{m:2d}m 单位断料纯降温中位数: {med[m*4-1]:+.2f} ℃/(t/h)")
' /opt/wwl_temp/<site_dir>/<site>_5s_all.csv <K_u> <tau_u0> <theta_u0>
```

### 第 3 步：工艺机理合理性交叉复核
- **无阶梯炉直喷式替代燃料**：通常 $\theta_{\text{af},0} \approx 45 \sim 90\text{ s}$，$\tau_{\text{af},0} \approx 160 \sim 240\text{ s}$；
- **经阶梯炉缓慢气化热解再入分解炉（如兴业）**：存在床层蓄热与气化传质滞后，通常 $\theta_{\text{af},0} \approx 120 \sim 240\text{ s}$（兴业 `180s`），$\tau_{\text{af},0} \approx 220 \sim 340\text{ s}$（兴业 `260s`）；
- **可选跨系统佐证（已配 `hongshi-cement` MCP 时）**：若发现某段 $K_u$ 或 $|\beta_2|$ 明显漂移，可调用 `mes.v2_metric_query` / `lims.v2_metric_query` 核查入炉煤粉热值/水分/灰分变化，或用 `hshb_base.warehouse_order_query` 核对近期替代燃料/固废入库品类切换，避免把煤质/废料结构变化误判为动力学参数错误；
- 将辨识结果作为 `--af-tau <tau_af0> --af-dead <theta_af0>`（及按剥离残差微调后的 `--af-gain-scale`）传入训练，并用至少 1 次未见真实断料事件回放验证。

---

## 三、交付物与跨厂参数归档

进入 Stage 3 训练前，必须在 `<site>` 项目记录中锁定以下 6 个物理参数并回显给用户确认：
```text
尾煤二阶 Erlang 先验 : K_u = __ ℃/(t/h),  tau_u0 = __ s,  dead_u0 = __ s  (来源: Tier 1/2/3)
替代燃料二阶 Erlang  : af_gain_scale = __ (|β2|=__, K_af=__ ℃/(t/h)),  tau_af0 = __ s,  dead_af0 = __ s
```
训练完成后，这 6 个参数自动写入 `best.pt["config"]` 与 `protocol.json`，`controller/service.py` 上线加载权重时会自动同步更新 MPC 自适应阻尼参考基准 `adapt_ref_*`，**全程零手工二次同步**。
