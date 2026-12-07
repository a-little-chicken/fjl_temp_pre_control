# 模型调参（Tuning）指南与标准精度验收报告规范

本手册规定评测版训练后的 **诊断驱动调参方法（Tuning Playbook）** 以及 **每次训练必须向用户交付的标准精度报告格式**。

---

## 1. 调参总原则：先物理定标，后按症状单因子微调

1. **严禁盲目暴力网格搜索**（73K 模型在 `sa-208` 单卡仅需 ~10~13 分钟，双卡可并行跑 2 组对照）；
2. **先守住防泄漏标准切分**：所有调参决策必须在「标准防泄漏切分（如 Train / Dev / Blind / Post-Blind）」上完成 A/B 验证，确认最优组合后再跑一次 `--full-train` 锁模；
3. **区分“预测层问题”与“控制层问题”**：预测误差/物理阶跃方向问题在模型侧调参；闭环超温/欠温偏置、煤量抖动、走廊率问题在 MPC 侧调参，绝不互相硬拧。

---

## 2. Step-by-Step 调参决策表（Tuning Playbook）

### 阶段 A：新厂物理先验定标（训练前做一次）
若目标厂炉容、煤质或给煤机滞后与兴业差异较大，先在 `sa-208` 运行外生 SP 阶跃无偏辨识：
```bash
python3 model_1116/identify_kinetics_sp_step.py \
  --csv /opt/wwl_temp/<site_dir>/<site>_5s_all.csv \
  --output /opt/wwl_temp/<site_dir>/sp_id_out
```
查看辨识出的分组阶跃响应曲线与 $(K_u, \tau_{u,0}, \theta_{u,0})$ 量级，确认是否沿用默认二阶 Erlang（`15.0 / 200s / 30s`）或调整名义参数（如鹰鹏 2# 秤 `8.0 / 280s / 45s`）。

### 阶段 B：模型训练侧诊断与调参旋钮

| 观察到的诊断症状 | 根因定位 | 调整旋钮与建议区间 | 验收关注指标 |
|---|---|---|---|
| `C1_O2` 掩码率 `> 40%` 或现场表计长期损坏（如鹰鹏） | 坏表引入假氧量脉冲与噪声 | `--alpha-o2 0.0 --aux-o2-weight 0.0`（必要时关闭 `enable_o2_burst_prior`） | `cl_w_rmse`、`free_w_rmse` 下降且无氧量误动作 |
| `free_w_rmse` 偏高（`> 42℃`），但 `cl_w_rmse` 尚可 | 闭环辅助项权重过大，模型过度迎合旧控制器轨迹 | 下调 `--cl-reg-weight`（`0.80 → 0.40` 或 `0.0` 做双卡对照） | `free_w_rmse` 明显下降、6h 闭环 `RMSE_SP` 改善 |
| `cl_w_rmse` / `cl_auto_w_rmse` 落后旧基线，但 `free_w_rmse` 很低 | 纯反事实目标下多情景均值与闭环轨迹对齐不足 | 上调 `--cl-reg-weight`（`0.0 → 0.60 ~ 0.80`） | `cl_w_rmse`、`cl_auto_w_rmse` 下降且 `free_w_rmse` 不恶化超过 `1℃` |
| `altfuel_stop_check` 降温过猛（如 `> 120℃`）或皮带称高频噪声拖累精度 | 替代燃料短期在途增益 `K_af` 偏大，放大了皮带称抖动 | 下调 `--af-gain-scale`（`0.55 → 0.35 ~ 0.45`）；若断料预警偏弱则上调至 `0.65 ~ 0.75` | `free_w_rmse` 下降且 `altfuel_stop_check` 仍明确负向 |
| `o2_step_check` 短中期 `+1m/+3m` 爆燃符号反转 | 闭环均值回归压过氧量物理前馈 | 检查 `o2_burst_gain_min`（默认 `2.5`）与 `c1_o2` 清洗掩码率；确认 Full 锁模版 `pass_short_term_sign == true` | `plunge_1m/2m > 0`、`surge_2m < 0`、`k_burst >= 2.5` |
| 训练前 4~5 轮 Dev 即反弹过拟合，或数据不足 6 个月 | 样本窗口偏少或学习率偏高 | 密化 `--window-stride`（`16 → 8`），下调 `--lr`（`1e-3 → 5e-4`）或缩减 `--epochs`（`12 → 8~10`） | Dev / Blind / Post-Blind 泛化差距收窄 |
| `scenario_prob_entropy < 1.20`（剧本坍缩） | 概率路由赢者通吃 | 确认 `--es-beta 1.0`（严格固有评分规则），勿人为压低排斥项 | `entropy > 1.40` 且 `best_of_5_rmse_c` 保持显著优势 |

### 阶段 C：闭环 MPC 控制侧调参（基于 6h 失配压测）

| 6h 闭环压测症状 | 调整旋钮（`controller/service_config_*.yaml`） |
|---|---|
| `FastHarsh`（高增益快响应）下出现振荡或煤量抖动大 | 确保 `adapt_move_damping: true`；适度增大 `w_move`（`+15%~30%`）或 `w_accel` |
| 炉温均值紧贴 `SP` 但工艺希望更强防 `<880℃` 欠温 | 适度上调 `w_low`（如 `14.0 → 16.0~18.0`）或与工艺确认将 `SP` 居中至 `900~905℃` |
| 低温慢燃烧段加煤偏保守 | 确认 `adapt_move_damping: true` 且 `adapt_move_min_scale: 0.45` 已生效 |

---

## 3. 每次训练必交的标准模型精度与验收报告模板

评测版（以及全量版）训练完成后，**必须向用户输出以下完整结构化报告**，禁止只丢一句话“训练完成了”：

### ① 离线样本外精度总表（与旧基线 / 上一轮同台对比）
```markdown
| 模型版本 | 参数量 / 权重 | 加权 CL (℃) | 加权 Auto CL (℃) | 加权 CL 15m (℃) | 加权 Free (℃) | 加权 MAP (℃) | 概率熵 | 煤量 |Δ²u| | NaN |
|---|---|---|---|---|---|---|---|---|---|
| 现役基线 / 上一轮 | ... | ... | ... | ... | ... | ... | ... | ... | 0 |
| 本轮候选（V10.1） | 73K / 509KB | **...** | **...** | **...** | **...** | **...** | ... | ... | 0 |
```
并附分拆三段（`Dev` / `Blind` / `Post-Blind`）明细及权重文件路径链接。

### ② 三项物理虚拟阶跃体检表（`V10_PhysicsAudit`）
- **尾煤燃烧动力学**：`dead_15s_zero` / `monotone_ok` / `kinetics_order_ok` / `superposition_max_err_c` / `tau_fast / norm / slow (s)` / `sr_3m` / `sr_5m`
- **替代燃料断料**：`stop_2m` 与 `stop_5m` 在 `3m / 5m / 10m / 15m` 的降温幅值（℃）及 `pass_altfuel_drop_sign`
- **`C1_O2` 单变量阶跃（区分有/无 O2 模式）**：有 O2 模式报告 `plunge_1m`、`plunge_2m`、`surge_2m` 在 `+1m / +3m` 的响应（℃）、`learned_o2_burst_gain_c_per_pct` 及 `pass_short_term_sign`；无 O2 模式报告 `mode="no_o2_sensor"`、`max_o2_perturbation_diff_c` 及 `o2_invariance_ok`

### ③ 真实突发工况回放 + 纯 CPU 延迟
- 指定具体时间锚点（如断料后 +2m / +5m）：实测温变 vs 自由演进预测 vs 闭环预测（℃）；
- 纯 CPU 单拍推理耗时：`P50` / `P95`（ms），确认远小于 5s 控制周期。

### ④ 6h 强波动闭环 Robust MPC 三对象压测表 + 四联图
- 同表列出 `Real_History` vs 旧基线 vs 本轮候选在 `Nominal / FastHarsh / SlowLow` 三对象上的 `RMSE_SP`、`走廊率 [880,930]`、`>930%`、`<880%`、`|Δ²u|` 与 `scale_min_max`；
- 生成并附上四联中文验收图 `acceptance_report.png` 的可点击链接，最后明确给出 **「通过 → 进入 Full 锁模与上线」** 或 **「建议按某项 Tuning 参数再跑一轮」** 的工程建议。
