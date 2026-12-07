# 五维精度与物理验收硬门槛规范

任何新模型或全量锁模权重，必须全部通过以下 **5 项硬门槛** 方可允许上线生产。

---

## 门槛 1：三段样本外离线精度（防泄漏标准切分）

使用与业务基准一致的时间切分（如兴业：`Train < 2026-10-01`、`Dev 10-01~10-15`、`Blind 10-15~10-30`、`Post-Blind Nov 10-30~11-26`，共 16,911 未见窗口）：

| 验收指标 | 物理/控制含义 | 兴业现役标杆 (`V10.1 Hybrid 73K`) | 准入门槛 |
|---|---|---|---|
| `16,911 加权 cl_w_rmse` | 接入旧控闭环的 15min 综合追踪误差 | **`25.188 ℃`**（胜过 V9 686K 的 `25.230 ℃`） | `<=` 现役冠军 `+0.10 ℃` |
| `16,911 加权 cl_rmse_15m` | +15min 远期闭环预测精度 | **`27.696 ℃`**（V9 为 `28.142 ℃`） | 严格优于旧基线 |
| `16,911 加权 free_w_rmse` | **反事实自由演进精度（MPC 真实输入）** | **`38.074 ℃`**（较 V9 `46.99 ℃` 降 `8.9 ℃`） | 严格 `< 42 ℃` |
| `16,911 加权 map_scenario_rmse_c` | 最高概率单剧本轨迹误差 | **`25.341 ℃`**（较 V9 `28.20 ℃` 降 `2.9 ℃`） | 严格优于旧基线 |
| `scenario_prob_entropy` | `K=5` 情景概率路由熵（满分 `ln5=1.609`） | **`1.591 ~ 1.596`** | `> 1.30`（防单剧本坍缩） |
| `mean_abs_d2_sim_u_tph` | 闭环给煤二阶加速度（执行器磨损） | **`0.0157 t/h`**（较 V9 `0.0195` 降 `20%`） | `<=` 旧基线 |
| `nan_count` | 数值稳定性 | **`0`** | **必须严格等于 `0`** |

---

## 门槛 2：三项物理虚拟阶跃体检（`V10_PhysicsAudit`）

训练脚本在锁模后自动运行 `virtual_physics_audit(model, device)` 并写入 `all_splits_metrics.json`：

1. **`coal_kinetics_check`（尾煤动力学核）**：
   - `dead_15s_zero == true`（首步纯滞后严格为 0，零代数环）；
   - `monotone_ok == true`（阶跃响应随时间单调递增）；
   - `superposition_max_err_c < 1e-4`（`+2 t/h` 严格等于 `2 × (+1 t/h)`，满足 MPC 线性叠加前提）；
   - `kinetics_order_ok == true`（高氧高温 $\tau_{\text{fast}} < \tau_{\text{norm}} < \tau_{\text{slow}}$，且 3m/5m 放热严格单调）。
2. **`altfuel_stop_check`（替代燃料突停）**：
   - `pass_altfuel_drop_sign == true`（18→0 t/h 停料 2m/5m 后，3m/5m/10m/15m 均给出明确负向降温预警）。
3. **`o2_step_check`（有/无 O2 双模式体检）**：
   - **有 O2 传感器模式（`use_o2_sensor=True`）**：核验 `plunge_1m` / `plunge_2m` 在 `+1m / +3m` 为正（缺氧爆燃升温）、`surge_2m` 为负（富氧燃尽降温），Full 版要求 `pass_short_term_sign == true` 且 `learned_o2_burst_gain_c_per_pct >= 2.5`；
   - **无 O2 传感器模式（`use_o2_sensor=False`）**：自动转为零泄露不变性核验，要求 `mode == "no_o2_sensor"`、`o2_invariance_ok == true`（注入任意假 O2 阶跃对预测轨迹最大影响 `< 1e-5℃`）且 `pass_short_term_sign == true`，同时 `coal_kinetics_check` 仍通过纯温度 Arrhenius 动力学检验（`940℃` 快于 `900℃` 快于 `860℃`）。

---

## 门槛 3：真实突发工况回放 + 纯 CPU 延迟

- 选取目标厂近期**未进入训练集的真实停料或大幅周期波动片段**（如兴业 `2026-11-30 15:54` 替代燃料突停），检验：
  - 停料后 2~5 分钟锚点处，自由演进曲线与实测暴跌同向且幅值量级一致（如 `V10.1 Full` 给出 `-63.5℃` 自由预警、`-19.1℃` 闭环预测 vs 实测 `-34.8℃`）；
  - 纯 CPU 单步推理延迟 `P50 < 20 ms`、`P95 < 35 ms`（实测 V10.1 `P50 ≈ 7.2 ms`）。

---

## 门槛 4：6 小时强波动闭环 Robust MPC 失配压测

使用 `controller/plant_simulator.py`（`CounterfactualCalcinerPlant`）在连续 6h 高波动全自动段（`1,440 步 × 15s`）上，测试三组被控对象失配矩阵：
- `Nominal` ($K=15,\ \tau=200,\ \theta=30$)
- `FastHarsh` ($K=20,\ \tau=130,\ \theta=15$，最易触发振荡的高增益快响应工况)
- `SlowLow` ($K=10,\ \tau=280,\ \theta=45$)

**硬门槛**：
- 三组对象均零发散、零 `NaN`、尾煤硬限幅与速率约束违背量 `max_bound_viol < 1e-4`；
- 开启 `adapt_move_damping=True` 后，在 `FastHarsh` 工况下的 `RMSE_SP` 与 `|Δ²u|` 应优于固定阻尼，且全段 `RMSE_SP` 显著优于旧基线。
- **调参提示**：V10.1 自由预测比 V9 更精准紧凑，不再自带 V9 的隐性 `+10~15℃` 悲观加煤偏置；若现场 SP 靠近 `880℃` 下红线且工艺强保欠温，应通过显式调高 `default_mpc.w_low` 实现。

---

## 门槛 5：端到端 HTTP 服务与 APC 契约回归

执行全量单元测试并确认 100% 通过：
```bash
PYTHONPATH=.:model_1116 python3 -m pytest -v \
  model_1116/test_v10_compact.py \
  controller/test_controller.py \
  controller/test_service.py
```
重点确认 `test_service_v10_compact_end_to_end_and_apc_script_contract` 通过——即 `/v1/control` JSON 经现场真实校验脚本 `controller/script_file_fjl_control.py::main()` 验收返回 `mpc_valid == 1`。
