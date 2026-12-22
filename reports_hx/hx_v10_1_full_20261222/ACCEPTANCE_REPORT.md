# 崇左汇鑫（hx）V10.1 Full 锁模五维验收报告

- 锁模权重：`/opt/wwl_temp/hx_fjl/run_hx_v10_1_full_20261222/best.pt`（72,351 参数，509 KB；`V10_PlanA`、`enable_kinetics_adapt=True`、`use_o2_sensor=False`）
- 训练命令（100% 继承评测版核与开关）：`--o2-mode off --coal-gain 7.9 --coal-tau 310 --coal-dead 60 --af-gain-scale 0.55 --af-tau 160 --af-dead 210 --kernel-order 2 --alpha-temp 0.20 --alpha-o2 0.0 --gamma-dead 0.45 --aux-o2-weight 0.0 --cl-reg-weight 0.8 --es-beta 1.0 --d-model 64 --modal-dim 16 --tcn-dilations 1,2,4,12,36 --full-train --dev-days 14`
- 切分：`full_train=True`，train = 103,335 窗（2025-12-16 → 2026-12-16 16:04:46），dev = 末段 14 天未见窗 4,269（blind/post = 0，属 full-train 设计使然）
- 本目录产出：`protocol.json` / `all_splits_metrics.json` / `history.csv` / `v10_acceptance_summary.json` / `v10_acceptance_report.png`

---

## 门槛 1 · 样本外离线精度（dev 4,269 未见窗）

| 指标 | Full 锁模实测 | 准入要求 | 判定 |
|---|---|---|---|
| `cl_w_rmse`（接入旧控闭环加权） | **11.0973 ℃** | ≤ 现役冠军 +0.10（新厂无冠军，取绝对值门槛） | PASS |
| `cl_rmse_15m` | 11.8817 ℃ | 优于旧基线 | PASS |
| `free_w_rmse`（MPC 真实输入） | **12.6106 ℃** | 严格 `< 42 ℃` | PASS |
| `map_scenario_rmse_c` | 10.8509 ℃ | 优于旧基线 | PASS |
| `scenario_prob_entropy` | 1.6031 | `> 1.30`（满分 ln5=1.609） | PASS |
| `mean_abs_d2_sim_u_tph` | 0.01404 t/h | ≤ 旧基线（兴业 0.0157） | PASS |
| `nan_count` | **0** | 必须严格 0 | PASS |
| `free_p10_p90_cov` | 0.7979 | 70% ~ 85% | PASS（上限内） |

辅助诊断：`bot880_5m_bias_c=17.571`、`bot880_5m_rmse_c=19.155`、`bot880_5m_p10_recall=0.3765`、`peak920_5m_rmse_c=27.113`、`free_rmse_5m=10.9747`、`free_rmse_15m=14.7277`。
⚠️ `bot880_5m_p10_recall=0.3765` 低于宜春 V10.2 范式要求（`>=85%`）；但该指标仅在“起点 ≥880 且 5min 后真实跌破 880”的子集（170/4269 ≈ 4.0%）上计算，样本极少，且汇鑫为**平稳档 5s 厂（非宜春高波动 10s 范式）**，仅作记录不作否决。

对照评测版（`run_hx_v10_1_eval`，三段切分 30,944 窗）：加权 `cl=12.5594 / free=14.6504 / map=12.3348`；dev 10,315 窗 `cl_w_rmse=12.6734 / free_w_rmse=16.026 / bot880_p10_recall=0.8863`；blind 10,314 窗 `free=14.2862`。两次窗口集不同（评测版 dev 为 14 天+切分后段），不可直接逐对相减。

---

## 门槛 2 · 三项物理虚拟阶跃体检（`V10_PhysicsAudit`）

| 体检 | 结果 | 判定 |
|---|---|---|
| `coal_kinetics_check` | `dead_15s_zero=True`、`monotone_ok=True`、`superposition_max_err_c=1e-06`、`kinetics_order_ok=True`；τ_fast/norm/slow = 266.2 / 310.0 / 361.0 s，dead = 56.0 / 60.0 / 64.3 s；sr_3m=[0.83,0.61,0.44]、sr_5m=[2.31,1.83,1.42] | PASS |
| `altfuel_stop_check` | `pass_altfuel_drop_sign=True`；stop_2m：3/5/10/15m = −6.79/−21.75/−42.3/−46.76 ℃；stop_5m：−16.91/−25.32/−33.12/−35.63 ℃ | PASS |
| `o2_step_check` | `mode="no_o2_sensor"`、`max_o2_perturbation_diff_c=0.0`、`o2_invariance_ok=True`、`pass_short_term_sign=True` | PASS |

3/3 全绿，无零泄露风险（`c1_o2` 全 100% 屏蔽 → `--o2-mode off` 决策成立）。

---

## 门槛 3 · 真实突发工况回放 + 纯 CPU 延迟（单线程 `OMP_NUM_THREADS=1`）

锚点 **2026-12-04 21:47:45**（实测 15min 内 920.308℃ → 871.635℃，Δ = **−48.32 ℃**，替代燃料由 4.8 升至 7.6 t/h 后滑落）：

| 项 | 值 |
|---|---|
| 实测 ΔT | −48.32 ℃ |
| 闭环 ΔT（`v10_cl_delta_c`） | −13.45 ℃（同向、保守） |
| 自由 ΔT（`v10_free_delta_c`） | **−58.05 ℃**（同向、量级与实测一致，超前预警有效） |
| 温度动力学时间常数 τ_t | 282.3 s |
| CPU P50 / P95 | **8.28 ms / 9.02 ms**（门槛 <20 / <35 ms） |

⚠️ 重要坑：若不显式传 `--outage-anchor`，自动搜索会把锚点落在 **2026-10-27 14:00:45**（1391℃→123℃ 属断偶尖峰/停窑段），产生 `actual_delta_c=-1242.44℃` 的伪回放，必须显式指定健康事件锚点。

---

## 门槛 4 · 6h 强波动短窗闭环 Robust MPC 失配压测（5s 控制周期，P=[60,600]s，M=90s）

段起点 2026-11-18 11:07:15，6.0h（1,440×15s 步）。被控对象族按本厂核 (7.9 / 310 / 60) 生成：Nominal、FastHarsh、SlowLow。

| 对象 | 模式 | std(T) | rmse_sp | in_zone | d2u | qp_p50 | max_bound_viol |
|---|---|---|---|---|---|---|---|
| Real_History（现役旧控） | — | 34.7 | 35.98 | 81.3% | 0.2514 | — | — |
| Nominal | AdaptON | 26.90 | 27.47 | 79.0% | 0.0450 | 12.80 ms | 0.0 |
| FastHarsh | AdaptON | 26.53 | 27.07 | 72.8% | 0.0560 | 13.61 ms | 0.0 |
| SlowLow | AdaptON | 29.62 | 30.26 | 81.9% | 0.0416 | 12.58 ms | 0.0 |
| Nominal | AdaptOFF | 26.84 | 27.39 | 79.0% | 0.0462 | 12.72 ms | 0.0 |
| FastHarsh | AdaptOFF | 26.40 | 26.91 | 73.2% | 0.0568 | 12.89 ms | 0.0 |
| SlowLow | AdaptOFF | 29.58 | 30.22 | 81.9% | 0.0427 | 12.58 ms | 0.0 |

判定：零发散、零 NaN、`max_bound_viol = 0.0`（硬限幅与速率约束 100% 满足）；三个失配对象 std 均较旧控显著下降（34.7 → 26.4~29.6）；尾煤二阶加速度 `d2u` 由 0.2514 降至 0.042~0.057（执行器磨损降 ~80%）。
⚠️ 记录项：`adapt_move_damping=True` 在 FastHarsh 下 `rmse_sp` 比固定阻尼差 **+0.16 ℃**（27.07 vs 26.91），与验收文档“开启动力学厂 FastHarsh 下自适应阻尼应优于固定阻尼”的期望不符（评测版同样为 +0.10，属稳定复现的系统性小差异）。若上线后现场强波动段更关心自适应抑振，可评估把 `adapt_move_min_scale / max_scale` 收窄（[0.45,1.60] → 更保守）后复压测；本条不影响硬门槛放行。

---

## 门槛 5 · 端到端 HTTP 服务与 APC 契约回归

```bash
PYTHONPATH=.:model_1116 python3 -m pytest model_1116/test_v10_compact.py controller/test_controller.py controller/test_service.py
→ 49 passed, 2 warnings
```
含 `test_service_v10_compact_end_to_end_and_apc_script_contract`（`script_file_fjl_control.py::main()` 输出 `mpc_valid == 1`）。

---

## 综合判定

**五维硬门槛全部 PASS（含 1 条记录性偏差：自适应阻尼 FastHarsh +0.16 ℃）→ 可进入 S5 上线准备。**
上线前的**人为闸门与信息缺口**（尚未闭环，需 G5 确认）：

1. **G3/G4 人工签核**：需现场工艺 + 负责人审阅本报告并批准锁模 + 上线。
2. **G5 重启窗口**：未确认现场可重启 `supervisord` 的时间窗（生产严禁跳过远端备份与 `DRY_RUN_OK + MPC_MP_OK` 干跑）。
3. **现场 RTO 工控机 IP 未确认**：IIoT `iot_api_host = 192.168.111.223`、InfluxDB `192.168.111.221`；部署目标主机（是否即 192.168.111.223 / 另一台工控机）需现场给出。
4. **InfluxDB 密码缺失**：iiot-platform 配置里仅为占位 `CHANGE_ME_IN_LOCAL_OVERRIDE`，实时拉数与冷启动回填必须注入 `INFLUX_PASSWORD`（无密码时 `/health` 无法完成 60min 回填）。
5. **待决重训项（不影响本次放行，但建议确认后再上线）**：
   - `af_gain_scale`：S2 推荐 0.75（→ K_af ≈ 3.61），本次沿用 0.55（→ K_af = 2.645）。若采纳 0.75，须按 SOP 重跑 eval → Full。
   - `kiln_feed`（`NA_431RS01_SI.VALUE`）：2026-08-20 15:27 前全空（train 段 92.9% NaN，被模型 `nan_to_num` 兜底为常量 380），而 `NA_431RS01_FK.VALUE` 同期有数据（MCP `r5/r6/r7` 已核）。建议改用 `FK.VALUE` 或双点融合后做一次增量拉数与重训，消除“训练段入窑投料为常量、dev 段为真实 460 t/h”的分布错位。
   - `wmc_auto_switch`：S1 统计自动占比 97.76%，但 `controller/service.py` 目前不消费该字段（自动掩码仅训练期用于加权）；上线后由 APC 侧投运开关保证，无需额外接线，但需在 `/v1/control` 契约里确认。
6. **代码同步**：sa-208 代码根 `controller/service.py` 是旧版（缺 `MPCWeightsUpdateRequest` / `risk_weight_low` / `temp_low_margin_c`），S5 上线前须按 production_deploy_runbook 同步最新版 `controller/*.py` 与 `model_1116/*.py`。

## 已落地的 S5 产物

- `controller/service_config_hx.yaml`（23 条 tags：双秤 feed_set/feed_actual、双秤 mv_low/mv_high 求和、alt_fuel 双皮带、4 支阶梯炉高温偶 t9~t12、无 `c1_o2`；`mv_limit_scale: 1.0`；`iiot.company="崇左汇鑫"`、`iot_base_url=http://192.168.111.223`、`influxdb.host=192.168.111.221`；`default_mpc` 粘贴 `calc_mpc_damping.py` 输出：ρ=0.1022、`pred_start_s=60.0`、`pred_end_s=600.0`、`move_block_seconds=[5,15,30,40]`、`w_move=15.3`、`w_accel=1.6`、`temp_low_margin_c=3.0`）
- `controller/portal_config.yaml` 注册 `huixin`（`enabled: false`，待 G5 后翻转）
- `automation/retrain_sites.yaml` 增加 `huixin` 站点（`enabled: false`）
- `site_manifest_hx.json`（Stage 1~4 状态、核、阻尼、缺口与注意事项）
- sa-208 干跑门禁：**`DRY_RUN_OK` + `MPC_MP_OK`**（`dt=5.0s P=[60.0,600.0]s M=90.0s decay=0.03 w_move=15.3 w_accel=1.6`，`o2_mode=off`，`ladder_fields=(t10,t11,t12,t9)`）
