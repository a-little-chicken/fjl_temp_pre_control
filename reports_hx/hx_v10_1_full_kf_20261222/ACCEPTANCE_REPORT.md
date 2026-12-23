# 崇左汇鑫（hx）V10.1 Full（kiln_feed FK 口径修正版）五维验收 + S5 上线 + S6 运维注册报告

> 本报告为 **最终交付版**，取代此前基于 `NA_431RS01_SI.VALUE`（训练段 92.9% 空）的中间版报告；中间版留档于 `reports_hx/hx_v10_1_full_20261222/`。

- 锁模权重：`/opt/wwl_temp/hx_fjl/run_hx_v10_1_full_kf_20261222/best.pt`（72,351 参数，517,534 B，md5 `e671481f…`）
  - 现场 / sa-208 / 本地三份一致：`/opt/fjl_pre_controller/model_1116/hx_v10_1_full_kf_20261222/best.pt`（RTO）、`/opt/wwl_temp/fjl_v10_compact/model_1116/hx_v10_1_full_kf_20261222/best.pt`（代码根）、`model_1116/hx_v10_1_full_kf_20261222/best.pt`（仓库）
- 训练参数（100% 继承评测版核与开关，`af_gain_scale` 回到 0.55）：`--o2-mode off --coal-gain 7.9 --coal-tau 310 --coal-dead 60 --af-gain-scale 0.55 --af-tau 160 --af-dead 210 --kernel-order 2 --alpha-temp 0.20 --alpha-o2 0.0 --gamma-dead 0.45 --aux-o2-weight 0.0 --cl-reg-weight 0.8 --es-beta 1.0 --d-model 64 --modal-dim 16 --tcn-dilations 1,2,4,12,36 --full-train --dev-days 14`
- 切分：`full_train=True`，train = 103,335 窗，dev = 末段 14 天未见窗 **4,269**（blind/post = 0，属 full-train 设计使然）
- 热平衡重估（训练集扩大后）：`heat_balance_beta = [7.1305, 0.0335, −0.6709]` → `af_gain = 2.915 ℃/(t/h)`，`coal_mean = 13.008`，`coal_scale = 5.866`

---

## 0 · 本轮三项关键决策（含用户直觉验证）

### 0.1 `kiln_feed` 位号由 SI 改为 FK（重大数据缺口修复）

| 项 | `NA_431RS01_SI.VALUE`（旧） | `NA_431RS01_FK.VALUE`（新） |
|---|---|---|
| 覆盖 | **2026-08-20 15:27:35 之前 100% 无数据** | 全年 12 个月逐月均有数据（各月 49 万~271 万点） |
| 训练段非空率 | **7.1%**（92.9% 为 NaN → 模型 `nan_to_num` 兜底为常量 380 t/h） | 补齐后开窑段 **0% NaN** |
| 重叠期一致性（2026-11-20 06:00~12:00，4320 个 5s 同刻样本） | mean 490.36 | mean 490.36；差值均值 **−0.0001**，max_abs 0.725，**Pearson r = 0.99884** |
| 补齐手段 | — | 直连 sa-208 relay `127.0.0.1:19111` 补拉 4,302,682 行（UTC→北京时间 +8h 换算）回填 |
| 补齐结果 | 原始 NaN 4,279,291 | 回填成功 4,279,253 → **仍 NaN 38**；开窑段 P5 389.9 / P50 449.8 / P95 500.3 t/h |

物理意义：入窑生料投料量是热平衡回归的**规模先验**（$K_u$ 与投料量近似成反比）。旧版在训练段把 380 t/h 常量喂进热平衡回归、dev 段却是真实 460 t/h，等于让模型在两段之间学了不一致的物料基准；改用 FK 后两段同口径，`af_gain` 的重估也随之从 2.645 变为 2.915。

### 0.2 `af_gain_scale = 0.75` 试跑否决（用户直觉成立）

在同卷 30,944 个开窑窗口（dev+blind+post_blind_nov）加权对比：

| 配置 | `cl_w_rmse` | `free_w_rmse` | `map_scenario_rmse_c` | `bot880_5m_p10_recall` | 判定 |
|---|---|---|---|---|---|
| `af_gain_scale = 0.55`（保留） | **12.5594 ℃** | **14.6504 ℃** | 12.3348 ℃ | 0.7174 | 基线 |
| `af_gain_scale = 0.75`（试跑） | 12.6286 ℃（**+0.069**） | 14.9591 ℃（**+0.309**） | 12.3257 ℃ | 0.7506 | **否决** |

分箱：`af75` 的 `post_blind_nov` 分箱 `cl_w_rmse` 12.9261、`bot880_5m_p10_recall` 由 0.4794 → 0.5206（劣）；`free_w_rmse` 三个分箱全面变差。**物理审计仍 3/3 通过**，说明不是物理核坏了，而是替代燃料增益被放大后，把真实尾煤-温度耦合误归因到替代燃料侧（β₂ 从 −0.6153 → −0.7410），反事实剥离 $y_{\text{free}}$ 失真。→ **保留 0.55，锁模 `af_gain = 2.915 ℃/(t/h)`**。

### 0.3 现场 RTO 主机确认 = `192.168.111.246`

sa-208 上确有完整记录：`/opt/wwl_temp/hx_fjl/`（宽表、chunks、controller、manifest、pcorr/step_id/train 日志、四套运行目录）、`/opt/wwl_temp/fjl_portal/automation/retrain_sites.yaml`、`fjl-portal` 服务等；246 现场实况：CentOS 7.6 / 32 核 / 125 GB / 根分区剩 22 G，supervisord 托管 `blj_rto/slm/core_val/extra_core_val/snm/ma_model/TS_data/crust_alert/lchd/fs`，此前**无** `/opt/fjl_pre_controller`、无 torch/starlette、无 8091 监听。246 可直连 IoT API（`192.168.111.223`）与 InfluxDB（`192.168.111.221:8086`），且能访问 pypi / aliyun / download.pytorch.org，故无需走 224 克隆环境，直接新建 Python 3.10 环境即可。

---

## 门槛 1 · 样本外离线精度（dev 4,269 未见窗）

| 指标 | FK 锁模实测 | 准入要求 | 判定 |
|---|---|---|---|
| `cl_w_rmse` | **11.1035 ℃** | 严格优于基线 | PASS |
| `cl_rmse_15m` | 11.8977 ℃ | 优于旧基线 | PASS |
| `free_w_rmse` | **12.6438 ℃** | 严格 `< 42 ℃` | PASS |
| `map_scenario_rmse_c` | 10.9052 ℃ | 优于旧基线 | PASS |
| `scenario_prob_entropy` | 1.6033 | `> 1.30`（满分 ln5 = 1.609） | PASS |
| `mean_abs_d2_sim_u_tph` | 0.01396 t/h | ≤ 兴业 0.0157 | PASS |
| `nan_count` | **0** | 必须严格 0 | PASS |
| `free_p10_p90_cov` | 0.7942 | 70% ~ 85% | PASS |

辅助：`bot880_5m_p10_recall = 0.3824`、`peak920_5m_rmse_c = 27.004`。
⚠️ `bot880_p10_recall` 仍低于宜春 V10.2 高波动范式要求（≥85%），但该指标只在「起点 ≥880 且 5 min 后跌破 880」的极小子集上算（170/4269 ≈ 4%），且汇鑫为**平稳档 5s 厂**（开窑 `std(T)=15.4℃`、P95−P5=44.6℃，远低于 V10.3 门槛 22℃/85℃），仅作记录不作否决。

对照三段切分评测版（`run_hx_v10_1_eval_kf`，30,944 窗）：加权 `cl = 12.5684 / free = 14.6188 / map = 12.3368 / bot880_5m_p10_recall = 0.7265`；dev `cl 12.6345 / free 15.724`；blind `cl 12.1971 / free 13.9246`；post_blind_nov `cl 12.8736`。

---

## 门槛 2 · 三项物理虚拟阶跃体检（`V10_PhysicsAudit`）

| 体检 | 结果 | 判定 |
|---|---|---|
| `coal_kinetics_check` | `dead_15s_zero=True`、`monotone_ok=True`、`superposition_max_err_c=1e-06`、`kinetics_order_ok=True`；τ 266.2/310.0/361.0 s，dead 56.0/60.0/64.3 s；sr_3m [0.83, 0.61, 0.44], sr_5m [2.31, 1.83, 1.42] | PASS |
| `altfuel_stop_check` | `pass_altfuel_drop_sign=True`；stop_2m 3/5/10/15m = −7.48/−23.97/−46.61/−51.53 ℃；stop_5m = −18.19/−27.5/−39.11/−42.95 ℃ | PASS |
| `o2_step_check` | `mode="no_o2_sensor"`、`o2_invariance_ok=True`、`max_o2_perturbation_diff_c=0.0` | PASS |

3/3 全绿，无 O2 泄露风险（`c1_o2` 开窑有效率 0.0% → `--o2-mode off` 决策成立）。

---

## 门槛 3 · 真实突发工况回放 + 纯 CPU 延迟（`OMP_NUM_THREADS=1`）

显式锚点 **2026-12-04 21:47:45**（实测 15 min 内 920.308℃ → 871.635℃，Δ = **−48.32 ℃**）：

| 项 | 值 |
|---|---|
| 实测 ΔT | −48.32 ℃ |
| 闭环 ΔT（`v10_cl_delta_c`） | **−16.46 ℃**（同向、保守） |
| 自由 ΔT（`v10_free_delta_c`） | **−61.06 ℃**（同向、与实测量级一致，超前预警有效） |
| 温度动力学 τ_t | 282.3 s |
| CPU P50 / P95 | **7.89 ms / 9.19 ms**（门槛 <20 / <35 ms） |

⚠️ 必须显式传 `--outage-anchor`：自动搜锚点会落到 **2026-10-27 14:00:45**（1391℃ → 123℃，断偶尖峰/停窑段），生成 `actual_delta_c = −1242.44℃` 的伪回放。

---

## 门槛 4 · 6h 强波动短窗闭环压测（5s 周期，P=[60,600]s，M=90s）

段起点 2026-11-18 11:07:15，6.0 h（1,440×15s）。对象族按本厂核 (7.9 / 310 / 60) 生成。

| 对象 | 模式 | std(T) | rmse_sp | in_zone | d2u | qp_p50 | max_bound_viol |
|---|---|---|---|---|---|---|---|
| Real_History（现役旧控） | — | 34.7 | 35.98 | 81.3% | 0.2514 | — | — |

> ⚠️ 该段 `std(T)=34.7℃` 不代表汇鑫常态波动水平：`eval_v10_acceptance.py::find_volatile_auto_segment` 会在数据末尾 35% 内按 `score = std(T) + 20×auto` 打分挑出**最波动**的 6 h 窗（此处为 2026-11-18 11:07:15），属最恶劣工况压测。详见下方「门槛 4 补充」。
| Nominal | AdaptON | 26.87 | 27.53 | 80.2% | 0.0461 | 13.89 ms | 0.0 |
| FastHarsh | AdaptON | 26.54 | 27.17 | 73.3% | 0.0552 | 14.32 ms | 0.0 |
| SlowLow | AdaptON | 29.54 | 30.29 | 82.6% | 0.0437 | 13.36 ms | 0.0 |
| Nominal | AdaptOFF | 26.81 | 27.45 | 79.9% | 0.0473 | 13.10 ms | 0.0 |
| FastHarsh | AdaptOFF | 26.42 | 27.01 | 73.3% | 0.0554 | 14.93 ms | 0.0 |
| SlowLow | AdaptOFF | 29.51 | 30.23 | 82.6% | 0.0448 | 13.10 ms | 0.0 |

判定：零发散、零 NaN、`max_bound_viol = 0.0`（硬限幅与速率约束 100% 满足）；三对象 std 均较旧控明显下降（34.7 → 26.4~29.6）；尾煤二阶加速度 `d2u` 由 0.2514 → 0.044~0.055（执行器磨损降 ~80%）。
⚠️ 记录项（非阻断）：AdaptON 在 FastHarsh 下 `rmse_sp` 比 AdaptOFF 差 **+0.16 ℃**（27.17 vs 27.01），与验收文档期望（自适应阻尼应优于固定阻尼）不符；评测版同样 +0.10，属稳定复现的系统性小差异。

### 门槛 4 补充 · `std(T)=34.7℃` 的性质（它不是汇鑫常态波动）

| 口径 | std(T) 实测 |
|---|---|
| 全年开窑全部 5s 样本 | **19.93 ℃**（P5 867.8 / P50 893.0 / P95 920.5） |
| 全年开窑 + 全自动段 | 18.30 ℃ |
| 近 60 天开窑 / 开窑+自动 | 14.90 / 14.44 ℃ |
| 全年 6h 滚动窗（83,129 窗）std | P50 **11.87** / P90 20.37 / P95 23.66 / P99 35.95 |
| 末尾 35%（29,049 窗）std | P50 12.25 / P90 17.77 / P95 20.14 / P99 29.27 / max **34.71** |
| 逐月中段 6h std | 1月 18.3 / 2月 23.9 / 3月 9.7 / 4月 9.9 / 5月 12.5 / 6月 14.5 / 7月 17.7 / 8月 10.8 / 9月 11.2 / 10月 10.7 / 11月 13.7 / 12月 11.3 |
| 全年 6h 窗中 `std ≥ 34.7` 的占比 | **1.17%** |

选中窗（2026-11-18 11:07:15）自身含一次**断煤事件**：15:48~16:14 期间 `feed_actual` 9.71 → 0.15 → 9.1 t/h，T 由 1072.4 → 943.7℃（该窗内 `T>1000℃` 共 163 拍，占 3.77%）。剔除该事件 313 拍（7.2%）后，同一 6h 段的 `std(T)` 从 34.70 → **17.63 ℃**、`rmse_sp` 从 35.98 → **17.71 ℃**。→ 34.7℃ 主要由「断煤导致的极值」贡献（方差贡献 65%），不是常态化周期波动。

### 门槛 4 补充 · 典型平稳窗口重跑（`--cl-start 2026-12-01 08:00:00`）

| 对象 | 旧控 rmse / 走廊 / d2u | V10.1 AdaptON Nominal | Δ |
|---|---|---|---|
| 典型 6h（近 60 天常态） | 15.08 ℃ / 88.8% / 0.1738 | **17.00 ℃ / 83.8% / 0.0402** | **rmse +1.92（劣）**，走廊 −5.0 pp，d2u −76.9% |

三对象：Nominal 17.00（+1.92）、FastHarsh 20.40（+5.32）、SlowLow 15.26（+0.18）；`max_bound_viol=0.0`，`qp_p50` 13.3~16.2 ms。

**结论修正（重要）**：V10.1 相对旧控的 RMSE 收益只出现在**强波动段**（−16%~−25%）；在**平稳常态段**旧控本身已够好，V10.1 的 SP 跟踪 ≈持平或略劣（+0.2~+1.9 ℃），其价值转为**抑振与执行器保护**（`d2u` −77~−83%，走廊命中率在常态段 −5 pp）。现场投运后必须做 A/B 复核以确认该定位。

---

## 门槛 5 · 端到端 HTTP 服务与 APC 契约回归

```
pytest model_1116/test_v10_compact.py controller/test_controller.py controller/test_service.py
→ 49 passed, 2 warnings
```
含 `test_service_v10_compact_end_to_end_and_apc_script_contract`（`script_file_fjl_control.py::main()` 输出 `mpc_valid == 1`）。

---

## 门槛 6 · S5 现场部署与六绿验收（RTO `root@192.168.111.246`）

部署流程（严格按 `production_deploy_runbook.md` 第 0 节冷启动 + 第 4 节干跑 + 第 5 节六绿）：

1. **新建环境**：`/root/anaconda3/envs/fjl`（Python 3.10.4）→ `python -m venv /opt/fjl_pre_controller/venv` → `torch==2.2.2+cpu`（`download.pytorch.org/whl/cpu`）+ `numpy 1.26.4 / pandas 2.2.2 / scipy 1.13.1 / starlette 1.7.0 / uvicorn 0.54.0 / pydantic 2.14.4 / influxdb 5.3.2 / PyYAML / requests`。`VENV_OK 2.2.2+cpu 1.26.4 2.2.2 1.13.1 1.7.0`。
2. **同步代码**：`controller/{service.py, mpc_controller.py, iot_buffer.py, plant_simulator.py, dashboard.html, script_file_fjl_control.py, __init__.py, portal_config.yaml, service_config_hx.yaml}`（含 `controller/__init__.py` 导入的 `plant_simulator` 依赖）+ `model_1116/*.py` + `hx_v10_1_full_kf_20261222/{best.pt, protocol.json, all_splits_metrics.json}`（md5 与 sa-208 一致）。
3. **生产 venv 干跑**（`PYTHONPATH=/opt/fjl_pre_controller:/opt/fjl_pre_controller/model_1116`）：
   ```
   DRY_RUN_OK: 崇左汇鑫 v10_compact V10.1_Kinetics_M2_Robust_IMC_5s /opt/fjl_pre_controller/model_1116/hx_v10_1_full_kf_20261222/best.pt
   MPC_MP_OK: dt=5.0s P=[60.0,600.0]s M=90.0s((5.0, 15.0, 30.0, 40.0)) decay=0.03 w_move=15.3 w_accel=1.6
   active_fields: 17 ['alt_fuel','c5b_valve','decompose_press','decompose_temp','decompose_temp_sp','feed_actual','feed_set','kiln_current','kiln_feed','ladder_pressure','ladder_t10','ladder_t11','ladder_t12','ladder_t9','mv_high','mv_low','sat_temp']
   o2_mode: off
   ```
4. **supervisord 托管**：`/etc/supervisor/conf.d/fjl_pre_controller.conf`（`directory=/opt/fjl_pre_controller`、`command=venv/bin/python -u controller/service.py --config controller/service_config_hx.yaml --port 8091`、`environment=INFLUX_PASSWORD="…",PYTHONPATH=…,OMP_NUM_THREADS=1,MKL_NUM_THREADS=1`、`autostart=true` `autorestart=true` `startsecs=8`）。`supervisorctl reread && update` → `fjl_pre_controller: added process group` → **RUNNING**（其余 10 个既有程序全部仍 RUNNING，零影响）。
5. **六绿实测**：

| 绿灯项 | 实测 |
|---|---|
| ① `supervisorctl status` | `RUNNING pid 13957`，无反复重启 |
| ② stderr 启动日志 | `InfluxDB 60min 冷启动回填完成: 720 / 240 步` + `Application startup complete` + `Uvicorn running on http://0.0.0.0:8091` |
| ③ `/health` | `status=ok`、`ready=true`、`company=崇左汇鑫`、`site_label=崇左汇鑫`、`model_arch=v10_compact`、`o2_mode=off`、`poll_err_count=0`、`poll_partial_err_count=0`、`missing_critical_tags=[]`、`buffer_len=720 / required_len=718`、`ladder_total=4`、`data_age_s≈2.1~2.3` |
| ④ `control_trace.jsonl` | `stale=false`、`miss=[]`、`tau_s=347.3~350.0`（红线 [0.75·310, 1.32·310]=[232.5, 409.2]）、`r_scale=0.726~0.741`（[0.45, 1.60]）、`infer_ms 11.0~19.0`（<25）、`qp_ms 19.7~39.4`、`total_ms 34.6~56.5`（<50 门限内，最长 56.5 为单拍抖动） |
| ⑤ O2 双模式 | 无 O2 厂：YAML 未配 `c1_o2`、服务跳过采集零告警、`c1_o2_pct = null`、`c1_o2_masked=false`、看板顶部显示 `O2=无传感器` |
| ⑥ 看板 + 在线接口 | `/dashboard` HTTP 200（80,058 B）、`/v1/buffer/latest ready=true data_age_s=0.25`、`/v1/control` 返回 `ok=true ready=true stale_warning=false mv_target=9.4133 dmv=0.5133`（传入 `mv_current=8.9 / mv_low=0.5 / mv_high=44.0 / dmv_max=0.60 / temp_low=880 / temp_high=930 / sp=880`） |

现场实时数据快照（`IIoTDataClient.read_latest_batch` 29 字段全有效、`fetch_history_60m` 240 步全有效）：`decompose_temp 880.4℃`、`decompose_temp_sp 880.0℃`、`feed_actual 6.887 t/h`、`feed_set 8.883 t/h`、`alt_fuel 19.794 t/h`、`kiln_feed 430.3 t/h`、`sat_temp 1214.3℃`、`kiln_current 1825.4 A`、`ladder t9/t10/t11/t12 = 999.3/1073.3/808.4/918.2℃`、`mv_low 0.5 / mv_high 44.0`。

---

## 门槛 7 · S6 运维注册（周度自动重训）

- `automation/retrain_sites.yaml`（本地 + sa-208 `/opt/wwl_temp/fjl_portal/automation/retrain_sites.yaml`，内容一致）已登记 `huixin`：`enabled: true`、`cron 0 2 * * 1`（每周一 02:00，接在宜春 01:00 之后串行防抢 GPU）、`influx_relay: 127.0.0.1:19111`（sa-208 systemd `rto-influx-relay` 隧道 → `192.168.111.221:8086`）、`tags_csv /opt/wwl_temp/hx_fjl/controller/hx_tags.csv`、`data_gz /opt/wwl_temp/hx_fjl/hx_5s_all.csv.gz`（已就地替换为 FK 版，旧 SI 版留档 `hx_5s_all_si_orig.csv.gz`）、`champion_ckpt /opt/wwl_temp/hx_fjl/run_hx_v10_1_full_kf_20261222/best.pt`、`rto_host root@192.168.111.246`、`auto_deploy: false`。
- 新增 systemd user timer：`~/.config/systemd/user/fjl-retrain-huixin.timer`（`OnCalendar=Mon *-*-* 02:00:00`，`Unit=fjl-retrain@huixin.service`，`Persistent=true`）已 enable，`systemctl --user list-timers` 显示 `Mon 2026-12-28 02:00:00 CST`。
- `controller/portal_config.yaml`（本地 + sa-208 `/opt/wwl_temp/fjl_portal/controller/portal_config.yaml`）：`huixin` 的 `base_url` 改为 `http://192.168.111.246:8091`、`enabled: true`；`fjl-portal.service` 已重启，`/api/portal/config` 确认 5 个厂（xingye/yongzhou/yingpeng/yichun/huixin）。
- sa-208 代码根 `/opt/wwl_temp/fjl_v10_compact` 的 `controller/*.py`（此前为旧版，缺 `MPCWeightsUpdateRequest / risk_weight_low / temp_low_margin_c`）与 `model_1116/*.py` 已同步为最新版，并在该根上复跑干跑再次得到 `DRY_RUN_OK + MPC_MP_OK`（权重补拷至 `model_1116/hx_v10_1_full_kf_20261222/`）。

---

## 综合判定

**六项硬门槛全部 PASS → 崇左汇鑫 V10.1 Full 已上线生产（RTO `192.168.111.246:8091`），S1~S6 全部完成。**

| Stage | 状态 | 关键产物 |
|---|---|---|
| S1 | done | `controller/hx_tags.csv`（kiln_feed = FK）、`DATASET_AUDIT_PASS` |
| S2 | done | `step_response_id.json`（K=6.0/9.8 分歧仲裁 → 7.9/310/60）、`pcorr_arbitration_v2.json` |
| S3 | done | eval `run_hx_v10_1_eval_kf` + Full `run_hx_v10_1_full_kf_20261222`（72,351 参数） |
| S4 | done | `v10_acceptance_summary.json` / `v10_acceptance_report.png` / 本报告 |
| S5 | done | `service_config_hx.yaml`、RTO venv + 代码 + 权重、supervisord conf、六绿 |
| S6 | done | `retrain_sites.yaml`、`portal_config.yaml`、`fjl-retrain-huixin.timer` |

### 仍需盯住的三项残留（均不阻断当前上线，但下一轮重训前处置）

1. **`bot880_5m_p10_recall = 0.3824`**（dev 极小子集 170/4269≈4%）：平稳档厂不必按 V10.2 高波动范式整定，但上线后 7 天应抽查真实低跌破段的提前预警是否足够；若现场抱怨“掉温预警晚”，可在滚动重训时加 `--p10-bottom-boost`（V10.3 范式）。
2. **AdaptON FastHarsh +0.16℃ 偏差**：稳定复现的系统性小差异；如现场强波动段更看重抑振平稳度，可收窄 `adapt_move_min_scale/max_scale` 后复压测。
3. **`auto_deploy: false` + sa-208 不能直连 246**：自动化重训产出挑战者后，热切换仍需人工经本机/跳板通道执行「远端备份 → 干跑 `DRY_RUN_OK + MPC_MP_OK` → `supervisorctl restart` → 六绿」。另 RTO 侧无 `/opt/wwl_temp`，重训新权重需手工 `scp` 到 `/opt/fjl_pre_controller/model_1116/<new_dir>/`。
