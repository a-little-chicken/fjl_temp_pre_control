# 已上线后的定期数据集更新、漂移监测与滚动重训手册（Stage 6）

预测器与 MPC 控制器上线后，窑况会随耐火砖磨损、煤种热值切换、替代燃料破碎机状态、季节气候及大修发生缓慢或突发性漂移。本手册规范**「线上漂移监测 → 增量拉数与滚动窗口维护 → 防闭环自激重训 → 冠军 vs 挑战者同卷 PK → 达标才热切换」**完整运维闭环。

---

## 一、重训触发机制（定期节拍 + 漂移事件双触发）

### 1. 定期滚动节拍（Scheduled）
- **常规周度滚动节拍（推荐，`dsh` 自动化编排）**：每周日夜间错峰自动执行（**兴业 周日 21:00 → 永州 周日 23:00 → 宜春 周一 01:00**，串行防抢 GPU），**每周一早上**在 `dsh Chat`（`sa-208:3080`）或统一看板 `sa-208:8091/retrain/` 审阅同卷 PK 与前后精度差异并人工确认是否更新；
- **低频基线节拍**：若某厂无自动化调度条件，仍可按每 **30 ~ 60 天** 手动执行一次增量拉数与健康体检；
- **停窑大修节点**：停窑期间可跳过本周重训（在 `dsh Chat` 记录 `skip`），重新开窑并连续稳定运行 **14 天** 后强制执行一次增量更新与评估。

### 2. 漂移/事件提前触发（Drift-Triggered，满足任一即启动）
从现场 RTO 抽查近 7 天 `logs/control_trace.jsonl`，一键统计核心漂移指标：

```bash
ssh root@<RTO_IP> "python3 -c '
import json, numpy as np
rows = [json.loads(l) for l in open(\"/opt/fjl_pre_controller/logs/control_trace.jsonl\", encoding=\"utf-8\")]
recent = [r for r in rows[-120960:] if r.get(\"T\", 0) > 800]  # 近 7 天开窑 5s 轨迹
imc = np.abs([r[\"imc_off\"] for r in recent if r.get(\"imc_off\") is not None])
stale_pct = np.mean([bool(r.get(\"stale\")) for r in recent]) * 100
print(f\"样本={len(recent):,} | |imc_off| P50={np.median(imc):.2f}℃ P95={np.percentile(imc,95):.2f}℃ | stale={stale_pct:.2f}%\")
'"
```

| 触发条件 | 告警阈值 | 建议动作 |
|---|---|---|
| **IMC 长期稳态偏置扩大** | 近 7 天开窑 $\lvert\text{imc\_off}\rvert$ 中位数 **`> 12 ℃`**（或较上线首周翻倍） | 核查煤质热值/替代燃料热值变化，启动增量更新 + 物理核复核 |
| **预测创新误差持续恶化** | 看板 `5m 创新 RMS (innov_rms_c)` 连续 7 天较上线基准上升 **`> 25%`** | 启动增量更新 + 滚动重训（Champion vs Challenger PK） |
| **工艺/设备结构性变更** | 替代燃料破碎机修复或停运、大换煤种（可用 `hongshi-cement` `mes`/`lims`/`hshb_base` 佐证）、窑大修、O2 探头新增或长期损毁 | 必须先重跑 Stage 2 阶跃响应辨识 + `--o2-mode` 体检，再重训 |
| **点位/量纲漂移** | `stale > 5%` 或某核心点长期缺测/冻结 | 先排查现场仪表与点表，**严禁带坏表数据直接重训** |

---

## 二、增量拉取数据集与滚动窗口维护（无需重拉全年）

使用 `scripts/pull_and_curate_5s.py` 的 **`--append-to`** 与 **`--retain-days`** 模式，仅从既有标准宽表的最后一个时间戳向后增量拉取新增时段（自动保留 2h 重叠防段首断层），原子合并并保留最新 365 天滚动窗口：

```bash
# 1) 本地（内网直连子公司 InfluxDB）执行增量拉取、合并与 6 项质检
python3 scripts/pull_and_curate_5s.py \
  --company <子公司简称或规范名> \
  --tags-csv controller/<site>_tags.csv \
  --append-to ./data_<site>/<site>_5s_all.csv.gz \
  --retain-days 365 \
  --work-dir ./data_<site>_inc_$(date +%Y%m%d) \
  --out-csv ./data_<site>/<site>_5s_all.csv.gz \
  --mv-limit-scale 1.0

# 2) 将更新后的标准 5s 宽表同步至算力机 sa-208
rsync -az --partial ./data_<site>/<site>_5s_all.csv.gz \
  sa@192.168.173.208:/opt/wwl_temp/<site_dir>/<site>_5s_all.csv.gz
```

**核查要点**：
- 确认控制台打印 **`DATASET_AUDIT_PASS`**；
- 核对脚本输出的 **`新旧分布漂移对比 (P50)`**（`decompose_temp / feed_actual / alt_fuel / c1_o2`）与 **`recommended_o2_mode`**；
- 若某厂历史不足 12 个月，可先不传 `--retain-days` 累积全量；超过 12 个月后固定 `--retain-days 365`，防止旧季节/旧窑况稀释近期动力学且控制文件体积在 ~1.5 GB 以内。

---

## 三、物理核复核与“已上线 MPC 数据”重训控制论红线

### 3.1 何时需要重跑 Stage 2（双燃料阶跃响应辨识）？
- **常规月度滚动更新**（无大修、无破碎机改造、无大幅换煤、`|imc_off|` 未剧烈漂移）：直接沿用现役 `best.pt["config"]` 中的 6 个双燃料阶跃参数（`coal_gain / coal_tau / coal_dead / af_gain_scale / af_tau / af_dead`）即可；
- **发生结构性工况变化或 `|imc_off|` 显著漂移**：必须在最新数据集上重跑 `model_1116/identify_plant_step_response.py`（并叠加独立高波动段条件零残余偏相关检验），核对 $K_u$、$|\beta_2|$、$\tau_u$、$\theta_{\text{af}}$、`kinetics_supported` 及 O2 有效率是否变化，再决定是否更新物理核。
- **应对近期工况/煤质漂移的因果样本重加权（宜春 V10.3 范式）**：在保留 365 天大样本防止过拟合的同时，滚动重训建议启用严格因果近期衰减 + 历史波动烈度加权（`--recency-halflife-days 45 --vol-boost 1.5`，下限自动钳制 `0.15` 防遗忘），既能紧贴最新煤质/替代燃料工况，又不丢弃季节性样本。

### 3.2 关键防坑：已投运 V10.1 MPC 后的重训闭环权重规则（严防“错误旧控回声室”）
> **第一性原理拆解**：
> 1. V10.1 的核心训练目标 **`l_es`（反事实自由轨迹 Energy Score）** 是在 $y_{\text{free}} = y_{\text{true}} - \Delta T_{\text{forced}}(u_{\text{actual}})$ 上计算的——只要物理核准确，无论现场跑的是旧 PID+DMC、手动操作，还是新 V10.1 MPC，**反事实剥离后的自由演进真值 $y_{\text{free}}$ 都是控制器无关（Policy-Invariant）的**。
> 2. **但闭环对齐项 `l_cl`（`--cl-reg-weight`）** 内部仿真的是**旧版线性 PID+DMC 控制器**（由 `calibrate_controller_scale()` 拟合）。一旦新数据里大部分全自动段跑的是我们自己的 **V10.1 MPC**，旧线性控制器拟合度 `ctrl_params["val_du_corr"]` 会显著下跌；此时若继续给高 `--cl-reg-weight 0.80`，会用错误的旧控假设去扭曲自由演进预测！

**执行铁律（按 `protocol.json["ctrl_params"]["val_du_corr"]` 自动判定）**：
| `val_du_corr` 实测区间 | 含义 | 重训 `--cl-reg-weight` 建议 | 主验收裁判指标 |
|---|---|---|---|
| **`>= 0.70`** | 数据集主体仍为旧 PID/DMC 控温期 | 沿用 `0.60 ~ 0.80` | `free_w_rmse` + `cl_w_rmse` + 6h 闭环 MPC |
| **`0.45 ~ 0.70`** | 旧控与 V10.1 MPC 混合运行期 | **下调至 `0.20 ~ 0.40`** | **`free_w_rmse`** + 真实事件回放 + 6h 闭环 MPC |
| **`< 0.45`** | 已全面长期投运 V10.1 MPC | **设为 `0.0`**（纯反事实自由轨迹训练） | **`free_w_rmse`** + 真实事件回放 + 6h 闭环 MPC |

---

## 四、冠军 vs 挑战者（Champion vs Challenger）同卷 PK 与晋级门禁

**核心纪律：严禁拿“旧模型在 3 个月前旧考卷上的 RMSE”与“新模型在最新考卷上的 RMSE”直接对比，也严禁不经 PK 就覆盖线上模型！**

### 第 1 步：训练挑战者评测版（`Challenger Eval`）
在最新滚动数据集上用 `--split-mode auto_days --dev-days 14 --blind-days 14 --post-blind-days 0`（或 `auto_ratio`），确保**最新 14 天完全留作未见盲测考卷**，训练候选挑战者 `run_<site>_v10_1_retrain_<YYYYMMDD>_eval/best.pt`。

### 第 2 步：运行同卷 PK 验收 CLI（现役冠军 vs 候选挑战者）
使用 `controller/eval_v10_acceptance.py` 的 **`--champion-ckpt`** 参数，在同一份最新 14 天未见开窑窗口与同一段 6h 强波动段上，对**现役生产冠军 `best.pt`** 与**挑战者评测版 `best.pt`** 做同台公平对决：

```bash
PYTHONPATH=.:model_1116 python3 controller/eval_v10_acceptance.py \
  --ckpt model_1116/run_<site>_v10_1_retrain_<YYYYMMDD>_eval/best.pt \
  --champion-ckpt model_1116/<现役生产冠军目录>/best.pt \
  --pk-days 14 \
  --csv /path/to/<site>_5s_all.csv.gz \
  --out-dir model_1116/run_<site>_v10_1_retrain_<YYYYMMDD>_eval
```

脚本会在 `v10_acceptance_summary.json["champion_vs_challenger"]` 中输出精确差值并自动给出判定：
- **`PROMOTE_CHALLENGER`（允许晋级）**：同时满足
  1. 挑战者通过全部 Stage 4 五维硬门槛（含 `V10_PhysicsAudit` 3/3 绿灯、`nan_count == 0`、`CPU P50 < 20 ms`）；
  2. 同卷近 14 天策略无关自由精度 `delta_free_w_rmse_c <= +0.20 ℃`；
  3. 自由精度或 6h 闭环 `Nominal / FastHarsh` 至少一项明确优于现役冠军（且 `FastHarsh` 未恶化 `> +0.50 ℃`）。
- **`HOLD_CHAMPION`（维持现役不动）**：若挑战者未胜出，**立即停止**，保留现役生产模型不动，并记录本次漂移体检结果备查。

### 第 2.5 步：强制记录重训前后精度差异（Delta 台账）
每轮同卷 PK 完成后，无论判定为 `PROMOTE_CHALLENGER` 还是 `HOLD_CHAMPION`，**必须**将 `before`（现役冠军）、`after`（挑战者）与 `delta = after - before`（负值代表改善）写入统一账本：
- 单轮快照：`/opt/wwl_temp/fjl_retrain_runs/<site>_<YYYYMMDD>/state.json`
- 跨周趋势台账：`/opt/wwl_temp/fjl_retrain_runs/retrain_history.jsonl`（核心列：`free_w_rmse_c`、`cl_w_rmse_c`、`nominal_rmse_c`、`fastharsh_rmse_c`、`cpu_p50_ms`）
- 交互与呈现：通过 `dsh` MCP 插件（[automation/fjl_mlops_mcp.py](file:///Users/wuweilong/Desktop/研发/fjl_temp_pre/automation/fjl_mlops_mcp.py)）支持在 `dsh Chat` 直接询问前后精度变化、归因并录入审批（`approve / hold / skip`），同时在 `http://192.168.173.208:8091/retrain/` 实时渲染节点流程图与周度精度对比表。

### 第 3 步：全量锁模并零停机热切换上线
仅当判定为 **`PROMOTE_CHALLENGER`** 且经人工复核四联验收图确认后：
1. 带完全相同的物理核、`--o2-mode`、`--disable-kinetics`（如适用）、特征开关和 `--cl-reg-weight`，在最新全量数据集上执行 `--full-train` 锁模产出 `run_<site>_v10_<ver>_full_<YYYYMMDD>/best.pt`；
2. 若本次重训变更了物理核 $(K_u, \tau_{u0}, \theta_{u0})$，**必须同步按锁定短窗（`P=600s, M=90~100s`）动态矩阵能量比 $\rho$ 重算并更新 YAML 中的 `w_move / w_accel`**；
3. 对锁模版再次核验 `V10_PhysicsAudit` 3/3 绿灯后，严格按 **Stage 5**（[生产部署、验证与 10 秒回滚手册](./production_deploy_runbook.md)）执行「远端备份旧版（含 `v10_compact_forecaster.py`）→ 同步权重 → `DRY_RUN_OK + MPC_MP_OK` 干跑 → 平滑重启 → 6 条绿灯验收」；
4. 将旧版权重与配置归档留存（至少保留最近 2 个生产版本），确保上线后发现任何异常可在 **10 秒内回滚**。
