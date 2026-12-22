---
name: fjl-calciner-mlops
description: >-
  Standard operating procedure for the end-to-end delivery and automated lifecycle
  operations of cement calciner coal-feed prediction & MPC systems (V10.1-V10.3 TCN +
  short-horizon robust MPC). Trigger whenever onboarding a new plant/kiln line (tag
  auditing, 5s dataset curation, dual-fuel step-response identification, model training,
  5-dimension acceptance gating, zero-downtime RTO deployment & rollback) or running
  ongoing MLOps on live plants (weekly/drift-triggered incremental retraining,
  champion-vs-challenger PK, degradation diagnosis, and release packaging via
  fjl-mlops MCP / dsh). Do not use for ad-hoc InfluxDB curve lookups (use iiot-platform)
  or pure theoretical Q&A.
---

# 分解炉尾煤预测与控制通用 MLOps 协议 (`fjl-calciner-mlops`)

> **渐进式披露原则**：本文件仅承载 **全局状态机、不可逾越红线、阶段路由与按需加载指针**。
> 执行任一阶段前，优先调用对应的 **`fjl-mlops` MCP 异步原子工具**；仅在需要具体 CLI 契约、决策阈值或单厂细则时，再按路由表按需读取 `references/` 中对应文档。

---

## 1. 环境自适应与执行铁律

1. **运行拓扑自适应**：若当前宿主机即 GPU 算力机（如 `sa-208` 上的 `dsh`），直接本机执行（无需 `ssh`），唯一权威代码根目录固定为 `$CODE_ROOT=/opt/wwl_temp/fjl_v10_compact`；严禁去其他子公司历史目录比对源码副本或反复 `sed/grep` 同一脚本。
2. **MCP 优先、严禁 `sleep` 轮询**：有 `fjl-mlops` MCP 工具时必须优先调用异步工具拿 `run_id / pid`；严禁在 `bash` 中同步跑长脚本或写 `sleep 240; tail` 阻塞会话。
3. **单一状态卡防失忆**：每完成一个 Stage，必须更新 `<SITE_DIR>/site_manifest.json`（Schema 见 [execution_contracts.md](./references/execution_contracts.md)）；上下文压缩或恢复会话时，仅读此文件即可接续。
4. **六条绝对红线**：① 缺信息必停（STOP-AND-ASK）；② 不见 `PASS` 不推进；③ 对现场 IoT 严格只读不写点；④ 严禁跨厂串物理核/阻尼或跨代架构错配；⑤ 严禁跳过远端备份与双门禁干跑（`DRY_RUN_OK + MPC_MP_OK`）重启生产；⑥ 严禁将 `.pt`、原始 5s CSV 或明文密码提交 `git`。

---

## 2. 两条通用业务路由

- **路径 A · 新窑线首次接入**：`S1 测点与质检` → `S2 阶跃辨识` → `S3 评测训练与锁模` → `S4 五维验收` → `S5 零停机上线`
- **路径 B · 已上线窑线持续运维**：`S6 增量拼接 → 物理核继承 → 训练 → 同卷 PK → 劣化归因 → 人工确认` →（仅当 `PROMOTE` 且获批锁模后）`S5 零停机上线`

---

## 3. 六阶段按需披露路由表（L1 → L2）

| 阶段 | 核心目标 | 首选 `fjl-mlops` MCP 工具 | 放行 `PASS` / 停机闸门 `STOP` | 按需加载文档（仅进本阶段时读取） |
|---|---|---|---|---|
| **S1 数据** | 双源点表定稿、5s 拉数与 6 项质检 | `fjl_audit_dataset` | 🛑 **G1 确认点表/倍率/周期**；`DATASET_AUDIT_PASS` + 新增段非空 `>=50%` | [subsidiary_onboarding_checklist.md](./references/subsidiary_onboarding_checklist.md) · [dataset_curation_standard.md](./references/dataset_curation_standard.md) |
| **S2 辨识** | 四路无偏辨识 6 核参数、`O2` 与动力学开关 | `fjl_run_step_id` | 🛑 **G2 工艺确认 6 核与开关**（严禁单用 SP-IV） | [step_response_identification.md](./references/step_response_identification.md) |
| **S3 训练** | 按波动烈度选 V10.1/V10.3 训练评测版与 Full 锁模 | `fjl_run_train_and_eval` | 🛑 **G3 审阅报告批准锁模**；Full 须 100% 继承核与开关 | [tuning_and_reporting_playbook.md](./references/tuning_and_reporting_playbook.md) |
| **S4 验收** | 五维硬门槛（离线/物理/突发+延迟/短窗闭环/契约） | 同上自动串联 | 🛑 **G4 五维一票否决**（`blind>0`、非 `NaN`、`CPU P50<20ms`、`PhysicsAudit 3/3`） | [verification_gates_and_metrics.md](./references/verification_gates_and_metrics.md) |
| **S5 部署** | 算准短窗阻尼、远端备份、双门禁干跑、重启或 10s 回滚 | `fjl_calc_mpc_damping` | **`MPC_DAMPING_CALC_OK`** + **`DRY_RUN_OK`** + **`MPC_MP_OK`** + 🛑 **G5 确认重启窗口** | [production_deploy_runbook.md](./references/production_deploy_runbook.md) |
| **S6 运维** | 周度/漂移触发 `T1→T6` 自动重训、PK、归因与审批 | `fjl_list_retrain_status` · `fjl_trigger_retrain` · `fjl_pull_incremental` · `fjl_cancel_run` · `fjl_get_run_log` · `fjl_get_accuracy_history` · `fjl_record_review_decision` · `fjl_trigger_release_build` | 仅 **`PROMOTE_CHALLENGER`** + 人工 `approve` 准许 T6 锁模打包；劣化自动输出归因卡片 | [periodic_retraining_runbook.md](./references/periodic_retraining_runbook.md) |

> **降级 CLI 契约、精确 `if/else` 决策阈值、`site_manifest.json` 模板与高频故障速查**：按需读取 [execution_contracts.md](./references/execution_contracts.md)。

---

## 4. 不可逾越的硬红线速览

- **短窗时域红线**：优化终点 `pred_end_s = 600.0`（10min）、`horizon_decay = 0.030`、控制时域 `move_block_seconds` 总长 `90~100s`（5s 厂 `[5,15,30,40]` / 10s 厂 `[10,20,30,40]`）。
- **跨厂阻尼换算**：必须按优化窗动态矩阵能量比 $\rho$ 换算（温和积极档 $w_{\text{move}}\approx 2\times 75\rho,\ w_{\text{accel}}\approx 2\times 8\rho$），严禁照抄他厂。
- **质量一票否决**：点表必为标准英文列、增量新增段非空率 `>=50%`、单线程 `OMP_NUM_THREADS=1` 评测 `CPU P50 < 20ms`、`blind > 0` 且突发回放零 `NaN`。
