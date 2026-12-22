# Stage 1~6 执行契约、状态卡 Schema 与故障速查表（L2 按需披露）

> 本文件由 `SKILL.md` 在进入具体执行阶段时按需加载，承载精确的 JSON 契约、降级 CLI 命令与高频报错修法。

---

## 1. 单厂状态卡 `<SITE_DIR>/site_manifest.json` 标准 Schema

每完成一个 Stage 必须原子更新本文件；发生上下文压缩或重开会话时，仅需读取本文件即可 100% 恢复状态。

```json
{
  "site_id": "<site>",
  "company": "<子公司简称>",
  "site_dir": "/opt/wwl_temp/<site>_fjl",
  "tags_csv": "/opt/wwl_temp/<site>_fjl/controller/<site>_tags.csv",
  "csv_path": "/opt/wwl_temp/<site>_fjl/<site>_5s_all.csv.gz",
  "control_dt_s": 5.0,
  "mv_limit_scale": 1.0,
  "temp_low_margin_c": 3.0,
  "rto_host": "root@<RTO_IP>",
  "physics": {
    "coal_gain": 8.0, "coal_tau": 260.0, "coal_dead": 45.0,
    "af_gain": 3.0, "af_tau": 300.0, "af_dead": 180.0,
    "o2_mode": "off", "disable_kinetics": false, "kernel_order": 2
  },
  "model_profile": "V10.1",
  "use_global_precursors": false,
  "stage_status": { "S1": "done", "S2": "done", "S3": "running", "S4": "pending", "S5": "pending" },
  "last_run_dir": "/opt/wwl_temp/<site>_fjl/run_<site>_v10_1_eval",
  "champion_ckpt": null
}
```

---

## 2. 降级 CLI 精确契约（仅在无 `fjl-mlops` MCP 时使用）

> 算力机唯一权威根目录：`$CODE_ROOT=/opt/wwl_temp/fjl_v10_compact`，拉数脚本：`$PULL_SCRIPT=/opt/wwl_temp/fjl_portal/scripts/pull_and_curate_5s.py`。

| Stage | 降级 CLI 命令模板 | 关键易错点与通过标志 |
|---|---|---|
| **S1 拉数质检** | `python3 $PULL_SCRIPT --tags-csv <tags_csv> --out-csv <out_csv> --work-dir <work_dir> --mv-limit-scale <scale>`（增量加 `--append-to <old_csv> --retain-days 365`） | `tags_csv` **必须为标准英文信号名**；强制输出 `DATASET_AUDIT_PASS` 且新增段非空率 `>=50%` |
| **S2 阶跃辨识** | `PYTHONPATH=$CODE_ROOT:$CODE_ROOT/model_1116 python3 $CODE_ROOT/model_1116/identify_plant_step_response.py --csv <csv> --out-dir <site_dir>/step_id_out` | 严禁单用 SP-IV（$F \le 20$ 作废）；分歧 `>25%` 用条件偏相关 $\to 0$ 裁决 |
| **S3 评测训练** | `PYTHONPATH=$CODE_ROOT:$CODE_ROOT/model_1116 python3 -u $CODE_ROOT/model_1116/v10_compact_forecaster.py --csv <csv> --output <out_dir> --split-mode auto_ratio --split-ratios 0.70,0.10,0.10,0.10 --o2-mode <on\|off> --coal-gain <K> --coal-tau <tau> --coal-dead <dead> --af-tau <af_tau> --af-dead <af_dead> --kernel-order 2 --epochs 12` | 输出目录参数是 **`--output`**（不是 `--out-dir`）；V10.3 高波动厂（开窑 `std(T)>=22℃`）加 `--use-global-precursors --use-kinematic-amp --use-amp-scale-gate --aux-lmax-weight 0.25 --aux-dp-weight 0.15 --p10-bottom-boost 1.5 --recency-halflife-days 45 --vol-boost 1.5 --mean-loss-weight 0.35 --route-nll-weight 0.10` |
| **S3 全量锁模** | 仅将切分参数替换为 `--full-train --dev-days 14`，其余物理核与开关 **100% 逐字继承** | 锁模后复核 `V10_PhysicsAudit 3/3` |
| **S4 五维验收** | `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$CODE_ROOT:$CODE_ROOT/model_1116 python3 $CODE_ROOT/controller/eval_v10_acceptance.py --ckpt <best.pt> [--champion-ckpt <champ.pt> --pk-days 14] --cl-hours <2.0\|6.0> --csv <csv> --out-dir <out_dir>` | **必须设单线程环境变量**防 CPU 延迟虚高；`blind==0` / 突发 `NaN` / `CPU P50>20ms` 一票否决 |
| **S5 阻尼计算** | `python3 .agents/skills/fjl-calciner-mlops/scripts/calc_mpc_damping.py --dt <dt> --coal-gain <K> --coal-tau <tau> --coal-dead <dead>` | 输出 `MPC_DAMPING_CALC_OK`；上线前生产 venv 干跑必须同时输出 `DRY_RUN_OK + MPC_MP_OK` |

---

## 3. Stage 2 & Stage 3 精确 `if/else` 决策表

1. **动力学开关**：`IF sp_step_kinetics.kinetics_supported == true` → 启用；`ELSE`（或有效事件 `<30`）→ 强制 `--disable-kinetics`。
2. **氧量模式**：`IF 无表/坏表 OR c1_o2_mask_frac >= 0.40 OR recommended_o2_mode == "off"` → `off`；`ELSE` → 先 `on`，盲测劣化改 `off`。
3. **替代燃料核**：`IF has_alt_fuel == false OR af_on_pct < 1.0` → `--af-gain-scale 0.0`；`ELSE` 采纳 `rec_af_tau / rec_af_dead`，`af_gain = min(k_af_event, 0.55*|β2|*K_u)`。
4. **架构档位**：`IF 开窑 std(T) < 22℃ AND (P95-P5) < 85℃` → `V10.1`；`ELSE` → `V10.3`。
5. **周度重训 `cl_reg_weight`**：读现役 `protocol.json["ctrl_params"]["val_du_corr"]`：`>=0.70 → 0.60`，`[0.45,0.70) → 0.25`，`<0.45 → 0.0`。

---

## 4. 高频故障唯一标准修法

| 报错 / 异常 | 根因 | 唯一标准修法 |
|---|---|---|
| 增量合并报“缺少标准英文核心列”或“新增段非空率 `<50%`” | 点表仍用中文信号名或位号/节点失效 | 将 `tags.csv` 统一为标准英文 Schema 并核查 `node` 与 InfluxDB 转发端口 |
| `v10_compact_forecaster.py` 报 `unrecognized arguments: --out-dir` | 参数名写错 | 统一使用 **`--output`** |
| `CUDA out of memory` | 选了高占卡或 `batch_size` 过大 | 使用自动选卡 MCP 工具或切至空闲显存最大卡并将 `--batch-size` 降至 `128` |
| `CPU P50 > 20ms`（如 `200ms+`） | 多核 OpenMP 线程争抢 | 强制注入 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` |
| 验收四联图中文变成方块 `□□□` | Linux 缺 CJK 字体注册 | 确认使用最新版 `eval_v10_acceptance.py`（已内置 `_configure_cjk_font()`） |
| `/health` 报 `missing_critical_tags` 或 `stale: true` | YAML 点位/节点拼错或无表厂残留 `c1_o2` | 对照 `<SITE>_tags.csv` 核对 `node`；`o2_mode=off` 厂删除 `tags.c1_o2` |
