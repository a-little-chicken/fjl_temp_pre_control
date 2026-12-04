# 生产部署、实时闭环验收与 10 秒回滚手册

适用于所有部署在现场 RTO 工控机（如兴业 `root@192.168.172.224:/opt/fjl_pre_controller/`、鹰鹏 `root@192.168.165.16:/opt/fjl_pre_controller/`）的 `supervisord` 托管预测控制子服务；重度 GPU 训练统一在算力服务器 `sa@192.168.173.208`（备选 `sa@100.80.232.116`）完成后拉回权重再上传至现场 RTO。

---

## 1. 部署前现役状态探查

```bash
TARGET="root@<RTO_IP>"
APP_DIR="/opt/fjl_pre_controller"
SVC_NAME="fjl_pre_controller"

ssh "$TARGET" "
  supervisorctl status $SVC_NAME
  curl -s http://127.0.0.1:8091/health && echo ''
  ls -la $APP_DIR/controller $APP_DIR/model_1116
"
```

---

## 2. 完整备份现役版本（强制步骤）

```bash
BAK_DIR="$APP_DIR/backup_$(date +%Y%m%d_%H%M)"
ssh "$TARGET" "
  mkdir -p $BAK_DIR $APP_DIR/model_1116/<NEW_CKPT_DIR>
  cp -a $APP_DIR/controller/{service.py,mpc_controller.py,iot_buffer.py,dashboard.html,service_config.yaml} $BAK_DIR/
  cp -a $APP_DIR/model_1116/control_forecast.py $BAK_DIR/
  ls -la $BAK_DIR
"
```

---

## 3. 同步代码、锁模权重与生产配置

```bash
# 1) 同步模型代码与 V10.1 Full 锁模权重 (~509 KB)
scp model_1116/control_forecast.py model_1116/v10_compact_forecaster.py \
    "$TARGET:$APP_DIR/model_1116/"
scp model_1116/<NEW_CKPT_DIR>/{best.pt,protocol.json,all_splits_metrics.json} \
    "$TARGET:$APP_DIR/model_1116/<NEW_CKPT_DIR>/"

# 2) 同步控制器、服务引擎、看板与配置
scp controller/service.py controller/mpc_controller.py controller/iot_buffer.py \
    controller/dashboard.html controller/<SITE_CONFIG>.yaml \
    "$TARGET:$APP_DIR/controller/"
```
> 若远端配置文件固定名为 `service_config.yaml`，请将 `<SITE_CONFIG>.yaml` 拷贝为 `$APP_DIR/controller/service_config.yaml`。

---

## 4. 重启前零停机干跑校验（Dry-Run，强制步骤）

**绝不允许未干跑就直接重启线上服务！** 在生产 venv 内加载真实配置并实例化引擎：

```bash
ssh "$TARGET" "cd $APP_DIR && $APP_DIR/venv/bin/python -c '
import yaml
from controller.service import V9ControlEngine
cfg = yaml.safe_load(open(\"controller/service_config.yaml\", encoding=\"utf-8\"))
eng = V9ControlEngine(cfg)
print(\"DRY_RUN_OK:\", eng.site_label, eng.model_arch, eng.model_version, eng.ckpt_path)
print(\"active_fields:\", eng.buffer.active_fields)
'"
```
确认输出 `DRY_RUN_OK` 且 `site_label`、`model_arch`、`c1_o2`（如启用）均正确后再进入第 5 步。

---

## 5. 平滑重启与实时闭环验收

```bash
ssh "$TARGET" "
  supervisorctl restart $SVC_NAME
  sleep 12
  echo '=== STATUS ===' && supervisorctl status $SVC_NAME
  echo '=== HEALTH ===' && curl -s http://127.0.0.1:8091/health && echo ''
  echo '=== TRACE (LAST 5) ===' && tail -n 5 $APP_DIR/logs/control_trace.jsonl
  echo '=== STDERR (LAST 8) ===' && tail -n 8 $APP_DIR/logs/supervisor.stderr.log
"
```

### 线上验收 6 条绿灯标准
1. `supervisorctl status` 为 `RUNNING` 且无反复重启；
2. `supervisor.stderr.log` 打印 `InfluxDB 60min 冷启动回填完成: 720 / 240 步` 与 `Application startup complete`；
3. `/health` 返回：`status: "ok"`、`ready: true`、`company` 与 `site_label` 正确、`model_arch: "v10_compact"`、`poll_err_count: 0`、`missing_critical_tags: []`；
4. `control_trace.jsonl` 最新数拍显示：`stale: false`、`miss: []`、`tau_s` 在 `[151, 265]` 内随温度/氧量合理波动、`r_scale` 在 `[0.45, 1.60]` 内、`ms < 50`；
5. 若接入 `c1_o2`，确认 `c1_o2` 非空且在正常区间（若现场正巧反吹，确认自动屏蔽且不产生异常煤量跳变）；
6. 浏览器打开 `http://<RTO_IP>:8091/dashboard`（看板自动检测 `ui_version` 热刷新），核对顶部子公司徽章（如 `🏭 兴业`）与浏览器标签页 `[兴业] 分解炉尾煤预测控制看板 (V10.1 TCN动力学)`。

---

## 6. 紧急 10 秒一键回滚

若上线后发现任何异常（采集报错、数据陈旧、煤量动作不符合现场工艺预期）：

```bash
ssh "$TARGET" "
  cp -a $BAK_DIR/{service.py,mpc_controller.py,iot_buffer.py,dashboard.html,service_config.yaml} $APP_DIR/controller/
  cp -a $BAK_DIR/control_forecast.py $APP_DIR/model_1116/
  supervisorctl restart $SVC_NAME
  sleep 10
  curl -s http://127.0.0.1:8091/health && echo ''
"
```
10 秒即可完整回退至旧版服务与权重。
