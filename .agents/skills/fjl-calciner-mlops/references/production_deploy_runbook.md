# 生产部署、实时闭环验收与 10 秒回滚手册

适用于所有部署在现场 RTO 工控机（如兴业 `root@192.168.172.224:/opt/fjl_pre_controller/`、鹰鹏 `root@192.168.165.16:/opt/fjl_pre_controller/`）的 `supervisord` 托管预测控制子服务；重度 GPU 训练统一在算力服务器 `sa@192.168.173.208`（备选 `sa@100.80.232.116`）完成后拉回权重再上传至现场 RTO。

---

## 0. 全新 RTO 工控机首次冷启动环境搭建（空白服务器必做）

若目标子公司为**首次部署**（`/opt/fjl_pre_controller` 尚不存在），先按以下 4 步初始化生产运行环境；已有现役服务热更新请直接跳至第 1 节。

### 0.1 创建目录与 Python 虚拟环境（纯 CPU 版依赖）
```bash
TARGET="root@<RTO_IP>"
APP_DIR="/opt/fjl_pre_controller"

ssh "$TARGET" "
  mkdir -p $APP_DIR/{controller,model_1116,logs}
  python3 -m venv $APP_DIR/venv
  $APP_DIR/venv/bin/pip install --upgrade pip
  $APP_DIR/venv/bin/pip install \
    torch --index-url https://download.pytorch.org/whl/cpu
  $APP_DIR/venv/bin/pip install \
    numpy pandas scipy pyyaml starlette uvicorn pydantic requests influxdb
"
```
> 若现场工控机无外网，可先从兴业或其他已部署 RTO 打包 `/opt/fjl_pre_controller/venv` 或离线 wheelhouse 拷贝安装。

### 0.2 配置 `supervisord` 托管与 `INFLUX_PASSWORD` 环境变量
在远端写入 `/etc/supervisord.d/fjl_pre_controller.ini`（Ubuntu/Debian 路径通常为 `/etc/supervisor/conf.d/fjl_pre_controller.conf`）：
```ini
[program:fjl_pre_controller]
directory=/opt/fjl_pre_controller
command=/opt/fjl_pre_controller/venv/bin/python -u controller/service.py --config controller/service_config.yaml --port 8091
user=root
autostart=true
autorestart=true
startsecs=5
stopasgroup=true
killasgroup=true
environment=INFLUX_PASSWORD="<现场InfluxDB密码>",PYTHONPATH="/opt/fjl_pre_controller:/opt/fjl_pre_controller/model_1116"
stdout_logfile=/opt/fjl_pre_controller/logs/supervisor.stdout.log
stderr_logfile=/opt/fjl_pre_controller/logs/supervisor.stderr.log
stdout_logfile_maxbytes=20MB
stderr_logfile_maxbytes=20MB
stdout_logfile_backups=3
stderr_logfile_backups=3
```
加载配置并确认进程注册成功：
```bash
ssh "$TARGET" "supervisorctl reread && supervisorctl update && supervisorctl status fjl_pre_controller"
```

### 0.3 APC 平台侧接口契约（`controller/script_file_fjl_control.py`）
- APC 平台每 5s 调用 `POST http://<RTO_IP>:8091/v1/control`（请求体传入 `mv_low / mv_high / dmv_max / temp_low / temp_high / sp / mv_current`，不传项自动取 IoT 实时值或 YAML 默认值）；
- 将回包 JSON 作为 `control_response` 喂入 APC 校验节点 `controller/script_file_fjl_control.py`（同时传入旧控备用目标 `fallback_mv_target`），节点自动校验 `ok / ready / stale_warning / 限幅 / |dmv| <= dmv_max` 后输出 `mv_target` 与 `mpc_valid (0/1)`，通讯异常时毫秒级无扰切回旧控。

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
3. `/health` 返回：`status: "ok"`、`ready: true`、`company` 与 `site_label` 正确、`model_arch: "v10_compact"`、`o2_mode` 与该厂一致（`"on"` 或 `"off"`）、`poll_err_count: 0`、`missing_critical_tags: []`；
4. `control_trace.jsonl` 最新数拍显示：`stale: false`、`miss: []`、`tau_s` 在 `[151, 265]` 内随工况合理波动、`r_scale` 在 `[0.45, 1.60]` 内、`ms < 50`；
5. **O2 传感器双模式核验**：
   - **有 O2 厂（`o2_mode == "on"`）**：确认 `tags:` 已配 `c1_o2`（或 `decomp_o2`）且实时值正常，反吹时自动屏蔽不产生煤量跳变；
   - **无 O2 厂（`o2_mode == "off"`）**：`tags:` 无需配置 O2 位号，服务自动跳过 O2 采集（零缺测告警），`c1_o2_pct` 为 `null`，看板顶部清晰展示 `O2=无传感器`；
6. 浏览器打开 `http://<RTO_IP>:8091/dashboard`（看板自动检测 `ui_version` 热刷新），核对顶部子公司徽章（如 `🏭 兴业`）与浏览器标签页 `[兴业] 分解炉尾煤预测控制看板 (V10.1 TCN动力学)`。
7. **上线后工艺效果复盘（可选，已配 `hongshi-cement` MCP 时）**：稳定运行 7~14 天后，可结合 `hongshi-cement` 的 `mes.v2_metric_query`（熟料 `f-CaO` / 烧成台时）与 `industry_metrics.metric_query`（整点指标）对比上线前后炉温标准差、尾煤动作平稳度与熟料质量收益。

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
