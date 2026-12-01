#!/usr/bin/env bash
# 在无现场配置、无网络采集的独立沙箱内验证鹰鹏权重；不会启动 controller/service.py。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
TARGET='鹰鹏-RTO'
ROOT='/opt/fjl_pre_controller'
MODEL='model_1116/yp_control_forecast_v9_full_20261201'
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15)
"${SSH[@]}" "$TARGET" "test -f '$ROOT/.env-clone-complete'"
# 本地现有鹰鹏训练权重仅用于软件兼容性验证，不放入正式服务部署目录。
tar -C "$REPO" -czf - \
  model_1116/control_forecast.py model_1116/loss_and_metrics.py \
  model_1116/exp_route_a_disturb_observer.py model_1116/exp_route_c_multi_scenario.py \
  model_1116/train_control_forecast.py model_1116/deploy_v9_predictor.py \
  model_1116/test_control_forecast.py "$MODEL/best.pt" "$MODEL/protocol.json" \
  | "${SSH[@]}" "$TARGET" "tar --no-same-owner -xzf - -C '$ROOT/env_validation'"
"${SSH[@]}" "$TARGET" "set -e; source '$ROOT/activate_env.sh'; cd '$ROOT/env_validation'; python -m pytest -q model_1116/test_control_forecast.py; python model_1116/deploy_v9_predictor.py --checkpoint-dir '$MODEL' --threads 4 --bench-iters 100 --out-json '$ROOT/env_setup/yp_model_cpu_audit.json'" \
  | tee "$HERE/evidence/model_validation.log"
scp -q "$TARGET:$ROOT/env_setup/yp_model_cpu_audit.json" "$HERE/evidence/yp_model_cpu_audit.json"
# 代码/模型清单用于识别验证对象，防止把软件验收误认为已经现场投运。
"${SSH[@]}" "$TARGET" "set -eo pipefail; cd '$ROOT/env_validation'; find model_1116 -type f ! -path '*/__pycache__/*' ! -path '*/.pytest_cache/*' -print0 | sort -z | xargs -0 sha256sum" \
  > "$HERE/evidence/validation_files_sha256.txt"
