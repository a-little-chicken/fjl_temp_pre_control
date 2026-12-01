#!/usr/bin/env bash
# 从兴业只读克隆已验证依赖；仅在鹰鹏新目录中操作，不修改/重启任何服务。
set -euo pipefail
SOURCE='兴业-RTO'
TARGET='鹰鹏-RTO'
BASE='/opt/crust-warning-xingye-test/miniconda'
ROOT='/opt/fjl_pre_controller'
HERE="$(cd "$(dirname "$0")" && pwd)"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
mkdir -p "$HERE/evidence"

# 默认拒绝覆盖；只有本脚本创建且尚未完成的目录允许显式 --resume 重传。
if [[ $# -eq 1 && "${1:-}" == '--resume' ]]; then
  "${SSH[@]}" "$TARGET" "test -f '$ROOT/.env-clone-in-progress'"
elif [[ $# -ne 0 ]]; then
  echo '仅支持无参数或 --resume' >&2
  exit 2
else
  "${SSH[@]}" "$TARGET" "set -e; test ! -e '$ROOT' || { echo '目标目录已存在，拒绝覆盖' >&2; exit 1; }; mkdir '$ROOT'; touch '$ROOT/.env-clone-in-progress'"
fi
"${SSH[@]}" "$TARGET" "set -e; test \"\$(uname -m)\" = x86_64; test \"\$(getconf GNU_LIBC_VERSION)\" = 'glibc 2.17'"
if [[ ! -f "$HERE/evidence/supervisor_before.txt" ]]; then
  "${SSH[@]}" "$TARGET" 'supervisorctl status || true' > "$HERE/evidence/supervisor_before.txt"
fi
"${SSH[@]}" "$SOURCE" "$ROOT/venv/bin/python - --out -" \
  < "$HERE/verify_env.py" > "$HERE/evidence/source_environment.json"
"${SSH[@]}" "$SOURCE" "$ROOT/venv/bin/python -m pip list --format=freeze --disable-pip-version-check" \
  > "$HERE/evidence/requirements-xingye.txt"
"${SSH[@]}" "$TARGET" "set -e; mkdir -p '$ROOT/python310' '$ROOT/logs' '$ROOT/env_setup' '$ROOT/env_validation'; touch '$ROOT/.env-clone-in-progress'"
printf '正在复制独立 Python 运行时……\n'

# 通过本地流式中转；剔除其他项目、Conda 管理包/缓存及字节码。
"${SSH[@]}" "$SOURCE" "tar -C '$BASE' --exclude='lib/python3.10/site-packages' --exclude='__pycache__' --exclude='*.pyc' --exclude='*.pyo' -czf - bin/python3.10 lib include ssl share/zoneinfo share/terminfo" \
  | "${SSH[@]}" "$TARGET" "tar --no-same-owner -xzf - -C '$ROOT/python310'"
"${SSH[@]}" "$TARGET" "set -e; ln -sfn python3.10 '$ROOT/python310/bin/python'; ln -sfn python3.10 '$ROOT/python310/bin/python3'; '$ROOT/python310/bin/python3.10' -m venv --without-pip '$ROOT/venv'"
printf '正在复制 PyTorch 及全部第三方依赖……\n'
# venv 在两端路径相同，CLI shebang 无需替换；Python 链接与激活脚本必须由目标重新生成。
"${SSH[@]}" "$SOURCE" "tar -C '$ROOT/venv' --exclude='bin/python*' --exclude='bin/activate*' --exclude='bin/Activate.ps1' --exclude='pyvenv.cfg' --exclude='__pycache__' --exclude='*.pyc' --exclude='*.pyo' -czf - bin lib lib64 include" \
  | "${SSH[@]}" "$TARGET" "tar --no-same-owner -xzf - -C '$ROOT/venv'"

# 只保存本任务文件，不复制 service_config.yaml、数据库凭据或 Supervisor 配置。
tar -C "$HERE" -czf - verify_env.py activate_env.sh evidence/source_environment.json evidence/requirements-xingye.txt \
  | "${SSH[@]}" "$TARGET" "tar --no-same-owner -xzf - -C '$ROOT/env_setup'"
"${SSH[@]}" "$TARGET" "set -e; cp '$ROOT/env_setup/activate_env.sh' '$ROOT/activate_env.sh'; source '$ROOT/activate_env.sh'; python '$ROOT/env_setup/verify_env.py' --reference '$ROOT/env_setup/evidence/source_environment.json' --out '$ROOT/env_setup/target_environment.json'" \
  | tee "$HERE/evidence/target_verification.log"
"${SSH[@]}" "$TARGET" 'supervisorctl status || true' > "$HERE/evidence/supervisor_after.txt"
scp -q "$TARGET:$ROOT/env_setup/target_environment.json" "$HERE/evidence/target_environment.json"
"${SSH[@]}" "$TARGET" "mv '$ROOT/.env-clone-in-progress' '$ROOT/.env-clone-complete'"
printf '\n独立环境配置及二进制一致性验收完成；控制器未启动。\n'
