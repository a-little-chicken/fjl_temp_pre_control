#!/usr/bin/env bash
# 用法：source /opt/fjl_pre_controller/activate_env.sh；只影响当前 shell。
source /opt/fjl_pre_controller/venv/bin/activate
# 与兴业 Supervisor 一致的计算线程上限，避免抢占其他 APC 服务 CPU。
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
# Python/OpenSSL 被重定位后明确指定 CA 路径；不关闭 HTTPS 证书校验。
export SSL_CERT_FILE=/opt/fjl_pre_controller/python310/ssl/cert.pem
export REQUESTS_CA_BUNDLE=/opt/fjl_pre_controller/venv/lib/python3.10/site-packages/certifi/cacert.pem
export PYTHONNOUSERSITE=1
