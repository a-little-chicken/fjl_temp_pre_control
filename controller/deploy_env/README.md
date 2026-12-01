# 鹰鹏独立运行环境配置计划

## Plan：范围与路径

- 来源：`兴业-RTO`（192.168.172.224），只读获取线上已验证环境。
- 目标：`鹰鹏-RTO`（192.168.165.16），新建 `/opt/fjl_pre_controller/`；已存在则脚本拒绝覆盖。
- Python 来源：`/opt/crust-warning-xingye-test/miniconda`，仅复制解释器、标准库、动态库、头文件与证书，不复制 Conda 管理器、缓存或其他项目。
- Python 目标：`/opt/fjl_pre_controller/python310/`。
- 依赖来源与目标：`/opt/fjl_pre_controller/venv/`，精确复制第三方包并重新创建解释器链接。
- 约束：不变更系统 Python、`/home/anaconda3`、Supervisor、端口、防火墙；不复制现场配置或密码；不启动采集、控制或 APC 写点。

## Do：实现

1. `clone_xingye_env.sh`：本地 Bash 入口，通过两条 SSH 管道转发压缩归档，不在本地保存大文件；`set -euo pipefail` 保证任一端失败立即停止。长时间传输建议后台执行并查看本目录日志；中断后仅允许对带 `.env-clone-in-progress` 标记的本次半成品显式 `--resume` 重传，验收完成标记为 `.env-clone-complete`。
2. 先记录源端包版本与第三方包逐文件 SHA-256，再复制最小 Python 运行时，在目标创建独立 venv，最后覆盖第三方依赖及 CLI 入口。
3. `verify_env.py`：`package_versions() -> dict[str, str]`、`file_hashes(root: Path) -> dict[str, str]`、`inspect_environment() -> dict`、`main() -> None`；核对版本与二进制文件、导入控制器依赖，并离线测试 PyTorch 前向/反向、SciPy 优化与 HTTP 路由。
4. 使用 `activate_env.sh` 设置仅当前 shell 生效的 PATH、4 线程限制、CA 证书路径；不修改全局 profile。

## Check：验收标准

- Python `3.10.10`，PyTorch `2.2.2+cpu`，无 CUDA 需求；CentOS 7 / glibc 2.17 / 无 AVX 的目标 CPU 上可真实运行。
- 源目标全部已安装分发包版本一致；venv 第三方文件 SHA-256 一致，排除可重新生成的 `__pycache__` / `.pyc` / `.pyo`。
- `python -m pip check` 零依赖冲突；PyTorch 矩阵、Conv1d、Transformer 与反向传播有限；SciPy SLSQP 解满足测试约束；HTTP 测试客户端响应正常。
- `validate_yp_model.sh` 在独立沙箱 `/opt/fjl_pre_controller/env_validation/` 使用鹰鹏已有训练权重执行 100 次离线 CPU 体检；必须通过既有 `run_deployment_audit()` 的所有判据。只复制必要代码、鹰鹏权重及协议，并运行不依赖现场数据的模型单元测试；仅验证运行兼容性，不代表现场控制投运验收。
- 前后对照原有 Supervisor 服务 PID/状态；已有 FATAL 状态只记录、不擅自修复。

## Act：归档

- 配置结果、源目标依赖清单、校验摘要和推理体检归档在本目录 `evidence/`。
- 仅提交本次新增脚本、证据和报告，不纳入工作区其他未提交改动。
- 失败时保留目标半成品与日志供诊断，不自动删除或覆盖；无生产服务切换，因此无需回切运行中服务。
- 下一阶段仍需单独配置鹰鹏点位、工艺常量、数据库凭据和控制安全边界，完成只读/影子验证后才可讨论投运。
- 实际完成情况见 [鹰鹏环境配置验收报告.md](./鹰鹏环境配置验收报告.md)。
