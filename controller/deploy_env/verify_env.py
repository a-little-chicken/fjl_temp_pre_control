#!/usr/bin/env python3
"""独立运行环境快照与离线验收，不读取现场数据、不启动控制服务。"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig


def package_versions() -> dict[str, str]:
    """获取全部分发包版本（含 pip/setuptools），避免 freeze 的失效本地 wheel 路径。"""
    return dict(sorted(
        (dist.metadata["Name"].lower().replace("_", "-"), dist.version)
        for dist in importlib.metadata.distributions()
    ))


def file_hashes(root: Path) -> dict[str, str]:
    """逐文件计算第三方依赖 SHA-256；忽略可重新生成的字节码。"""
    hashes = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[str(path.relative_to(root))] = digest.hexdigest()
    return hashes


def inspect_environment() -> dict:
    """记录实际解释器、系统、依赖版本与第三方包内容，不采集凭据。"""
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "base_prefix": sys.base_prefix,
        # 旧 Python 的 platform.libc_ver 可能误报，使用系统 getconf 确认。
        "glibc": subprocess.check_output(["getconf", "GNU_LIBC_VERSION"], text=True).strip(),
        "machine": platform.machine(),
        "packages": package_versions(),
        "site_packages_sha256": file_hashes(Path(sysconfig.get_path("purelib"))),
    }


def run_smoke_tests() -> dict:
    """真实执行 CPU 算子、反向传播、约束优化和 HTTP 请求，发现指令集/动态库问题。"""
    modules = [
        "torch", "numpy", "pandas", "scipy", "yaml", "pydantic", "starlette",
        "uvicorn", "httpx", "requests", "influxdb", "pytest", "ssl", "sqlite3",
        "bz2", "lzma", "ctypes",
    ]
    for name in modules:
        importlib.import_module(name)
    import numpy as np
    import torch
    from scipy.optimize import minimize
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    torch.set_num_threads(4)
    torch.manual_seed(20261201)
    # 公式: loss = mean((XW)^2)，X:[8,16]、W:[16,4]，无量纲测试张量。
    x = torch.randn(8, 16)
    weight = torch.randn(16, 4, requires_grad=True)
    loss = (x @ weight).square().mean()
    loss.backward()
    assert torch.isfinite(weight.grad).all()
    conv = torch.nn.Conv1d(4, 8, kernel_size=3, padding=1)
    assert torch.isfinite(conv(torch.randn(1, 4, 240))).all()
    encoder = torch.nn.TransformerEncoderLayer(d_model=16, nhead=4, batch_first=True)
    assert torch.isfinite(encoder(torch.randn(1, 60, 16))).all()
    # 公式: min (u-2)^2，约束 0<=u<=1，解析最优 u*=1；u 无量纲。
    result = minimize(lambda u: float((u[0] - 2.0) ** 2), np.array([0.0]),
                      method="SLSQP", bounds=[(0.0, 1.0)])
    assert result.success and abs(float(result.x[0]) - 1.0) < 1e-6

    async def health(_request):
        """仅供进程内测试客户端访问，不监听网络端口。"""
        return JSONResponse({"status": "ok"})

    with TestClient(Starlette(routes=[Route("/health", health)])) as client:
        response = client.get("/health")
        assert response.status_code == 200 and response.json() == {"status": "ok"}
    assert torch.__version__ == "2.2.2+cpu" and torch.version.cuda is None
    assert platform.python_version() == "3.10.10"
    pip_check = subprocess.run([sys.executable, "-m", "pip", "check"],
                               capture_output=True, text=True, check=True)
    cert = Path(os.environ["SSL_CERT_FILE"])
    assert cert.is_file()
    import ssl
    context = ssl.create_default_context()
    assert context.cert_store_stats()["x509_ca"] > 0
    return {
        "imports": modules, "torch": torch.__version__, "cuda": torch.version.cuda,
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_threads": torch.get_num_threads(), "backward_finite": True,
        "conv1d_finite": True, "transformer_finite": True,
        "slsqp_solution": result.x.tolist(), "http_test": "ok",
        "pip_check": pip_check.stdout.strip(), "ca_certificates": context.cert_store_stats(),
    }


def main() -> None:
    """生成源快照或校验目标；任一验收项失败返回非零退出码。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reference")
    args = parser.parse_args()
    report = inspect_environment()
    if args.reference:
        reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
        for key in ["python", "glibc", "machine", "packages", "site_packages_sha256"]:
            assert report[key] == reference[key], f"源目标不一致：{key}"
        report["reference_match"] = True
        report["smoke_tests"] = run_smoke_tests()
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out == "-":
        sys.stdout.write(serialized)
        return
    Path(args.out).write_text(serialized, encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "site_packages_sha256"}
    summary["hashed_files"] = len(report["site_packages_sha256"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
