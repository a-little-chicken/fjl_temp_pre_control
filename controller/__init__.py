"""分解炉尾煤独立前瞻控制器包（基于 V9 热力学扰动观测器 + K=5 多情景预测模型）。

核心模块：
- `plant_simulator`: 基于能量守恒叠加原理的高保真反事实闭环仿真器、失配压力测试对象与闭环控制 KPI 计算器；
- `mpc_controller` : M1（期望前瞻 MPC）、M2（双模型增益鲁棒 + IMC 滤波多情景 MPC）、M3（两阶段情景树 Recourse MPC）；
- `iot_buffer`     : 基于 `iiot-platform` 协议的实时批量读取、InfluxDB 60min 冷启动回填与 5s→15s 抗野值环形历史队列；
- `service`        : 对接现有 APC 平台的极简 HTTP 预测+控制子服务（`GET /health`, `GET /v1/buffer/latest`, `POST /v1/control`）；
- `eval_closed_loop`: Dev / Blind 真实长连续全自动大波动段闭环仿真评测与多子图联动报告生成。
"""

from .iot_buffer import CalcinerHistoryBuffer, IIoTDataClient
from .mpc_controller import (
    BaselinePIDDMCController,
    MPCConfig,
    V9ScenarioMPCController,
    build_dynamic_matrix,
)
from .plant_simulator import (
    ClosedLoopKPI,
    CounterfactualCalcinerPlant,
    PlantSpec,
    compute_closed_loop_kpi,
)

__all__ = [
    "BaselinePIDDMCController",
    "CalcinerHistoryBuffer",
    "ClosedLoopKPI",
    "CounterfactualCalcinerPlant",
    "IIoTDataClient",
    "MPCConfig",
    "PlantSpec",
    "V9ScenarioMPCController",
    "build_dynamic_matrix",
    "compute_closed_loop_kpi",
]
