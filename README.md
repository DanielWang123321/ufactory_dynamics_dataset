# `ufactory_dynamics`

UFACTORY 五款裸法兰机械臂真机动力学私有数据集与采集质检仓库，用于为公开仿真仓库 `ufactory_mujoco` 与 `ufactory_genesis` 提供可追溯、仿真器中立（Simulator-Agnostic）的真机运动学标定与动力学真值数据。

## 环境要求

- 控制主机：`192.168.1.27`（Ubuntu 26.04 x86-64）
- Conda 环境：`conda activate py313`（Python 3.13、`xarm-python-sdk 1.18.4`、`numpy`、`scipy`、`pyyaml`、`pytest`、`ruff`）

## 五机硬件与配置台账

所有机械臂均为**无末端执行器（裸法兰）**配置：

| 机型 | 自由度 | IP | 序列号 (SN) | 标定方案 |
| --- | --- | --- | --- | --- |
| `xarm6` | 6 | `192.168.1.65` | `XI130504F56A14` | 端口 502 标定 |
| `lite6` | 6 | `192.168.1.72` | `LI100609241B56` | 端口 502 标定 |
| `uf850` | 6 | `192.168.1.55` | `FX851005F54B07` | 端口 502 标定（保留原机旋转 `tcp_offset`） |
| `xarm7` | 7 | `192.168.1.54` | `XS130502F56A0C` | 端口 502 标定 |
| `xarm5` | 5 | `192.168.1.76` | `XF130505D43A02` | POE 旋量重建标定 |

## 仓库规划结构

```text
ufactory_dynamics/
├── AGENTS.md              # 仓库协作规则与设备约束（只读不改）
├── README.md              # 项目说明与快速索引
├── docs/
│   └── dev_test_plan.md   # 需求分析、TCP 30000 架构、Schema v1 与开发-测试总文档
├── calibrations/          # 5 台真机单机运动学标定 YAML（规划 Phase 1 入库）
├── configs/               # 机型限值与 S/Q/D 轨迹配方（规划 Phase 1-3 入库）
├── assets/                # 离线安全预检用最小模型资产（规划 Phase 1 从只读仓复制）
├── ufactory_dynamics/     # 采集、安全门禁、清洗 QA 与数据集读取包（规划 Phase 1-3 开发）
├── datasets/              # 经 Gate 4 质检通过的正式真机数据集（规划 Phase 2-4 入库）
├── tests/                 # 离线单元测试与 Schema 契约测试（规划 Phase 1-3 开发）
└── worklog.md             # 研发与实测进展日志
```

## 核心文档

- 需求分析与完整开发-测试规范：[docs/dev_test_plan.md](docs/dev_test_plan.md)
- 研发进展日志：[worklog.md](worklog.md)
