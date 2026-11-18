# `ufactory_dynamics`

UFACTORY 五款裸法兰机械臂真机动力学私有数据集与采集质检仓库，用于为公开仿真仓库 `ufactory_mujoco` 与 `ufactory_genesis` 提供可追溯、仿真器中立（Simulator-Agnostic）的真机运动学标定与动力学真值数据。

> **当前进展**：已完成全部 5 款机械臂（`xarm6`、`lite6`、`xarm5`、`uf850`、`xarm7`）共 **50/50 组**（`619,784` 帧，`273 MB`）裸法兰真机动力学数据集采集、Gate-4 QA 质检入库与全局索引冻结（[datasets/INDEX.json](datasets/INDEX.json)），可供 `ufactory_mujoco` 与 `ufactory_genesis` 通过 `ufactory_dynamics.schema.load_dataset()` 只读消费；阶段进度与验收明细见 [todolist.md](todolist.md) 与 [worklog.md](worklog.md)。

## 环境要求

- 控制主机：`192.168.1.27`（Ubuntu 26.04 x86-64）
- Conda 环境：`conda activate py313`（Python 3.13、`xarm-python-sdk 1.18.4`、`mujoco`、`numpy`、`scipy`、`pyyaml`、`pytest`、`ruff`）
- 软件包可编辑安装：`conda run -n py313 pip install --no-build-isolation --no-deps -e .`

## 五机硬件与配置台账

所有机械臂均为**无末端执行器（裸法兰）**配置：

| 机型 | 自由度 | IP | 序列号 (SN) | 标定方案 |
| --- | --- | --- | --- | --- |
| `lite6` | 6 | `192.168.1.72` | `LI100609241B56` | 端口 502 标定 |
| `xarm5` | 5 | `192.168.1.76` | `XF130505D43A02` | POE 旋量重建标定 |
| `xarm6` | 6 | `192.168.1.65` | `XI130504F56A14` | 端口 502 标定 |
| `xarm7` | 7 | `192.168.1.54` | `XS130502F56A0C` | 端口 502 标定 |
| `uf850` | 6 | `192.168.1.55` | `FX851005F54B07` | 端口 502 标定（保留原机旋转 `tcp_offset`） |

## 常用 CLI 工具速查

| 命令 | 用途 | 需要真机 |
| --- | --- | --- |
| `traj-preflight --robot all --regime all` | Gate 1 离线关节限位、自碰撞与最小基座高度预检 | 否 |
| `calib-sync --robot all --verify-only` | Gate 0 绑定核对与只读 FK 标定精度检验 | 是 |
| `rt-probe --robot all --read-only --duration 0.5` | TCP `30000` 实时流被动抓包频率与抖动检验 | 是 |
| `collect-static --robot <r> --regime {s1,s2} --confirm-real` | 执行静态 S1/S2 工况采集并自动运行 Gate 4 QA | 是 |
| `collect-sweep --robot <r> --regime {q1,q2} --confirm-real` | 执行准静态 Q1/Q2 双向扫掠采集 | 是 |
| `collect-dynamic --robot <r> --regime {d1,d2} --tier {low,med,high} --confirm-real` | 执行多速度梯度动态激励采集（严格低 → 中 → 高） | 是 |
| `dataset-qa <run_dir> [--promote \| --allow-subset]` | 离线执行 Gate 4 质检并转入正式 `datasets/` | 否 |
| `dataset-index` | 校验全部已入库数据集并生成全局索引 `datasets/INDEX.json` | 否 |

## 仓库结构

```text
ufactory_dynamics/
├── AGENTS.md              # 仓库协作规则与设备约束（只读不改）
├── README.md              # 项目说明与 CLI 速查
├── todolist.md            # 分阶段任务清单与真机恢复采集命令
├── worklog.md             # 研发与实测进展日志
├── pyproject.toml         # Python 打包、CLI 入口与 ruff/pytest 配置
├── docs/
│   └── dev_test_plan.md   # 需求分析、TCP 30000 架构、Schema v1 与开发-测试总文档
├── calibrations/          # 5 台真机单机 Schema v1 运动学标定 YAML
├── configs/               # 机型限值、S1 姿态与固件语义标定结果
├── assets/                # Gate 1 离线安全预检用无视觉最小模型与碰撞 STL
├── ufactory_dynamics/     # 采集、安全门禁、清洗 QA、Schema 与 CLI 核心包
├── tests/                 # 离线 pytest 单元测试（20 项）
├── runs_staging/          # 未入库暂存目录（Git 忽略）
└── datasets/              # 经 Gate 4 QA 的 50 组五机正式真机数据集与 INDEX.json
```

## 核心文档

- 需求分析与开发-测试规范：[docs/dev_test_plan.md](docs/dev_test_plan.md)
- 分阶段任务清单与恢复命令：[todolist.md](todolist.md)
- 研发进展日志：[worklog.md](worklog.md)
