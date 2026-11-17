# `ufactory_dynamics` 工作日志

## 2026-11-17（项目初始化、TCP `30000` 实时流核验与开发-测试文档编写）

- **需求调研与架构决策**：
  - 调研只读参考仓库 `/home/uf/Desktop/dev/ufactory_mujoco` 与 `/home/uf/Desktop/dev/ufactory_genesis`，确认两仓目前仅验证 20 姿态静态重力项，且关节被动参数存在明显差异（如 `xarm6` 关节阻尼 Genesis 为 `1.0`、MuJoCo 为 `10/5/2`；`uf850` / `lite6` 阻尼与摩擦参数亦存在分歧，两仓 `armature` 均为经验统一值）。
  - 确定 `ufactory_dynamics` 定位为**私有真机数据集 + 采集与质检（QA）工具仓库**：输出仿真器中立的 Dataset Schema v1，不耦合 `mujoco_*` / `genesis_*` 字段；跨仿真器误差对账与参数辨识保留在下游两仓实现。
  - 确定三层采集工况：**S 层**（`S1` 标准 20 姿态回归 + `S2` 空间覆盖多姿态，记录 `3.0 s` 高频稳态时序）、**Q 层**（单轴与耦合 `2/5/10 °/s` 准静态正反向恒速扫掠）、**D 层**（`D1` 低/中/高三档五次多项式点到点 + `D2` 5 阶有限傅里叶 `Mode 1` 周期激励）。
  - 确定既有 5 份单机运动学标定复用策略（后续校验入库）：`xarm6_kinematics_F56A14.yaml`、`lite6_kinematics_241B56.yaml`、`uf850_kinematics_F54B07.yaml`、`xarm7_kinematics_F56A0C.yaml` 与 `xarm5_kinematics_D43A02.yaml`（`xarm5` 采用 POE 旋量重建）。
- **TCP `30000` 实时流源码核查与五机在线只读实测（`py313`，`xarm-python-sdk 1.18.4`）**：
  - 核查 SDK `xarm/x3/report.py` 确认 `_Report30000DataStructure` 固定帧长 `804 B`，单帧原子同步包含控制器硬件微秒 `timestamp`、规划三阶量（`target_joint_angle/velocity/acceleration`）、实测/估计全量（`actual_joint_angle/velocity/acceleration`、`actual_joint_current`、`estimated_joint_torque`）及 TCP 量。
  - 对全部 5 台在线裸法兰真机执行被动只读 101 帧抓包验证（零控制指令下发）：
    - `xarm6` (`192.168.1.65`): `804 B`, `dt_us` min/med/p99/max = `3910/4017/4122/5825`（~`248.9 Hz`）
    - `lite6` (`192.168.1.72`): `804 B`, `dt_us` min/med/p99/max = `3905/4036/4125/5715`（~`247.7 Hz`）
    - `uf850` (`192.168.1.55`): `804 B`, `dt_us` min/med/p99/max = `3969/4024/4108/5443`（~`248.5 Hz`）
    - `xarm7` (`192.168.1.54`): `804 B`, `dt_us` min/med/p99/max = `3974/4006/4126/5805`（~`249.6 Hz`）
    - `xarm5` (`192.168.1.76`): `804 B`, `dt_us` min/med/p99/max = `4005/4025/4054/4061`（~`248.4 Hz`）
  - 基于以上实测结果，确定以 **TCP `30000` 为唯一高频时序源、`502/XArmAPI` 仅作控制与起止快照/哨兵**的采集架构，并规划后续 Phase 1 开展 `Mode 0/1` 规划字段与固件滤波器相位/扭矩常数摸底实验。
- **本轮交付文件**：
  - 新建 `.gitignore`
  - 新建 `docs/dev_test_plan.md`（需求分析与开发-测试文档）
  - 新建 `README.md`
  - 新建 `worklog.md`
  - 受保护文件 `AGENTS.md` 保持只读零修改，准备初始化本地 Git 并创建推送至 GitHub 私有仓库 `DanielWang123321/ufactory_dynamics`。
