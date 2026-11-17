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

## 2026-11-17（核心采集包实现、五机标定/RT30000 核验、xarm6 摸底冒烟与阶段性暂停）

- **资产、标定与软件包交付**：
  - 复制五机最小无视觉碰撞模型与 STL 至 `assets/{xarm5,xarm6,xarm7,lite6,uf850}/`（总计 `1.1 MB`），固化配置 `configs/robots.yaml` 与 `configs/dynamics_validation_pose.yaml`。
  - 完成 5 份单机 Schema v1 运动学标定 YAML 入库 `calibrations/`（`24 KB`），其中 `xarm5_kinematics_D43A02.yaml` 通过自包含 POE 旋量重建链路导出。
  - 新建 `pyproject.toml` 与软件包 `ufactory_dynamics/`（`config.py`、`schema.py`、`rt30000.py`、`calibration.py`、`trajectories.py`、`safety.py`、`cleaning.py`、`qa.py`、`session.py`、`cli.py`），在 `py313` 中以可编辑模式安装并提供 7 个 CLI 工具。
  - 五机全工况离线 Gate 1 安全预检 `traj-preflight --robot all --regime all` 全部通过（**50/50 PREFLIGHT PASS**）。
- **真机只读核验、`xarm6` 固件摸底与 S1 闭环冒烟**：
  - 五机在线标定只读验证 `calib-sync --robot all --verify-only` **5/5 PASS**（位置偏差 `0.0003–0.8541 mm`）；`rt-probe --robot all --read-only` **5/5 PASS**（`804 B` 帧、`248.1–249.4 Hz`、`non_monotonic_count=0`）。
  - 完成 `xarm6` 固件口径摸底（`rt-probe --robot xarm6 --probe-motion --confirm-real` PASS），结果写入 `configs/firmware_semantics.json`：实测 `actual_qd` 相对零相位滤波滞后 **`28.203 ms`**，`actual_qdd` 滞后 **`36.261 ms`**；`Mode 1`（`set_servo_angle_j`）`target_qdd` 出现离散指令跳变峰值（`17.822 rad/s^2`），验证了 `D2` 同步记录上位机解析轨迹 `cmd_q/qd/qdd` 的必要性。
  - 完成 `xarm6` 静态 `S1` 3 姿态（`0,1,9`）端到端闭环冒烟（`static_s1_20poses_20261117_110821`，暂存于 `runs_staging/`）：Gate 0 → Gate 1 → Gate 2 `sdk-sim`（物理关节漂移 `6e-06 rad`）→ Gate 3 → 实机采样 `2227` 帧（`248.45 Hz`、`max |actual_qd|=6.85e-5 rad/s`）→ 平稳回零（`home_err=0.0 rad, err=0, warn=0, state=2, sim=false`），与历史 `S1` 均值最大 L2 偏差 `<= 2e-6 Nm`；同时观测到静态下固件 `estimated_tau` 方差为 `0.0`，而 `actual_current` 保留伺服电流噪声（std `0.017–0.096 A`）。
- **缺陷修复与离线 QA 门禁校准**：
  - 修复 `RT30000StreamParser.feed` 缓冲区切片 `BufferError`、`schema.assert_no_forbidden_keys` 字符键检测遗漏、`RT30000Recorder.drain_records()` 非重入锁死锁（改用 `threading.RLock` 并补充回环线程单测）及 `cleaning.clean_and_differentiate` 分段等间隔重采样后再执行零相位 `sosfiltfilt` 微分。
  - 基于五机实测调度特征（控制器每 ~80 帧出现一次 `~5.8–5.9 ms` 正常调度节拍，如 `dt_us_max=5931 us`，占比约 `1.2%`，而单帧丢包对应 `~8.0 ms`），在 `qa.py` 与 `docs/dev_test_plan.md` 中将 Gate 4 单步抖动阈值从 `5500 us` 校准为 `6500 us`（`>= 99%`），并增加 `S1` 完整 20 姿态校验（`dataset-qa --allow-subset` 与 `--promote` 互斥，阻止冒烟子集合入 `datasets/`）。
  - 离线复测 staged `xarm6` 冒烟目录：`dataset-qa --allow-subset` 通过（`dt_le_6500us_frac=1.0, drop_count=0`），严格模式拦截（`S1 pose count 3 != 20`）；`pytest tests -v` **17/17 PASS**，`ruff` 零告警。
- **阶段性暂停与后续交接**：
  - 因 5 台真机暂不可用，立即停止全部真机采集（零活跃连机），创建 `todolist.md` 标记阶段一/二完成状态并固化阶段三（五机 S1/S2/Q1/Q2/D1/D2）与阶段四（`datasets/INDEX.json` 冻结与下游对接）待办命令。
