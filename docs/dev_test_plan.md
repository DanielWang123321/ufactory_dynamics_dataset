# `ufactory_dynamics` 需求分析与开发-测试文档

本文档定义 `ufactory_dynamics` 私有仓库的需求边界、硬件与标定基线、TCP `30000` 实时采集规范、三层动力学工况设计（静态 / 准静态 / 多速动态）、数据集 Schema v1、安全门禁与分阶段验收标准。

---

## 1. 项目定位与职责边界

### 1.1 背景与痛点

1. **公开仓库脱敏限制**：`ufactory_mujoco` 与 `ufactory_genesis` 为公开仓库，无法入库真机序列号（`SN`）、单机运动学标定 YAML 及原始力矩/电流时序数据。`ufactory_dynamics` 作为私有仓库，统一管理 UFACTORY 五款裸法兰机械臂的真机标定与动力学实测数据集。
2. **补齐静态外的高阶动力学缺口**：现有两仓动力学验证仅覆盖 20 姿态静态持位（仅观测重力项 $g(q)$）。经源码比对，两仓虽已对齐刚体惯量，但在关节被动动力学参数上存在显著分歧，且转子反射惯量 `armature` 均取经验统一值：

| 机型 | MuJoCo `damping` (Nm·s/rad) | Genesis URDF `damping` | MuJoCo `frictionloss` (Nm) | Genesis URDF `friction` | MuJoCo `armature` (kg·m^2) |
| --- | --- | --- | --- | --- | --- |
| `xarm5` | `[10, 10, 5, 2, 2]` | `[10, 10, 5, 3, 3]` | `[1, 1, 1, 1, 1]` | `[1, 1, 1, 1, 1]` | `0.1` |
| `xarm6` | `[10, 10, 5, 5, 5, 2]` | `[1, 1, 1, 1, 1, 1]` | `[1, 1, 1, 1, 1, 1]` | `[1, 1, 1, 1, 1, 1]` | `0.1` |
| `xarm7` | `[10, 10, 5, 5, 5, 2, 2]` | `[10, 10, 5, 5, 5, 2, 2]` | `[1, 1, 1, 1, 1, 1, 1]` | `[1, 1, 1, 1, 1, 1, 1]` | `0.1` |
| `lite6` | `[1.0, 1.0, 1.0, 0.0, 0.1, 0.0]` | `[1.0, 1.0, 1.0, 0.0, 0.1, 0.0]` | `[0, 0, 0, 0, 0, 0]` | `[1.0, 1.0, 1.0, 0.0, 0.1, 0.0]` | `0.05` |
| `uf850` | `[15, 15, 6, 6, 3, 3]` | `[16.6, 12.5, 4.0, 3.6, 3.45, 3.4]` | `[2, 2, 2, 2, 2, 2]` | `[9.6, 12.1, 5.5, 2.2, 3.2, 1.1]` | `0.1` |

因此必须采集覆盖**静态 + 准静态正反向 + 多速动态激励**的逐帧高频真机数据集，分别约束重力项、库仑/粘滞摩擦项以及惯量/科氏力项。

### 1.2 职责边界与系统架构

- **本仓职责**：单机运动学标定管理与核验、离线安全预检、真机安全控制与 TCP `30000` 高频同步采集、信号清洗与物理质检（QA）、仿真器中立（Simulator-Agnostic）数据集存储与只读加载接口。
- **下游职责**：跨仿真引擎（MuJoCo MJCF / Genesis URDF / Pinocchio）的动力学对账、参数辨识与回归门禁留在 `ufactory_mujoco` 与 `ufactory_genesis` 中实施。
- **解耦红线**：本仓库数据 Schema 与文件名严禁出现 `mujoco_*`、`genesis_*` 等仿真器耦合字段；需用于离线碰撞预检的 URDF/网格资产须复制到本仓库 `assets/` 目录自包含使用，不修改外部仓库。

```mermaid
flowchart LR
    subgraph HW["5 台裸法兰真机 (LAN)"]
        R["xArm6 (.65) / Lite6 (.72)\nUF850 (.55) / xArm7 (.54)\nxArm5 (.76)"]
    end

    subgraph DYN["ufactory_dynamics (本私有仓库)"]
        CAL["calibrations/\n5 机单机标定 YAML + SHA-256"]
        SAFE["安全门禁 (Gate 0-3)\n身份核验 -> 离线碰撞预检\n-> 控制器仿真 -> 分级限速"]
        REC["采集引擎 (py313 + xArm SDK)\nTCP 30000 高频流 (248-250 Hz)\n+ 502 快照/哨兵监控"]
        QA["清洗与质检 (Gate 4)\n丢包/抖动检查 + 零相位滤波\n+ 对称性/周期重复性校验"]
        DS["datasets/ (Schema v1)\nmanifest.json + raw_timeseries.csv\n+ summary.json (仿真器中立)"]
    end

    subgraph DOWN["下游仿真仓库 (只读消费)"]
        MJ["ufactory_mujoco\nMJCF 逆动力学/阻尼/转子惯量对账"]
        GS["ufactory_genesis\nURDF/Genesis/Pinocchio 对账"]
    end

    HW <-->|"30000 实时推送 + 502 控制"| SAFE --> REC --> QA --> DS
    CAL --> SAFE
    CAL --> DS
    DS -.->|"只读加载"| MJ
    DS -.->|"只读加载"| GS
```

---

## 2. 运行环境与五机硬件基线

### 2.1 控制端环境

- **主机**：`192.168.1.27`，Ubuntu 26.04 x86-64，NVIDIA RTX 4060 Ti
- **Python 环境**：`conda activate py313`（Python `3.13.13`）
- **核心依赖**：`xarm-python-sdk 1.18.4`、`numpy`、`scipy`、`pyyaml`、`pytest`、`ruff`、`pinocchio`

### 2.2 五机台账与既有标定基线

全部真机**无末端执行器（裸法兰）**，采集前强制核验 `tcp_load = [0.0, [0.0, 0.0, 0.0]]`、`gravity_direction = [0.0, 0.0, -1.0]`、`report_tau_or_i = 0`：

| 机型 | DOF | 变体标识 | IP | 序列号 (SN) | 固件版本 | 既有标定文件及 SHA-256（来自 `ufactory_mujoco/calibrations/`） | 关节边界与机型注意事项 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `xarm6` | 6 | `xarm6_1305` | `192.168.1.65` | `XI130504F56A14` | `v2.8.0` | `xarm6_kinematics_F56A14.yaml`<br>`a1c263fd8c54b5a3bc1d81a72d246d52e76140d98f79d0c80f9ccf407155857a` | 端口 502 标定；典型代表机型，优先单机闭环验证 |
| `lite6` | 6 | `lite6` | `192.168.1.72` | `LI100609241B56` | `v2.8.2` | `lite6_kinematics_241B56.yaml`<br>`e2bdc736f772f2abf4306966329787ff6422aaf1070562313491ec149fa7dcfe` | 端口 502 标定；`J3` 下限 `-0.0611 rad`（-3.5°），腕部力矩量程小（1.36–3.27 Nm），需防限位与过流 |
| `uf850` | 6 | `uf850` | `192.168.1.55` | `FX851005F54B07` | `v2.8.100` | `uf850_kinematics_F54B07.yaml`<br>`ca20f17e25a533ef4faf91c3de50ec26d9f574c36bdb4602585fe2df7fa40c22` | 端口 502 标定；控制器保留原厂纯旋转 `tcp_offset`，不清零但原样记录至 `manifest.json` |
| `xarm7` | 7 | `xarm7_1305` | `192.168.1.54` | `XS130502F56A0C` | `v2.8.2` | `xarm7_kinematics_F56A0C.yaml`<br>`83617b75f550f431c4f54cead38bae80592b68202c1f04ca73ab377d127d8ab9` | 端口 502 标定；7 轴冗余构型，Q/D 工况需覆盖非零 `J3` 偏置 |
| `xarm5` | 5 | `xarm5_1305` | `192.168.1.76` | `XF130505D43A02` | `v2.8.2` | `xarm5_kinematics_D43A02.yaml`<br>`6d29b5dc5e8299532f53201e7eb5e50530cdb69502aa18c53f5213157a3d560d` | **必须用 POE 旋量寄存器重建标定**（固件端口 502 对 `J2/J3/J4` 平行轴存在共垂线交点退化） |

### 2.3 标定文件复用与入库策略

1. 将 `ufactory_mujoco/calibrations/` 中上述 5 份 YAML 复制至本仓库 `calibrations/`，校验 SHA-256 与上表一致。
2. 首次连接每台真机时，执行 `calib-sync --verify-only` 进行只读双核验：
   - 核对在线 `SN` 与文件内 `serial_number`、`robot_key` 完全一致；
   - 使用不少于 5 组无碰撞关节姿态核对本地标定运动学 FK 与控制器 `get_forward_kinematics` 的位置误差（< 1.0 mm）和姿态误差（< 0.5°）。
3. 严禁直接覆盖通过校验的标定文件；如控制器换件或重新出厂标定，需导出为带日期后缀的新修订版并在 `worklog.md` 留痕。

---

## 3. 采集通道架构（基于 TCP `30000` 实时端口）

### 3.1 高频主通道：`TCP 30000`（`TCP_REPORT_RT_PORT`）

经 `xarm-python-sdk 1.18.4` 源码核查及五台在线真机被动只读抓包实测：

- **SDK 差异**：`XArmAPI` 高层封装默认仅连接 `30001/30002/30003`，未暴露 `30000`；但 `xarm.x3.report` 已内置 `_Report30000DataStructure`（固定包长 **`804` 字节**，前 4 字节大端 `uint32` 为包长 `data_size`）。
- **五机实测性能（无力矩传感器）**：

| 机型 (IP) | 帧字节数 | 帧间隔 `min / med / p99 / max` (us) | 实测频率 | 备注 |
| --- | --- | --- | --- | --- |
| `xarm6` (`192.168.1.65`) | 804 B | `3910 / 4017 / 4122 / 5825` | ~248.9 Hz | 实测状态 `state=2, mode=0` |
| `lite6` (`192.168.1.72`) | 804 B | `3905 / 4036 / 4125 / 5715` | ~247.7 Hz | 实测状态 `state=2, mode=0` |
| `uf850` (`192.168.1.55`) | 804 B | `3969 / 4024 / 4108 / 5443` | ~248.5 Hz | 实测状态 `state=2, mode=0` |
| `xarm7` (`192.168.1.54`) | 804 B | `3974 / 4006 / 4126 / 5805` | ~249.6 Hz | 实测状态 `state=2, mode=0` |
| `xarm5` (`192.168.1.76`) | 804 B | `4005 / 4025 / 4054 / 4061` | ~248.4 Hz | 实测状态 `state=5, mode=0` |

- **单帧原子字段（按机型取前 `dof` 维）**：
  - 时钟与运行态：`timestamp`（控制器硬件微秒 `uint64`，唯一时间基准）、`state`、`mode`、`cmd_num`（同步记录宿主机 `host_mono_ns` 仅作网络传输抖动观测）。
  - 规划三阶量：`target_joint_angle`、`target_joint_velocity`、`target_joint_acceleration`。
  - 真实/估计全量：`actual_joint_angle`、`actual_joint_velocity`、`actual_joint_acceleration`、`actual_joint_current` (A)、`estimated_joint_torque` (Nm)。
  - TCP 空间参考量：`target_tcp_pose/speed/acceleration`、`actual_tcp_pose/speed/acceleration`、`estimated_tcp_torque`。

### 3.2 低频控制与哨兵通道：端口 `502` / `XArmAPI`

- **采集前/后静态快照**：读取 `30000` 报文不含的静态字段，包括 `SN`、固件版本、SDK 版本、`tcp_load`、`tcp_offset`、`gravity_direction`、起止电机温度 `temperatures`、`is_simulation_robot`、`report_tau_or_i`。
- **运动监控哨兵**：运动期间仅利用 `XArmAPI` 默认报告属性监控 `error_code`、`warn_code` 与 `state`，禁止在 `Mode 1` 高频伺服循环中混发阻塞式 `502` 查询指令，也禁止将低频流数据混入主时序 CSV。

---

## 4. 三层动力学采集工况设计（S / Q / D）

围绕关节驱动力学方程设计三层互补激励，实现各物理项解耦：

$$\tau = \left(M(q) + \operatorname{diag}(I_a)\right)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) + \tau_f(\dot{q}, T)$$

| 工况层 | 代号 | 激励目标 | 目标物理项 | 控制模式与速率约束 |
| --- | --- | --- | --- | --- |
| 静态多姿态 | `S1` | 对齐 5 锚点往返 20 姿态（`"0".."19"`） | 重力项 $g(q)$ 及历史报告交叉回归 | Mode 0，到位速度 `<= 40 °/s`，稳态采样 `3.0 s` |
| 静态多姿态 | `S2` | 工作空间分层覆盖 `>= 30` 姿态（含高低力臂、关节正负对称位） | 全局 $g(q)$ 与标定敏感位 | Mode 0，到位速度 `<= 40 °/s`，稳态采样 `3.0 s` |
| 准静态扫掠 | `Q1` | 单轴解耦往返扫掠（覆盖全部关节，J1 评估零偏与纯摩擦，肩肘轴评估重力+摩擦耦合） | 库仑摩擦 $f_c \operatorname{sgn}(\dot{q})$、低速粘滞与 $g(q)$ 分离 | Mode 0 恒速往返：`2 °/s`、`5 °/s`、`10 °/s` |
| 准静态扫掠 | `Q2` | 多轴协同恒速往返扫掠（正向 $q_a \to q_b$ 与反向 $q_b \to q_a$ 严格成对） | 耦合姿态下的正反向滞回环 $\frac{1}{2}(\tau_+ \pm \tau_-)$ | Mode 0 恒速往返：`2 °/s`、`5 °/s`、`10 °/s` |
| 动态轨迹 | `D1` | 多速五次多项式点到点扫掠（起止 $\dot{q}=0,\ \ddot{q}=0$） | 瞬态加减速惯量项 $M(q)\ddot{q} + I_a\ddot{q}$ 与粘滞阻尼 $b\dot{q}$ | Mode 0/1，分三档峰值速度：`<= 30 / 60 / 120 °/s`（按机型限幅裁剪） |
| 动态轨迹 | `D2` | 5 阶有限傅里叶周期激励轨迹（边界 $q(0)=q(T)=q_0,\ \dot{q}=0,\ \ddot{q}=0$） | 惯量矩阵 $M(q)$、转子惯量 $I_a$、科氏/离心力 $C(q,\dot{q})\dot{q}$ 与线性粘滞阻尼 | Mode 1 (`set_servo_angle_j`) `250 Hz` 透传，连续执行 `N >= 3` 周期 |

### 4.1 D2 傅里叶轨迹设计要点

- 轨迹形式：$q_i(t) = q_{0,i} + \sum_{k=1}^{L} \left[ \frac{a_{i,k}}{\omega_f k}\sin(k\omega_f t) - \frac{b_{i,k}}{\omega_f k}\cos(k\omega_f t) \right]$，取 $L = 5$、基频 $\omega_f = 2\pi / T$。
- 边界零条件约束：通过线性约束强制起止时刻 $t=0$ 与 $t=T$ 满足位置归位、速度为零、加速度为零，避免进入 `Mode 1` 首尾跳变并消除频域截断泄露。
- 优化准则：在关节位置/速度/加速度包络、自碰撞间距及连杆最低高度 $z \ge 50\text{ mm}$ 约束下，最小化刚体惯性参数回归矩阵的条件数；按低/中/高三档最大速度梯度逐级生成配方 YAML。

---

## 5. 信号清洗与仿真器中立数据集规范（Dataset Schema v1）

### 5.1 离线清洗规则

1. **原始保真原则**：TCP `30000` 接收到的所有原始列**原封不动写入落盘文件**，严禁覆盖或删改。
2. **附加滤波对照列**：基于非均匀 `timestamp_us` 检查并标记异常帧后，对 `actual_joint_angle` 施加零相位 Butterworth 低通滤波（`scipy.signal.sosfiltfilt`），再使用局部中心差分计算 `qd_filt_rad_s` 与 `qdd_filt_rad_s2` 附加列，以对照固件实时输出 `actual_qd` / `actual_qdd`。
3. **解析指令附列**：在 `D2` 等 `Mode 1` 轨迹中，合并上位机按控制周期发送的解析指令 `cmd_q_rad`、`cmd_qd_rad_s`、`cmd_qdd_rad_s2`。

### 5.2 目录组织与文件格式

```text
datasets/
└── <robot>_<SN>/                          # 如 xarm6_XI130504F56A14
    ├── static_s1_20poses/<run_id>/
    │   ├── manifest.json                  # 全量元数据、标定绑定、温度快照与 QA 结论
    │   ├── raw_timeseries.csv             # ~250 Hz 逐帧原始数据 + 滤波对照列（短/中序列）
    │   └── summary.json                   # 按段/姿态聚合统计与分项 QA 指标
    ├── static_s2_grid/<run_id>/
    ├── quasistatic_q1/<run_id>/
    ├── quasistatic_q2/<run_id>/
    ├── dynamic_d1_ptp/<run_id>/
    └── dynamic_d2_fourier/<run_id>/       # 高频长序列同步写入 raw_timeseries.npz（字段与 CSV 同名对齐）
```

### 5.3 核心字段定义（统一 SI 国际单位制）

- **`manifest.json` 必填字段**：
  - `schema_version`: `"1.0"`
  - `robot_key`, `robot_name`, `dof`, `serial_number`, `firmware`, `sdk_version`
  - `calibration_path`, `calibration_sha256`
  - `controller_config`: `{tcp_load, tcp_offset, gravity_direction, report_tau_or_i, is_simulation_robot}`
  - `thermal_snapshot`: `{temp_start_c, temp_end_c}`
  - `regime`, `run_id`, `speed_tier`, `recipe_path`, `program_sha256`
  - `sampling_stats`: `{packet_bytes: 804, target_hz: 250, actual_hz_median, dt_us_p99, dt_us_max, drop_count}`
  - `firmware_notes`: 记录模底核验所得 `target_qd/qdd` 有效性与 `actual_qd/qdd` 相位特性说明
  - `qa_status`: `"PASS" | "FAIL"` 及详细检查清单
- **`raw_timeseries.csv` 列命名规范**（`i = 1..dof`）：
  - `timestamp_us`, `host_mono_ns`, `segment_id`, `state`, `mode`, `cmd_num`
  - `target_q_J{i}_rad`, `target_qd_J{i}_rad_s`, `target_qdd_J{i}_rad_s2`
  - `actual_q_J{i}_rad`, `actual_qd_J{i}_rad_s`, `actual_qdd_J{i}_rad_s2`
  - `actual_current_J{i}_a`, `estimated_tau_J{i}_nm`
  - `qd_filt_J{i}_rad_s`, `qdd_filt_J{i}_rad_s2`（清洗阶段附加）
  - `cmd_q_J{i}_rad`, `cmd_qd_J{i}_rad_s`, `cmd_qdd_J{i}_rad_s2`（Mode 1 轨迹附加）
- **`summary.json` 必填字段**：按 `segment_id` 汇总帧数、起止时间戳、有效采样率、稳态误差、`max |actual_qd|`、各轴电流与力矩均值/中位数/标准差/极值，以及对应工况 QA 指标（如 `Q` 正反向滞回差、`D2` 周期重复性 RMSE）。

---

## 6. 软件模块与 CLI 规划（后续开发阶段实施）

### 6.1 仓库目录蓝图

```text
ufactory_dynamics/
├── AGENTS.md                         # 项目规则（只读保留）
├── README.md                         # 仓库概览与导航
├── pyproject.toml                    # 包配置与 CLI 入口定义
├── docs/dev_test_plan.md             # 本文档
├── calibrations/                     # 5 台真机单机标定 YAML
├── configs/                          # 机型动力学边界、S/Q/D 轨迹配方 YAML
├── assets/                           # 从只读仓复制的最小 URDF 与碰撞网格（仅作离线预检）
├── ufactory_dynamics/                # 核心 Python 包
│   ├── calibration.py                # 标定 YAML 读取、SHA-256 校验、只读 SN/FK 对账与 POE 校验
│   ├── rt30000.py                    # 独立 TCP 30000 异步接收线程、粘包定界与 804B 结构解码
│   ├── safety.py                     # Gate 0-3 安全门禁、离线碰撞/高度预检、sdk-sim 与急停控制
│   ├── trajectories.py               # S1/S2 姿态展开、Q 正反向恒速生成、D1 五次曲线、D2 傅里叶生成
│   ├── session.py                    # 502 控制会话、Mode 0/Mode 1 周期调度与温度/异常哨兵
│   ├── cleaning.py                   # 异常帧剔除、非均匀时间检验、零相位滤波微分与对照列生成
│   ├── qa.py                         # Gate 4 自动物理质检与 S1 历史基线交叉比对
│   ├── schema.py                     # Schema v1 Pydantic/Dataclass 校验、CSV/JSON/NPZ 读写与下游加载 API
│   └── cli.py                        # 统一命令行入口
├── datasets/                         # 通过 QA 的正式数据集
├── tests/                            # 离线单元测试与契约测试
└── worklog.md                        # 研发与实测工作日志
```

### 6.2 CLI 命令接口规划

| CLI 命令 | 职责 | 真机权限需求 |
| --- | --- | --- |
| `calib-sync` | 同步/校验本地标定 YAML 与真机 SN/FK 一致性 | 只读（`502`） |
| `rt-probe` | 被动监听 TCP `30000` 并开展 `Mode 0/1` 字段及相位摸底诊断 | 只读 / 冒烟需 `--confirm-real` |
| `traj-preflight` | 离线离散化校验 `configs/` 下轨迹配方（限位、速度、碰撞、高度） | 离线无真机 |
| `collect-static` | 执行 `S1` / `S2` 静态多姿态采集合成数据集 | `--confirm-real` + Gate 0–3 |
| `collect-sweep` | 执行 `Q1` / `Q2` 准静态正反向恒速扫掠采集 | `--confirm-real` + Gate 0–3 |
| `collect-dynamic` | 执行 `D1` / `D2` 分级限速动态轨迹采集 | `--confirm-real` + Gate 0–3 |
| `dataset-qa` | 对暂存或已有数据集运行 Gate 4 质检并转入正式 `datasets/` | 离线无真机 |
| `dataset-index` | 校验全部已入库 QA-PASS 数据并生成全局索引 `datasets/INDEX.json` | 离线无真机 |

---

## 7. 测试、安全门禁与验收标准

### 7.1 离线单元测试矩阵（`pytest`）

| 测试套件 | 覆盖内容 | 验收标准 |
| --- | --- | --- |
| `test_rt30000.py` | 804B 二进制报文结构解析、TCP 半包/粘包边界、大端时间戳与小端浮点字节序解码 | 100% 字节级精确还原 |
| `test_calibration.py` | 5 份标定 YAML Schema 解析、SHA-256 校验、xArm5 POE 标定加载与 SN 不匹配拒绝 | 异常输入 Fail-Closed |
| `test_trajectories.py` | S1 与 `dynamics_validation_pose.yaml` 逐位一致性；Q 正反向严格镜像对称；D2 傅里叶起止位置/速度/加速度零边界校验 | 边界误差 `< 1e-6` |
| `test_safety_gates.py` | Mock `XArmAPI` 下 Gate 0–3 全异常分支（无 `--confirm-real`、`program_sha256` 篡改、超速、`err!=0`、`sdk-sim` 编码器漂移超限、碰撞/最低高度越界） | 100% 阻断并触发 `set_state(4)` |
| `test_cleaning_qa.py` | 合成非均匀采样/丢帧/噪声正弦轨迹下 `sosfiltfilt` 相位零延迟验证、QA 各项阈值判定与 Schema v1 往返读写 | 零相位偏差且 QA 判据无误报漏报 |

### 7.2 前期必测两项固件口径摸底实验（Phase 1 末尾单机执行）

1. **规划字段有效性摸底**：在 `xarm6` 上分别执行一段低速 `Mode 0`（`set_servo_angle`）与 `Mode 1`（`set_servo_angle_j`）微幅安全运动，抓包核验 TCP `30000` 中 `target_joint_velocity` 与 `target_joint_acceleration` 在两种模式下是否均实时填充有效非零值，从而确定 `D2` 数据集对控制器规划真值 vs 上位机指令真值的依赖策略。
2. **固件观测器与扭矩口径摸底**：对比 TCP `30000` `actual_qd / actual_qdd` 与离线零相位 `sosfiltfilt` 差分结果的滞后毫秒数；统计静态与准静态下 `estimated_joint_torque` 与 `actual_joint_current` 的线性度 $K_t$ 及正反向跳变幅度（确认固件 `estimated_joint_torque` 是否扣除了内部模型摩擦），结果固化入 `manifest.json.firmware_notes`。

### 7.3 真机五道安全与 QA 门禁 SOP

| 门禁 | 阶段 | 强制检查项与量化阈值 | 失败动作 |
| --- | --- | --- | --- |
| **Gate 0** | 连机只读门禁 | `IP <-> robot_key <-> SN <-> calibration_sha256` 四元绑定；`err==0, warn==0`；裸法兰配置（`tcp_load=[0,[0,0,0]]`, `gravity_dir=[0,0,-1]`, `report_tau_or_i=0`） | 立即断开连接，拒绝任何控制指令 |
| **Gate 1** | 离线轨迹预检 | 按 `dt <= 4 ms` 全程采样：位置在限位内（裕度 `>= 0.01 rad`）、关节速度/加速度/加加速度及笛卡尔 TCP 线速度包络（`max_tcp_speed_m_s`：`lite6 <= 0.45 m/s`、其余四机 `<= 0.85 m/s`，防范 `ControllerError 60`）不超机型红线、无自碰撞、全连杆基座高度 `z >= 50 mm` | 禁止生成执行计划，退出码非零 |
| **Gate 2** | 控制器内部仿真 (`sdk-sim`) | 开启 `set_simulation_robot(True)` 与 `set_self_collision_detection(True)` 完整预演全轨迹，零控制器报警，退出仿真后编码器漂移 `<= 0.001 rad` | 置位暂停并退出仿真模式，阻断真机动作 |
| **Gate 3** | 真机分级执行门禁 | 必须显式传入 `--confirm-real` 且轨迹 `program_sha256` 匹配；S/Q 速度硬限 `<= 40 °/s`，D 按低(`<=30 °/s`)→中(`<=60 °/s`)→高(`<=120 °/s`)逐级解锁；先跑冒烟子集/单周期再跑全量 | 任何 SDK 非零返回或报错立即 `set_state(4)` 停机，严禁自动清错 |
| **Gate 4** | 离线清洗与 QA 门禁 | ① `30000` 有效采样率 `>= 200 Hz`、单步间隔 `<= 6.5 ms` 占比 `>= 99%`（兼容控制器 `~5.9 ms` 周期调度抖动并拦截 `~8.0 ms` 单帧丢包）、最大间隔 `< 15 ms`、无时钟倒退/NaN/Inf；<br>② S 工况稳态段满足 `static_settled_ok`（`p99 |actual_qd| <= 0.005 rad/s`、`max |actual_qd| <= 0.02 rad/s`、`max std(q) <= 0.001 rad`，兼容 `DL1000` 18-bit 编码器速度量化），且 S1 20 姿态完整（子集禁止入库）及均值与 `ufactory_mujoco` 既有实测 L2 偏差 `max <= 1.0 Nm` 且 `mean <= 0.35 Nm`；<br>③ Q 工况恒速段速度波动 `< max(12%, 0.006 rad/s)`（平台均值对称性偏差 `< 10%`），正反向轨迹位置跨度偏差 `< 0.015 rad`；<br>④ D1/D2 `Mode 1` 采用因果平滑滞后补偿轮廓跟踪误差检查，D2 基于与 `segment_id`/`cmd_q` 同源的 `host_mono_ns` 时钟对齐，连续周期位置重复性 RMSE `< 0.005 rad`；<br>⑤ 采集结束平稳回零且 `err/warn=[0,0]`、`is_simulation_robot=False` | 滞留 `runs_staging/`，禁止合入 `datasets/` |

---

## 8. 分阶段开发-测试路线图与下游接入契约

### 8.1 开发迭代路线

| 阶段 | 主要开发交付物 | 实机验证范围 | 阶段退出条件 |
| --- | --- | --- | --- |
| **Phase 1：骨架与摸底** | `pyproject.toml`、`assets/`、`calibrations/`、`rt30000.py`、`schema.py`、`calibration.py`、`rt-probe`/`calib-sync` 及离线单测 | 5 台真机只读连机核对 + `xarm6` 摸底实验 | 离线单测 100% 通过；5 机标定入库；摸底结论书面定稿 |
| **Phase 2：静态与准静态闭环** | `safety.py`、`session.py`、`trajectories.py` (S/Q)、`cleaning.py`、`qa.py`、`collect-static`、`collect-sweep` | 先在 `xarm6` 打通全流程，随后完成其余 4 机 S1/S2/Q1/Q2 | 5 机 S1 与 `ufactory_mujoco` 历史均值回归一致；5 机 S/Q 数据集全部通过 Gate 4 入库 |
| **Phase 3：动态激励与多速采集** | `trajectories.py` (D1/D2 傅里叶条件数优化)、`Mode 1` 周期透传调度器、`collect-dynamic` 及单测 | 5 机按低 → 中 → 高速度梯度逐级通过 Gate 2 后采集 | 5 机 D1/D2 多速数据集全部通过 Gate 4 入库，无碰撞或过流停机 |
| **Phase 4：数据集封版与下游联调** | 数据集总索引 `datasets/INDEX.json`、只读 Python 读取 API `load_dataset()`、回归测试集 | 无新真机动作（可做抽检复现） | 下游 `ufactory_mujoco` 与 `ufactory_genesis` 可无依赖冲突地只读消费全量数据 |

### 8.2 下游仓库只读接入契约

`ufactory_mujoco` 与 `ufactory_genesis` 后续可通过本地路径或只读依赖加载 `ufactory_dynamics.schema.load_dataset(run_dir)`：
- 输入：`datasets/<robot>_<SN>/<regime>/<run_id>` 目录路径；
- 输出：经 Schema v1 与 `qa_status == "PASS"` 校验后的不可变数据对象（含 `manifest`、标定 YAML 路径、对齐后时序数组 `timestamp_us`, `q`, `qd_filt`, `qdd_filt`, `estimated_tau`, `actual_current`, `cmd_q/qd/qdd`）；
- 下游各自使用其内部模型（MuJoCo MJCF / Genesis URDF / Pinocchio）加载同源 `calibration_path` 与时序真值，计算逆动力学预测残差并对 `damping`、`frictionloss`、`armature` 开展系统辨识与回归测试。
