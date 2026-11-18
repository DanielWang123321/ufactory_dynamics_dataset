# `ufactory_dynamics_dataset`

UFACTORY 五款裸法兰机械臂（`lite6`、`xarm5`、`xarm6`、`xarm7`、`uf850`）真机运动学标定与 ~`248.5 Hz` 动力学实测基准数据集（Schema v1，仿真器中立）。全库包含 **5 机 × 10 组 = 50 组**（共 `619,784` 帧，`273 MB`）经 Gate-4 物理质检的时序数据，供动力学建模、惯量/摩擦参数辨识及仿真引擎（如 `ufactory_mujoco`、`ufactory_genesis`、Pinocchio 等）对标参考。

---

## 1. 覆盖机型与单机标定基线

所有数据均在**无末端执行器（裸法兰）**状态下采集，采集前强制核验控制器配置 `tcp_load = [0.0, [0.0, 0.0, 0.0]]`、`gravity_direction = [0.0, 0.0, -1.0]`、`report_tau_or_i = 0`：

| 机型 | DOF | 变体标识 | 序列号 (`SN`) | 固件版本 | 单机运动学标定文件 | 标定与配置说明 |
| --- | --- | --- | --- | --- | --- | --- |
| `lite6` | 6 | `lite6` | `LI100609241B56` | `v2.8.2` | [`calibrations/lite6_kinematics_241B56.yaml`](calibrations/lite6_kinematics_241B56.yaml) | 端口 502 标定；腕部采用 18-bit 编码器（`DL1000`） |
| `xarm5` | 5 | `xarm5_1305` | `XF130505D43A02` | `v2.8.2` | [`calibrations/xarm5_kinematics_D43A02.yaml`](calibrations/xarm5_kinematics_D43A02.yaml) | POE 旋量重建标定（规避 `J2/J3/J4` 平行轴 DH 退化） |
| `xarm6` | 6 | `xarm6_1305` | `XI130504F56A14` | `v2.8.0` | [`calibrations/xarm6_kinematics_F56A14.yaml`](calibrations/xarm6_kinematics_F56A14.yaml) | 端口 502 标定 |
| `xarm7` | 7 | `xarm7_1305` | `XS130502F56A0C` | `v2.8.2` | [`calibrations/xarm7_kinematics_F56A0C.yaml`](calibrations/xarm7_kinematics_F56A0C.yaml) | 端口 502 标定；7 轴冗余构型（动态轨迹覆盖非零 `J3`） |
| `uf850` | 6 | `uf850` | `FX851005F54B07` | `v2.8.100` | [`calibrations/uf850_kinematics_F54B07.yaml`](calibrations/uf850_kinematics_F54B07.yaml) | 端口 502 标定；控制器保留原厂纯旋转 `tcp_offset=[0, 0, 0, 3.141593, -0.436332, 0]` |

---

## 2. 三层激励工况设计（每机 10 组）

围绕关节驱动动力学方程设计静态、准静态与动态三层互补激励，实现重力、摩擦与惯量/科氏力项的分步解耦辨识：

$$\tau = \left(M(q) + \operatorname{diag}(I_a)\right)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) + \tau_f(\dot{q}, T)$$

| 代号 | 子目录名 | 组数/机 | 控制模式与轨迹配置 | 目标约束物理项 |
| --- | --- | --- | --- | --- |
| `S1` | `static_s1_20poses` | 1 | `Mode 0`，标准 5 锚点往返 20 姿态（[`configs/dynamics_validation_pose.yaml`](configs/dynamics_validation_pose.yaml)），每姿态稳态采样 `3.0 s` | 重力项 $g(q)$ 及静态基线回归 |
| `S2` | `static_s2_grid` | 1 | `Mode 0`，工作空间分层覆盖 30 姿态（高低力臂、正负对称位），每姿态稳态采样 `3.0 s` | 全局重力项 $g(q)$ 与标定敏感位 |
| `Q1` | `quasistatic_q1` | 1 | `Mode 0`，全关节单轴独立正反向恒速往返扫掠（`2 / 5 / 10 °/s` 成对） | 库仑摩擦 $f_c\operatorname{sgn}(\dot{q})$、低速粘滞阻尼与 $g(q)$ 分离 |
| `Q2` | `quasistatic_q2` | 1 | `Mode 0`，多轴协同正反向恒速往返扫掠（`2 / 5 / 10 °/s` 严格镜像成对） | 耦合姿态下的正反向摩擦滞回环 $\frac{1}{2}(\tau_+ \pm \tau_-)$ |
| `D1` | `dynamic_d1_ptp` | 3 (`low`/`med`/`high`) | `Mode 1`（`250 Hz` `set_servo_angle_j`），起止 $\dot{q}=\ddot{q}=0$ 的五次多项式点到点扫掠 | 瞬态加减速惯量项 $(M(q)+\operatorname{diag}(I_a))\ddot{q}$ 与粘滞阻尼 |
| `D2` | `dynamic_d2_fourier` | 3 (`low`/`med`/`high`) | `Mode 1`（`250 Hz` `set_servo_angle_j`），零边界约束 5 阶有限傅里叶周期激励（连续 3 周期 × `10 s`） | 惯量矩阵 $M(q)$、转子反射惯量 $I_a$、科氏/离心力 $C(q,\dot{q})\dot{q}$ 与线性阻尼 |

---

## 3. 数据格式规范（Dataset Schema v1）

全局索引 [`datasets/INDEX.json`](datasets/INDEX.json) 汇总了全部 50 组数据的相对路径、帧数、实测采样率与文件 SHA-256。每组数据目录 `datasets/<robot>_<SN>/<regime>/<run_id>/` 包含：

- **`manifest.json`**：元数据头（`robot_key`、`dof`、`serial_number`、`firmware`、`calibration_path` + `calibration_sha256`、`controller_config`、起止电机温度 `thermal_snapshot`、采样统计 `sampling_stats`、固件口径说明 `firmware_notes`、`qa_status`）。
- **`summary.json`**：按 `segment_id`（如 `pose_00`、`j1_v2_pos`/`neg`、`cycle_0..2`）聚合的统计量与分项 QA 指标。
- **`raw_timeseries.csv` 或 `raw_timeseries.npz`**：TCP `30000` 实时流逐帧数据 + 离线零相位滤波对照列（预估超过 `9.5 MB` 的长序列自动存为同名键压缩 `raw_timeseries.npz`，确保单文件 `< 10 MB`）。

### 时序字段字典（国际单位制 SI，`i = 1..dof`）

| 字段名 | 类型 / 单位 | 说明 |
| --- | --- | --- |
| `timestamp_us` | `int64` (μs) | 控制器硬件微秒时间戳（TCP `30000` `804 B` 实时帧主时钟，中位频率 `248.0–248.7 Hz`） |
| `host_mono_ns` | `int64` (ns) | 上位机单调接收时钟（与 `segment_id` 切分及 `Mode 1` 指令发送同源） |
| `segment_id` | `str` | 有效工况段标识（如 `pose_00..19`、`j1_v5_pos`、`cycle_0..2`） |
| `state`, `mode`, `cmd_num` | `int64` | 控制器运行状态、控制模式（`0` 位置模式 / `1` 关节伺服透传）与指令计数 |
| `target_q_J{i}_rad`, `target_qd_J{i}_rad_s`, `target_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | 控制器内部规划器三阶目标量 |
| `actual_q_J{i}_rad`, `actual_qd_J{i}_rad_s`, `actual_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | 控制器实时上报的关节位置、速度、加速度（原始值未改写） |
| `actual_current_J{i}_a` | `float64` (A) | 关节驱动器实测电流 |
| `estimated_tau_J{i}_nm` | `float64` (N·m) | 控制器估算关节力矩 |
| `qd_filt_J{i}_rad_s`, `qdd_filt_J{i}_rad_s2` | `float64` (rad/s, rad/s²) | 对 `actual_q` 按段等间隔重采样后经零相位 Butterworth (`sosfiltfilt`) 低通滤波中心差分得到的**无相移**速度与加速度 |
| `cmd_q_J{i}_rad`, `cmd_qd_J{i}_rad_s`, `cmd_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | `Mode 1`（`D1`/`D2`）上位机周期下发的解析位置、速度、加速度（仅 `Mode 1` 数据包含） |

---

## 4. 关键物理与固件口径提示（使用必读）

基于实机固件口径标定（[`configs/firmware_semantics.json`](configs/firmware_semantics.json)）与五机采集实测，使用本数据集建模或对账时请注意：

1. **固件速度/加速度存在因果滤波滞后**：控制器实时输出的 `actual_qd` 与 `actual_qdd` 相对离线零相位结果分别滞后约 **`28.2 ms`** 与 **`36.3 ms`**。开展逆动力学回归或参数辨识时，**推荐使用零相位列 `qd_filt` 与 `qdd_filt`**，避免将相位滞后误拟合为虚假阻尼或惯量偏差。
2. **静态力矩死区与实测电流对比**：静态稳态持位期间，固件 `estimated_tau` 方差为 `0.0`（存在内部死区/锁存），而 `actual_current` 完整保留伺服电流纹波；分析静摩擦滞后或标定电流-力矩常数时，建议结合 `actual_current` 与准静态 `Q1/Q2` 正反向成对数据。
3. **`Mode 1` 平滑群延迟与规划加速度尖峰**：`D1/D2` 在 `250 Hz` `set_servo_angle_j` 透传下，控制器内部存在约 **`20–23` 帧（`80–92 ms`）**因果平滑群延迟，且对离散步进指令求导的 `target_qdd` 含阶跃尖峰；轨迹跟踪参考请使用 `cmd_q / cmd_qd / cmd_qdd`，动力学方程输入请使用 `actual_q` + `qd_filt / qdd_filt`。
4. **腕部编码器速度量化**：`lite6` 腕部 18-bit 编码器在极低速下 `actual_qd` 最小量化台阶约为 `0.0034 rad/s`。
5. **同源运动学对齐**：若对账涉及末端笛卡尔位姿或雅可比，请加载 `manifest.json` 中 `calibration_path` 指向的单机标定 YAML（其中 `uf850` 含原厂旋转 `tcp_offset`，裸法兰负载质量均为 `0`）。

---

## 5. 快速读取示例

### 方式一：仅用 `numpy` 与标准库直接读取（零额外依赖）

```python
import csv
import json
from pathlib import Path
import numpy as np

repo = Path("/path/to/ufactory_dynamics_dataset")
index = json.loads((repo / "datasets/INDEX.json").read_text(encoding="utf-8"))

run_dir = repo / index["runs"][0]["path"]
manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

npz_path = run_dir / "raw_timeseries.npz"
if npz_path.is_file():
    cols = dict(np.load(npz_path, allow_pickle=False))
else:
    with (run_dir / "raw_timeseries.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    cols = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
```

### 方式二：使用本仓库 Schema 校验加载器

```python
from ufactory_dynamics_dataset.schema import load_dataset

ds = load_dataset("datasets/xarm6_XI130504F56A14/dynamic_d2_fourier/high_20261118_022221")
# 自动校验 Schema v1 与 qa_status == "PASS"，并按 (N, dof) 返回矩阵视图：
t_s = (ds.timestamp_us - ds.timestamp_us[0]) * 1e-6
q, qd, qdd, tau = ds.q, ds.qd_filt, ds.qdd_filt, ds.estimated_tau
```

---

## 6. 仓库目录结构

```text
ufactory_dynamics_dataset/
├── README.md                       # 数据集说明、Schema v1 字典与读取指南
├── pyproject.toml                  # Python 包配置与 CLI 入口
├── datasets/                       # 5 机 × 10 组共 50 组 QA-PASS 真机数据集与 INDEX.json
├── calibrations/                   # 5 台真机单机运动学标定 YAML（Schema v1）
├── configs/                        # 机型动力学安全包络、S1 姿态与固件口径标定结果
├── assets/                         # 离线碰撞预检用最小无视觉模型与碰撞网格
├── ufactory_dynamics_dataset/      # Schema 加载器、TCP 30000 采集、安全门禁与离线 QA 包
└── tests/                          # 离线单元测试套件（20 项）
```

---

## 7. 附录：离线校验与重采工具（可选）

如需复跑离线单元测试、索引校验或连接真机补充采集，可在安装 `mujoco`、`scipy`、`pyyaml`、`xarm-python-sdk` 的环境中执行：

```bash
pip install --no-build-isolation --no-deps -e .
pytest tests -v
```

| CLI 命令 | 用途 | 需要真机 |
| --- | --- | --- |
| `dataset-index` | 校验全部已入库数据并重新生成 `datasets/INDEX.json` | 否 |
| `dataset-qa <run_dir> [--promote]` | 对采集目录运行 Gate-4 物理质检并晋升入库 | 否 |
| `traj-preflight --robot all --regime all` | Gate-1 离线关节限位、自碰撞与笛卡尔速度预检 | 否 |
| `calib-sync --robot all --verify-only` | Gate-0 真机序列号与只读正运动学标定核验 | 是 |
| `rt-probe --robot <r> --read-only` | TCP `30000` 实时流被动抓包频率与抖动诊断 | 是 |
| `collect-static` / `collect-sweep` / `collect-dynamic` | 经 Gate 0–3 安全门禁后执行 S / Q / D 工况采集 | 是 |
