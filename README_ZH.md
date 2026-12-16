# `ufactory_dynamics_dataset`

![Python](https://img.shields.io/badge/python-%3E%3D3.12-blue) ![Schema](https://img.shields.io/badge/schema-v1.0-green) ![Robots](https://img.shields.io/badge/robots-Lite%206%20%7C%20xArm%205%2F6%2F7%20%7C%20UF850-orange)

[English](README.md) | [简体中文](README_ZH.md)

面向 UFACTORY 开发者与研究人员的五款机械臂（`lite6`、`xarm5`、`xarm6`、`xarm7`、`uf850`）真机运动学标定与 ~`248.5 Hz` 多负载关节动力学基准数据集（裸法兰 `0kg` 与直锁法兰负载 `1kg / 3kg`，配置可扩展至 `0.5kg`），以及 `xarm6` 挂载 `AI1500` 六维力矩传感器的 ~`198.4 Hz` 多负载参考数据。两类基准共包含 **130 组关节动力学数据**（`datasets/`，`xarm5`、`xarm6`、`xarm7`、`uf850` 完整 `0kg / 1kg / 3kg` 与 `lite6` 裸法兰 `0kg`，`2,012,955` 帧、约 `516 MB`）与 **9 组六维力矩多负载数据**（`datasets_ft/`，`0kg / 1kg / 3kg`，`71,270` 帧、约 `71 MB`），统一采用仿真器中立的 **Dataset Schema v1.0** 格式，可直接用于惯量与摩擦辨识、负载与六维力/力矩动力学校验及仿真与真机一致性评估（如 `ufactory_mujoco`、`ufactory_genesis`、Pinocchio、Isaac Lab、Drake 等）。

另有 [xArm 7 搭载 AI1500 的静态小负载实测数据](datasets_ft_static/README_ZH.md)，按批次提供空载和加载时的双路六轴 CSV、同批基线及[分通道统计](datasets_ft_static/summary.csv)。

---

## 1. 快速上手

### 方式一：仅使用 `numpy` 与 Python 标准库（零额外依赖）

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
    with np.load(npz_path, allow_pickle=False) as data:
        cols = {k: data[k] for k in data.files}
else:
    int_cols = {"timestamp_us", "host_mono_ns", "state", "mode", "cmd_num"}
    with (run_dir / "raw_timeseries.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    cols = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        if k == "segment_id":
            cols[k] = np.asarray(vals, dtype=str)
        elif k in int_cols:
            cols[k] = np.asarray([int(v) for v in vals], dtype=np.int64)
        else:
            cols[k] = np.asarray([float(v) for v in vals], dtype=np.float64)

t_s = (cols["timestamp_us"] - cols["timestamp_us"][0]) * 1e-6
q_j1 = cols["actual_q_J1_rad"]
```

### 方式二：使用仓库内置 Schema v1 加载器

在仓库根目录安装 Python 包后（`python -m pip install -e .`），可直接以 `(N, dof)` NumPy 矩阵形式读取 `datasets/` 和 `datasets_ft/` 下的 Schema v1 数据。

```python
from ufactory_dynamics_dataset.schema import load_dataset

ds = load_dataset("datasets/xarm6_XI130505L56A01/0kg/dynamic_d2_fourier/high_20261119_085116")
# 自动校验 Schema v1.0 完整性与 qa_status == "PASS"
t_s = (ds.timestamp_us - ds.timestamp_us[0]) * 1e-6
q, qd, qdd = ds.q, ds.qd_filt, ds.qdd_filt
tau, current, cmd_q = ds.estimated_tau, ds.actual_current, ds.cmd_q

# 读取直锁法兰负载数据时，位于同一机型目录的 <payload_id>/ 下
ds_1kg = load_dataset("datasets/xarm6_XI130505L56A01/1kg/static_s1_20poses/static_s1_20poses_20261130_081142")
payload_meta = ds_1kg.manifest.payload_config

# 读取六维力矩多负载数据时，可直接获取 (N, 6) 力/力矩矩阵 [Fx, Fy, Fz, Tx, Ty, Tz]
ds_ft = load_dataset("datasets_ft/xarm6_XI130505L56A01_AI15000626001F/3kg/ft_static_24poses/ft_static_24poses_20261119_094310")
ft_raw, ft_ext = ds_ft.ft_raw, ds_ft.ft_ext
```

---

## 2. 覆盖机型与单机运动学标定

`datasets/` 下数据统一按负载档位分层存放（`datasets/<robot>_<SN>/<payload_id>/<regime>/<run_id>/`）。裸法兰基准（`0kg`，50 组）核验 `tcp_load = [0.0, [0.0, 0.0, 0.0]]`；直锁法兰负载（`1kg / 3kg`，见 [`configs/payloads.yaml`](configs/payloads.yaml)）不挂载 `AI1500`，保持 ~`248.5 Hz` 实时流并核验对应 `tcp_load`、零平移 `tcp_offset`、关闭 F/T 传感器使能、`gravity_direction = [0.0, 0.0, -1.0]`、`report_tau_or_i = 0` 与 `is_simulation_robot = false`：

| 机型 | DOF | 变体标识 | 序列号 (`SN`) | 固件版本 | 单机运动学标定文件 | 标定与硬件说明 |
| --- | --- | --- | --- | --- | --- | --- |
| `lite6` | 6 | `lite6` | `LI100609241B56` | `v2.8.2` | [`calibrations/lite6_kinematics_241B56.yaml`](calibrations/lite6_kinematics_241B56.yaml) | 导出的控制器单机运动学标定；腕部采用 18-bit 编码器（`DL1000`） |
| `xarm5` | 5 | `xarm5_1305` | `XF130505D43A02` | `v2.8.2` | [`calibrations/xarm5_kinematics_D43A02.yaml`](calibrations/xarm5_kinematics_D43A02.yaml) | 基于 POE 旋量重建的单机运动学标定（规避 `J2/J3/J4` 平行轴 DH 退化） |
| `xarm6` | 6 | `xarm6_1305` | `XI130505L56A01` | `v2.8.2` | [`calibrations/xarm6_kinematics_L56A01.yaml`](calibrations/xarm6_kinematics_L56A01.yaml) | 导出的控制器单机运动学标定（同时用于 `AI1500` 六维力矩多负载基准采集） |
| `xarm7` | 7 | `xarm7_1305` | `XS130510D43A04` | `v2.8.2` | [`calibrations/xarm7_kinematics_D43A04.yaml`](calibrations/xarm7_kinematics_D43A04.yaml) | 导出的控制器单机运动学标定；采用 `open_above_table` 大行程 7 轴激励配置及时间缩放同空间路径 `D2` |
| `uf850` | 6 | `uf850` | `FX851005F54B07` | `v2.8.100` | [`calibrations/uf850_kinematics_F54B07.yaml`](calibrations/uf850_kinematics_F54B07.yaml) | 导出的控制器单机运动学标定；保留原厂纯旋转 `tcp_offset=[0, 0, 0, 3.141593, -0.436332, 0]` |

---

## 3. 激励轨迹设计（每机 10 组）

围绕刚体关节动力学方程设计静态、准静态与动态三层互补激励，实现重力、摩擦与惯量/科氏力项的分步解耦辨识：

$$\tau = \left(M(q) + \mathrm{diag}(I_a)\right)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) + \tau_f(\dot{q}, T)$$

| 代号 | 子目录名 | 组数/机 | 控制模式与轨迹配置 | `segment_id` 命名规则 | 目标约束物理项 |
| --- | --- | --- | --- | --- | --- |
| `S1` | `static_s1_20poses` | 1 | `Mode 0`，20 组标准验证姿态（[`configs/dynamics_validation_pose.yaml`](configs/dynamics_validation_pose.yaml)），每姿态稳态持位采样 `3.0 s` | `'0'`–`'19'` | 重力项 $g(q)$ 及静态基线校验 |
| `S2` | `static_s2_grid` | 1 | `Mode 0`，工作空间分层覆盖 30 姿态（高低力臂、正负对称位），每姿态稳态持位采样 `3.0 s` | `'s2_00'`–`'s2_29'` | 全局重力项 $g(q)$ 与标定敏感姿态 |
| `Q1` | `quasistatic_q1` | 1 | `Mode 0`，全关节单轴独立正反向恒速往返扫掠（`2 / 5 / 10 °/s` 成对，`i = 1..dof`） | `'J{i}_{2\|5\|10}deg_{fwd\|rev}'` | 库仑摩擦 $f_c \mathrm{sgn}(\dot{q})$、低速粘滞阻尼与 $g(q)$ 分离 |
| `Q2` | `quasistatic_q2` | 1 | `Mode 0`，多轴协同正反向恒速往返扫掠（`2 / 5 / 10 °/s` 严格镜像成对） | `'coupled_{2\|5\|10}deg_{fwd\|rev}'` | 耦合姿态下的正反向摩擦滞回环 $\frac{1}{2}(\tau_+ \pm \tau_-)$ |
| `D1` | `dynamic_d1_ptp` | 3 (`low`/`med`/`high`) | `Mode 1`（`250 Hz` `set_servo_angle_j`），起止 $\dot{q}=\ddot{q}=0$ 的五次多项式点到点扫掠（速度档位见 [`configs/robots.yaml`](configs/robots.yaml)） | `'d1_seg{0..4}'` 与 `'d1_seg{0..4}_hold'` | 瞬态加减速惯量项 $(M(q)+\mathrm{diag}(I_a))\ddot{q}$ 与粘滞阻尼 |
| `D2` | `dynamic_d2_fourier` | 3 (`low`/`med`/`high`) | `Mode 1`（`250 Hz` `set_servo_angle_j`），零边界约束 5 阶有限傅里叶周期激励（连续 3 周期 × `10 s`） | `'cycle_0'`–`'cycle_2'` | 惯量矩阵 $M(q)$、转子反射惯量 $I_a$、科氏/离心力 $C(q,\dot{q})\dot{q}$ 与线性阻尼 |

[`configs/robots.yaml`](configs/robots.yaml) 中的增强激励配置说明：
- **`xarm7`（`trajectory_profile: open_above_table`, `d2_same_spatial_path: true`）**：6 层结构化 `S2`（30 姿态）、大行程 4 速档 `Q1`（`2/5/15/35 °/s`，28 对）、负载摩擦解耦与耦合扫掠 `Q2`（`J4`/`J2`/`J6` 高低重力对比对 + `2/5/15/30 °/s` 7 轴耦合扫掠，16 对），以及时间缩放同空间路径 `D2`（单周期 `T = 44.0 / 22.0 / 10.0 s`）。
- **`uf850`（`d2_same_spatial_path: true`）**：时间缩放同空间路径 `D2`（单周期 `T = 21.2 / 10.6 / 10.0 s`）。

### 直锁法兰多负载配置（[`configs/payloads.yaml`](configs/payloads.yaml)）

直锁法兰负载数据集直接将实心钢质圆柱砝码锁紧在裸法兰上（不安装 `AI1500`，保持原生 ~`248.5 Hz` 实时流），采集前执行 `+5 mm` 径向/轴向 3D 碰撞包络与刚体 RNE 力矩利用率（`<= 85%`）离线预检（额定 `0.6 kg` 的 `lite6` 已在配置中拦截 `1kg / 3kg`）：

| 负载档位 | 圆柱砝码几何规格 | 法兰系质心 (`mm`) | 解析主转动惯量 $[I_{xx}, I_{yy}, I_{zz}]$ ($\mathrm{kg\cdot m^2}$) | 当前已入库机型（`datasets/INDEX.json`） |
| --- | --- | --- | --- | --- |
| `0kg` | 裸法兰（无外部砝码） | `[0.0, 0.0, 0.0]` | `[0, 0, 0]` | `lite6`、`xarm5`、`xarm6`、`xarm7`（10 组，`70.2 MB`，`open_above_table`）、`uf850`（各 10 组） |
| `1kg` | `1.000 kg` 钢质圆柱（`h=26 mm, d=80 mm`，参考净重 `~0.970 kg`） | `[0.0, 0.0, 13.0]` | `[4.5633e-4, 4.5633e-4, 8.0000e-4]` | `xarm6`（10 组，`20.6 MB`，`m_est=1.0038 kg`）、`xarm5`（10 组，`16.5 MB`，`m_est=1.0021 kg`）、`uf850`（10 组，`20.6 MB`，`m_est=1.0035 kg`）、`xarm7`（10 组，`50.4 MB`，`m_est=1.0481 kg`） |
| `3kg` | `3.000 kg` 钢质圆柱（`h=42 mm, d=110 mm`，参考净重 `~3.027 kg`） | `[0.0, 0.0, 21.0]` | `[2.7098e-3, 2.7098e-3, 4.5375e-3]` | `xarm6`（10 组，`20.6 MB`）、`xarm5`（10 组，`16.6 MB`，`m_est=3.0065 kg`）、`uf850`（10 组，`24.1 MB`，`m_est=3.0077 kg`，同路径 `D2`）、`xarm7`（10 组，`51.3 MB`，`m_est=3.1493 kg`） |

### 六维力矩传感器（`AI1500`）多负载数据集（`datasets_ft/`，共 9 组）

基于 `xarm6`（`SN=XI130505L56A01`，`v2.8.2`）直接锁紧 UFACTORY `AI1500` 六维力矩传感器（`SN=AI15000626001F`，`v1.1.1`，`0.600 kg`，高 `58.6 mm`、直径 `77.6 mm`，无转接板）采集。启用六维力矩传感器后，控制器 TCP `30000` 上报频率会从 ~`248.5 Hz` 降频至 ~**`198.4 Hz`**（`dt ≈ 5.04 ms`），因此所有 F/T `Mode 1` 轨迹统一以 `200 Hz`（`dt = 5 ms`）下发，并均按最严苛的 `3kg` 3D 碰撞包络完成离线预检（[`configs/ft_payloads.yaml`](configs/ft_payloads.yaml)）：

| 负载档位 | 末端挂载配置 | 控制器 `tcp_load` `[kg, 法兰系质心 mm]` | 包含工况（`datasets_ft/INDEX.json`） | 24 姿态 3D 重力辨识（`m_eff`、`Δm`、力/力矩 RMSE） |
| --- | --- | --- | --- | --- |
| `0kg` | 仅 `AI1500` 传感器（`0.600 kg`） | `[0.600, [0, 0, 22.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier`（`low`、`med`） | `0.1502 kg`（传感器敏感面下游质量），`0.0378 N` / `0.00109 N·m` |
| `1kg` | `AI1500` + `1.000 kg` 钢质圆柱砝码（`h=26 mm, d=80 mm`） | `[1.600, [0, 0, 53.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier`（`low`、`med`） | `1.1165 kg`（`Δm = 0.9663 kg`），`0.0801 N` / `0.00426 N·m` |
| `3kg` | `AI1500` + `3.000 kg` 钢质圆柱砝码（`h=42 mm, d=110 mm`） | `[3.600, [0, 0, 70.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier`（`low`、`med`） | `3.1690 kg`（`Δm = 3.0187 kg`），`0.2025 N` / `0.01303 N·m` |

### 静态小负载六维力与力矩数据（`datasets_ft_static/`）

[首批记录](datasets_ft_static/ai1500_xarm7/20261216_142506/README.md)包含空载和标称 50 g 各约 30 s，共 11,893 帧。本次使用的 xArm 7 与关节动力学基准中的 xArm 7 为不同设备，采集前已完成力矩负载辨识。每帧包含控制器时间戳、相对时间及两路六轴读数，不含关节轨迹或单机标定。按[独立索引](datasets_ft_static/INDEX.json)直接读取 CSV。

---

## 4. 数据格式规范（Schema v1.0）

全局索引 [`datasets/INDEX.json`](datasets/INDEX.json) 汇总了全部 130 组 `250 Hz` 关节动力学数据（含 `0kg` 裸法兰与直锁负载，每条均标注 `payload_id`），[`datasets_ft/INDEX.json`](datasets_ft/INDEX.json) 汇总了全部 9 组六维力矩多负载数据（含相对路径、帧数、实测采样率与文件 SHA-256 校验值）。每组数据目录（`datasets/<robot>_<SN>/<payload_id>/<regime>/<run_id>/` 或 `datasets_ft/<robot>_<SN>_<ft_sn>/<payload>/<regime>/<run_id>/`）包含：

- **`manifest.json`**：元数据头（`robot_key`、`dof`、`serial_number`、`firmware`、`calibration_path` 与 `calibration_sha256`、`controller_config`、起止电机温度 `thermal_snapshot`、采样统计 `sampling_stats`、固件特性说明 `firmware_notes`、`qa_status`）。
- **`summary.json`**：按 `segment_id` 聚合的统计量与分项质量评估指标。
- **`raw_timeseries.csv` 与/或 `raw_timeseries.npz`**：TCP `30000` 实时流逐帧数据与离线零相位滤波导数列（预估 CSV 超过 `9.5 MB` 的长序列自动存为同名键压缩 `raw_timeseries.npz`，确保单文件 `< 15 MB`）。

### 时序字段字典（国际单位制 SI，`i = 1..dof`）

| 字段名 | 类型 / 单位 | 说明 |
| --- | --- | --- |
| `timestamp_us` | `int64` (μs) | 控制器硬件微秒时间戳（TCP `30000` `804 B` 实时帧主时钟：裸法兰 `248.1–248.7 Hz`，启用 `AI1500` 后 `198.3–198.4 Hz`） |
| `host_mono_ns` | `int64` (ns) | 上位机单调接收时钟（与 `segment_id` 分段切分及 `Mode 1` 指令发送同源） |
| `segment_id` | `str` | 有效工况段标识（如 `'0'`–`'19'`、`'s2_00'`–`'s2_29'`、`'J1_5deg_fwd'`、`'d1_seg0'`、`'cycle_0'`） |
| `state`, `mode`, `cmd_num` | `int64` | 控制器运行状态、控制模式（`0` 位置模式 / `1` 关节伺服透传）与指令计数 |
| `target_q_J{i}_rad`, `target_qd_J{i}_rad_s`, `target_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | 控制器内部规划器三阶目标量 |
| `actual_q_J{i}_rad`, `actual_qd_J{i}_rad_s`, `actual_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | 控制器实时上报的关节位置、速度、加速度（原始值未改写） |
| `actual_current_J{i}_a` | `float64` (A) | 关节驱动器实测电流 |
| `estimated_tau_J{i}_nm` | `float64` (N·m) | 控制器估算关节力矩 |
| `qd_filt_J{i}_rad_s`, `qdd_filt_J{i}_rad_s2` | `float64` (rad/s, rad/s²) | 对 `actual_q` 按段等间隔重采样后，经 4 阶 `10 Hz` 零相位 Butterworth（`sosfiltfilt`）滤波与中心差分得到的**无相移**速度与加速度 |
| `cmd_q_J{i}_rad`, `cmd_qd_J{i}_rad_s`, `cmd_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | `Mode 1`（`D1`/`D2`）上位机周期下发的解析位置、速度、加速度（仅 `Mode 1` 数据包含） |
| `ft_raw_fx_n`..`ft_raw_tz_nm`, `ft_ext_fx_n`..`ft_ext_tz_nm` | `float64` (N, N·m) | TCP `30000` 字节偏移 `688..736` 解码的六维原始/滤波力与力矩（仅 `datasets_ft/` 数据包含；未做零偏归零且 `ft_mass_kg = 0`） |

---

## 5. 控制器特性与建模须知

基于控制器实测特性（[`configs/firmware_semantics.json`](configs/firmware_semantics.json)）与五款机型实采分析，使用本数据集进行动力学建模或精度评估时请注意：

1. **固件速度/加速度存在因果滤波滞后**：控制器实时输出的 `actual_qd` 与 `actual_qdd` 相对离线零相位结果分别滞后约 **`28.2 ms`** 与 **`36–40 ms`**。开展逆动力学回归或参数辨识时，**推荐使用零相位列 `qd_filt` 与 `qdd_filt`**，避免将滤波器相位滞后误拟合为虚假阻尼或惯量偏差。
2. **静态力矩死区与实测电流对比**：静态稳态持位期间，固件 `estimated_tau` 方差为 `0.0`（存在内部死区/锁存），而 `actual_current` 完整保留伺服电流纹波；分析静摩擦滞后或标定电流-力矩常数时，建议结合 `actual_current` 与准静态 `Q1/Q2` 正反向成对数据。
3. **`Mode 1` 伺服平滑群延迟与规划加速度尖峰**：`D1/D2`（`250 Hz`）与 `ft_dynamic_d2_fourier`（`200 Hz`）在 `set_servo_angle_j` 透传下，控制器内部存在约 **`80–92 ms`**（`250 Hz` 约 `20–23` 帧、`200 Hz` 约 `16–18` 帧）因果平滑群延迟，且对离散步进指令求导的 `target_qdd` 含阶跃尖峰；轨迹跟踪评估请使用 `cmd_q / cmd_qd / cmd_qdd`，动力学方程输入请使用 `actual_q` + `qd_filt / qdd_filt`。
4. **`lite6` 腕部编码器低速量化**：`lite6` 腕部 18-bit 编码器（`DL1000`）在极低速下 `actual_qd` 最小量化台阶约为 `0.0034 rad/s`。
5. **同源运动学对齐**：若分析涉及末端笛卡尔位姿或雅可比矩阵，请加载 `manifest.json` 中 `calibration_path` 指向的单机标定 YAML（其中 `uf850` 保留了原厂纯旋转 `tcp_offset`，全部机型的裸法兰负载质量均为 `0`）。
6. **六维力矩传感器（`AI1500`）标定与固件语义**（[`configs/ft_firmware_semantics.json`](configs/ft_firmware_semantics.json)）：
   - 启用 `AI1500` 后 TCP `30000` 由 ~`248.5 Hz` 降至 ~`198.4 Hz`。修改 `set_tcp_load` 会改变关节 `estimated_tau`（`0.6 kg` 变化 `2.39 N·m`），但不影响 `ft_raw_force` 与 `ft_ext_force`（`Δ < 0.01 N`）。
   - `0kg / 1kg / 3kg` 三档 24 姿态 3D 重力与力矩独立辨识表明：`AI1500` 应变桥下游敏感端质量为 **`0.1502 kg`**（上游 `0.450 kg`），力矩测量原点位于 `+58.6 mm` 输出端面内侧 **`15.85 mm`** 处（即距 `link6` 法兰 **`+42.75 mm`**，`1kg` 与 `3kg` 独立推算一致性达 `0.05 mm`）。上述 `datasets_ft/` 中的 9 组数据保留原始未归零读数（`ft_zero_wrench = 0`、`ft_mass_kg = 0`），便于仿真器直接校验原始六维力/力矩模型。

---

## 6. 仓库目录结构

```text
ufactory_dynamics_dataset/
├── README.md                       # 英文开发者文档（Dataset Schema v1.0 与使用指南）
├── README_ZH.md                    # 简体中文开发者文档
├── pyproject.toml                  # Python 包配置与 CLI 入口
├── datasets/                       # 130 组通过质量校验的 250 Hz 数据集（<robot>_<SN>/<payload_id>/...）及 INDEX.json
├── datasets_ft/                    # 9 组通过质量校验的 200 Hz AI1500 六维力矩数据（xarm6, 0/1/3 kg）及 INDEX.json
├── datasets_ft_static/             # 静态小负载六轴 CSV、同批基线、INDEX.json 和 summary.csv
├── calibrations/                   # 5 台真机单机运动学标定 YAML（Schema v1）
├── configs/                        # 机型安全包络、直锁与 F/T 负载配置、S1 标准姿态与固件特性记录
├── assets/                         # 离线轨迹碰撞预检用最小无视觉模型与碰撞网格（含 AI1500 包络 STL）
├── ufactory_dynamics_dataset/      # Schema v1 加载器、TCP 30000 采集、安全校验与离线 QA 工具包
└── tests/                          # 离线单元测试套件
```

---

## 7. 离线校验与自定义采集命令行工具（可选）

如需运行离线单元测试、重新校验数据集索引，或连接您自己的 UFACTORY 机械臂导出标定并补充采集（需 Python `>=3.12` 及 `mujoco`、`numpy`、`scipy`、`pyyaml`、`xarm-python-sdk`）：

```bash
python -m pip install -e .
# 若处于离线环境且依赖已预先安装，可执行：
# python -m pip install --no-build-isolation --no-deps -e .
pytest tests -v
```

在执行真机采集时，采集工具会自动校验控制器健康状态、序列号、标定校验和与裸法兰配置，完成离线碰撞/包络预检（`traj-preflight`）及控制器内置仿真预演（`sdk-sim`），并要求显式传入 `--confirm-real` 确认后才驱动真机运动：

| CLI 命令 | 用途 | 需要真机 |
| --- | --- | --- |
| `dataset-index` | 校验 `datasets/` 下全部数据并重新生成 `datasets/INDEX.json` | 否 |
| `ft-static-index` | 离线校验 `datasets_ft_static/`，加 `--write` 更新索引与统计，加 `--zip` 生成独立发布包 | 否 |
| `dataset-qa <run_dir> [--promote]` | 对采集目录运行离线数据质量校验（加 `--promote` 可将通过校验的数据归档至 `datasets/`） | 否 |
| `traj-preflight --robot all --regime all [--payload all \| --ft]` | 离线关节限位、自碰撞、桌面净空、笛卡尔线速度与 RNE 力矩预检（`--payload` 校验直锁圆柱包络；`--ft` 校验 `AI1500` 包络） | 否 |
| `calib-sync --robot <r> [--ip <ip>] [--verify-only \| --export]` | 从控制器导出单机运动学标定（`--export`），或核验序列号、校验和与正运动学（`--verify-only`） | 是 |
| `rt-probe --robot <r> [--ip <ip>] --read-only` | 被动监听 TCP `30000` 实时流频率与时间抖动 | 是 |
| `collect-static` / `collect-sweep` / `collect-dynamic` | 依次完成离线预检、控制器仿真预演（`sdk-sim`）、硬件状态核验与 `--confirm-real` 确认后执行裸法兰（`0kg`）`S` / `Q` / `D` 采集 | 是 |
| `collect-payload --robot <r> --payload <1kg\|3kg> --regime all --confirm-real` | 结合 3D 圆柱碰撞包络、RNE 力矩预检、`sdk-sim` 与 `S1` 重力增量质量校验，执行 `250 Hz` 直锁负载 `S` / `Q` / `D` 采集 | 是 |
| `collect-ft --robot xarm6 --payload <0kg\|1kg\|3kg> --regime all --confirm-real` | 结合 3D 负载碰撞包络预检与仿真预演，执行 `200 Hz` 六维力矩静态（24 姿态）与动态（`low`/`med`）采集 | 是 |

### 追加静态小负载记录

1. 在 `datasets_ft_static/<sensor>_<robot>/<YYYYMMDD_HHMMSS>/` 按首段的主机本地开始时间新建批次。更换设备、拆装、改变姿态或补偿后另建批次，重新采集空载。只归档实测数据。
2. 每段保存一份原始 CSV，重复测量用序号区分。按[批次示例](datasets_ft_static/ai1500_xarm7/20261216_142506/session.json)依次填写开始时间、标称附加质量（g）和文件名。空载的 `baseline` 填 `null`，每段加载指定同批较早的空载文件。另写本批 `README.md` 并更新中英文数据目录，避免写入设备序列号、IP 和本机路径。
3. 在仓库根目录运行 `python -m ufactory_dynamics_dataset.ft_static --write`，核对索引、统计和说明。再运行 `python -m ufactory_dynamics_dataset.ft_static --zip` 校验并生成 `dist/ufactory_ft_static.zip`。包内仅含独立数据说明、批次元数据、索引、统计和已登记的 CSV。
