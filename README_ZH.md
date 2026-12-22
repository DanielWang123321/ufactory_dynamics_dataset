# `ufactory_dynamics_dataset`

![Python](https://img.shields.io/badge/python-%3E%3D3.12-blue) ![Schema](https://img.shields.io/badge/schema-v1.0-green) ![Robots](https://img.shields.io/badge/robots-Lite%206%20%7C%20xArm%205%2F6%2F7%20%7C%20UF850-orange)

[English](README.md) | [简体中文](README_ZH.md)

面向 UFACTORY 开发者与研究人员的五款机械臂（`lite6`、`xarm5`、`xarm6`、`xarm7`、`uf850`）单机运动学标定、多负载关节动力学与六维力矩（`AI1500`）真机基准数据集。两类动力学基准采用仿真器中立的 **Dataset Schema v1.0** 格式，用于惯量/摩擦辨识、负载与力矩校验及仿真真机一致性评估（如 `ufactory_mujoco`、`ufactory_genesis`、Pinocchio、Isaac Lab、Drake 等），另附独立的静态小负载六维力 CSV 数据集。

| 数据集 | 覆盖机型与负载 | 组数 / 分段 | 帧数 | 实测采样率 | 体积 | 格式 |
| --- | --- | --- | ---: | --- | ---: | --- |
| [`datasets/`](datasets/INDEX.json) | `lite6`（`0kg`）；`xarm5`/`xarm6`/`xarm7`/`uf850`（`0/1/3 kg`） | 130 组 | `2,012,955` | `247.6–248.9 Hz`（~`248.5 Hz`） | 约 `516 MB` | Schema v1.0 |
| [`datasets_ft/`](datasets_ft/INDEX.json) | `xarm6` + `AI1500`（`0/1/3 kg`） | 9 组 | `71,270` | `198.3–198.4 Hz` | 约 `75 MB` | Schema v1.0 |
| [`datasets_ft_static/`](datasets_ft_static/README_ZH.md) | `xarm7` + `AI1500`（`0/1/5/10/20/50 g`） | 2 批 · 9 段 | `53,554` | `198.2–198.4 Hz` | 约 `14 MB` | 扁平 CSV（[`INDEX.json`](datasets_ft_static/INDEX.json)、[`summary.csv`](datasets_ft_static/summary.csv)） |

---

## 1. 快速上手

### 方式一：仅用 `numpy` 与 Python 标准库（`datasets/`，零额外依赖）

```python
import csv, json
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
    cols = {
        k: np.asarray(
            [r[k] for r in rows] if k == "segment_id" else ([int(r[k]) for r in rows] if k in int_cols else [float(r[k]) for r in rows]),
            dtype=str if k == "segment_id" else (np.int64 if k in int_cols else np.float64),
        )
        for k in rows[0]
    }

t_s = (cols["timestamp_us"] - cols["timestamp_us"][0]) * 1e-6
q_j1 = cols["actual_q_J1_rad"]
```

### 方式二：使用仓库内置 Schema v1 加载器（`datasets/` 与 `datasets_ft/`）

在仓库根目录安装 Python 包后（`python -m pip install -e .`），直接读取通过质检的 `(N, dof)` 矩阵（自动校验 `qa_status == "PASS"`）：

```python
from ufactory_dynamics_dataset.schema import load_dataset

ds = load_dataset("datasets/xarm6_XI130505L56A01/0kg/dynamic_d2_fourier/high_20261119_085116")
t_s = (ds.timestamp_us - ds.timestamp_us[0]) * 1e-6
q, qd, qdd = ds.q, ds.qd_filt, ds.qdd_filt
tau, current, cmd_q = ds.estimated_tau, ds.actual_current, ds.cmd_q

ds_1kg = load_dataset("datasets/xarm6_XI130505L56A01/1kg/static_s1_20poses/static_s1_20poses_20261130_081142")
payload_meta = ds_1kg.manifest.payload_config

ds_ft = load_dataset("datasets_ft/xarm6_XI130505L56A01_AI15000626001F/3kg/ft_static_24poses/ft_static_24poses_20261119_094310")
ft_raw, ft_ext = ds_ft.ft_raw, ds_ft.ft_ext  # (N, 6): [Fx, Fy, Fz, Tx, Ty, Tz]
```

### 方式三：读取静态小负载六维力 CSV（`datasets_ft_static/`）

独立扁平 CSV + [`INDEX.json`](datasets_ft_static/INDEX.json) 格式（非 Schema v1.0，不走 `load_dataset()`）；完整说明见[数据指南](datasets_ft_static/README_ZH.md)与[分通道统计](datasets_ft_static/summary.csv)。

```python
import csv, json
from pathlib import Path
import numpy as np

ft_static_root = Path("datasets_ft_static")
ft_static_idx = json.loads((ft_static_root / "INDEX.json").read_text(encoding="utf-8"))
session = ft_static_idx["sessions"][-1]
hold = session["holds"][0]  # 例如 0g_start 空载段
with (ft_static_root / session["path"] / hold["file"]).open(encoding="utf-8", newline="") as fh:
    rows = list(csv.DictReader(fh))
t_s = np.asarray([float(r["elapsed_s"]) for r in rows], dtype=np.float64)
fz_ext_n = np.asarray([float(r["ft_ext_fz_n"]) for r in rows], dtype=np.float64)
```

---

## 2. 覆盖机型与单机运动学标定

所有 Schema v1.0 数据均核验 `gravity_direction = [0.0, 0.0, -1.0]`、`report_tau_or_i = 0`、`is_simulation_robot = false`、零平移 `tcp_offset` 及对应 `tcp_load`（50 组 `0kg` 裸法兰基准为 `[0.0, [0.0, 0.0, 0.0]]`）：

| 机型 | DOF | 变体标识 | 序列号 (`SN`) | 固件版本 | 单机运动学标定 | 标定与硬件说明 |
| --- | --- | --- | --- | --- | --- | --- |
| `lite6` | 6 | `lite6` | `LI100609241B56` | `v2.8.2` | [`lite6_kinematics_241B56.yaml`](calibrations/lite6_kinematics_241B56.yaml) | 导出的控制器标定；腕部 18-bit 编码器（`DL1000`） |
| `xarm5` | 5 | `xarm5_1305` | `XF130505D43A02` | `v2.8.2` | [`xarm5_kinematics_D43A02.yaml`](calibrations/xarm5_kinematics_D43A02.yaml) | POE 旋量标定（规避 `J2/J3/J4` 平行轴 DH 退化） |
| `xarm6` | 6 | `xarm6_1305` | `XI130505L56A01` | `v2.8.2` | [`xarm6_kinematics_L56A01.yaml`](calibrations/xarm6_kinematics_L56A01.yaml) | 导出的控制器标定（同时用于 `AI1500` 六维力矩基准） |
| `xarm7` | 7 | `xarm7_1305` | `XS130510D43A04` | `v2.8.2` | [`xarm7_kinematics_D43A04.yaml`](calibrations/xarm7_kinematics_D43A04.yaml) | 导出的控制器标定；`open_above_table` 7 轴配置及同空间路径 `D2` |
| `uf850` | 6 | `uf850` | `FX851005F54B07` | `v2.8.100` | [`uf850_kinematics_F54B07.yaml`](calibrations/uf850_kinematics_F54B07.yaml) | 导出的控制器标定；6 组早期 `0kg`（`S1`/`S2`/`Q1`/`Q2`/`D1 low`/`med`）记录了控制器既有纯旋转 `tcp_offset=[0, 0, 0, 3.141593, -0.436332, 0]`（零平移，不影响关节动力学），其余 24 组为 `[0]*6` |

---

## 3. 关节动力学基准（`datasets/`，共 130 组）

围绕刚体关节动力学方程设计静态、准静态与动态三层激励（每机每负载档 10 组，不启用 F/T），分步解耦重力、摩擦与惯量/科氏力项：

$$\tau = \left(M(q) + \mathrm{diag}(I_a)\right)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) + \tau_f(\dot{q}, T)$$

| 代号 | 子目录名 | 组数/机·档 | 控制模式与轨迹配置 | `segment_id` 命名规则 | 目标约束物理项 |
| --- | --- | --- | --- | --- | --- |
| `S1` | `static_s1_20poses` | 1 | `Mode 0`，20 组标准姿态（[`configs/dynamics_validation_pose.yaml`](configs/dynamics_validation_pose.yaml)），持位 `3.0 s` | `'0'`–`'19'` | 重力项 $g(q)$ 及静态基线 |
| `S2` | `static_s2_grid` | 1 | `Mode 0`，工作空间分层 30 姿态（高低力臂、正负对称位），持位 `3.0 s` | `'s2_00'`–`'s2_29'` | 全局重力项 $g(q)$ 与标定敏感姿态 |
| `Q1` | `quasistatic_q1` | 1 | `Mode 0`，单轴正反向恒速扫掠（`2 / 5 / 10 °/s` 成对，`i = 1..dof`） | `'J{i}_{2\|5\|10}deg_{fwd\|rev}'` | 库仑摩擦 $f_c \mathrm{sgn}(\dot{q})$、低速阻尼与 $g(q)$ 分离 |
| `Q2` | `quasistatic_q2` | 1 | `Mode 0`，多轴协同镜像正反向扫掠（`2 / 5 / 10 °/s` 成对） | `'coupled_{2\|5\|10}deg_{fwd\|rev}'` | 耦合姿态正反向摩擦滞回 $\frac{1}{2}(\tau_+ \pm \tau_-)$ |
| `D1` | `dynamic_d1_ptp` | 3 (`low`/`med`/`high`) | `Mode 1`（`250 Hz` `set_servo_angle_j`），零边界五次多项式点到点（[`configs/robots.yaml`](configs/robots.yaml)） | `'d1_seg{0..4}'` 与 `'_hold'` | 瞬态惯量项 $(M(q)+\mathrm{diag}(I_a))\ddot{q}$ 与粘滞阻尼 |
| `D2` | `dynamic_d2_fourier` | 3 (`low`/`med`/`high`) | `Mode 1`（`250 Hz` `set_servo_angle_j`），零边界 5 阶有限傅里叶激励（3 周期 × `10 s`） | `'cycle_0'`–`'cycle_2'` | 惯量矩阵 $M(q)$、转子惯量 $I_a$、科氏/离心力 $C(q,\dot{q})\dot{q}$ 与阻尼 |

[`configs/robots.yaml`](configs/robots.yaml) 增强配置：
- **`xarm7`（`trajectory_profile: open_above_table`, `d2_same_spatial_path: true`）**：6 层结构化 `S2`（30 姿态）、大行程 4 速档 `Q1`（`2/5/15/35 °/s`，28 对）、负载摩擦解耦与 7 轴耦合 `Q2`（`J4`/`J2`/`J6` 高低重力 + `2/5/15/30 °/s` 耦合，16 对），以及时间缩放同空间路径 `D2`（单周期 `T = 44.0 / 22.0 / 10.0 s`）。
- **`uf850`（`d2_same_spatial_path: true`）**：时间缩放同空间路径 `D2`（单周期 `T = 21.2 / 10.6 / 10.0 s`）。

### 直锁法兰多负载配置（[`configs/payloads.yaml`](configs/payloads.yaml)）

实心钢质圆柱直接锁紧在裸法兰上（`+5 mm` 径向/轴向 3D 碰撞包络与离线 RNE 力矩利用率 `<= 85%` 预检；额定 `0.6 kg` 的 `lite6` 已拦截 `1kg / 3kg`）：

| 负载档位 | 圆柱砝码几何规格 | 法兰系质心 (`mm`) | 主转动惯量 $[I_{xx}, I_{yy}, I_{zz}]$ ($\mathrm{kg\cdot m^2}$) | 已入库机型（`datasets/INDEX.json`） |
| --- | --- | --- | --- | --- |
| `0kg` | 裸法兰（无外部砝码） | `[0.0, 0.0, 0.0]` | `[0, 0, 0]` | `lite6`（10 组，`58.0 MB`）、`xarm5`（10 组，`48.8 MB`）、`xarm6`（10 组，`58.7 MB`）、`xarm7`（10 组，`70.2 MB`）、`uf850`（10 组，`56.6 MB`） |
| `1kg` | `1.000 kg` 钢质圆柱（`h=26 mm, d=80 mm`，参考净重 `~0.970 kg`） | `[0.0, 0.0, 13.0]` | `[4.5633e-4, 4.5633e-4, 8.0000e-4]` | `xarm5`（10 组，`16.5 MB`，`m_est=1.0021 kg`）、`xarm6`（10 组，`20.6 MB`，`m_est=1.0038 kg`）、`xarm7`（10 组，`50.4 MB`，`m_est=1.0481 kg`）、`uf850`（10 组，`24.0 MB`，`m_est=1.0035 kg`） |
| `3kg` | `3.000 kg` 钢质圆柱（`h=42 mm, d=110 mm`，参考净重 `~3.027 kg`） | `[0.0, 0.0, 21.0]` | `[2.7098e-3, 2.7098e-3, 4.5375e-3]` | `xarm5`（10 组，`16.6 MB`，`m_est=3.0065 kg`）、`xarm6`（10 组，`20.6 MB`，`m_est=3.3560 kg`†）、`xarm7`（10 组，`51.3 MB`，`m_est=3.1493 kg`）、`uf850`（10 组，`24.1 MB`，`m_est=3.0077 kg`） |

† `xarm6 3kg` 的 `S1` 含 7 个重载去程姿态的静摩擦滞回与 `estimated_tau` 慢斜坡松弛；仅用其余 13 个完全稳态姿态拟合为 `m_est=3.0086 kg`。

---

## 4. 六维力矩传感器多负载基准（`datasets_ft/`，共 9 组）

基于 `xarm6`（`SN=XI130505L56A01`，`v2.8.2`）直接锁紧 UFACTORY `AI1500` 六维力矩传感器（`SN=AI15000626001F`，`v1.1.1`，`0.600 kg`，`h=58.6 mm`、`d=77.6 mm`，无转接板）采集。`Mode 1` 轨迹以 `200 Hz`（`dt = 5 ms`）下发，并按最严苛的 `3kg` 3D 碰撞包络完成离线预检（[`configs/ft_payloads.yaml`](configs/ft_payloads.yaml)）：

| 负载档位 | 末端挂载配置 | 控制器 `tcp_load` `[kg, 法兰系质心 mm]` | 包含工况（`datasets_ft/INDEX.json`） | 24 姿态 3D 重力辨识（`m_eff`、`Δm`、力/力矩 RMSE） |
| --- | --- | --- | --- | --- |
| `0kg` | 仅 `AI1500` 传感器（`0.600 kg`） | `[0.600, [0, 0, 22.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier`（`low`、`med`） | `0.1502 kg`（传感器敏感面下游质量），`0.0378 N` / `0.00109 N·m` |
| `1kg` | `AI1500` + `1.000 kg` 圆柱（`h=26 mm, d=80 mm`） | `[1.600, [0, 0, 53.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier`（`low`、`med`） | `1.1165 kg`（`Δm = 0.9663 kg`），`0.0801 N` / `0.00426 N·m` |
| `3kg` | `AI1500` + `3.000 kg` 圆柱（`h=42 mm, d=110 mm`） | `[3.600, [0, 0, 70.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier`（`low`、`med`） | `3.1690 kg`（`Δm = 3.0187 kg`），`0.2025 N` / `0.01303 N·m` |

标定与固件语义（[`configs/ft_firmware_semantics.json`](configs/ft_firmware_semantics.json)）：
- 启用 `AI1500` 后 TCP `30000` 降频至 ~`198.4 Hz`（`dt ≈ 5.04 ms`）；修改 `set_tcp_load` 会改变关节 `estimated_tau`（`0.6 kg` 变化 `2.39 N·m`），但不影响 `ft_raw_force` 与 `ft_ext_force`（`Δ < 0.01 N`）。
- 独立 24 姿态拟合识别出应变桥下游质量 **`0.1502 kg`**（上游 `0.450 kg`），力矩测量原点位于 `+58.6 mm` 输出端面内侧 **`15.85 mm`** 处（距 `link6` 法兰 **`+42.75 mm`**，`1kg` 与 `3kg` 一致性 `0.05 mm`）。全部 9 组数据均保留原始未归零读数（`ft_zero_wrench = 0`、`ft_mass_kg = 0`）。

---

## 5. 静态小负载六维力实测数据（`datasets_ft_static/`）

同一台 `xarm7` / `AI1500`（与 §2 中 `xarm7` 为不同设备，采集前已完成力矩负载辨识）的两批实测数据，共 9 段、`53,554` 帧（每段约 `30 s`）、约 `14 MB`：[2026-12-16](datasets_ft_static/ai1500_xarm7/20261216_142506/README.md)（`0 / 50 g`，`11,893` 帧）与 [2026-12-22](datasets_ft_static/ai1500_xarm7/20261222_164029/README.md)（`0 / 1 / 5 / 10 / 20 / 50 / 0 g`，`41,661` 帧）。每行包含控制器时间戳、相对时间与双路六轴读数（`ft_raw_*`、`ft_ext_*`），不含关节轨迹与单机标定；详见[数据指南](datasets_ft_static/README_ZH.md)、[INDEX.json](datasets_ft_static/INDEX.json) 与 [summary.csv](datasets_ft_static/summary.csv)。

---

## 6. 数据格式规范（Schema v1.0）

[`datasets/INDEX.json`](datasets/INDEX.json) 与 [`datasets_ft/INDEX.json`](datasets_ft/INDEX.json) 汇总全部相对路径、`payload_id`、帧数、实测采样率与 SHA-256 校验值。每组目录（`datasets/<robot>_<SN>/<payload_id>/<regime>/<run_id>/` 或 `datasets_ft/<robot>_<SN>_<ft_sn>/<payload>/<regime>/<run_id>/`）包含：

- **`manifest.json`**：元数据（`robot_key`、`dof`、`serial_number`、`firmware`、`calibration_path` 与 `calibration_sha256`、`controller_config`、`thermal_snapshot`、`sampling_stats`、`firmware_notes`、`qa_status`）。
- **`summary.json`**：按 `segment_id` 聚合的统计量与分项质量指标。
- **`raw_timeseries.csv` 与/或 `raw_timeseries.npz`**：TCP `30000` 逐帧数据与零相位滤波导数列；预估 CSV 超过 `9.5 MB` 的长序列以及全部直锁负载 `1kg / 3kg` 默认存为同名键压缩 `raw_timeseries.npz`，确保单文件 `< 15 MB`。

| 时序字段（SI 单位，`i = 1..dof`） | 类型 / 单位 | 说明 |
| --- | --- | --- |
| `timestamp_us` | `int64` (μs) | 控制器硬件时间戳（TCP `30000` `804 B`：`datasets/` `247.6–248.9 Hz`，启用 `AI1500` `198.3–198.4 Hz`） |
| `host_mono_ns` | `int64` (ns) | 上位机单调接收时钟（与 `segment_id` 切分及 `Mode 1` 指令发送同源） |
| `segment_id` | `str` | 工况段标识（`'0'`–`'19'`、`'s2_00'`–`'s2_29'`、`'J1_5deg_fwd'`、`'d1_seg0'`、`'cycle_0'`） |
| `state`, `mode`, `cmd_num` | `int64` | 控制器运行状态、控制模式（`0` 位置 / `1` 关节伺服）与指令计数 |
| `target_{q,qd,qdd}_J{i}_{rad,rad_s,rad_s2}` | `float64` | 控制器内部规划器三阶目标量 |
| `actual_{q,qd,qdd}_J{i}_{rad,rad_s,rad_s2}` | `float64` | 控制器实时上报的关节位置、速度、加速度（原始值未改写） |
| `actual_current_J{i}_a` | `float64` (A) | 关节驱动器实测电流 |
| `estimated_tau_J{i}_nm` | `float64` (N·m) | 控制器估算关节力矩 |
| `qd_filt_J{i}_rad_s`, `qdd_filt_J{i}_rad_s2` | `float64` | 按段等间隔重采样 + 4 阶 `10 Hz` 零相位 Butterworth（`sosfiltfilt`）滤波 + 中心差分得到的**无相移**导数 |
| `cmd_{q,qd,qdd}_J{i}_{rad,rad_s,rad_s2}` | `float64` | `Mode 1` 上位机解析指令（仅 `D1`/`D2` 数据包含） |
| `ft_{raw,ext}_{fx..tz}_{n,nm}` | `float64` (N, N·m) | TCP `30000` 字节偏移 `688..736` 解码的原始/滤波六维力与力矩（仅 `datasets_ft/` 包含；`ft_mass_kg = 0`） |

---

## 7. 控制器特性与建模须知

基于 [`configs/firmware_semantics.json`](configs/firmware_semantics.json) 与多机实采分析：

1. **固件导数因果滤波滞后**：`actual_qd` 与 `actual_qdd` 相对零相位导数分别滞后约 **`28.2 ms`** 与 **`36–40 ms`**，逆动力学回归与参数辨识**请使用 `qd_filt` 与 `qdd_filt`**。
2. **静态力矩死区与实测电流**：静态持位期间，固件 `estimated_tau` 在多数姿态下因内部死区/锁存呈 `0.0` 方差（部分重载姿态存在慢斜坡松弛，`lite6` 有约 `≤ 0.01 N·m` 微小波动），而 `actual_current` 保留实时伺服电流纹波；辨识静摩擦或电流-力矩常数请结合 `actual_current` 与 `Q1`/`Q2`。
3. **`Mode 1` 平滑群延迟与规划尖峰**：`250 Hz`（`D1`/`D2`）或 `200 Hz`（`ft_dynamic_d2_fourier`）`set_servo_angle_j` 透传存在约 **`80–92 ms`** 因果平滑延迟（`250 Hz` 约 `20–23` 帧、`200 Hz` 约 `16–18` 帧），且 `target_qdd` 含阶跃尖峰；跟踪评估用 `cmd_*`，动力学输入用 `actual_q` + `qd_filt`/`qdd_filt`。
4. **`lite6` 腕部编码器量化**：18-bit `DL1000` 腕部编码器在极低速下 `actual_qd` 最小量化台阶约 `0.0034 rad/s`。
5. **同源运动学对齐**：计算末端位姿或雅可比时请加载 `manifest.json` 的 `calibration_path`，并核对 `controller_config.tcp_offset`（`uf850` 仅 6 组早期 `0kg` 含纯旋转偏移，其余 24 组与其他机型均为 `[0]*6`；全部机型 `0kg` 裸法兰质量为 `0`）。

---

## 8. 工具、目录结构与贡献

```text
ufactory_dynamics_dataset/
├── README.md / README_ZH.md     # 中英文开发者文档
├── pyproject.toml               # Python 包配置与 CLI 入口（Python >=3.12）
├── datasets/                    # 130 组 250 Hz 关节动力学数据集及 INDEX.json
├── datasets_ft/                 # 9 组 200 Hz AI1500 六维力矩数据集及 INDEX.json
├── datasets_ft_static/          # 静态小负载六轴 CSV、INDEX.json 与 summary.csv
├── calibrations/                # 5 台真机单机运动学标定 YAML（Schema v1）
├── configs/                     # 机型安全包络、直锁/FT 负载配置、S1 姿态与固件语义
├── assets/                      # 离线碰撞预检用最小无视觉 MJCF 与碰撞网格（含 AI1500 STL）
├── ufactory_dynamics_dataset/   # Schema v1 加载器、TCP 30000 采集、安全校验与 QA 包
└── tests/                       # 离线单元测试套件
```

### 离线校验与自定义采集命令行工具（可选）

需 Python `>=3.12` 及 `mujoco`、`numpy`、`scipy`、`pyyaml`、`xarm-python-sdk`：

```bash
python -m pip install -e .  # 离线环境：python -m pip install --no-build-isolation --no-deps -e .
pytest tests -v
```

真机采集脚本自动校验控制器健康状态、序列号、标定校验和与对应负载/传感器配置，依次执行离线预检（`traj-preflight`）与控制器仿真预演（`sdk-sim`），并需显式 `--confirm-real` 确认后才驱动真机运动：

| CLI 命令 | 用途 | 需真机 |
| --- | --- | --- |
| `dataset-index` | 校验 `datasets/` 并重新生成 `datasets/INDEX.json` | 否 |
| `ft-static-index [--write \| --zip]` | 离线校验 `datasets_ft_static/`，更新索引统计（`--write`）或构建发布包（`--zip`） | 否 |
| `dataset-qa <run_dir> [--promote]` | 对采集目录运行离线 QA（加 `--promote` 归档至 `datasets/`） | 否 |
| `traj-preflight --robot all --regime all [--payload all \| --ft]` | 离线关节限位、自碰撞、桌面净空、TCP 速度与 RNE 力矩预检 | 否 |
| `calib-sync --robot <r> [--ip <ip>] [--verify-only \| --export]` | 导出单机运动学标定或核验序列号、校验和与正运动学 | 是 |
| `rt-probe --robot <r> [--ip <ip>] --read-only` | 被动监听 TCP `30000` 实时流频率与抖动 | 是 |
| `collect-static` / `collect-sweep` / `collect-dynamic` | 裸法兰（`0kg`）`S` / `Q` / `D` 采集（含预检、`sdk-sim` 与 `--confirm-real`） | 是 |
| `collect-payload --robot <r> --payload <1kg\|3kg> --regime all --confirm-real` | `250 Hz` 直锁负载采集（含 3D 圆柱碰撞 + RNE 预检、`sdk-sim` 与 `S1` 质量校验） | 是 |
| `collect-ft --robot xarm6 --payload <0kg\|1kg\|3kg> --regime all --confirm-real` | `200 Hz` 六维力矩静态（24 姿态）与动态（`low`/`med`）采集（含 3D 包络预检） | 是 |

### 追加静态小负载记录

1. 按首段主机本地开始时间新建 `datasets_ft_static/<sensor>_<robot>/<YYYYMMDD_HHMMSS>/`；更换设备、拆装、改变姿态或补偿后另建批次并重采空载，仅归档实测数据。
2. 每段保留唯一原始 CSV 文件名（重复测量加序号）。按[批次示例](datasets_ft_static/ai1500_xarm7/20261216_142506/session.json)依次登记：空载 `baseline` 填 `null`，加载段指向同批较早空载。补写本批 `README.md` 并更新中英文指南，避免写入序列号、IP 与本机路径。
3. 运行 `ft-static-index --write`（未安装包时可用 `python -m ufactory_dynamics_dataset.ft_static`），核对索引、统计和说明后运行 `ft-static-index --zip` 校验并生成 `dist/ufactory_ft_static.zip`。
