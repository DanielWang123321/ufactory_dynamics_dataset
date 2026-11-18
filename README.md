# `ufactory_dynamics_dataset`

![Python](https://img.shields.io/badge/python-%3E%3D3.12-blue) ![Schema](https://img.shields.io/badge/schema-v1.0-green) ![Robots](https://img.shields.io/badge/robots-Lite%206%20%7C%20xArm%205%2F6%2F7%20%7C%20UF850-orange)

[English](README.md) | [简体中文](README_ZH.md)

Real-robot bare-flange kinematic calibrations and ~`248.5 Hz` joint dynamics benchmark dataset across all five UFACTORY robotic arms (`lite6`, `xarm5`, `xarm6`, `xarm7`, `uf850`). The repository contains **50 quality-validated runs** (5 arms × 10 excitation trajectories, `619,784` frames, ~`272 MB`) stored in the simulator-agnostic **Dataset Schema v1.0** for inertial and friction parameter identification, inverse-dynamics benchmarking, and sim-to-real validation (e.g., `ufactory_mujoco`, `ufactory_genesis`, Pinocchio, Isaac Lab, or Drake).

---

## 1. Quick Start

### Option A — `numpy` + Python Standard Library (Zero Extra Dependencies)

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

### Option B — Built-in Schema v1 Loader

Install the package from the repository root (`python -m pip install -e .`), then load any validated run as `(N, dof)` NumPy matrices:

```python
from ufactory_dynamics_dataset.schema import load_dataset

ds = load_dataset("datasets/xarm6_XI130504F56A14/dynamic_d2_fourier/high_20261118_022221")
# Automatically validates Schema v1.0 and qa_status == "PASS"
t_s = (ds.timestamp_us - ds.timestamp_us[0]) * 1e-6
q, qd, qdd = ds.q, ds.qd_filt, ds.qdd_filt
tau, current, cmd_q = ds.estimated_tau, ds.actual_current, ds.cmd_q
```

---

## 2. Covered Robots & Per-Unit Kinematic Calibrations

All runs were captured in a **bare-flange configuration** (no end-effector attached). Prior to recording, the controller configuration was verified on hardware as `tcp_load = [0.0, [0.0, 0.0, 0.0]]`, `gravity_direction = [0.0, 0.0, -1.0]`, `report_tau_or_i = 0`, and `is_simulation_robot = false`:

| Robot | DOF | Variant Key | Serial Number (`SN`) | Firmware | Kinematic Calibration File | Calibration & Hardware Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `lite6` | 6 | `lite6` | `LI100609241B56` | `v2.8.2` | [`calibrations/lite6_kinematics_241B56.yaml`](calibrations/lite6_kinematics_241B56.yaml) | Exported controller kinematic calibration; 18-bit wrist encoders (`DL1000`) |
| `xarm5` | 5 | `xarm5_1305` | `XF130505D43A02` | `v2.8.2` | [`calibrations/xarm5_kinematics_D43A02.yaml`](calibrations/xarm5_kinematics_D43A02.yaml) | POE screw-axis kinematic calibration (avoids `J2/J3/J4` parallel-axis DH singularity) |
| `xarm6` | 6 | `xarm6_1305` | `XI130504F56A14` | `v2.8.0` | [`calibrations/xarm6_kinematics_F56A14.yaml`](calibrations/xarm6_kinematics_F56A14.yaml) | Exported controller kinematic calibration |
| `xarm7` | 7 | `xarm7_1305` | `XS130502F56A0C` | `v2.8.2` | [`calibrations/xarm7_kinematics_F56A0C.yaml`](calibrations/xarm7_kinematics_F56A0C.yaml) | Exported controller kinematic calibration; 7-DOF redundant motion covering non-zero `J3` |
| `uf850` | 6 | `uf850` | `FX851005F54B07` | `v2.8.100` | [`calibrations/uf850_kinematics_F54B07.yaml`](calibrations/uf850_kinematics_F54B07.yaml) | Exported controller kinematic calibration; retains factory rotational `tcp_offset=[0, 0, 0, 3.141593, -0.436332, 0]` |

---

## 3. Excitation Trajectories (10 Runs per Robot)

Three complementary trajectory tiers—static, quasi-static, and dynamic—are designed around the rigid-body joint dynamics equation to decouple gravity, friction, and inertial/Coriolis terms:

$$\tau = \left(M(q) + \operatorname{diag}(I_a)\right)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) + \tau_f(\dot{q}, T)$$

| Code | Subdirectory | Runs / Arm | Control Mode & Trajectory Configuration | `segment_id` Pattern | Target Physical Terms |
| --- | --- | --- | --- | --- | --- |
| `S1` | `static_s1_20poses` | 1 | `Mode 0`, 20 standard validation poses ([`configs/dynamics_validation_pose.yaml`](configs/dynamics_validation_pose.yaml)), `3.0 s` steady hold per pose | `'0'`–`'19'` | Gravity torque $g(q)$ & static baseline |
| `S2` | `static_s2_grid` | 1 | `Mode 0`, 30 workspace-stratified poses (high/low moment arms, symmetric pairs), `3.0 s` steady hold per pose | `'s2_00'`–`'s2_29'` | Global gravity $g(q)$ & calibration-sensitive postures |
| `Q1` | `quasistatic_q1` | 1 | `Mode 0`, per-joint independent bidirectional constant-speed sweeps (`2 / 5 / 10 °/s` pairs, `i = 1..dof`) | `'J{i}_{2\|5\|10}deg_{fwd\|rev}'` | Coulomb friction $f_c\operatorname{sgn}(\dot{q})$, low-speed viscous damping & separation from $g(q)$ |
| `Q2` | `quasistatic_q2` | 1 | `Mode 0`, multi-joint coupled mirrored bidirectional constant-speed sweeps (`2 / 5 / 10 °/s` pairs) | `'coupled_{2\|5\|10}deg_{fwd\|rev}'` | Coupled-posture directional friction hysteresis $\frac{1}{2}(\tau_+ \pm \tau_-)$ |
| `D1` | `dynamic_d1_ptp` | 3 (`low`/`med`/`high`) | `Mode 1` (`250 Hz` `set_servo_angle_j`), quintic polynomial PTP sweeps with zero boundary $\dot{q}=\ddot{q}=0$ (speed tiers in [`configs/robots.yaml`](configs/robots.yaml)) | `'d1_seg{0..4}'` & `'d1_seg{0..4}_hold'` | Transient inertial torque $(M(q)+\operatorname{diag}(I_a))\ddot{q}$ & viscous damping |
| `D2` | `dynamic_d2_fourier` | 3 (`low`/`med`/`high`) | `Mode 1` (`250 Hz` `set_servo_angle_j`), zero-boundary 5-harmonic finite Fourier excitation (3 continuous `10 s` cycles) | `'cycle_0'`–`'cycle_2'` | Mass matrix $M(q)$, rotor reflected inertia $I_a$, Coriolis/centrifugal $C(q,\dot{q})\dot{q}$ & linear damping |

---

## 4. Dataset Format (Schema v1.0)

The global index [`datasets/INDEX.json`](datasets/INDEX.json) catalogs relative paths, frame counts, measured sampling rates, and SHA-256 checksums for all 50 runs. Each run directory `datasets/<robot>_<SN>/<regime>/<run_id>/` contains:

- **`manifest.json`**: Run metadata (`robot_key`, `dof`, `serial_number`, `firmware`, `calibration_path` + `calibration_sha256`, `controller_config`, start/end joint motor temperatures `thermal_snapshot`, `sampling_stats`, `firmware_notes`, `qa_status`).
- **`summary.json`**: Per-`segment_id` statistics and trajectory-specific validation metrics.
- **`raw_timeseries.csv` and/or `raw_timeseries.npz`**: Frame-by-frame TCP `30000` real-time stream data plus offline zero-phase filtered derivatives. Long sequences estimated to exceed `9.5 MB` as CSV are stored as compressed `raw_timeseries.npz` with identical column keys so every file remains `< 10 MB`.

### Time-Series Columns (SI Units, `i = 1..dof`)

| Column | Type / Unit | Description |
| --- | --- | --- |
| `timestamp_us` | `int64` (μs) | Controller hardware microsecond timestamp (TCP `30000` `804 B` real-time stream, median rate `248.0–248.7 Hz`) |
| `host_mono_ns` | `int64` (ns) | Host monotonic receive timestamp (shared clock for `segment_id` slicing and `Mode 1` command streaming) |
| `segment_id` | `str` | Active trajectory segment label (e.g., `'0'`–`'19'`, `'s2_00'`–`'s2_29'`, `'J1_5deg_fwd'`, `'d1_seg0'`, `'cycle_0'`) |
| `state`, `mode`, `cmd_num` | `int64` | Controller execution state, control mode (`0` position / `1` joint servo streaming), and command counter |
| `target_q_J{i}_rad`, `target_qd_J{i}_rad_s`, `target_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | Controller internal planner position, velocity, and acceleration targets |
| `actual_q_J{i}_rad`, `actual_qd_J{i}_rad_s`, `actual_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | Raw joint position, velocity, and acceleration reported by the controller (unmodified) |
| `actual_current_J{i}_a` | `float64` (A) | Measured joint motor drive current |
| `estimated_tau_J{i}_nm` | `float64` (N·m) | Controller-estimated joint torque |
| `qd_filt_J{i}_rad_s`, `qdd_filt_J{i}_rad_s2` | `float64` (rad/s, rad/s²) | **Zero-phase** joint velocity and acceleration obtained via per-segment uniform-grid resampling, 4th-order `10 Hz` Butterworth low-pass filtering (`sosfiltfilt`), and central differentiation of `actual_q` |
| `cmd_q_J{i}_rad`, `cmd_qd_J{i}_rad_s`, `cmd_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | Analytical joint position, velocity, and acceleration sent by the host in `Mode 1` (`D1`/`D2` runs only) |

---

## 5. Controller Characteristics & Modeling Notes

Based on hardware firmware characterization ([`configs/firmware_semantics.json`](configs/firmware_semantics.json)) and observations across all five arms, keep the following points in mind when fitting or evaluating dynamics models:

1. **Causal filtering lag in firmware derivatives**: Real-time controller outputs `actual_qd` and `actual_qdd` lag offline zero-phase derivatives by approximately **`28.2 ms`** and **`36.3 ms`**, respectively. **Use `qd_filt` and `qdd_filt`** for inverse-dynamics regression and parameter identification so filter phase lag is not misidentified as spurious damping or inertia error.
2. **Static torque deadzone vs. live motor current**: During steady static holds, firmware `estimated_tau` has `0.0` variance due to an internal deadzone/latch, whereas `actual_current` retains live servo current ripple. Combine `actual_current` with paired `Q1`/`Q2` sweeps when identifying static friction hysteresis or motor torque constants.
3. **`Mode 1` servo smoothing delay & planner spikes**: Under `250 Hz` `set_servo_angle_j` streaming (`D1`/`D2`), the controller introduces a causal smoothing group delay of ~**`20–23` frames (`80–92 ms`)**, and differentiating discrete servo steps produces step spikes in `target_qdd`. Use `cmd_q / cmd_qd / cmd_qdd` as command-tracking references, and `actual_q` + `qd_filt / qdd_filt` as dynamics inputs.
4. **Low-speed wrist encoder quantization on `lite6`**: The `lite6` 18-bit wrist encoders (`DL1000`) exhibit a minimum velocity quantization step of ~`0.0034 rad/s` in `actual_qd` at very low speeds.
5. **Per-unit kinematic alignment**: When evaluating Cartesian poses or Jacobians, load the per-unit calibration YAML referenced by `calibration_path` in `manifest.json` (note that `uf850` retains its factory rotational `tcp_offset`, while bare-flange payload mass is `0` on all units).

---

## 6. Repository Structure

```text
ufactory_dynamics_dataset/
├── README.md                       # English documentation (Dataset Schema v1.0 & usage guide)
├── README_ZH.md                    # Simplified Chinese documentation
├── pyproject.toml                  # Python package metadata and CLI entry points
├── datasets/                       # 50 validated runs (5 arms × 10 trajectories) and INDEX.json
├── calibrations/                   # Per-unit kinematic calibration YAMLs (Schema v1)
├── configs/                        # Robot safety envelopes, S1 poses, and firmware characterization
├── assets/                         # Minimal headless MJCFs and collision meshes for offline preflight
├── ufactory_dynamics_dataset/      # Schema v1 loader, TCP 30000 collector, safety checks & QA tools
└── tests/                          # Offline unit test suite (20 tests)
```

---

## 7. Validation & Custom Data Collection CLI (Optional)

If you want to run the offline unit tests, validate datasets, or collect additional trajectories on your own UFACTORY arm (requires Python `>=3.12` and `mujoco`, `numpy`, `scipy`, `pyyaml`, `xarm-python-sdk`):

```bash
python -m pip install -e .
# Or when dependencies are already installed in an offline environment:
# python -m pip install --no-build-isolation --no-deps -e .
pytest tests -v
```

For real-robot operations, collection scripts automatically verify controller state, serial number, calibration checksum, and bare-flange settings, run offline collision/envelope preflight (`traj-preflight`), execute a dry-run replay inside the controller's built-in simulator (`sdk-sim`), and require explicit `--confirm-real` before commanding physical motion:

| CLI Command | Purpose | Hardware Required |
| --- | --- | --- |
| `dataset-index` | Validate all runs under `datasets/` and regenerate `datasets/INDEX.json` | No |
| `dataset-qa <run_dir> [--promote]` | Run offline data quality checks on a capture directory (with `--promote`, archive passing runs to `datasets/`) | No |
| `traj-preflight --robot all --regime all` | Offline joint limit, self-collision, floor clearance, and Cartesian speed preflight | No |
| `calib-sync --robot <r> [--ip <ip>] [--verify-only \| --export]` | Export per-unit kinematic calibration from the controller (`--export`) or verify SN, checksum, and FK (`--verify-only`) | Yes |
| `rt-probe --robot <r> [--ip <ip>] --read-only` | Passively inspect TCP `30000` packet rate and timing jitter | Yes |
| `collect-static` / `collect-sweep` / `collect-dynamic` | Execute `S` / `Q` / `D` captures with preflight, `sdk-sim` dry-run, hardware verification, and `--confirm-real` | Yes |
