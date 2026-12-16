# `ufactory_dynamics_dataset`

![Python](https://img.shields.io/badge/python-%3E%3D3.12-blue) ![Schema](https://img.shields.io/badge/schema-v1.0-green) ![Robots](https://img.shields.io/badge/robots-Lite%206%20%7C%20xArm%205%2F6%2F7%20%7C%20UF850-orange)

[English](README.md) | [简体中文](README_ZH.md)

Real-robot kinematic calibrations and ~`248.5 Hz` joint dynamics benchmark dataset across all five UFACTORY robotic arms (`lite6`, `xarm5`, `xarm6`, `xarm7`, `uf850`) under bare-flange (`0kg`) and direct-flange payload configurations (`1kg / 3kg`, extensible to `0.5kg`), plus a ~`198.4 Hz` 6-axis Force/Torque (`AI1500`) multi-payload reference suite on `xarm6`. The two benchmark suites contain **130 joint-dynamics runs** (`datasets/`, full `0kg / 1kg / 3kg` suites on `xarm5`, `xarm6`, `xarm7`, `uf850` plus bare-flange `0kg` on `lite6`, `2,012,955` frames, ~`516 MB`) and **9 F/T multi-payload runs** (`datasets_ft/`, `0kg / 1kg / 3kg`, `71,270` frames, ~`71 MB`), stored in the simulator-agnostic **Dataset Schema v1.0** for inertial/friction identification, payload and F/T gravity/wrench validation, and sim-to-real benchmarking (e.g., `ufactory_mujoco`, `ufactory_genesis`, Pinocchio, Isaac Lab, or Drake).

The separate [stationary small-load measurements on an xArm 7 with an AI1500](datasets_ft_static/README.md) include paired six-axis CSV recordings, explicit unloaded references and [per-channel statistics](datasets_ft_static/summary.csv).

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

Install the package from the repository root (`python -m pip install -e .`), then load Schema v1 runs from `datasets/` and `datasets_ft/` as `(N, dof)` NumPy matrices.

```python
from ufactory_dynamics_dataset.schema import load_dataset

ds = load_dataset("datasets/xarm6_XI130505L56A01/0kg/dynamic_d2_fourier/high_20261119_085116")
# Automatically validates Schema v1.0 and qa_status == "PASS"
t_s = (ds.timestamp_us - ds.timestamp_us[0]) * 1e-6
q, qd, qdd = ds.q, ds.qd_filt, ds.qdd_filt
tau, current, cmd_q = ds.estimated_tau, ds.actual_current, ds.cmd_q

# Direct-flange payload runs live alongside 0kg under datasets/<robot>_<SN>/<payload_id>/
ds_1kg = load_dataset("datasets/xarm6_XI130505L56A01/1kg/static_s1_20poses/static_s1_20poses_20261130_081142")
payload_meta = ds_1kg.manifest.payload_config

# Loading a 6-axis F/T multi-payload run exposes (N, 6) wrench arrays [Fx, Fy, Fz, Tx, Ty, Tz]
ds_ft = load_dataset("datasets_ft/xarm6_XI130505L56A01_AI15000626001F/3kg/ft_static_24poses/ft_static_24poses_20261119_094310")
ft_raw, ft_ext = ds_ft.ft_raw, ds_ft.ft_ext
```

---

## 2. Covered Robots & Per-Unit Kinematic Calibrations

All runs under `datasets/` are organized by payload tier (`datasets/<robot>_<SN>/<payload_id>/<regime>/<run_id>/`). Bare-flange (`0kg`, 50 runs) sets `tcp_load = [0.0, [0.0, 0.0, 0.0]]`; direct-flange payload runs (`1kg` / `3kg`, configured in [`configs/payloads.yaml`](configs/payloads.yaml)) bolt solid steel cylinders directly to the tool flange with matching `tcp_load`, zero translational `tcp_offset`, F/T sensor disabled (`~248.5 Hz`), `gravity_direction = [0.0, 0.0, -1.0]`, `report_tau_or_i = 0`, and `is_simulation_robot = false`:

| Robot | DOF | Variant Key | Serial Number (`SN`) | Firmware | Kinematic Calibration File | Calibration & Hardware Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `lite6` | 6 | `lite6` | `LI100609241B56` | `v2.8.2` | [`calibrations/lite6_kinematics_241B56.yaml`](calibrations/lite6_kinematics_241B56.yaml) | Exported controller kinematic calibration; 18-bit wrist encoders (`DL1000`) |
| `xarm5` | 5 | `xarm5_1305` | `XF130505D43A02` | `v2.8.2` | [`calibrations/xarm5_kinematics_D43A02.yaml`](calibrations/xarm5_kinematics_D43A02.yaml) | POE screw-axis kinematic calibration (avoids `J2/J3/J4` parallel-axis DH singularity) |
| `xarm6` | 6 | `xarm6_1305` | `XI130505L56A01` | `v2.8.2` | [`calibrations/xarm6_kinematics_L56A01.yaml`](calibrations/xarm6_kinematics_L56A01.yaml) | Exported controller kinematic calibration (also used for the `AI1500` F/T multi-payload suite) |
| `xarm7` | 7 | `xarm7_1305` | `XS130510D43A04` | `v2.8.2` | [`calibrations/xarm7_kinematics_D43A04.yaml`](calibrations/xarm7_kinematics_D43A04.yaml) | Exported controller kinematic calibration; `open_above_table` wide-stroke 7-DOF profile and time-scaled same-spatial-path `D2` |
| `uf850` | 6 | `uf850` | `FX851005F54B07` | `v2.8.100` | [`calibrations/uf850_kinematics_F54B07.yaml`](calibrations/uf850_kinematics_F54B07.yaml) | Exported controller kinematic calibration; retains factory rotational `tcp_offset=[0, 0, 0, 3.141593, -0.436332, 0]` |

---

## 3. Excitation Trajectories (10 Runs per Robot)

Three complementary trajectory tiers—static, quasi-static, and dynamic—are designed around the rigid-body joint dynamics equation to decouple gravity, friction, and inertial/Coriolis terms:

$$\tau = \left(M(q) + \mathrm{diag}(I_a)\right)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) + \tau_f(\dot{q}, T)$$

| Code | Subdirectory | Runs / Arm | Control Mode & Trajectory Configuration | `segment_id` Pattern | Target Physical Terms |
| --- | --- | --- | --- | --- | --- |
| `S1` | `static_s1_20poses` | 1 | `Mode 0`, 20 standard validation poses ([`configs/dynamics_validation_pose.yaml`](configs/dynamics_validation_pose.yaml)), `3.0 s` steady hold per pose | `'0'`–`'19'` | Gravity torque $g(q)$ & static baseline |
| `S2` | `static_s2_grid` | 1 | `Mode 0`, 30 workspace-stratified poses (high/low moment arms, symmetric pairs), `3.0 s` steady hold per pose | `'s2_00'`–`'s2_29'` | Global gravity $g(q)$ & calibration-sensitive postures |
| `Q1` | `quasistatic_q1` | 1 | `Mode 0`, per-joint independent bidirectional constant-speed sweeps (`2 / 5 / 10 °/s` pairs, `i = 1..dof`) | `'J{i}_{2\|5\|10}deg_{fwd\|rev}'` | Coulomb friction $f_c \mathrm{sgn}(\dot{q})$, low-speed viscous damping & separation from $g(q)$ |
| `Q2` | `quasistatic_q2` | 1 | `Mode 0`, multi-joint coupled mirrored bidirectional constant-speed sweeps (`2 / 5 / 10 °/s` pairs) | `'coupled_{2\|5\|10}deg_{fwd\|rev}'` | Coupled-posture directional friction hysteresis $\frac{1}{2}(\tau_+ \pm \tau_-)$ |
| `D1` | `dynamic_d1_ptp` | 3 (`low`/`med`/`high`) | `Mode 1` (`250 Hz` `set_servo_angle_j`), quintic polynomial PTP sweeps with zero boundary $\dot{q}=\ddot{q}=0$ (speed tiers in [`configs/robots.yaml`](configs/robots.yaml)) | `'d1_seg{0..4}'` & `'d1_seg{0..4}_hold'` | Transient inertial torque $(M(q)+\mathrm{diag}(I_a))\ddot{q}$ & viscous damping |
| `D2` | `dynamic_d2_fourier` | 3 (`low`/`med`/`high`) | `Mode 1` (`250 Hz` `set_servo_angle_j`), zero-boundary 5-harmonic finite Fourier excitation (3 continuous `10 s` cycles) | `'cycle_0'`–`'cycle_2'` | Mass matrix $M(q)$, rotor reflected inertia $I_a$, Coriolis/centrifugal $C(q,\dot{q})\dot{q}$ & linear damping |

Enhanced trajectory profiles configured in [`configs/robots.yaml`](configs/robots.yaml):
- **`xarm7` (`trajectory_profile: open_above_table`, `d2_same_spatial_path: true`)**: structured 6-layer `S2` (30 poses), wide-stroke 4-speed `Q1` (`2/5/15/35 °/s`, 28 pairs), load-dependent friction decoupling + coupled sweeps `Q2` (`J4`/`J2`/`J6` high/low gravity pairs + `2/5/15/30 °/s` 7-axis coupled sweeps, 16 pairs), and time-scaled same-spatial-path `D2` (`T = 44.0 / 22.0 / 10.0 s` per cycle).
- **`uf850` (`d2_same_spatial_path: true`)**: time-scaled same-spatial-path `D2` (`T = 21.2 / 10.6 / 10.0 s` per cycle).

### Direct-Flange Payload Configurations (`configs/payloads.yaml`)

Direct-flange payload runs bolt cylindrical steel weights directly onto the bare ISO tool flange (no `AI1500` F/T sensor, preserving the full ~`248.5 Hz` stream) and verify 3D cylinder collision clearance (`+5 mm` radial/axial padding) and rigid-body RNE torque utilization (`<= 85%`) offline before execution (`lite6`, rated `0.6 kg`, is excluded from `1kg / 3kg`):

| Payload ID | Cylinder Geometry | Flange CoM (`mm`) | Analytical Principal Inertia $[I_{xx}, I_{yy}, I_{zz}]$ ($\mathrm{kg\cdot m^2}$) | Currently Captured Units (`datasets/INDEX.json`) |
| --- | --- | --- | --- | --- |
| `0kg` | Bare flange (no payload) | `[0.0, 0.0, 0.0]` | `[0, 0, 0]` | `lite6`, `xarm5`, `xarm6`, `xarm7` (10 runs, `70.2 MB`, `open_above_table`), `uf850` (10 runs each) |
| `1kg` | `1.000 kg` steel cylinder (`h=26 mm, d=80 mm`, ref `~0.970 kg`) | `[0.0, 0.0, 13.0]` | `[4.5633e-4, 4.5633e-4, 8.0000e-4]` | `xarm6` (10 runs, `20.6 MB`, `m_est=1.0038 kg`), `xarm5` (10 runs, `16.5 MB`, `m_est=1.0021 kg`), `uf850` (10 runs, `20.6 MB`, `m_est=1.0035 kg`), `xarm7` (10 runs, `50.4 MB`, `m_est=1.0481 kg`) |
| `3kg` | `3.000 kg` steel cylinder (`h=42 mm, d=110 mm`, ref `~3.027 kg`) | `[0.0, 0.0, 21.0]` | `[2.7098e-3, 2.7098e-3, 4.5375e-3]` | `xarm6` (10 runs, `20.6 MB`), `xarm5` (10 runs, `16.6 MB`, `m_est=3.0065 kg`), `uf850` (10 runs, `24.1 MB`, `m_est=3.0077 kg`, same-path `D2`), `xarm7` (10 runs, `51.3 MB`, `m_est=3.1493 kg`) |

### 6-Axis Force/Torque (`AI1500`) Multi-Payload Suite (`datasets_ft/`, 9 Runs)

Captured on `xarm6` (`SN=XI130505L56A01`, `v2.8.2`) with a UFACTORY `AI1500` 6-axis F/T sensor (`SN=AI15000626001F`, `v1.1.1`, `0.600 kg`, `h=58.6 mm`, `d=77.6 mm`, directly bolted without an adapter plate). Enabling the F/T sensor lowers the controller TCP `30000` reporting rate from ~`248.5 Hz` to ~**`198.4 Hz`** (`dt ≈ 5.04 ms`), so all `Mode 1` F/T trajectories stream at `200 Hz` (`dt = 5 ms`) and are verified offline against the worst-case `3kg` 3D collision envelope ([`configs/ft_payloads.yaml`](configs/ft_payloads.yaml)):

| Payload ID | Attached Hardware | Controller `tcp_load` `[kg, CoM_flange mm]` | Runs (`datasets_ft/INDEX.json`) | 24-Pose 3D Gravity Fit (`m_eff`, `Δm`, Force / Torque RMSE) |
| --- | --- | --- | --- | --- |
| `0kg` | Bare `AI1500` sensor (`0.600 kg`) | `[0.600, [0, 0, 22.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier` (`low`, `med`) | `0.1502 kg` (sensor downstream mass), `0.0378 N` / `0.00109 N·m` |
| `1kg` | `AI1500` + `1.000 kg` steel cylinder (`h=26 mm, d=80 mm`) | `[1.600, [0, 0, 53.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier` (`low`, `med`) | `1.1165 kg` (`Δm = 0.9663 kg`), `0.0801 N` / `0.00426 N·m` |
| `3kg` | `AI1500` + `3.000 kg` steel cylinder (`h=42 mm, d=110 mm`) | `[3.600, [0, 0, 70.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier` (`low`, `med`) | `3.1690 kg` (`Δm = 3.0187 kg`), `0.2025 N` / `0.01303 N·m` |

### Stationary small-load F/T measurements (`datasets_ft_static/`)

The [first session](datasets_ft_static/ai1500_xarm7/20261216_142506/README.md) includes two holds of about 30 s each at 0 g and a nominal 50 g, totaling 11,893 frames. The operator completed F/T load identification on a different xArm 7 from the unit in the joint benchmark. Each row contains controller time, elapsed time and two six-axis streams. These recordings omit joint trajectories and unit calibration. Read the CSV files directly using their [separate index](datasets_ft_static/INDEX.json).

---

## 4. Dataset Format (Schema v1.0)

The global index [`datasets/INDEX.json`](datasets/INDEX.json) catalogs all 130 joint-dynamics runs (`0kg` bare-flange + direct-flange payloads, each tagged with `payload_id`), and [`datasets_ft/INDEX.json`](datasets_ft/INDEX.json) catalogs all 9 F/T multi-payload runs (relative paths, frame counts, measured sampling rates, and SHA-256 checksums). Each run directory (`datasets/<robot>_<SN>/<payload_id>/<regime>/<run_id>/` or `datasets_ft/<robot>_<SN>_<ft_sn>/<payload>/<regime>/<run_id>/`) contains:

- **`manifest.json`**: Run metadata (`robot_key`, `dof`, `serial_number`, `firmware`, `calibration_path` + `calibration_sha256`, `controller_config`, start/end joint motor temperatures `thermal_snapshot`, `sampling_stats`, `firmware_notes`, `qa_status`).
- **`summary.json`**: Per-`segment_id` statistics and trajectory-specific validation metrics.
- **`raw_timeseries.csv` and/or `raw_timeseries.npz`**: Frame-by-frame TCP `30000` real-time stream data plus offline zero-phase filtered derivatives. Long sequences estimated to exceed `9.5 MB` as CSV are stored as compressed `raw_timeseries.npz` with identical column keys so every file remains `< 15 MB`.

### Time-Series Columns (SI Units, `i = 1..dof`)

| Column | Type / Unit | Description |
| --- | --- | --- |
| `timestamp_us` | `int64` (μs) | Controller hardware microsecond timestamp (TCP `30000` `804 B` real-time stream: `248.1–248.7 Hz` bare-flange, `198.3–198.4 Hz` with `AI1500` F/T enabled) |
| `host_mono_ns` | `int64` (ns) | Host monotonic receive timestamp (shared clock for `segment_id` slicing and `Mode 1` command streaming) |
| `segment_id` | `str` | Active trajectory segment label (e.g., `'0'`–`'19'`, `'s2_00'`–`'s2_29'`, `'J1_5deg_fwd'`, `'d1_seg0'`, `'cycle_0'`) |
| `state`, `mode`, `cmd_num` | `int64` | Controller execution state, control mode (`0` position / `1` joint servo streaming), and command counter |
| `target_q_J{i}_rad`, `target_qd_J{i}_rad_s`, `target_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | Controller internal planner position, velocity, and acceleration targets |
| `actual_q_J{i}_rad`, `actual_qd_J{i}_rad_s`, `actual_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | Raw joint position, velocity, and acceleration reported by the controller (unmodified) |
| `actual_current_J{i}_a` | `float64` (A) | Measured joint motor drive current |
| `estimated_tau_J{i}_nm` | `float64` (N·m) | Controller-estimated joint torque |
| `qd_filt_J{i}_rad_s`, `qdd_filt_J{i}_rad_s2` | `float64` (rad/s, rad/s²) | **Zero-phase** joint velocity and acceleration obtained via per-segment uniform-grid resampling, 4th-order `10 Hz` Butterworth low-pass filtering (`sosfiltfilt`), and central differentiation of `actual_q` |
| `cmd_q_J{i}_rad`, `cmd_qd_J{i}_rad_s`, `cmd_qdd_J{i}_rad_s2` | `float64` (rad, rad/s, rad/s²) | Analytical joint position, velocity, and acceleration sent by the host in `Mode 1` (`D1`/`D2` runs only) |
| `ft_raw_fx_n`..`ft_raw_tz_nm`, `ft_ext_fx_n`..`ft_ext_tz_nm` | `float64` (N, N·m) | Unfiltered and controller-filtered 6-axis wrench from TCP `30000` bytes `688..736` (`datasets_ft/` runs only; zero-bias untouched, `ft_mass_kg = 0`) |

---

## 5. Controller Characteristics & Modeling Notes

Based on hardware firmware characterization ([`configs/firmware_semantics.json`](configs/firmware_semantics.json)) and observations across all five arms, keep the following points in mind when fitting or evaluating dynamics models:

1. **Causal filtering lag in firmware derivatives**: Real-time controller outputs `actual_qd` and `actual_qdd` lag offline zero-phase derivatives by approximately **`28.2 ms`** and **`36–40 ms`**, respectively. **Use `qd_filt` and `qdd_filt`** for inverse-dynamics regression and parameter identification so filter phase lag is not misidentified as spurious damping or inertia error.
2. **Static torque deadzone vs. live motor current**: During steady static holds, firmware `estimated_tau` has `0.0` variance due to an internal deadzone/latch, whereas `actual_current` retains live servo current ripple. Combine `actual_current` with paired `Q1`/`Q2` sweeps when identifying static friction hysteresis or motor torque constants.
3. **`Mode 1` servo smoothing delay & planner spikes**: Under `250 Hz` (`D1`/`D2`) or `200 Hz` (`ft_dynamic_d2_fourier`) `set_servo_angle_j` streaming, the controller introduces a causal smoothing group delay of ~**`80–92 ms`** (`20–23` frames at `250 Hz`, `16–18` frames at `200 Hz`), and differentiating discrete servo steps produces step spikes in `target_qdd`. Use `cmd_q / cmd_qd / cmd_qdd` as command-tracking references, and `actual_q` + `qd_filt / qdd_filt` as dynamics inputs.
4. **Low-speed wrist encoder quantization on `lite6`**: The `lite6` 18-bit wrist encoders (`DL1000`) exhibit a minimum velocity quantization step of ~`0.0034 rad/s` in `actual_qd` at very low speeds.
5. **Per-unit kinematic alignment**: When evaluating Cartesian poses or Jacobians, load the per-unit calibration YAML referenced by `calibration_path` in `manifest.json` (note that `uf850` retains its factory rotational `tcp_offset`, while bare-flange payload mass is `0` on all units).
6. **6-Axis F/T (`AI1500`) calibration & firmware semantics** ([`configs/ft_firmware_semantics.json`](configs/ft_firmware_semantics.json)):
   - Enabling `AI1500` lowers TCP `30000` from ~`248.5 Hz` to ~`198.4 Hz`. Updating `set_tcp_load` modifies joint `estimated_tau` (`Δ = 2.39 N·m` for `0.6 kg`) while leaving `ft_raw_force` and `ft_ext_force` invariant (`Δ < 0.01 N`).
   - Independent 24-pose 3D gravity/torque fits across `0kg`, `1kg`, and `3kg` identify **`0.1502 kg`** of sensor mass downstream of the strain bridge (`0.450 kg` upstream) and locate the sensor torque reference origin **`15.85 mm`** inside the `+58.6 mm` output face (**`+42.75 mm`** from the `link6` flange, agreeing to `0.05 mm` between the `1kg` and `3kg` weights). All nine `datasets_ft/` runs keep raw zero-bias untouched (`ft_zero_wrench = 0`, `ft_mass_kg = 0`) so simulator models can validate directly against uncompensated measurements.

---

## 6. Repository Structure

```text
ufactory_dynamics_dataset/
├── README.md                       # English documentation (Dataset Schema v1.0 & usage guide)
├── README_ZH.md                    # Simplified Chinese documentation
├── pyproject.toml                  # Python package metadata and CLI entry points
├── datasets/                       # 130 validated 250 Hz runs (<robot>_<SN>/<payload_id>/...) and INDEX.json
├── datasets_ft/                    # 9 validated 200 Hz AI1500 F/T runs (xarm6, 0/1/3 kg) and INDEX.json
├── datasets_ft_static/             # Stationary F/T holds, references, INDEX.json and summary.csv
├── calibrations/                   # Per-unit kinematic calibration YAMLs (Schema v1)
├── configs/                        # Robot safety envelopes, direct & F/T payload configs, S1 poses & firmware notes
├── assets/                         # Minimal headless MJCFs and collision meshes (incl. AI1500 hull STL)
├── ufactory_dynamics_dataset/      # Schema v1 loader, TCP 30000 collector, safety checks & QA tools
└── tests/                          # Offline unit test suite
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
| `ft-static-index` | Check `datasets_ft_static/` offline. Use `--write` to refresh the index and statistics or `--zip` to build a standalone archive. | No |
| `dataset-qa <run_dir> [--promote]` | Run offline data quality checks on a capture directory (with `--promote`, archive passing runs to `datasets/`) | No |
| `traj-preflight --robot all --regime all [--payload all \| --ft]` | Offline joint limit, self-collision, floor clearance, Cartesian speed & RNE torque preflight (`--payload` checks direct-flange cylinders; `--ft` checks `AI1500` envelopes) | No |
| `calib-sync --robot <r> [--ip <ip>] [--verify-only \| --export]` | Export per-unit kinematic calibration from the controller (`--export`) or verify SN, checksum, and FK (`--verify-only`) | Yes |
| `rt-probe --robot <r> [--ip <ip>] --read-only` | Passively inspect TCP `30000` packet rate and timing jitter | Yes |
| `collect-static` / `collect-sweep` / `collect-dynamic` | Execute bare-flange (`0kg`) `S` / `Q` / `D` captures with preflight, `sdk-sim` dry-run, hardware verification, and `--confirm-real` | Yes |
| `collect-payload --robot <r> --payload <1kg\|3kg> --regime all --confirm-real` | Execute `250 Hz` direct-flange payload `S` / `Q` / `D` captures with 3D cylinder collision + RNE torque preflight, `sdk-sim`, and `S1` gravity-delta mass QA | Yes |
| `collect-ft --robot xarm6 --payload <0kg\|1kg\|3kg> --regime all --confirm-real` | Execute `200 Hz` F/T static (24 poses) and dynamic (`low`/`med`) captures with 3D payload envelope verification | Yes |

### Adding stationary F/T holds

1. Create `datasets_ft_static/<sensor>_<robot>/<YYYYMMDD_HHMMSS>/` using the first hold’s local host start time. Start a new session with a fresh unloaded reference after changing hardware, mounting, pose or compensation. Include only recorded holds.
2. Keep each original CSV under a unique name. Use a sequence suffix for repeats. Follow the [session example](datasets_ft_static/ai1500_xarm7/20261216_142506/session.json) to list start times, nominal added masses in grams and filenames in acquisition order. Set `baseline` to `null` for each 0 g hold. Each loaded hold names an earlier 0 g file from the same session. Supply a session `README.md` and update both dataset guides. Omit serial numbers, IP addresses and local paths.
3. From the repository root run `python -m ufactory_dynamics_dataset.ft_static --write`. Review the index, statistics and notes. Run `python -m ufactory_dynamics_dataset.ft_static --zip` to verify and build `dist/ufactory_ft_static.zip`. The archive includes only the dataset guides, session notes and metadata, index, statistics and listed CSV files.
