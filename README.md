# `ufactory_dynamics_dataset`

![Python](https://img.shields.io/badge/python-%3E%3D3.12-blue) ![Schema](https://img.shields.io/badge/schema-v1.0-green) ![Robots](https://img.shields.io/badge/robots-Lite%206%20%7C%20xArm%205%2F6%2F7%20%7C%20UF850-orange)

[English](README.md) | [简体中文](README_ZH.md)

Real-robot per-unit kinematic calibrations, multi-payload joint dynamics, and 6-axis Force/Torque (`AI1500`) benchmark datasets across all five UFACTORY robotic arms (`lite6`, `xarm5`, `xarm6`, `xarm7`, `uf850`). The two dynamics suites use the simulator-agnostic **Dataset Schema v1.0** for inertial/friction identification, payload/wrench validation, and sim-to-real benchmarking (e.g., `ufactory_mujoco`, `ufactory_genesis`, Pinocchio, Isaac Lab, or Drake), alongside a separate stationary small-load F/T CSV collection.

| Suite | Robots & Payloads | Runs / Holds | Frames | Measured Rate | Size | Format |
| --- | --- | --- | ---: | --- | ---: | --- |
| [`datasets/`](datasets/INDEX.json) | `lite6` (`0kg`); `xarm5`/`xarm6`/`xarm7`/`uf850` (`0/1/3 kg`) | 130 runs | `2,012,955` | `247.6–248.9 Hz` (~`248.5 Hz`) | ~`516 MB` | Schema v1.0 |
| [`datasets_ft/`](datasets_ft/INDEX.json) | `xarm6` + `AI1500` (`0/1/3 kg`) | 9 runs | `71,270` | `198.3–198.4 Hz` | ~`75 MB` | Schema v1.0 |
| [`datasets_ft_static/`](datasets_ft_static/README.md) | `xarm7` + `AI1500` (`0/1/5/10/20/50 g`) | 2 sessions · 9 holds | `53,554` | `198.2–198.4 Hz` | ~`14 MB` | Flat CSV ([`INDEX.json`](datasets_ft_static/INDEX.json), [`summary.csv`](datasets_ft_static/summary.csv)) |

---

## 1. Quick Start

### Option A — `numpy` + Python Standard Library (`datasets/`, Zero Extra Dependencies)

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

### Option B — Built-in Schema v1 Loader (`datasets/` & `datasets_ft/`)

Install from the repository root (`python -m pip install -e .`), then load validated `(N, dof)` matrices (`qa_status == "PASS"` enforced automatically):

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

### Option C — Stationary Small-Load F/T CSVs (`datasets_ft_static/`)

Flat CSV + [`INDEX.json`](datasets_ft_static/INDEX.json) format (not Schema v1.0; do not call `load_dataset()`); see [its dataset guide](datasets_ft_static/README.md) and [per-channel statistics](datasets_ft_static/summary.csv).

```python
import csv, json
from pathlib import Path
import numpy as np

ft_static_root = Path("datasets_ft_static")
ft_static_idx = json.loads((ft_static_root / "INDEX.json").read_text(encoding="utf-8"))
session = ft_static_idx["sessions"][-1]
hold = session["holds"][0]  # e.g., 0g_start hold
with (ft_static_root / session["path"] / hold["file"]).open(encoding="utf-8", newline="") as fh:
    rows = list(csv.DictReader(fh))
t_s = np.asarray([float(r["elapsed_s"]) for r in rows], dtype=np.float64)
fz_ext_n = np.asarray([float(r["ft_ext_fz_n"]) for r in rows], dtype=np.float64)
```

---

## 2. Covered Robots & Kinematic Calibrations

All Schema v1.0 runs verify `gravity_direction = [0.0, 0.0, -1.0]`, `report_tau_or_i = 0`, `is_simulation_robot = false`, zero translational `tcp_offset`, and matching `tcp_load` (`[0.0, [0.0, 0.0, 0.0]]` for the 50 bare-flange `0kg` runs):

| Robot | DOF | Variant Key | Serial Number (`SN`) | Firmware | Kinematic Calibration | Hardware & Calibration Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `lite6` | 6 | `lite6` | `LI100609241B56` | `v2.8.2` | [`lite6_kinematics_241B56.yaml`](calibrations/lite6_kinematics_241B56.yaml) | Exported controller calibration; 18-bit wrist encoders (`DL1000`) |
| `xarm5` | 5 | `xarm5_1305` | `XF130505D43A02` | `v2.8.2` | [`xarm5_kinematics_D43A02.yaml`](calibrations/xarm5_kinematics_D43A02.yaml) | POE screw-axis calibration (avoids `J2/J3/J4` parallel-axis DH singularity) |
| `xarm6` | 6 | `xarm6_1305` | `XI130505L56A01` | `v2.8.2` | [`xarm6_kinematics_L56A01.yaml`](calibrations/xarm6_kinematics_L56A01.yaml) | Exported controller calibration (also used for the `AI1500` F/T suite) |
| `xarm7` | 7 | `xarm7_1305` | `XS130510D43A04` | `v2.8.2` | [`xarm7_kinematics_D43A04.yaml`](calibrations/xarm7_kinematics_D43A04.yaml) | Exported controller calibration; `open_above_table` 7-DOF profile & same-path `D2` |
| `uf850` | 6 | `uf850` | `FX851005F54B07` | `v2.8.100` | [`uf850_kinematics_F54B07.yaml`](calibrations/uf850_kinematics_F54B07.yaml) | Exported controller calibration; 6 early `0kg` runs (`S1`/`S2`/`Q1`/`Q2`/`D1 low`/`med`) record pre-existing pure-rotation `tcp_offset=[0, 0, 0, 3.141593, -0.436332, 0]` (zero translation, no effect on joint dynamics), other 24 runs use `[0]*6` |

---

## 3. Joint Dynamics Suite (`datasets/`, 130 Runs)

Static, quasi-static, and dynamic excitation tiers (10 runs per robot & payload tier, F/T disabled) decouple gravity, friction, and inertial/Coriolis terms in the rigid-body dynamics equation:

$$\tau = \left(M(q) + \mathrm{diag}(I_a)\right)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) + \tau_f(\dot{q}, T)$$

| Code | Subdirectory | Runs / Arm & Tier | Control Mode & Trajectory Configuration | `segment_id` Pattern | Target Physical Terms |
| --- | --- | --- | --- | --- | --- |
| `S1` | `static_s1_20poses` | 1 | `Mode 0`, 20 standard poses ([`configs/dynamics_validation_pose.yaml`](configs/dynamics_validation_pose.yaml)), `3.0 s` hold | `'0'`–`'19'` | Gravity $g(q)$ & static baseline |
| `S2` | `static_s2_grid` | 1 | `Mode 0`, 30 workspace-stratified poses (high/low moment arms, symmetric pairs), `3.0 s` hold | `'s2_00'`–`'s2_29'` | Global gravity $g(q)$ & calibration-sensitive postures |
| `Q1` | `quasistatic_q1` | 1 | `Mode 0`, per-joint bidirectional constant-speed sweeps (`2 / 5 / 10 °/s` pairs, `i = 1..dof`) | `'J{i}_{2\|5\|10}deg_{fwd\|rev}'` | Coulomb friction $f_c \mathrm{sgn}(\dot{q})$, low-speed damping & $g(q)$ separation |
| `Q2` | `quasistatic_q2` | 1 | `Mode 0`, multi-joint coupled mirrored bidirectional sweeps (`2 / 5 / 10 °/s` pairs) | `'coupled_{2\|5\|10}deg_{fwd\|rev}'` | Coupled directional friction hysteresis $\frac{1}{2}(\tau_+ \pm \tau_-)$ |
| `D1` | `dynamic_d1_ptp` | 3 (`low`/`med`/`high`) | `Mode 1` (`250 Hz` `set_servo_angle_j`), zero-boundary quintic PTP sweeps ([`configs/robots.yaml`](configs/robots.yaml)) | `'d1_seg{0..4}'` & `'_hold'` | Transient inertial torque $(M(q)+\mathrm{diag}(I_a))\ddot{q}$ & viscous damping |
| `D2` | `dynamic_d2_fourier` | 3 (`low`/`med`/`high`) | `Mode 1` (`250 Hz` `set_servo_angle_j`), zero-boundary 5-harmonic Fourier excitation (3 × `10 s` cycles) | `'cycle_0'`–`'cycle_2'` | Mass matrix $M(q)$, rotor inertia $I_a$, Coriolis/centrifugal $C(q,\dot{q})\dot{q}$ & damping |

Enhanced profiles in [`configs/robots.yaml`](configs/robots.yaml):
- **`xarm7` (`trajectory_profile: open_above_table`, `d2_same_spatial_path: true`)**: 6-layer `S2` (30 poses), 4-speed wide-stroke `Q1` (`2/5/15/35 °/s`, 28 pairs), load-decoupling + 7-axis coupled `Q2` (`J4`/`J2`/`J6` high/low gravity + `2/5/15/30 °/s` coupled, 16 pairs), and time-scaled same-spatial-path `D2` (`T = 44.0 / 22.0 / 10.0 s` per cycle).
- **`uf850` (`d2_same_spatial_path: true`)**: time-scaled same-spatial-path `D2` (`T = 21.2 / 10.6 / 10.0 s` per cycle).

### Direct-Flange Payload Configurations ([`configs/payloads.yaml`](configs/payloads.yaml))

Solid steel cylinders bolt directly to the bare ISO flange (`+5 mm` radial/axial 3D collision padding, offline RNE torque utilization `<= 85%`; `lite6`, rated `0.6 kg`, is excluded from `1kg / 3kg`):

| Payload | Cylinder Geometry | Flange CoM (`mm`) | Principal Inertia $[I_{xx}, I_{yy}, I_{zz}]$ ($\mathrm{kg\cdot m^2}$) | Captured Units (`datasets/INDEX.json`) |
| --- | --- | --- | --- | --- |
| `0kg` | Bare flange (no payload) | `[0.0, 0.0, 0.0]` | `[0, 0, 0]` | `lite6` (10 runs, `58.0 MB`), `xarm5` (10 runs, `48.8 MB`), `xarm6` (10 runs, `58.7 MB`), `xarm7` (10 runs, `70.2 MB`), `uf850` (10 runs, `56.6 MB`) |
| `1kg` | `1.000 kg` steel cylinder (`h=26 mm, d=80 mm`, ref `~0.970 kg`) | `[0.0, 0.0, 13.0]` | `[4.5633e-4, 4.5633e-4, 8.0000e-4]` | `xarm5` (10 runs, `16.5 MB`, `m_est=1.0021 kg`), `xarm6` (10 runs, `20.6 MB`, `m_est=1.0038 kg`), `xarm7` (10 runs, `50.4 MB`, `m_est=1.0481 kg`), `uf850` (10 runs, `24.0 MB`, `m_est=1.0035 kg`) |
| `3kg` | `3.000 kg` steel cylinder (`h=42 mm, d=110 mm`, ref `~3.027 kg`) | `[0.0, 0.0, 21.0]` | `[2.7098e-3, 2.7098e-3, 4.5375e-3]` | `xarm5` (10 runs, `16.6 MB`, `m_est=3.0065 kg`), `xarm6` (10 runs, `20.6 MB`, `m_est=3.3560 kg`†), `xarm7` (10 runs, `51.3 MB`, `m_est=3.1493 kg`), `uf850` (10 runs, `24.1 MB`, `m_est=3.0077 kg`) |

† `xarm6 3kg` `S1` includes 7 heavy-load outbound poses with static friction hysteresis and slow `estimated_tau` ramp relaxation; fitting only the 13 completely steady poses yields `m_est=3.0086 kg`.

---

## 4. 6-Axis F/T Multi-Payload Suite (`datasets_ft/`, 9 Runs)

Captured on `xarm6` (`SN=XI130505L56A01`, `v2.8.2`) with a directly bolted UFACTORY `AI1500` F/T sensor (`SN=AI15000626001F`, `v1.1.1`, `0.600 kg`, `h=58.6 mm`, `d=77.6 mm`, no adapter plate). `Mode 1` trajectories stream at `200 Hz` (`dt = 5 ms`) and are preflight-verified against the worst-case `3kg` 3D collision envelope ([`configs/ft_payloads.yaml`](configs/ft_payloads.yaml)):

| Payload | Attached Hardware | Controller `tcp_load` `[kg, CoM_flange mm]` | Runs (`datasets_ft/INDEX.json`) | 24-Pose 3D Gravity Fit (`m_eff`, `Δm`, Force / Torque RMSE) |
| --- | --- | --- | --- | --- |
| `0kg` | Bare `AI1500` sensor (`0.600 kg`) | `[0.600, [0, 0, 22.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier` (`low`, `med`) | `0.1502 kg` (sensor downstream mass), `0.0378 N` / `0.00109 N·m` |
| `1kg` | `AI1500` + `1.000 kg` cylinder (`h=26 mm, d=80 mm`) | `[1.600, [0, 0, 53.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier` (`low`, `med`) | `1.1165 kg` (`Δm = 0.9663 kg`), `0.0801 N` / `0.00426 N·m` |
| `3kg` | `AI1500` + `3.000 kg` cylinder (`h=42 mm, d=110 mm`) | `[3.600, [0, 0, 70.0]]` | `ft_static_24poses` + `ft_dynamic_d2_fourier` (`low`, `med`) | `3.1690 kg` (`Δm = 3.0187 kg`), `0.2025 N` / `0.01303 N·m` |

Calibration & firmware semantics ([`configs/ft_firmware_semantics.json`](configs/ft_firmware_semantics.json)):
- Enabling `AI1500` lowers TCP `30000` reporting to ~`198.4 Hz` (`dt ≈ 5.04 ms`); updating `set_tcp_load` changes joint `estimated_tau` (`Δ = 2.39 N·m` for `0.6 kg`) while leaving `ft_raw_force` and `ft_ext_force` invariant (`Δ < 0.01 N`).
- Independent 24-pose fits identify **`0.1502 kg`** downstream of the strain bridge (`0.450 kg` upstream) and locate the torque reference origin **`15.85 mm`** inside the `+58.6 mm` output face (**`+42.75 mm`** from the `link6` flange, agreeing to `0.05 mm` across `1kg` and `3kg`). All 9 runs keep raw zero-bias untouched (`ft_zero_wrench = 0`, `ft_mass_kg = 0`).

---

## 5. Stationary Small-Load F/T Measurements (`datasets_ft_static/`)

Two sessions on the same `xarm7` / `AI1500` setup (a different `xarm7` unit from §2, recorded after F/T load identification) total 9 holds, `53,554` frames (~`30 s` each), and ~`14 MB`: [2026-12-16](datasets_ft_static/ai1500_xarm7/20261216_142506/README.md) (`0 / 50 g`, `11,893` frames) and [2026-12-22](datasets_ft_static/ai1500_xarm7/20261222_164029/README.md) (`0 / 1 / 5 / 10 / 20 / 50 / 0 g`, `41,661` frames). Each CSV row stores controller time, elapsed time, and dual six-axis streams (`ft_raw_*`, `ft_ext_*`), omitting joint trajectories and unit calibration. Read directly via the [dataset guide](datasets_ft_static/README.md), [INDEX.json](datasets_ft_static/INDEX.json), and [summary.csv](datasets_ft_static/summary.csv).

---

## 6. Dataset Format (Schema v1.0)

[`datasets/INDEX.json`](datasets/INDEX.json) and [`datasets_ft/INDEX.json`](datasets_ft/INDEX.json) catalog relative paths, `payload_id`, frame counts, measured rates, and SHA-256 checksums. Each run directory (`datasets/<robot>_<SN>/<payload_id>/<regime>/<run_id>/` or `datasets_ft/<robot>_<SN>_<ft_sn>/<payload>/<regime>/<run_id>/`) contains:

- **`manifest.json`**: Metadata (`robot_key`, `dof`, `serial_number`, `firmware`, `calibration_path` + `calibration_sha256`, `controller_config`, `thermal_snapshot`, `sampling_stats`, `firmware_notes`, `qa_status`).
- **`summary.json`**: Per-`segment_id` statistics and trajectory validation metrics.
- **`raw_timeseries.csv` and/or `raw_timeseries.npz`**: TCP `30000` frames plus zero-phase filtered derivatives. Sequences estimated to exceed `9.5 MB` as CSV—and all direct-flange `1kg / 3kg` runs by default—use compressed `raw_timeseries.npz` with identical keys so every file stays `< 15 MB`.

| Column (SI Units, `i = 1..dof`) | Type / Unit | Description |
| --- | --- | --- |
| `timestamp_us` | `int64` (μs) | Controller hardware timestamp (TCP `30000` `804 B`: `247.6–248.9 Hz` in `datasets/`, `198.3–198.4 Hz` with `AI1500`) |
| `host_mono_ns` | `int64` (ns) | Host monotonic receive timestamp (shared clock for `segment_id` slicing and `Mode 1` streaming) |
| `segment_id` | `str` | Active segment label (`'0'`–`'19'`, `'s2_00'`–`'s2_29'`, `'J1_5deg_fwd'`, `'d1_seg0'`, `'cycle_0'`) |
| `state`, `mode`, `cmd_num` | `int64` | Controller execution state, control mode (`0` position / `1` joint servo), and command counter |
| `target_{q,qd,qdd}_J{i}_{rad,rad_s,rad_s2}` | `float64` | Controller internal planner position, velocity, and acceleration targets |
| `actual_{q,qd,qdd}_J{i}_{rad,rad_s,rad_s2}` | `float64` | Raw joint position, velocity, and acceleration reported by the controller (unmodified) |
| `actual_current_J{i}_a` | `float64` (A) | Measured joint motor drive current |
| `estimated_tau_J{i}_nm` | `float64` (N·m) | Controller-estimated joint torque |
| `qd_filt_J{i}_rad_s`, `qdd_filt_J{i}_rad_s2` | `float64` | **Zero-phase** velocity/acceleration via per-segment uniform resampling, 4th-order `10 Hz` Butterworth (`sosfiltfilt`), and central differentiation of `actual_q` |
| `cmd_{q,qd,qdd}_J{i}_{rad,rad_s,rad_s2}` | `float64` | Analytical host commands in `Mode 1` (`D1`/`D2` runs only) |
| `ft_{raw,ext}_{fx..tz}_{n,nm}` | `float64` (N, N·m) | Unfiltered and filtered 6-axis wrench from TCP `30000` bytes `688..736` (`datasets_ft/` only; `ft_mass_kg = 0`) |

---

## 7. Controller Characteristics & Modeling Notes

Based on [`configs/firmware_semantics.json`](configs/firmware_semantics.json) and multi-arm characterization:

1. **Firmware derivative lag**: Real-time `actual_qd` and `actual_qdd` lag zero-phase derivatives by ~**`28.2 ms`** and **`36–40 ms`**. **Use `qd_filt` and `qdd_filt`** for inverse-dynamics regression and parameter identification.
2. **Static torque deadzone vs. live current**: During steady static holds, `estimated_tau` has `0.0` variance on most poses due to an internal deadzone/latch (some heavy-load poses show slow ramp relaxation, and `lite6` shows `≤ 0.01 N·m` fluctuations), whereas `actual_current` preserves live servo ripple. Pair `actual_current` with `Q1`/`Q2` sweeps for friction or motor-constant identification.
3. **`Mode 1` smoothing delay & planner spikes**: Under `250 Hz` (`D1`/`D2`) or `200 Hz` (`ft_dynamic_d2_fourier`) `set_servo_angle_j` streaming, the controller adds ~**`80–92 ms`** causal smoothing lag (`20–23` frames at `250 Hz`, `16–18` frames at `200 Hz`), and `target_qdd` exhibits discrete step spikes. Use `cmd_*` for tracking error and `actual_q` + `qd_filt`/`qdd_filt` for dynamics.
4. **`lite6` wrist quantization**: The 18-bit `DL1000` wrist encoders quantize low-speed `actual_qd` in steps of ~`0.0034 rad/s`.
5. **Kinematic alignment**: Load `calibration_path` from `manifest.json` for Cartesian poses or Jacobians, and check `controller_config.tcp_offset` (6 early `uf850 0kg` runs have a pure-rotation offset while the other 24 `uf850` runs and all other units are `[0]*6`; bare-flange mass is `0` on all units).

---

## 8. Tools, Layout & Contributing

```text
ufactory_dynamics_dataset/
├── README.md / README_ZH.md     # English & Simplified Chinese documentation
├── pyproject.toml               # Package metadata & CLI entry points (Python >=3.12)
├── datasets/                    # 130 validated 250 Hz joint-dynamics runs & INDEX.json
├── datasets_ft/                 # 9 validated 200 Hz AI1500 F/T runs & INDEX.json
├── datasets_ft_static/          # Stationary small-load F/T holds, INDEX.json & summary.csv
├── calibrations/                # Per-unit kinematic calibration YAMLs (Schema v1)
├── configs/                     # Robot envelopes, payload/FT configs, S1 poses & firmware notes
├── assets/                      # Minimal headless MJCFs & collision meshes (incl. AI1500 STL)
├── ufactory_dynamics_dataset/   # Schema v1 loader, TCP 30000 collector, safety & QA tools
└── tests/                       # Offline unit test suite
```

### Offline Validation & Real-Robot Collection CLI (Optional)

Requires Python `>=3.12` (`mujoco`, `numpy`, `scipy`, `pyyaml`, `xarm-python-sdk`):

```bash
python -m pip install -e .  # Offline env: python -m pip install --no-build-isolation --no-deps -e .
pytest tests -v
```

Real-robot scripts automatically verify controller state, serial number, calibration checksum, and configured payload/sensor settings, run offline collision/envelope preflight (`traj-preflight`) and controller simulation replay (`sdk-sim`), and require `--confirm-real` before physical motion:

| CLI Command | Purpose | Hardware |
| --- | --- | --- |
| `dataset-index` | Validate `datasets/` and regenerate `datasets/INDEX.json` | No |
| `ft-static-index [--write \| --zip]` | Validate `datasets_ft_static/`, refresh index/stats (`--write`), or build release zip (`--zip`) | No |
| `dataset-qa <run_dir> [--promote]` | Offline QA check on a capture directory (`--promote` archives passing runs to `datasets/`) | No |
| `traj-preflight --robot all --regime all [--payload all \| --ft]` | Offline joint-limit, self-collision, floor, TCP speed & RNE torque preflight | No |
| `calib-sync --robot <r> [--ip <ip>] [--verify-only \| --export]` | Export per-unit kinematic calibration or verify SN, checksum, and FK | Yes |
| `rt-probe --robot <r> [--ip <ip>] --read-only` | Passively inspect TCP `30000` packet rate and timing jitter | Yes |
| `collect-static` / `collect-sweep` / `collect-dynamic` | Bare-flange (`0kg`) `S` / `Q` / `D` captures with preflight, `sdk-sim`, and `--confirm-real` | Yes |
| `collect-payload --robot <r> --payload <1kg\|3kg> --regime all --confirm-real` | `250 Hz` direct-flange payload captures with 3D collision + RNE preflight, `sdk-sim`, and `S1` mass QA | Yes |
| `collect-ft --robot xarm6 --payload <0kg\|1kg\|3kg> --regime all --confirm-real` | `200 Hz` F/T static (24 poses) & dynamic (`low`/`med`) captures with 3D payload envelope check | Yes |

### Adding Stationary F/T Holds

1. Create `datasets_ft_static/<sensor>_<robot>/<YYYYMMDD_HHMMSS>/` from the first hold's local host start time; start a new session with a fresh unloaded hold after changing hardware, mounting, pose, or compensation, and include only recorded holds.
2. Keep each original CSV under a unique name (sequence suffix for repeats). Follow the [session example](datasets_ft_static/ai1500_xarm7/20261216_142506/session.json) in acquisition order: `baseline: null` for `0 g` holds, and each loaded hold naming an earlier `0 g` file in the same session. Add a session `README.md`, update both dataset guides, and omit serial numbers, IP addresses, and local paths.
3. Run `ft-static-index --write` (or `python -m ufactory_dynamics_dataset.ft_static` if not installed), review the index, statistics, and notes, then run `ft-static-index --zip` to verify and build `dist/ufactory_ft_static.zip`.
