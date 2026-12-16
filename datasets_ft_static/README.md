# UFACTORY stationary force and torque measurements

[English](README.md) | [简体中文](README_ZH.md)

Each CSV records a stationary hold at one nominal added mass. The two six-axis streams share the same controller timestamps. **0 g** means the sensor was installed with no added mass on its output face. The controller can still report a nonzero force or torque.

## Recorded sessions

| Session | Hardware | Nominal added mass | Frames | Duration per hold |
| --- | --- | --- | ---: | ---: |
| [16 Dec 2026 · 14:25 UTC+8](ai1500_xarm7/20261216_142506/README.md) | AI1500 on xArm 7 | [0 g](ai1500_xarm7/20261216_142506/ai1500_xarm7_0g_30s.csv), [50 g](ai1500_xarm7/20261216_142506/ai1500_xarm7_50g_30s.csv) | 11,893 | ~30 s |

For this pair, the sensor's +Z axis pointed up. The mean external Fz changed from +0.44769 N to −0.05959 N (Δ = −0.50728 N). Recording paused during placement. The [session notes](ai1500_xarm7/20261216_142506/README.md) give the configuration, timing and results for all axes.

## Reading the data

| CSV columns | Meaning | Units |
| --- | --- | --- |
| `timestamp_us` | Controller timestamp for the report, with no conversion to UTC | µs |
| `elapsed_s` | Time since the first report in this file | s |
| `ft_raw_{fx,fy,fz}_n`, `ft_raw_{tx,ty,tz}_nm` | Raw force and torque as reported by the controller | N, N·m |
| `ft_ext_{fx,fy,fz}_n`, `ft_ext_{tx,ty,tz}_nm` | Controller-processed external force and torque | N, N·m |

Each row comes from one TCP port 30000 report. The files retain the original timing and readings. Use the recorded timestamps when calculating intervals.

- [INDEX.json](INDEX.json) lists sessions and holds. Resolve each `file` and `baseline` relative to its session's `path`. Each hold CSV has a SHA-256 checksum. Mean rate is (frames − 1) divided by the first-to-last span.
- The [session.json](ai1500_xarm7/20261216_142506/session.json) file in each session records the hardware models, controller firmware and holds in acquisition order. `host_started_at` is the recorder's start time with UTC offset. `nominal_mass_g` excludes the sensor. Repeated holds have distinct files. Each loaded hold names its own earlier 0 g reference in the same session.
- [summary.csv](summary.csv) gives the mean and sample standard deviation (`sample_sd`, divisor n − 1) over all frames per channel and hold. `delta_mean` subtracts the referenced 0 g mean before rounding and is blank for 0 g holds. Units follow the channel name.

## Scope

Within-hold variation includes all fluctuations in the recorded system. These measurements apply to the tested hardware, setup and time window. One pair without a recorded return to 0 g cannot separate drift from the load response or establish repeatability, accuracy, a noise specification or a detection threshold.
