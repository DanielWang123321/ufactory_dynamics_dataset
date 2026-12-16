# AI1500 on an xArm 7 · Two stationary holds · 16 December 2026

[Dataset guide](../../README.md) | [Acquisition order and baseline](session.json) | [Per-channel statistics](../../summary.csv)

Mean Fz changed by **−0.50732 N on the raw channel** and **−0.50728 N on the external channel** when a nominal 50 g mass was added. The sensor's positive Z axis pointed up. For reference, 0.050 kg under standard gravity (9.80665 m/s²) would contribute −0.49033 N along this axis.

## Procedure

The operator completed F/T load identification before testing. The first recording used the bare sensor. Recording stopped for placement. The intended position was near the centre of the recess on the upward-facing output, with no plate. No placement coordinates were recorded. The second recording began after the operator confirmed placement. The gap between the last unloaded frame and the first loaded frame was 88.386992 s. The placement transient and exact contact time were not recorded.

The controller ran v2.8.2. The TCP was near (300, 0, 500) mm with roll, pitch and yaw near zero. All seven joint targets remained constant within each hold. The joint angles and TCP pose reported before and after both holds matched. All four configuration snapshots showed a TCP load of 0.600 kg at (0, 0, 22) mm from the flange, a TCP Z offset of 58.6 mm, an F/T compensation mass of 0.153 kg and identical F/T offsets. The recorder made no configuration changes and issued no motion or zeroing commands.

## Data

| CSV | Frames | Span (s) | Mean rate (Hz) | Min / median / max interval (ms) |
|---|---:|---:|---:|---:|
| [ai1500_xarm7_0g_30s.csv](./ai1500_xarm7_0g_30s.csv) | 5,947 | 30.004993 | 198.167 | 4.914 / 5.032 / 7.171 |
| [ai1500_xarm7_50g_30s.csv](./ai1500_xarm7_50g_30s.csv) | 5,946 | 30.002157 | 198.152 | 4.920 / 5.032 / 7.163 |

Each row contains both six-axis streams from one TCP port 30000 report. `timestamp_us` is the controller timestamp in microseconds. `elapsed_s` starts at zero in each file. Timestamps increase strictly. The mean rate is the number of intervals divided by the first-to-last span.

`ft_raw_*` contains the reported raw readings and `ft_ext_*` contains the controller-processed external readings. Values were checked against the xArm Python SDK 1.18.4 decoder for every frame. No additional filtering, centring, resampling or interpolation was applied.

## Results

All rows were included. SD is the sample standard deviation within each hold (divisor n − 1). Change in mean is the 50 g mean minus the 0 g mean, computed before rounding.

### Raw

| Axis | 0 g mean | 0 g SD | 50 g mean | 50 g SD | Change in mean |
|---|---:|---:|---:|---:|---:|
| Fx (N) | -9.61817 | 0.06520 | -9.63267 | 0.06464 | -0.01450 |
| Fy (N) | 3.41350 | 0.06166 | 3.39857 | 0.06336 | -0.01494 |
| Fz (N) | -9.98129 | 0.04871 | -10.48861 | 0.05030 | -0.50732 |
| Tx (N·m) | -0.103786 | 0.000989 | -0.103846 | 0.000995 | -0.000060 |
| Ty (N·m) | 0.526225 | 0.001065 | 0.526380 | 0.001009 | 0.000155 |
| Tz (N·m) | 0.432623 | 0.001504 | 0.432188 | 0.001486 | -0.000435 |

### External

| Axis | 0 g mean | 0 g SD | 50 g mean | 50 g SD | Change in mean |
|---|---:|---:|---:|---:|---:|
| Fx (N) | 0.45685 | 0.03079 | 0.44232 | 0.03054 | -0.01452 |
| Fy (N) | 0.03143 | 0.02940 | 0.01651 | 0.03123 | -0.01493 |
| Fz (N) | 0.44769 | 0.02335 | -0.05959 | 0.02330 | -0.50728 |
| Tx (N·m) | 0.002093 | 0.000471 | 0.002034 | 0.000471 | -0.000059 |
| Ty (N·m) | -0.005840 | 0.000497 | -0.005687 | 0.000483 | 0.000154 |
| Tz (N·m) | -0.005376 | 0.000701 | -0.005811 | 0.000694 | -0.000435 |

The unloaded external Fz mean was +0.44769 N. The change in mean accounts for this baseline. With one recording per condition and no return to zero load in this pair, the effect of any drift between recordings cannot be separated from the load response. These data do not establish repeatability, measurement accuracy or a minimum detectable force.
