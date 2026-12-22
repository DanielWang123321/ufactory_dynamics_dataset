# AI1500 on an xArm 7 · Seven stationary holds · 22 December 2026

[Dataset guide](../../README.md) | [Acquisition order and baseline](session.json) | [Per-channel statistics](../../summary.csv)

Seven ~30 s stationary holds (41,661 frames total) were sliced without modification from one continuous recording covering an initial 0 g baseline (`0g_start`), nominal 1 / 5 / 10 / 20 / 50 g added masses, and a trailing 0 g hold (`0g_end`). The sensor's positive Z axis pointed up. Referenced to `0g_start`, mean external Fz changed by **−0.00982 N (1 g), −0.04489 N (5 g), −0.09824 N (10 g), −0.21834 N (20 g), and −0.53135 N (50 g)**, while the trailing unloaded hold shifted by **−0.03856 N on raw Fz** and **−0.03861 N on external Fz**.

## Procedure

The same xArm 7 and AI1500 setup as the [16 December 2026 session](../20261216_142506/README.md) was used with no hardware, mounting, or configuration changes (controller firmware v2.8.2; TCP near `(300, 0, 500)` mm with roll, pitch and yaw near zero). Controller snapshots taken immediately before and after the continuous stream matched on TCP load (`0.600 kg` at `(0, 0, 22)` mm from the flange), TCP Z offset (`58.6 mm`), F/T compensation mass (`0.153 kg`), F/T centroid, F/T zero wrench, gravity vector, world offset, and all seven joint motor temperatures (`25, 28, 29, 32, 28, 31, 32 °C`). Reported joint angles differed by at most `0.00023°` and TCP position by at most `0.00046 mm`.

All seven holds were extracted from a single uninterrupted TCP port 30000 recording spanning `695.701 s` (`137,980` frames, `state=5`, `mode=0`, zero non-monotonic timestamps). Weights were placed near the center of the upward-facing output recess with no plate, in ascending order (`1, 5, 10, 20, 50 g`), with an unloaded interval between consecutive weights. Placement coordinates were not recorded. Each archived CSV is an unmodified contiguous ~30 s slice chosen strictly inside its steady hold window to exclude placement and removal transients. The recorder issued no configuration, motion, or zeroing commands, and no filtering, centering, drift removal, resampling, or interpolation was applied to the readings.

## Data

| CSV | Nominal mass | Frames | Span (s) | Mean rate (Hz) | Min / median / max interval (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [ai1500_xarm7_0g_start_30s.csv](./ai1500_xarm7_0g_start_30s.csv) | 0 g | 5,952 | 30.001072 | 198.360 | 4.906 / 5.028 / 7.182 |
| [ai1500_xarm7_1g_30s.csv](./ai1500_xarm7_1g_30s.csv) | 1 g | 5,952 | 30.004961 | 198.334 | 4.924 / 5.029 / 7.158 |
| [ai1500_xarm7_5g_30s.csv](./ai1500_xarm7_5g_30s.csv) | 5 g | 5,951 | 30.003888 | 198.308 | 4.922 / 5.029 / 7.155 |
| [ai1500_xarm7_10g_30s.csv](./ai1500_xarm7_10g_30s.csv) | 10 g | 5,951 | 30.000165 | 198.332 | 4.917 / 5.029 / 7.161 |
| [ai1500_xarm7_20g_30s.csv](./ai1500_xarm7_20g_30s.csv) | 20 g | 5,953 | 30.003360 | 198.378 | 4.913 / 5.027 / 7.134 |
| [ai1500_xarm7_50g_30s.csv](./ai1500_xarm7_50g_30s.csv) | 50 g | 5,951 | 30.004942 | 198.301 | 4.914 / 5.029 / 7.155 |
| [ai1500_xarm7_0g_end_30s.csv](./ai1500_xarm7_0g_end_30s.csv) | 0 g | 5,951 | 30.000009 | 198.333 | 4.904 / 5.028 / 7.158 |

Each row retains both six-axis streams and the original controller `timestamp_us` (microseconds) from one TCP port 30000 report. `elapsed_s` starts at zero within each file. Timestamps increase strictly. The mean rate is the number of intervals divided by the first-to-last span.

`ft_raw_*` contains the reported raw readings and `ft_ext_*` contains the controller-processed external readings. Every archived row matches the captured binary TCP port 30000 frames bit-for-bit.

## Results

All rows in each file are included. SD is the sample standard deviation within each hold (divisor n − 1). Δ values below subtract the `0g_start` mean before rounding; reference gravity uses standard gravity `g = 9.80665 m/s²`. Note that `summary.csv` leaves `delta_mean` blank for both 0 g holds.

### Fz overview across holds

| Hold | Mass | Raw mean (N) | Raw SD (N) | Raw Δ vs `0g_start` (N) | Ext mean (N) | Ext SD (N) | Ext Δ vs `0g_start` (N) | Reference −m·g (N) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0g_start` | 0 g | -10.73050 | 0.04950 | +0.00000 | -0.30153 | 0.02274 | +0.00000 | +0.00000 |
| `1g` | 1 g | -10.74030 | 0.04944 | -0.00981 | -0.31134 | 0.02323 | -0.00982 | -0.00981 |
| `5g` | 5 g | -10.77536 | 0.05056 | -0.04486 | -0.34641 | 0.02373 | -0.04489 | -0.04903 |
| `10g` | 10 g | -10.82860 | 0.05253 | -0.09810 | -0.39976 | 0.02475 | -0.09824 | -0.09807 |
| `20g` | 20 g | -10.94880 | 0.04843 | -0.21830 | -0.51987 | 0.02252 | -0.21834 | -0.19613 |
| `50g` | 50 g | -11.26183 | 0.04694 | -0.53134 | -0.83288 | 0.02281 | -0.53135 | -0.49033 |
| `0g_end` | 0 g | -10.76906 | 0.04981 | -0.03856 | -0.34013 | 0.02450 | -0.03861 | +0.00000 |

### Raw six-axis means (SD)

| Hold | Fx (N) | Fy (N) | Fz (N) | Tx (N·m) | Ty (N·m) | Tz (N·m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0g_start` | -9.49366 (0.06694) | 3.54561 (0.06585) | -10.73050 (0.04950) | -0.104017 (0.001059) | 0.520584 (0.001142) | 0.427034 (0.001482) |
| `1g` | -9.49108 (0.06955) | 3.51496 (0.06641) | -10.74030 (0.04944) | -0.104212 (0.001033) | 0.520527 (0.001144) | 0.427080 (0.001480) |
| `5g` | -9.49375 (0.06721) | 3.55653 (0.06632) | -10.77536 (0.05056) | -0.103725 (0.001068) | 0.520527 (0.001125) | 0.426914 (0.001487) |
| `10g` | -9.49405 (0.06658) | 3.54388 (0.06504) | -10.82860 (0.05253) | -0.103771 (0.001087) | 0.520557 (0.001053) | 0.426832 (0.001501) |
| `20g` | -9.50005 (0.06535) | 3.49010 (0.06345) | -10.94880 (0.04843) | -0.104435 (0.001014) | 0.520439 (0.001067) | 0.426955 (0.001453) |
| `50g` | -9.49869 (0.06730) | 3.48697 (0.06431) | -11.26183 (0.04694) | -0.104340 (0.000983) | 0.521168 (0.001013) | 0.426708 (0.001489) |
| `0g_end` | -9.50701 (0.06727) | 3.50568 (0.06490) | -10.76906 (0.04981) | -0.104288 (0.001043) | 0.520544 (0.001116) | 0.426693 (0.001457) |

### External six-axis means (SD)

| Hold | Fx (N) | Fy (N) | Fz (N) | Tx (N·m) | Ty (N·m) | Tz (N·m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0g_start` | 0.58126 (0.03187) | 0.16352 (0.03225) | -0.30153 (0.02274) | 0.001861 (0.000502) | -0.011483 (0.000572) | -0.010963 (0.000710) |
| `1g` | 0.58382 (0.03355) | 0.13288 (0.03323) | -0.31134 (0.02323) | 0.001669 (0.000490) | -0.011539 (0.000527) | -0.010924 (0.000685) |
| `5g` | 0.58123 (0.03155) | 0.17461 (0.03163) | -0.34641 (0.02373) | 0.002155 (0.000490) | -0.011538 (0.000511) | -0.011087 (0.000682) |
| `10g` | 0.58086 (0.03166) | 0.16178 (0.03067) | -0.39976 (0.02475) | 0.002108 (0.000506) | -0.011509 (0.000493) | -0.011166 (0.000688) |
| `20g` | 0.57498 (0.03044) | 0.10804 (0.03065) | -0.51987 (0.02252) | 0.001445 (0.000478) | -0.011627 (0.000490) | -0.011048 (0.000673) |
| `50g` | 0.57623 (0.03234) | 0.10507 (0.03078) | -0.83288 (0.02281) | 0.001541 (0.000466) | -0.010895 (0.000493) | -0.011293 (0.000698) |
| `0g_end` | 0.56802 (0.03222) | 0.12363 (0.03112) | -0.34013 (0.02450) | 0.001592 (0.000510) | -0.011522 (0.000547) | -0.011304 (0.000723) |

### Drift and scope

Between `0g_start` and `0g_end` (midpoint separation `657.914 s`), the unloaded zero reading shifted by **−0.03856 N** on raw Fz and **−0.03861 N** on external Fz (equivalent to `+3.94 g` downward force), with a concurrent shift of approximately `−0.0399 N` on Fy. Because `ft_raw_*` and `ft_ext_*` moved identically, the shift reflects sensor/system baseline drift rather than a controller parameter change. Any `delta_mean` referenced solely to `0g_start` therefore mixes accumulated drift with the load response, particularly for later holds (`20 g` and `50 g`). With one run per nominal mass, these data do not establish repeatability, measurement accuracy, or a minimum detectable force.
