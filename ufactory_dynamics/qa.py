"""Gate 4 dataset quality assurance, per-segment statistics, and historical S1 cross-check."""

from __future__ import annotations

import csv
import math
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .cleaning import iter_contiguous_segments
from .config import RobotConfig
from .schema import SCHEMA_VERSION, DatasetSummary

HISTORICAL_REPORTS_ROOT = Path("/home/uf/Desktop/dev/ufactory_mujoco/reports")
_SPEED_RE = re.compile(r"_(\d+(?:\.\d+)?)deg$")


def _load_historical_s1_means(
    serial_number: str,
    dof: int,
    *,
    reports_root: Path = HISTORICAL_REPORTS_ROOT,
) -> dict[str, np.ndarray] | None:
    """Read-only lookup of historical S1 static torque means for cross-regression QA."""
    sn_dir = reports_root / f"dyn_ver_{serial_number}"
    if not sn_dir.is_dir():
        return None
    csv_files = sorted(sn_dir.glob("*/*.csv"))
    if not csv_files:
        return None
    latest = csv_files[-1]
    out: dict[str, np.ndarray] = {}
    with latest.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pose = str(row["pose"])
            vals = [float(row[f"sdk_tau_mean_J{i}_nm"]) for i in range(1, dof + 1)]
            out[pose] = np.asarray(vals, dtype=np.float64)
    return out if out else None


def evaluate_dataset_qa(
    cfg: RobotConfig,
    regime: str,
    arrays: dict[str, np.ndarray],
    *,
    historical_reports_root: Path = HISTORICAL_REPORTS_ROOT,
    allow_subset: bool = False,
) -> tuple[bool, DatasetSummary, dict[str, Any]]:
    """Compute per-segment summary and run Gate 4 QA checks across stream and regime rules."""
    ts_all = np.asarray(arrays["timestamp_us"], dtype=np.int64)
    segs_arr = np.asarray(arrays["segment_id"], dtype=str)
    state_all = np.asarray(arrays["state"], dtype=np.int64)
    q_all = np.asarray(arrays["actual_q"], dtype=np.float64)
    qd_raw = np.asarray(arrays["actual_qd"], dtype=np.float64)
    qd_filt = np.asarray(arrays["qd_filt"], dtype=np.float64)
    target_q = np.asarray(arrays["target_q"], dtype=np.float64)
    cur_all = np.asarray(arrays["actual_current"], dtype=np.float64)
    tau_all = np.asarray(arrays["estimated_tau"], dtype=np.float64)

    dof = cfg.dof
    non_finite_count = 0
    for key in (
        "actual_q",
        "actual_qd",
        "actual_qdd",
        "actual_current",
        "estimated_tau",
        "qd_filt",
        "qdd_filt",
    ):
        arr = np.asarray(arrays[key], dtype=np.float64)
        non_finite_count += int(np.sum(~np.isfinite(arr)))

    dt_parts: list[np.ndarray] = []
    non_monotonic_count = 0
    seg_summaries: list[dict[str, Any]] = []
    seg_slices: dict[str, tuple[int, int]] = {}

    for seg_name, start, end in iter_contiguous_segments(segs_arr):
        seg_slices[seg_name] = (start, end)
        ts = ts_all[start:end]
        dt = np.diff(ts)
        if len(dt):
            non_monotonic_count += int(np.sum(dt <= 0))
            dt_parts.append(dt)
            med_dt = float(np.median(dt))
            hz = float(1e6 / med_dt) if med_dt > 0 else 0.0
            p99_dt = float(np.percentile(dt, 99))
            max_dt = int(dt.max())
        else:
            hz, p99_dt, max_dt = 0.0, 0.0, 0

        q_seg = q_all[start:end]
        tau_seg = tau_all[start:end]
        cur_seg = cur_all[start:end]
        qd_seg = qd_raw[start:end]
        seg_summaries.append(
            {
                "segment_id": seg_name,
                "n_frames": int(end - start),
                "duration_s": float((ts[-1] - ts[0]) * 1e-6) if len(ts) >= 2 else 0.0,
                "hz_median": hz,
                "dt_us_p99": p99_dt,
                "dt_us_max": max_dt,
                "q_mean_rad": np.round(q_seg.mean(axis=0), 6).tolist(),
                "actual_qd_max_abs_rad_s": float(np.max(np.abs(qd_seg))),
                "tau_mean_nm": np.round(tau_seg.mean(axis=0), 6).tolist(),
                "tau_median_nm": np.round(np.median(tau_seg, axis=0), 6).tolist(),
                "tau_std_nm": np.round(tau_seg.std(axis=0), 6).tolist(),
                "tau_min_nm": np.round(tau_seg.min(axis=0), 6).tolist(),
                "tau_max_nm": np.round(tau_seg.max(axis=0), 6).tolist(),
                "current_mean_a": np.round(cur_seg.mean(axis=0), 6).tolist(),
                "current_std_a": np.round(cur_seg.std(axis=0), 6).tolist(),
            }
        )

    if dt_parts:
        dt_cat = np.concatenate(dt_parts)
        overall_med = float(np.median(dt_cat))
        hz_median = float(1e6 / overall_med) if overall_med > 0 else 0.0
        dt_p99 = float(np.percentile(dt_cat, 99))
        dt_max = int(dt_cat.max())
        frac_le_6500 = float(np.mean(dt_cat <= 6500))
        drop_count = int(np.sum(dt_cat > 6500))
    else:
        hz_median, dt_p99, dt_max, frac_le_6500, drop_count = 0.0, 0.0, 0, 0.0, 0

    failures: list[str] = []
    if non_finite_count > 0:
        failures.append(f"non_finite_count={non_finite_count}")
    if non_monotonic_count > 0:
        failures.append(f"non_monotonic_count={non_monotonic_count}")
    if hz_median < 200.0:
        failures.append(f"hz_median={hz_median:.2f} < 200.0 Hz")
    if frac_le_6500 < 0.99:
        failures.append(f"frac_dt_le_6500us={frac_le_6500:.4f} < 0.99")
    if dt_max >= 15000:
        failures.append(f"dt_us_max={dt_max} >= 15000 us")
    if np.any(state_all == 4):
        failures.append("controller entered STOP state (state=4) during capture")

    qa_checks: dict[str, Any] = {
        "stream_finite": non_finite_count == 0,
        "stream_monotonic": non_monotonic_count == 0,
        "hz_median_ge_200": hz_median >= 200.0,
        "dt_le_6500us_frac": frac_le_6500,
        "dt_us_max": dt_max,
        "no_stop_state": not bool(np.any(state_all == 4)),
    }
    regime_metrics: dict[str, Any] = {}

    if regime.startswith("static_"):
        max_qd = max(item["actual_qd_max_abs_rad_s"] for item in seg_summaries)
        settled_ok = max_qd <= 0.01
        qa_checks["static_settled_max_qd_le_0.01"] = settled_ok
        regime_metrics["max_actual_qd_abs_rad_s"] = max_qd
        if not settled_ok:
            failures.append(f"static max |actual_qd|={max_qd:.5f} > 0.01 rad/s")

        if regime == "static_s1_20poses":
            full_s1 = len(seg_summaries) == 20
            qa_checks["s1_full_20poses"] = full_s1
            if not full_s1 and not allow_subset:
                failures.append(
                    f"S1 pose count {len(seg_summaries)} != 20 (subset smoke run cannot be promoted)"
                )
            hist = _load_historical_s1_means(cfg.expected_sn, dof, reports_root=historical_reports_root)
            if hist is not None:
                cur_means = {item["segment_id"]: np.asarray(item["tau_mean_nm"]) for item in seg_summaries}
                common = sorted(set(cur_means) & set(hist), key=lambda x: int(x) if x.isdigit() else 999)
                diffs = [float(np.linalg.norm(cur_means[k] - hist[k])) for k in common]
                max_diff = max(diffs, default=0.0)
                mean_diff = float(np.mean(diffs)) if diffs else 0.0
                xcheck_ok = bool(common) and max_diff <= 0.5
                qa_checks["historical_s1_cross_check_passed"] = xcheck_ok
                regime_metrics["historical_s1_cross_check"] = {
                    "available": True,
                    "pose_count": len(common),
                    "max_pose_l2_diff_nm": max_diff,
                    "mean_pose_l2_diff_nm": mean_diff,
                }
                if not xcheck_ok:
                    failures.append(f"S1 historical L2 diff {max_diff:.4f} Nm > 0.5 Nm")
            else:
                regime_metrics["historical_s1_cross_check"] = {"available": False}

    elif regime.startswith("quasistatic_"):
        bases: list[str] = []
        for sname in seg_slices:
            if sname.endswith("_fwd"):
                bases.append(sname[:-4])
        pair_metrics: list[dict[str, Any]] = []
        speed_ok_all = True
        overlap_ok_all = True
        v_ceil = math.radians(40.0) * math.sqrt(dof)
        for base in bases:
            fwd_name, rev_name = f"{base}_fwd", f"{base}_rev"
            if fwd_name not in seg_slices or rev_name not in seg_slices:
                failures.append(f"missing pair partner for {base}")
                speed_ok_all = False
                continue
            fs, fe = seg_slices[fwd_name]
            rs, re_ = seg_slices[rev_name]
            m = _SPEED_RE.search(base)
            target_rad_s = math.radians(float(m.group(1))) if m else 0.0
            qf, qr = q_all[fs:fe], q_all[rs:re_]
            vnorm_f = np.linalg.norm(qd_filt[fs:fe], axis=1)
            vnorm_r = np.linalg.norm(qd_filt[rs:re_], axis=1)
            pf_active = vnorm_f[vnorm_f > 0.5 * float(np.percentile(vnorm_f, 95))]
            pr_active = vnorm_r[vnorm_r > 0.5 * float(np.percentile(vnorm_r, 95))]
            f_lo, f_hi = (
                int(0.15 * len(pf_active)),
                max(int(0.85 * len(pf_active)), int(0.15 * len(pf_active)) + 1),
            )
            r_lo, r_hi = (
                int(0.15 * len(pr_active)),
                max(int(0.85 * len(pr_active)), int(0.15 * len(pr_active)) + 1),
            )
            plat_f = pf_active[f_lo:f_hi]
            plat_r = pr_active[r_lo:r_hi]
            if len(plat_f) < 5 or len(plat_r) < 5:
                speed_ok_all = False
                failures.append(
                    f"sweep {base}: insufficient plateau samples (fwd={len(plat_f)}, rev={len(plat_r)})"
                )
                continue
            vf, vr = float(np.mean(plat_f)), float(np.mean(plat_r))
            cv_f = float(np.std(plat_f) / max(vf, 1e-9))
            cv_r = float(np.std(plat_r) / max(vr, 1e-9))
            sym_err = abs(vf - vr) / max(vf, vr, 1e-6)
            span_err = max(
                float(np.max(np.abs(qf.min(axis=0) - qr.min(axis=0)))),
                float(np.max(np.abs(qf.max(axis=0) - qr.max(axis=0)))),
            )
            hyst = float(0.5 * np.mean(np.abs(tau_all[fs:fe].mean(axis=0) - tau_all[rs:re_].mean(axis=0))))
            if cv_f > 0.12 or cv_r > 0.12:
                speed_ok_all = False
                failures.append(f"sweep {base}: plateau speed CV fwd={cv_f:.3f}, rev={cv_r:.3f} > 0.12")
            if sym_err > 0.10:
                speed_ok_all = False
                failures.append(f"sweep {base}: fwd/rev speed asymmetry {sym_err:.3f} > 0.10")
            if not (0.01 < vf <= v_ceil and 0.01 < vr <= v_ceil):
                speed_ok_all = False
                failures.append(f"sweep {base}: plateau speed out of range (fwd={vf:.3f}, rev={vr:.3f})")
            if span_err > 0.015:
                overlap_ok_all = False
                failures.append(f"sweep {base}: fwd/rev span mismatch {span_err:.4f} > 0.015 rad")
            pair_metrics.append(
                {
                    "pair": base,
                    "target_speed_rad_s": target_rad_s,
                    "fwd_speed_norm_rad_s": vf,
                    "rev_speed_norm_rad_s": vr,
                    "fwd_cv": cv_f,
                    "rev_cv": cv_r,
                    "sym_err": sym_err,
                    "span_diff_rad": span_err,
                    "hysteresis_half_nm": hyst,
                }
            )
        qa_checks["sweep_plateau_and_symmetry_ok"] = speed_ok_all
        qa_checks["sweep_fwd_rev_overlap_ok"] = overlap_ok_all
        regime_metrics["sweep_pairs"] = pair_metrics

    elif regime.startswith("dynamic_"):
        target_q_active = bool(float(np.max(np.ptp(target_q, axis=0))) > 1e-3)
        regime_metrics["target_q_active"] = target_q_active
        if target_q_active:
            target_track_err = float(np.max(np.abs(q_all - target_q)))
            track_ok = target_track_err < 0.12
            qa_checks["controller_target_tracking_lt_0.12rad"] = track_ok
            regime_metrics["max_target_tracking_err_rad"] = target_track_err
            if not track_ok:
                failures.append(f"dynamic target tracking err {target_track_err:.4f} >= 0.12 rad")

        if "cmd_q" in arrays:
            cmd_err = float(np.max(np.abs(q_all - np.asarray(arrays["cmd_q"], dtype=np.float64))))
            cmd_ok = cmd_err < 0.15
            qa_checks["host_cmd_tracking_lt_0.15rad"] = cmd_ok
            regime_metrics["max_host_cmd_tracking_err_rad"] = cmd_err
            if not cmd_ok:
                failures.append(f"dynamic host cmd tracking err {cmd_err:.4f} >= 0.15 rad")

        if regime == "dynamic_d2_fourier":
            cycle_names = sorted(k for k in seg_slices if k.startswith("cycle_"))
            if len(cycle_names) >= 2:
                grid = np.linspace(0.0, 1.0, 500, endpoint=False)
                q_cycles, tau_cycles = [], []
                for cname in cycle_names:
                    cs, ce = seg_slices[cname]
                    ts_c = ts_all[cs:ce]
                    phase = (ts_c - ts_c[0]) / max(float(ts_c[-1] - ts_c[0]), 1.0)
                    q_c = np.column_stack([np.interp(grid, phase, q_all[cs:ce, j]) for j in range(dof)])
                    t_c = np.column_stack([np.interp(grid, phase, tau_all[cs:ce, j]) for j in range(dof)])
                    q_cycles.append(q_c)
                    tau_cycles.append(t_c)
                q_stack = np.stack(q_cycles, axis=0)
                t_stack = np.stack(tau_cycles, axis=0)
                q_rep_rmse = float(np.sqrt(np.mean(np.var(q_stack, axis=0))))
                tau_rep_rmse = float(np.sqrt(np.mean(np.var(t_stack, axis=0))))
                rep_ok = q_rep_rmse < 0.005
                qa_checks["fourier_cycle_repeatability_lt_0.005rad"] = rep_ok
                regime_metrics["cycle_count"] = len(cycle_names)
                regime_metrics["cycle_q_repeatability_rmse_rad"] = q_rep_rmse
                regime_metrics["cycle_tau_repeatability_rmse_nm"] = tau_rep_rmse
                if not rep_ok:
                    failures.append(f"D2 cycle q repeatability RMSE {q_rep_rmse:.5f} >= 0.005 rad")

    passed = len(failures) == 0
    qa_status = "PASS" if passed else "FAIL"
    sampling_stats = {
        "packet_bytes": 804,
        "target_hz": 250,
        "frame_count": int(len(ts_all)),
        "actual_hz_median": hz_median,
        "dt_us_p99": dt_p99,
        "dt_us_max": dt_max,
        "dt_le_6500us_frac": frac_le_6500,
        "drop_count": drop_count,
    }
    regime_metrics["failures"] = failures
    summary = DatasetSummary(
        schema_version=SCHEMA_VERSION,
        robot_name=cfg.name,
        serial_number=cfg.expected_sn,
        regime=regime,
        run_id=str(arrays.get("run_id", "")),
        qa_status=qa_status,
        qa_checks=qa_checks,
        segments=seg_summaries,
        regime_metrics=regime_metrics,
    )
    return passed, summary, sampling_stats


def promote_staging_to_datasets(staging_dir: Path, datasets_dest_dir: Path) -> Path:
    """Move a QA-PASS dataset directory from ``runs_staging/`` into ``datasets/``."""
    if datasets_dest_dir.exists():
        shutil.rmtree(datasets_dest_dir)
    datasets_dest_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(staging_dir), str(datasets_dest_dir))
    return datasets_dest_dir
