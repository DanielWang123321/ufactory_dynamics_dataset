"""Gate 4 dataset quality assurance, per-segment statistics, and historical S1 cross-check."""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import ArmKinematicEnv, KinematicsCalibration, ToolEnvelopeSpec
from .cleaning import iter_contiguous_segments
from .config import DATASETS_ROOT, RobotConfig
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


def _min_causal_lag_tracking_err(
    q_actual: np.ndarray,
    q_ref: np.ndarray,
    *,
    max_shift_frames: int = 35,
) -> tuple[float, int]:
    """Return ``(min_max_abs_err_rad, best_shift_frames)`` over causal integer lags."""
    limit = min(max_shift_frames, max(0, len(q_actual) // 4))
    best_err = float(np.max(np.abs(q_actual - q_ref)))
    best_shift = 0
    for shift in range(1, limit + 1):
        err = float(np.max(np.abs(q_actual[shift:] - q_ref[:-shift])))
        if err < best_err:
            best_err = err
            best_shift = shift
    return best_err, best_shift


def _fit_ft_gravity_identification(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    q_means: list[np.ndarray],
    ft_raw_means: list[np.ndarray],
    ft_ext_means: list[np.ndarray],
) -> dict[str, Any]:
    """Identify effective downstream mass, bias, and lever arm from multi-pose F/T means."""
    env = ArmKinematicEnv(cfg, calib)
    world_g = np.array([0.0, 0.0, -9.80665], dtype=np.float64)
    g_flange_list: list[np.ndarray] = []
    for q_k in q_means:
        env.fk_site(q_k)
        rot = env.data.site_xmat[env.site_id].reshape(3, 3)
        g_flange_list.append(rot.T @ world_g)

    g_mat = np.vstack(g_flange_list)  # (K, 3)
    f_raw = np.vstack([row[:3] for row in ft_raw_means])  # (K, 3)
    tau_raw = np.vstack([row[3:] for row in ft_raw_means])  # (K, 3)
    ft_ext_arr = np.vstack(ft_ext_means)

    design_f = np.hstack([np.ones((len(q_means), 1), dtype=np.float64), g_mat])
    sol_f, _, _, _ = np.linalg.lstsq(design_f, f_raw, rcond=None)
    f_bias = sol_f[0, :]
    mass_mat = sol_f[1:, :].T  # (3, 3)
    f_pred = design_f @ sol_f
    force_rmse_n = float(np.sqrt(np.mean((f_raw - f_pred) ** 2)))
    svals = np.linalg.svd(mass_mat, compute_uv=False)
    effective_mass_kg = float(np.mean(svals))

    out: dict[str, Any] = {
        "pose_count": len(q_means),
        "effective_mass_kg": effective_mass_kg,
        "mass_matrix_singular_values_kg": [float(v) for v in svals],
        "mass_matrix": np.round(mass_mat, 6).tolist(),
        "force_bias_n": np.round(f_bias, 4).tolist(),
        "force_fit_rmse_n": force_rmse_n,
        "ft_ext_force_rms_n": float(np.sqrt(np.mean(ft_ext_arr[:, :3] ** 2))),
        "ft_ext_torque_rms_nm": float(np.sqrt(np.mean(ft_ext_arr[:, 3:] ** 2))),
    }

    if effective_mass_kg > 0.05:
        f_grav = f_raw - f_bias[None, :]
        rows_a: list[np.ndarray] = []
        rows_b: list[np.ndarray] = []
        for fg, tr in zip(f_grav, tau_raw):
            fx, fy, fz = float(fg[0]), float(fg[1]), float(fg[2])
            rows_a.append(
                np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0, fz, -fy],
                        [0.0, 1.0, 0.0, -fz, 0.0, fx],
                        [0.0, 0.0, 1.0, fy, -fx, 0.0],
                    ],
                    dtype=np.float64,
                )
            )
            rows_b.append(tr)
        a_tau = np.vstack(rows_a)
        b_tau = np.concatenate(rows_b)
        sol_t, _, _, _ = np.linalg.lstsq(a_tau, b_tau, rcond=None)
        tau_pred = a_tau @ sol_t
        out["torque_bias_nm"] = np.round(sol_t[:3], 5).tolist()
        out["com_from_sensor_origin_mm"] = np.round(sol_t[3:] * 1000.0, 3).tolist()
        out["torque_fit_rmse_nm"] = float(np.sqrt(np.mean((b_tau - tau_pred) ** 2)))
    return out


def _load_bare_s1_means(
    cfg: RobotConfig,
    *,
    bare_datasets_root: Path = DATASETS_ROOT,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """Load frozen 0 kg bare-flange S1 per-pose torque and current means for payload cross-check."""
    unit_root = bare_datasets_root / f"{cfg.name}_{cfg.expected_sn}"
    candidates = sorted((unit_root / "0kg" / "static_s1_20poses").glob("*/summary.json"))
    if not candidates:
        candidates = sorted((unit_root / "static_s1_20poses").glob("*/summary.json"))
    if not candidates:
        return None
    data = json.loads(candidates[-1].read_text(encoding="utf-8"))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for seg in data.get("segments", []):
        sid = str(seg["segment_id"])
        out[sid] = (
            np.asarray(seg["tau_mean_nm"], dtype=np.float64),
            np.asarray(seg["current_mean_a"], dtype=np.float64),
        )
    return out if out else None


def _evaluate_loaded_s1_gravity_delta(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    payload_spec: ToolEnvelopeSpec,
    seg_summaries: list[dict[str, Any]],
    *,
    bare_datasets_root: Path = DATASETS_ROOT,
) -> dict[str, Any] | None:
    """Compare loaded S1 static torque delta against analytical ``-J_com(q)^T m g``."""
    bare = _load_bare_s1_means(cfg, bare_datasets_root=bare_datasets_root)
    if not bare:
        return None
    env = ArmKinematicEnv(cfg, calib)
    com_m = [v * 1e-3 for v in payload_spec.total_com_flange_mm]
    nom_mass = float(payload_spec.external_mass_kg)

    unit_rows: list[np.ndarray] = []
    meas_rows: list[np.ndarray] = []
    cur_deltas: list[np.ndarray] = []
    for item in seg_summaries:
        sid = str(item["segment_id"])
        if sid not in bare:
            continue
        q_k = np.asarray(item["q_mean_rad"], dtype=np.float64)
        tau_loaded = np.asarray(item["tau_mean_nm"], dtype=np.float64)
        cur_loaded = np.asarray(item["current_mean_a"], dtype=np.float64)
        tau_bare, cur_bare = bare[sid]
        unit_rows.append(env.payload_gravity_torque(q_k, 1.0, com_m))
        meas_rows.append(tau_loaded - tau_bare)
        cur_deltas.append(cur_loaded - cur_bare)

    if not unit_rows:
        return None
    u_mat = np.vstack(unit_rows)
    m_mat = np.vstack(meas_rows)
    c_mat = np.vstack(cur_deltas)
    denom = float(np.sum(u_mat * u_mat))
    m_est = float(np.sum(u_mat * m_mat) / denom) if denom > 1e-12 else 0.0
    pred_mat = nom_mass * u_mat
    diffs = np.linalg.norm(m_mat - pred_mat, axis=1)
    ratio = m_est / nom_mass if nom_mass > 1e-9 else 0.0
    return {
        "available": True,
        "pose_count": len(unit_rows),
        "nominal_mass_kg": nom_mass,
        "estimated_payload_mass_kg": m_est,
        "mass_ratio": ratio,
        "mean_pose_l2_diff_nm": float(np.mean(diffs)),
        "max_pose_l2_diff_nm": float(np.max(diffs)),
        "current_delta_rms_a": float(np.sqrt(np.mean(c_mat * c_mat))),
    }


def evaluate_dataset_qa(
    cfg: RobotConfig,
    regime: str,
    arrays: dict[str, np.ndarray],
    *,
    historical_reports_root: Path = HISTORICAL_REPORTS_ROOT,
    allow_subset: bool = False,
    target_hz: int = 250,
    calib: KinematicsCalibration | None = None,
    payload_spec: ToolEnvelopeSpec | None = None,
    bare_datasets_root: Path = DATASETS_ROOT,
) -> tuple[bool, DatasetSummary, dict[str, Any]]:
    """Compute per-segment summary and run dataset QA checks across stream and regime rules."""
    ts_all = np.asarray(arrays["timestamp_us"], dtype=np.int64)
    segs_arr = np.asarray(arrays["segment_id"], dtype=str)
    state_all = np.asarray(arrays["state"], dtype=np.int64)
    q_all = np.asarray(arrays["actual_q"], dtype=np.float64)
    qd_raw = np.asarray(arrays["actual_qd"], dtype=np.float64)
    qd_filt = np.asarray(arrays["qd_filt"], dtype=np.float64)
    target_q = np.asarray(arrays["target_q"], dtype=np.float64)
    cur_all = np.asarray(arrays["actual_current"], dtype=np.float64)
    tau_all = np.asarray(arrays["estimated_tau"], dtype=np.float64)
    has_ft = "ft_raw_force" in arrays and "ft_ext_force" in arrays
    ft_raw_all = np.asarray(arrays["ft_raw_force"], dtype=np.float64) if has_ft else None
    ft_ext_all = np.asarray(arrays["ft_ext_force"], dtype=np.float64) if has_ft else None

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
    if ft_raw_all is not None and ft_ext_all is not None:
        non_finite_count += int(np.sum(~np.isfinite(ft_raw_all))) + int(np.sum(~np.isfinite(ft_ext_all)))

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
        seg_item: dict[str, Any] = {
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
        if ft_raw_all is not None and ft_ext_all is not None:
            fr_seg = ft_raw_all[start:end]
            fe_seg = ft_ext_all[start:end]
            seg_item["ft_raw_mean"] = np.round(fr_seg.mean(axis=0), 6).tolist()
            seg_item["ft_raw_std"] = np.round(fr_seg.std(axis=0), 6).tolist()
            seg_item["ft_ext_mean"] = np.round(fe_seg.mean(axis=0), 6).tolist()
            seg_item["ft_ext_std"] = np.round(fe_seg.std(axis=0), 6).tolist()
        seg_summaries.append(seg_item)

    if int(target_hz) == 200:
        min_hz, dt_thresh_us, dt_max_lim = 190.0, 8000, 20000
        hz_key, dt_key = "hz_median_ge_190", "dt_le_8000us_frac"
    else:
        # 250 Hz (~4020 us nominal): tolerate AC1320 (~6.0-6.3 ms) and AC1304 moving (~6.7-7.2 ms)
        # periodic ~1.4% RTOS housekeeping ticks while strictly catching real 1-frame drops (~8.0 ms).
        min_hz, dt_thresh_us, dt_max_lim = 200.0, 7500, 15000
        hz_key, dt_key = "hz_median_ge_200", "dt_le_7500us_frac"

    if dt_parts:
        dt_cat = np.concatenate(dt_parts)
        overall_med = float(np.median(dt_cat))
        hz_median = float(1e6 / overall_med) if overall_med > 0 else 0.0
        dt_p99 = float(np.percentile(dt_cat, 99))
        dt_max = int(dt_cat.max())
        frac_le_thresh = float(np.mean(dt_cat <= dt_thresh_us))
        drop_count = int(np.sum(dt_cat > dt_thresh_us))
    else:
        hz_median, dt_p99, dt_max, frac_le_thresh, drop_count = 0.0, 0.0, 0, 0.0, 0

    failures: list[str] = []
    if non_finite_count > 0:
        failures.append(f"non_finite_count={non_finite_count}")
    if non_monotonic_count > 0:
        failures.append(f"non_monotonic_count={non_monotonic_count}")
    if hz_median < min_hz:
        failures.append(f"hz_median={hz_median:.2f} < {min_hz:.1f} Hz")
    if frac_le_thresh < 0.99:
        failures.append(f"frac_dt_le_{dt_thresh_us}us={frac_le_thresh:.4f} < 0.99")
    if dt_max >= dt_max_lim:
        failures.append(f"dt_us_max={dt_max} >= {dt_max_lim} us")
    if np.any(state_all == 4):
        failures.append("controller entered STOP state (state=4) during capture")

    qa_checks: dict[str, Any] = {
        "stream_finite": non_finite_count == 0,
        "stream_monotonic": non_monotonic_count == 0,
        hz_key: hz_median >= min_hz,
        dt_key: frac_le_thresh,
        "dt_us_max": dt_max,
        "no_stop_state": not bool(np.any(state_all == 4)),
    }
    regime_metrics: dict[str, Any] = {}

    if ft_raw_all is not None and ft_ext_all is not None:
        max_f_raw = float(np.max(np.abs(ft_raw_all[:, :3])))
        max_t_raw = float(np.max(np.abs(ft_raw_all[:, 3:])))
        within_range = max_f_raw < 400.0 and max_t_raw < 20.0
        qa_checks["ft_within_range"] = within_range
        regime_metrics["ft_raw_max_abs_force_n"] = max_f_raw
        regime_metrics["ft_raw_max_abs_torque_nm"] = max_t_raw
        if not within_range:
            failures.append(
                f"F/T sensor out of nominal range: max|F|={max_f_raw:.2f}N, max|T|={max_t_raw:.3f}Nm"
            )

    if regime.startswith("static_") or regime.startswith("ft_static_"):
        qd_abs_all = (
            np.concatenate([np.abs(qd_raw[s:e]).ravel() for s, e in seg_slices.values()])
            if seg_slices
            else np.empty(0, dtype=np.float64)
        )
        p99_qd = float(np.percentile(qd_abs_all, 99.0)) if len(qd_abs_all) else 0.0
        max_qd = max(item["actual_qd_max_abs_rad_s"] for item in seg_summaries)
        max_q_std = (
            max(float(np.max(q_all[s:e].std(axis=0))) for s, e in seg_slices.values()) if seg_slices else 0.0
        )
        settled_ok = (p99_qd <= 0.005) and (max_qd <= 0.02) and (max_q_std <= 0.001)
        qa_checks["static_settled_ok"] = settled_ok
        regime_metrics["max_actual_qd_abs_rad_s"] = max_qd
        regime_metrics["p99_actual_qd_abs_rad_s"] = p99_qd
        regime_metrics["max_pose_q_std_rad"] = max_q_std
        if not settled_ok:
            failures.append(
                f"static settle violated: p99|qd|={p99_qd:.5f} (<=0.005), "
                f"max|qd|={max_qd:.5f} (<=0.02), max_std(q)={max_q_std:.5f} (<=0.001)"
            )

        if regime == "static_s1_20poses":
            full_s1 = len(seg_summaries) == 20
            qa_checks["s1_full_20poses"] = full_s1
            if not full_s1 and not allow_subset:
                failures.append(
                    f"S1 pose count {len(seg_summaries)} != 20 (subset smoke run cannot be promoted)"
                )
            if payload_spec is not None and payload_spec.external_mass_kg > 0.0:
                if calib is not None:
                    p_chk = _evaluate_loaded_s1_gravity_delta(
                        cfg,
                        calib,
                        payload_spec,
                        seg_summaries,
                        bare_datasets_root=bare_datasets_root,
                    )
                    if p_chk is not None:
                        mass_ok = 0.75 <= float(p_chk["mass_ratio"]) <= 1.25
                        qa_checks["payload_s1_mass_check_passed"] = mass_ok
                        regime_metrics["payload_s1_gravity_check"] = p_chk
                        if not mass_ok:
                            failures.append(
                                f"S1 payload gravity mass check failed: "
                                f"estimated={p_chk['estimated_payload_mass_kg']:.3f} kg "
                                f"vs nominal={p_chk['nominal_mass_kg']:.3f} kg "
                                f"(ratio={p_chk['mass_ratio']:.3f} outside [0.75, 1.25])"
                            )
                    else:
                        regime_metrics["payload_s1_gravity_check"] = {"available": False}
                else:
                    regime_metrics["payload_s1_gravity_check"] = {"available": False}
            else:
                hist = _load_historical_s1_means(cfg.expected_sn, dof, reports_root=historical_reports_root)
                if hist is not None:
                    cur_means = {
                        item["segment_id"]: np.asarray(item["tau_mean_nm"]) for item in seg_summaries
                    }
                    common = sorted(set(cur_means) & set(hist), key=lambda x: int(x) if x.isdigit() else 999)
                    diffs = [float(np.linalg.norm(cur_means[k] - hist[k])) for k in common]
                    max_diff = max(diffs, default=0.0)
                    mean_diff = float(np.mean(diffs)) if diffs else 0.0
                    xcheck_ok = bool(common) and max_diff <= 1.0 and mean_diff <= 0.35
                    qa_checks["historical_s1_cross_check_passed"] = xcheck_ok
                    regime_metrics["historical_s1_cross_check"] = {
                        "available": True,
                        "pose_count": len(common),
                        "max_pose_l2_diff_nm": max_diff,
                        "mean_pose_l2_diff_nm": mean_diff,
                    }
                    if not xcheck_ok:
                        failures.append(
                            f"S1 historical L2 diff max={max_diff:.4f} (<=1.0), "
                            f"mean={mean_diff:.4f} (<=0.35) Nm"
                        )
                else:
                    regime_metrics["historical_s1_cross_check"] = {"available": False}

        if regime == "ft_static_24poses":
            full_ft_s1 = len(seg_summaries) == 24
            qa_checks["ft_s1_full_24poses"] = full_ft_s1
            if not full_ft_s1 and not allow_subset:
                failures.append(
                    f"FT S1 pose count {len(seg_summaries)} != 24 (subset smoke run cannot be promoted)"
                )
            if (
                ft_raw_all is not None
                and ft_ext_all is not None
                and calib is not None
                and len(seg_summaries) >= 6
            ):
                ft_id = _fit_ft_gravity_identification(
                    cfg,
                    calib,
                    [np.asarray(item["q_mean_rad"], dtype=np.float64) for item in seg_summaries],
                    [np.asarray(item["ft_raw_mean"], dtype=np.float64) for item in seg_summaries],
                    [np.asarray(item["ft_ext_mean"], dtype=np.float64) for item in seg_summaries],
                )
                fit_ok = float(ft_id["force_fit_rmse_n"]) <= 1.0
                qa_checks["ft_gravity_fit_rmse_le_1n"] = fit_ok
                regime_metrics["ft_gravity_identification"] = ft_id
                if not fit_ok:
                    failures.append(f"F/T gravity force fit RMSE {ft_id['force_fit_rmse_n']:.4f} N > 1.0 N")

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
            std_f, std_r = float(np.std(plat_f)), float(np.std(plat_r))
            cv_f = float(std_f / max(vf, 1e-9))
            cv_r = float(std_r / max(vr, 1e-9))
            sym_err = abs(vf - vr) / max(vf, vr, 1e-6)
            span_err = max(
                float(np.max(np.abs(qf.min(axis=0) - qr.min(axis=0)))),
                float(np.max(np.abs(qf.max(axis=0) - qr.max(axis=0)))),
            )
            hyst = float(0.5 * np.mean(np.abs(tau_all[fs:fe].mean(axis=0) - tau_all[rs:re_].mean(axis=0))))
            if std_f > max(0.12 * vf, 0.006) or std_r > max(0.12 * vr, 0.006):
                speed_ok_all = False
                failures.append(
                    f"sweep {base}: plateau speed ripple std=({std_f:.4f},{std_r:.4f}) "
                    f"cv=({cv_f:.3f},{cv_r:.3f}) exceeds max(12%, 0.006 rad/s)"
                )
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

    elif regime.startswith("dynamic_") or regime.startswith("ft_dynamic_"):
        target_q_active = bool(float(np.max(np.ptp(target_q, axis=0))) > 1e-3)
        regime_metrics["target_q_active"] = target_q_active

        tracking_specs: list[tuple[np.ndarray, str, str, str, str, float, float, str]] = []
        if target_q_active:
            tracking_specs.append(
                (
                    target_q,
                    "controller_target_tracking_ok",
                    "max_target_tracking_err_rad",
                    "lag_comp_target_tracking_err_rad",
                    "estimated_target_servo_lag_frames",
                    0.25,
                    0.06,
                    "target",
                )
            )
        if "cmd_q" in arrays:
            tracking_specs.append(
                (
                    np.asarray(arrays["cmd_q"], dtype=np.float64),
                    "host_cmd_tracking_ok",
                    "max_host_cmd_tracking_err_rad",
                    "lag_comp_host_cmd_tracking_err_rad",
                    "estimated_host_cmd_lag_frames",
                    0.28,
                    0.08,
                    "host cmd",
                )
            )

        for ref_arr, qa_key, err_key, lag_err_key, lag_fr_key, raw_lim, lag_lim, label in tracking_specs:
            raw_err = float(np.max(np.abs(q_all - ref_arr)))
            lag_err, lag_frames = _min_causal_lag_tracking_err(q_all, ref_arr)
            ok = (raw_err < raw_lim) and (lag_err < lag_lim)
            qa_checks[qa_key] = ok
            regime_metrics[err_key] = raw_err
            regime_metrics[lag_err_key] = lag_err
            regime_metrics[lag_fr_key] = lag_frames
            if not ok:
                failures.append(
                    f"dynamic {label} tracking err raw={raw_err:.4f} (lim {raw_lim}), "
                    f"lag_comp={lag_err:.4f} (lim {lag_lim})"
                )

        if regime in ("dynamic_d2_fourier", "ft_dynamic_d2_fourier"):
            clk_all = (
                np.asarray(arrays["host_mono_ns"], dtype=np.int64) if "host_mono_ns" in arrays else ts_all
            )
            cycle_names = sorted(k for k in seg_slices if k.startswith("cycle_"))
            cycle_durs = [
                float(clk_all[seg_slices[c][1] - 1] - clk_all[seg_slices[c][0]])
                for c in cycle_names
                if seg_slices[c][1] - seg_slices[c][0] >= 2
            ]
            if len(cycle_names) >= 2 and cycle_durs:
                ref_dur = max(float(np.median(cycle_durs)), 1.0)
                grid = np.linspace(0.0, 1.0, 500, endpoint=False)
                q_cycles, tau_cycles = [], []
                for cname in cycle_names:
                    cs, ce = seg_slices[cname]
                    t_c = clk_all[cs:ce]
                    mask = (t_c - t_c[0]) <= ref_dur * 1.002
                    t_m = t_c[mask]
                    phase = (t_m - t_m[0]) / ref_dur
                    q_m = q_all[cs:ce][mask]
                    tau_m = tau_all[cs:ce][mask]
                    q_c = np.column_stack([np.interp(grid, phase, q_m[:, j]) for j in range(dof)])
                    t_c = np.column_stack([np.interp(grid, phase, tau_m[:, j]) for j in range(dof)])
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
        "target_hz": int(target_hz),
        "frame_count": int(len(ts_all)),
        "actual_hz_median": hz_median,
        "dt_us_p99": dt_p99,
        "dt_us_max": dt_max,
        dt_key: frac_le_thresh,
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
