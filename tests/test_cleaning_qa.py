"""Offline unit tests for segment-wise zero-phase cleaning, Gate 4 QA, and Schema v1 I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ufactory_dynamics.cleaning import clean_and_differentiate
from ufactory_dynamics.config import load_robot_config
from ufactory_dynamics.qa import evaluate_dataset_qa
from ufactory_dynamics.schema import (
    SCHEMA_VERSION,
    DatasetManifest,
    SchemaError,
    build_columns_dict,
    load_dataset,
    save_dataset,
)


def _synth_sinusoid_arrays(
    dof: int = 6, *, n_per_seg: int = 1000, freq_hz: float = 0.25
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    dt_us_a = 4000 + rng.integers(-60, 61, size=n_per_seg - 1)
    dt_us_b = 4000 + rng.integers(-60, 61, size=n_per_seg - 1)
    ts_a = np.concatenate([[1_000_000], 1_000_000 + np.cumsum(dt_us_a)])
    ts_b = np.concatenate([[8_000_000], 8_000_000 + np.cumsum(dt_us_b)])
    ts = np.concatenate([ts_a, ts_b])

    ta = (ts_a - ts_a[0]) * 1e-6
    tb = (ts_b - ts_b[0]) * 1e-6
    w = 2.0 * np.pi * freq_hz
    qa = 0.5 * np.sin(w * ta)[:, None] * np.ones((1, dof))
    qb = (0.8 + 0.5 * np.cos(w * tb))[:, None] * np.ones((1, dof))  # discontinuous jump between seg_a & seg_b
    qda = 0.5 * w * np.cos(w * ta)[:, None] * np.ones((1, dof))
    qdb = -0.5 * w * np.sin(w * tb)[:, None] * np.ones((1, dof))
    qdda = -0.5 * w * w * np.sin(w * ta)[:, None] * np.ones((1, dof))
    qddb = -0.5 * w * w * np.cos(w * tb)[:, None] * np.ones((1, dof))

    q_true = np.vstack([qa, qb])
    qd_true = np.vstack([qda, qdb])
    qdd_true = np.vstack([qdda, qddb])
    q_meas = q_true + rng.normal(0.0, 2e-5, size=q_true.shape)
    segs = np.asarray(["cycle_0"] * n_per_seg + ["cycle_1"] * n_per_seg, dtype=str)

    return {
        "timestamp_us": ts,
        "host_mono_ns": ts * 1000,
        "segment_id": segs,
        "state": np.ones(len(ts), dtype=np.int64),
        "mode": np.ones(len(ts), dtype=np.int64),
        "cmd_num": np.zeros(len(ts), dtype=np.int64),
        "target_q": q_true,
        "target_qd": qd_true,
        "target_qdd": qdd_true,
        "actual_q": q_meas,
        "actual_qd": qd_true,
        "actual_qdd": qdd_true,
        "actual_current": np.zeros_like(q_true),
        "estimated_tau": np.zeros_like(q_true),
        "qd_true": qd_true,
        "qdd_true": qdd_true,
    }


def test_clean_and_differentiate_zero_phase_per_segment() -> None:
    raw = _synth_sinusoid_arrays(dof=6)
    cleaned = clean_and_differentiate(raw, cutoff_hz=10.0)

    # Interior check (skip 5% edge padding) verifies zero phase shift & zero cross-segment spike
    sl = slice(80, 920)
    qd_err = np.max(np.abs(cleaned["qd_filt"][sl] - raw["qd_true"][sl]))
    qdd_err = np.max(np.abs(cleaned["qdd_filt"][sl] - raw["qdd_true"][sl]))
    qdd_rmse = float(np.sqrt(np.mean((cleaned["qdd_filt"][sl] - raw["qdd_true"][sl]) ** 2)))
    assert qd_err < 0.002
    assert qdd_err < 0.04
    assert qdd_rmse < 0.015
    # Verify raw actual_qd untouched
    np.testing.assert_array_equal(cleaned["actual_qd"], raw["actual_qd"])


def test_qa_and_schema_v1_roundtrip_and_forbidden_prefix(tmp_path: Path) -> None:
    cfg = load_robot_config("xarm6")
    raw = _synth_sinusoid_arrays(dof=cfg.dof)
    # Use matching periodic data for D2 repeatability pass
    raw["actual_q"][1000:] = raw["actual_q"][:1000]
    raw["target_q"][1000:] = raw["target_q"][:1000]
    raw["run_id"] = "test_run"
    cleaned = clean_and_differentiate(raw)

    passed, summary, stats = evaluate_dataset_qa(cfg, "dynamic_d2_fourier", cleaned)
    assert passed
    assert summary.qa_checks["fourier_cycle_repeatability_lt_0.005rad"]

    cols = build_columns_dict(
        dof=cfg.dof,
        timestamp_us=cleaned["timestamp_us"],
        host_mono_ns=cleaned["host_mono_ns"],
        segment_id=cleaned["segment_id"],
        state=cleaned["state"],
        mode=cleaned["mode"],
        cmd_num=cleaned["cmd_num"],
        target_q=cleaned["target_q"],
        target_qd=cleaned["target_qd"],
        target_qdd=cleaned["target_qdd"],
        actual_q=cleaned["actual_q"],
        actual_qd=cleaned["actual_qd"],
        actual_qdd=cleaned["actual_qdd"],
        actual_current=cleaned["actual_current"],
        estimated_tau=cleaned["estimated_tau"],
        qd_filt=cleaned["qd_filt"],
        qdd_filt=cleaned["qdd_filt"],
    )
    manifest = DatasetManifest(
        schema_version=SCHEMA_VERSION,
        robot_key=cfg.variant_key,
        robot_name=cfg.name,
        dof=cfg.dof,
        serial_number=cfg.expected_sn,
        firmware="v2.8.0",
        sdk_version="1.18.4",
        calibration_path="calibrations/xarm6_kinematics_F56A14.yaml",
        calibration_sha256=cfg.calibration_sha256,
        controller_config={"tcp_load": [0.0, [0.0, 0.0, 0.0]]},
        thermal_snapshot={"temp_start_c": [30.0] * 6, "temp_end_c": [31.0] * 6},
        regime="dynamic_d2_fourier",
        run_id="test_run",
        speed_tier="low",
        recipe_path="configs/robots.yaml",
        program_sha256="abc",
        sampling_stats=stats,
        firmware_notes={"probed": False},
        qa_status="PASS",
        qa_checks=summary.qa_checks,
    )

    run_dir = tmp_path / "run_csv_npz"
    save_dataset(run_dir, manifest, summary, cols, write_npz=True)
    loaded = load_dataset(run_dir)
    assert loaded.q.shape == (2000, 6)
    np.testing.assert_allclose(loaded.qd_filt, cleaned["qd_filt"], atol=1e-12)

    # Large-run NPZ-only fallback keeps files compact
    run_npz = tmp_path / "run_npz_only"
    save_dataset(run_npz, manifest, summary, cols, write_npz=False, max_csv_bytes=1024)
    assert not (run_npz / "raw_timeseries.csv").exists()
    assert (run_npz / "raw_timeseries.npz").is_file()
    loaded2 = load_dataset(run_npz)
    np.testing.assert_allclose(loaded2.q, cleaned["actual_q"], atol=1e-12)

    # Simulator-coupled keys must be rejected
    bad_cols = dict(cols)
    bad_cols["mujoco_tau_J1_nm"] = np.zeros(2000)
    with pytest.raises(SchemaError, match="forbidden simulator-coupled"):
        save_dataset(tmp_path / "bad_run", manifest, summary, bad_cols)


def _synth_static_s1_subset(
    *, dof: int = 6, tick_stride: int = 80, tick_us: int = 5900
) -> dict[str, np.ndarray]:
    n_per_pose = 240
    ts_parts: list[np.ndarray] = []
    segs: list[str] = []
    t_cur = 1_000_000
    for p_idx in range(3):
        dt = np.full(n_per_pose - 1, 4020, dtype=np.int64)
        dt[tick_stride - 1 :: tick_stride] = tick_us
        ts_p = np.concatenate([[t_cur], t_cur + np.cumsum(dt)])
        ts_parts.append(ts_p)
        segs.extend([str(p_idx)] * n_per_pose)
        t_cur = int(ts_p[-1]) + 2_000_000

    ts = np.concatenate(ts_parts)
    n_tot = len(ts)
    q = np.zeros((n_tot, dof), dtype=np.float64)
    zeros = np.zeros((n_tot, dof), dtype=np.float64)
    return {
        "timestamp_us": ts,
        "host_mono_ns": ts * 1000,
        "segment_id": np.asarray(segs, dtype=str),
        "state": np.full(n_tot, 2, dtype=np.int64),
        "mode": np.zeros(n_tot, dtype=np.int64),
        "cmd_num": np.zeros(n_tot, dtype=np.int64),
        "target_q": q,
        "target_qd": zeros,
        "target_qdd": zeros,
        "actual_q": q,
        "actual_qd": zeros,
        "actual_qdd": zeros,
        "actual_current": zeros,
        "estimated_tau": zeros,
        "run_id": "s1_smoke_subset",
    }


def test_qa_tolerates_periodic_5900us_scheduler_tick_and_blocks_s1_subset_promotion(
    tmp_path: Path,
) -> None:
    cfg = load_robot_config("xarm6")

    # 1. Normal ~5900 us scheduler tick (~1.25%): sampling passes, promotion blocked unless allow_subset=True
    cleaned_ok = clean_and_differentiate(_synth_static_s1_subset(dof=cfg.dof, tick_stride=80, tick_us=5900))
    passed_strict, summary_strict, stats_strict = evaluate_dataset_qa(
        cfg, "static_s1_20poses", cleaned_ok, historical_reports_root=tmp_path, allow_subset=False
    )
    assert not passed_strict
    assert summary_strict.qa_checks["dt_le_6500us_frac"] == 1.0
    assert stats_strict["drop_count"] == 0
    assert not summary_strict.qa_checks["s1_full_20poses"]
    assert any("S1 pose count 3 != 20" in msg for msg in summary_strict.regime_metrics["failures"])

    passed_sub, summary_sub, stats_sub = evaluate_dataset_qa(
        cfg, "static_s1_20poses", cleaned_ok, historical_reports_root=tmp_path, allow_subset=True
    )
    assert passed_sub
    assert summary_sub.qa_checks["dt_le_6500us_frac"] == 1.0
    assert stats_sub["drop_count"] == 0

    # 2. Actual ~8050 us dropped frames (>1% of steps) must fail even with allow_subset=True
    cleaned_drop = clean_and_differentiate(_synth_static_s1_subset(dof=cfg.dof, tick_stride=40, tick_us=8050))
    passed_drop, summary_drop, stats_drop = evaluate_dataset_qa(
        cfg, "static_s1_20poses", cleaned_drop, historical_reports_root=tmp_path, allow_subset=True
    )
    assert not passed_drop
    assert stats_drop["dt_le_6500us_frac"] < 0.99
    assert stats_drop["drop_count"] > 0
    assert any("frac_dt_le_6500us" in msg for msg in summary_drop.regime_metrics["failures"])
