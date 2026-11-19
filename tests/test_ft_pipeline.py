"""Offline unit tests for 6-axis F/T RT30000 decoding, 3D collision envelopes, Schema v1, and 200 Hz QA."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
from xarm.x3.report import ReportDataStructure

from ufactory_dynamics_dataset.calibration import (
    ArmKinematicEnv,
    load_ft_payload_spec,
    load_ft_payload_specs,
    load_kinematics_calibration,
    rpy_to_matrix,
)
from ufactory_dynamics_dataset.cleaning import clean_and_differentiate
from ufactory_dynamics_dataset.config import REPO_ROOT, load_robot_config
from ufactory_dynamics_dataset.qa import evaluate_dataset_qa
from ufactory_dynamics_dataset.rt30000 import (
    RT30000_PACKET_BYTES,
    decode_rt30000_packet,
    packets_to_arrays,
)
from ufactory_dynamics_dataset.safety import run_gate1_preflight
from ufactory_dynamics_dataset.schema import (
    SCHEMA_VERSION,
    DatasetManifest,
    build_columns_dict,
    build_datasets_index,
    load_dataset,
    save_dataset,
)
from ufactory_dynamics_dataset.trajectories import (
    FT_SERVO_DT_S,
    build_ft_d2_plan,
    build_ft_static_plan,
)


def _pack_804_with_ft(ft_raw: np.ndarray, ft_ext: np.ndarray, ts_us: int = 2_000_000) -> bytes:
    buf = bytearray(RT30000_PACKET_BYTES)
    struct.pack_into(">IQBH", buf, 0, RT30000_PACKET_BYTES, ts_us, (0 << 4) | 2, 7)
    vecs = np.zeros((8, 7), dtype=np.float32)
    struct.pack_into("<56f", buf, 32, *vecs.ravel().tolist())
    struct.pack_into("<6f", buf, 688, *ft_raw.astype(np.float32).tolist())
    struct.pack_into("<6f", buf, 712, *ft_ext.astype(np.float32).tolist())
    return bytes(buf)


def test_rt30000_ft_decoding_and_short_fallback() -> None:
    ft_raw = np.array([2.81, 9.43, -3.19, -0.013, 0.288, 0.278], dtype=np.float32)
    ft_ext = np.array([0.19, -0.24, -3.01, 0.078, 0.044, -0.007], dtype=np.float32)
    raw = _pack_804_with_ft(ft_raw, ft_ext)

    pkt = decode_rt30000_packet(raw, host_mono_ns=12345)
    sdk_struct = ReportDataStructure.create(30000, is_radian=True)
    sdk_struct.update(raw)

    np.testing.assert_allclose(pkt.ft_raw_force, sdk_struct.ft_raw_force, rtol=0, atol=1e-6)
    np.testing.assert_allclose(pkt.ft_ext_force, sdk_struct.ft_ext_force, rtol=0, atol=1e-6)

    arrs = packets_to_arrays([("ft_p00_zp", pkt)], dof=6, include_ft=True)
    assert arrs["ft_raw_force"].shape == (1, 6)
    assert arrs["ft_ext_force"].shape == (1, 6)
    np.testing.assert_allclose(arrs["ft_raw_force"][0], ft_raw, atol=1e-5)

    # 256-byte frame fallback keeps zeros without failing
    short = bytearray(256)
    struct.pack_into(">IQBH", short, 0, RT30000_PACKET_BYTES, 1000, 2, 0)
    pkt_short = decode_rt30000_packet(bytes(short))
    np.testing.assert_array_equal(pkt_short.ft_raw_force, np.zeros(6))
    np.testing.assert_array_equal(pkt_short.ft_ext_force, np.zeros(6))


def test_ft_schema_roundtrip_and_bare_backcompat(tmp_path: Path) -> None:
    cfg = load_robot_config("xarm6")
    spec = load_ft_payload_spec("1kg", cfg.name)
    n = 120
    ts = np.arange(n, dtype=np.int64) * 5034 + 1_000_000
    zeros = np.zeros((n, cfg.dof), dtype=np.float64)
    ft_raw = np.tile(np.array([1.0, -2.0, -5.0, 0.1, -0.2, 0.05]), (n, 1))
    ft_ext = np.tile(np.array([0.05, -0.05, -4.9, 0.01, -0.01, 0.0]), (n, 1))

    raw = {
        "timestamp_us": ts,
        "host_mono_ns": ts * 1000,
        "segment_id": np.asarray(["ft_p00_zp"] * n, dtype=str),
        "state": np.full(n, 2, dtype=np.int64),
        "mode": np.zeros(n, dtype=np.int64),
        "cmd_num": np.zeros(n, dtype=np.int64),
        "target_q": zeros,
        "target_qd": zeros,
        "target_qdd": zeros,
        "actual_q": zeros,
        "actual_qd": zeros,
        "actual_qdd": zeros,
        "actual_current": zeros,
        "estimated_tau": zeros,
        "ft_raw_force": ft_raw,
        "ft_ext_force": ft_ext,
        "run_id": "ft_test_1kg",
    }
    cleaned = clean_and_differentiate(raw)
    passed, summary, stats = evaluate_dataset_qa(
        cfg, "ft_static_24poses", cleaned, allow_subset=True, target_hz=200
    )
    assert passed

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
        ft_raw_force=cleaned["ft_raw_force"],
        ft_ext_force=cleaned["ft_ext_force"],
    )
    manifest = DatasetManifest(
        schema_version=SCHEMA_VERSION,
        robot_key=cfg.variant_key,
        robot_name=cfg.name,
        dof=cfg.dof,
        serial_number=cfg.expected_sn,
        firmware="v2.8.0",
        sdk_version="1.18.4",
        calibration_path="calibrations/xarm6_kinematics_L56A01.yaml",
        calibration_sha256=cfg.calibration_sha256,
        controller_config={"tcp_load": [1.6, [0.0, 0.0, 53.0]]},
        thermal_snapshot={"temp_start_c": [30.0] * 6, "temp_end_c": [31.0] * 6},
        regime="ft_static_24poses",
        run_id="ft_test_1kg",
        speed_tier="static_24poses",
        recipe_path="configs/ft_payloads.yaml",
        program_sha256="ft_sha",
        sampling_stats=stats,
        firmware_notes={"probed": True},
        qa_status="PASS",
        qa_checks=summary.qa_checks,
        ft_sensor_info={"serial_number": "AI1500TEST", "firmware_version": "1.1.1"},
        payload_config=spec.to_manifest_dict(),
    )

    ds_ft_root = tmp_path / "datasets_ft"
    run_dir = (
        ds_ft_root / f"{cfg.name}_{cfg.expected_sn}_AI1500TEST" / "1kg" / "ft_static_24poses" / "run0"
    )
    save_dataset(run_dir, manifest, summary, cols, write_npz=True)

    loaded = load_dataset(run_dir)
    assert loaded.ft_raw is not None and loaded.ft_raw.shape == (n, 6)
    assert loaded.ft_ext is not None and loaded.ft_ext.shape == (n, 6)
    np.testing.assert_allclose(loaded.ft_raw, ft_raw, atol=1e-6)

    idx = build_datasets_index(ds_ft_root)
    assert idx["total_runs"] == 1
    assert idx["runs"][0]["payload_id"] == "1kg"
    assert idx["runs"][0]["ft_sensor_sn"] == "AI1500TEST"

    bare_manifests = sorted((REPO_ROOT / "datasets").glob("*/static_s1_20poses/*/manifest.json"))
    assert bare_manifests
    bare = load_dataset(bare_manifests[0].parent)
    assert bare.ft_raw is None
    assert bare.ft_ext is None


def test_ft_3d_collision_preflight_and_shared_sha() -> None:
    cfg = load_robot_config("xarm6")
    calib = load_kinematics_calibration(cfg.calibration_file, robot=cfg.name, serial_number=cfg.expected_sn)
    specs = load_ft_payload_specs(cfg.name)
    spec_3kg = specs["3kg"]

    env3 = ArmKinematicEnv(cfg, calib, tool_envelope=spec_3kg)
    zero_eval = env3.evaluate_pose(np.zeros(cfg.dof))
    assert not zero_eval["ok"]
    assert zero_eval["min_floor_distance_m"] < spec_3kg.min_floor_distance_m

    park_eval = env3.evaluate_pose(spec_3kg.park_q_rad)
    assert park_eval["ok"]
    assert park_eval["ee_z_m"] > 0.30

    s_plan_a = build_ft_static_plan(cfg, calib)
    s_plan_b = build_ft_static_plan(cfg, calib)
    assert len(s_plan_a.poses) == 24
    assert s_plan_a.program_sha256 == s_plan_b.program_sha256

    d_low = build_ft_d2_plan(cfg, calib, speed_tier="low")
    d_med = build_ft_d2_plan(cfg, calib, speed_tier="med")
    assert d_low.dt_s == FT_SERVO_DT_S == 0.005
    assert d_med.dt_s == FT_SERVO_DT_S == 0.005

    for pid in ("0kg", "1kg", "3kg"):
        spec = specs[pid]
        for plan in (s_plan_a, d_low, d_med):
            rep = run_gate1_preflight(
                cfg,
                calib,
                plan,
                dt_s=spec.servo_dt_s,
                tool_envelope=spec,
                rest_pose_q=spec.park_q_rad,
            )
            assert rep["passed"]
            assert rep["min_self_distance_m"] >= spec.min_self_distance_m
            assert rep["min_floor_distance_m"] >= spec.min_floor_distance_m


def test_ft_200hz_qa_and_gravity_ls_identification(tmp_path: Path) -> None:
    cfg = load_robot_config("xarm6")
    calib = load_kinematics_calibration(cfg.calibration_file, robot=cfg.name, serial_number=cfg.expected_sn)
    plan = build_ft_static_plan(cfg, calib)
    env = ArmKinematicEnv(cfg, calib)

    rng = np.random.default_rng(123)
    true_mass = 1.67
    r_mount = rpy_to_matrix(0.0, 0.0, math.radians(35.0))
    r_com = np.array([0.0, 0.0, 0.035], dtype=np.float64)
    f_bias = np.array([1.5, -2.2, 3.1], dtype=np.float64)
    tau_bias = np.array([0.05, -0.04, 0.02], dtype=np.float64)
    g_world = np.array([0.0, 0.0, -9.80665], dtype=np.float64)

    n_per_pose = 80
    ts_parts, segs, q_rows, f_raw_rows, f_ext_rows = [], [], [], [], []
    t_cur = 1_000_000
    for seg_name, q_pose in plan.poses:
        dt = np.full(n_per_pose - 1, 5034, dtype=np.int64)  # ~198.65 Hz
        ts_p = np.concatenate([[t_cur], t_cur + np.cumsum(dt)])
        ts_parts.append(ts_p)
        t_cur = int(ts_p[-1]) + 1_500_000

        env.fk_site(q_pose)
        rot_flange = env.data.site_xmat[env.site_id].reshape(3, 3)
        f_grav = true_mass * (r_mount @ (rot_flange.T @ g_world))
        f_clean = f_bias + f_grav
        t_clean = tau_bias + np.cross(r_com, f_grav)

        f_noisy = f_clean[None, :] + rng.normal(0.0, 0.02, size=(n_per_pose, 3))
        t_noisy = t_clean[None, :] + rng.normal(0.0, 0.001, size=(n_per_pose, 3))
        segs.extend([seg_name] * n_per_pose)
        q_rows.append(np.repeat(q_pose[None, :], n_per_pose, axis=0))
        f_raw_rows.append(np.hstack([f_noisy, t_noisy]))
        f_ext_rows.append(rng.normal(0.0, 0.02, size=(n_per_pose, 6)))

    ts = np.concatenate(ts_parts)
    n_tot = len(ts)
    q_mat = np.vstack(q_rows)
    zeros = np.zeros((n_tot, cfg.dof), dtype=np.float64)
    raw = {
        "timestamp_us": ts,
        "host_mono_ns": ts * 1000,
        "segment_id": np.asarray(segs, dtype=str),
        "state": np.full(n_tot, 2, dtype=np.int64),
        "mode": np.zeros(n_tot, dtype=np.int64),
        "cmd_num": np.zeros(n_tot, dtype=np.int64),
        "target_q": q_mat,
        "target_qd": zeros,
        "target_qdd": zeros,
        "actual_q": q_mat,
        "actual_qd": zeros,
        "actual_qdd": zeros,
        "actual_current": zeros,
        "estimated_tau": zeros,
        "ft_raw_force": np.vstack(f_raw_rows),
        "ft_ext_force": np.vstack(f_ext_rows),
        "run_id": "synth_200hz_ft_s1",
    }
    cleaned = clean_and_differentiate(raw)
    passed, summary, stats = evaluate_dataset_qa(
        cfg,
        "ft_static_24poses",
        cleaned,
        historical_reports_root=tmp_path,
        target_hz=200,
        calib=calib,
    )
    assert passed
    assert summary.qa_checks["hz_median_ge_190"]
    assert summary.qa_checks["ft_s1_full_24poses"]
    assert summary.qa_checks["ft_gravity_fit_rmse_le_1n"]
    assert stats["target_hz"] == 200
    ft_id = summary.regime_metrics["ft_gravity_identification"]
    assert abs(ft_id["effective_mass_kg"] - true_mass) < 0.02
    assert ft_id["force_fit_rmse_n"] < 0.1
    np.testing.assert_allclose(ft_id["com_from_sensor_origin_mm"], [0.0, 0.0, 35.0], atol=1.5)
