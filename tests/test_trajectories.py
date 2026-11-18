"""Offline unit tests for S1/S2, Q1/Q2, and D1/D2 trajectory generators."""

from __future__ import annotations

import numpy as np

from ufactory_dynamics_dataset.calibration import ArmKinematicEnv, load_kinematics_calibration
from ufactory_dynamics_dataset.config import ROBOT_NAMES, load_robot_config
from ufactory_dynamics_dataset.safety import run_gate1_preflight
from ufactory_dynamics_dataset.trajectories import (
    FOURIER_PERIOD_S,
    MAX_STATIC_SWEEP_SPEED_RAD_S,
    build_d1_plan,
    build_d2_plan,
    build_q1_plan,
    build_q2_plan,
    build_s1_plan,
    build_s2_plan,
)


def test_s1_pose_count_and_anchors() -> None:
    for rname in ROBOT_NAMES:
        cfg = load_robot_config(rname)
        plan = build_s1_plan(cfg)
        assert len(plan.poses) == 20
        assert plan.poses[9][0] == "9"
        np.testing.assert_allclose(plan.poses[9][1], np.zeros(cfg.dof), atol=1e-12)
        np.testing.assert_allclose(plan.poses[19][1], np.zeros(cfg.dof), atol=1e-12)


def test_d2_fourier_exact_zero_boundary_conditions() -> None:
    for rname in ("xarm6", "lite6"):
        cfg = load_robot_config(rname)
        calib = load_kinematics_calibration(cfg.calibration_file)
        plan = build_d2_plan(cfg, calib, speed_tier="high")
        q0, qd0, qdd0, seg0 = plan.evaluate(0.0)
        qT, qdT, qddT, _ = plan.evaluate(FOURIER_PERIOD_S - 1e-12)
        qEnd, qdEnd, qddEnd, seg_last = plan.evaluate(plan.total_duration_s)

        assert seg0 == "cycle_0"
        assert seg_last == "cycle_2"
        np.testing.assert_allclose(q0, cfg.center_q_rad, atol=1e-11)
        np.testing.assert_allclose(qT, cfg.center_q_rad, atol=1e-10)
        np.testing.assert_allclose(qEnd, cfg.center_q_rad, atol=1e-11)
        np.testing.assert_allclose(qd0, 0.0, atol=1e-12)
        np.testing.assert_allclose(qdT, 0.0, atol=1e-10)
        np.testing.assert_allclose(qdEnd, 0.0, atol=1e-12)
        np.testing.assert_allclose(qdd0, 0.0, atol=1e-11)
        np.testing.assert_allclose(qddT, 0.0, atol=1e-9)
        np.testing.assert_allclose(qddEnd, 0.0, atol=1e-11)


def test_d1_quintic_boundary_zero_vel_acc() -> None:
    cfg = load_robot_config("xarm6")
    calib = load_kinematics_calibration(cfg.calibration_file)
    plan = build_d1_plan(cfg, calib, speed_tier="med")
    q0, qd0, qdd0, _ = plan.evaluate(0.0)
    qe, qde, qdde, _ = plan.evaluate(plan.total_duration_s)
    np.testing.assert_allclose(q0, cfg.center_q_rad, atol=1e-12)
    np.testing.assert_allclose(qe, cfg.center_q_rad, atol=1e-12)
    np.testing.assert_allclose(qd0, 0.0, atol=1e-12)
    np.testing.assert_allclose(qdd0, 0.0, atol=1e-12)
    np.testing.assert_allclose(qde, 0.0, atol=1e-12)
    np.testing.assert_allclose(qdde, 0.0, atol=1e-12)


def test_q1_q2_s2_and_gate1_preflight_pass_xarm6_and_lite6() -> None:
    for rname in ("xarm6", "lite6"):
        cfg = load_robot_config(rname)
        calib = load_kinematics_calibration(cfg.calibration_file)
        for plan in (
            build_s1_plan(cfg),
            build_s2_plan(cfg, calib),
            build_q1_plan(cfg, calib),
            build_q2_plan(cfg, calib),
            build_d1_plan(cfg, calib, speed_tier="high"),
            build_d2_plan(cfg, calib, speed_tier="high"),
        ):
            rep = run_gate1_preflight(cfg, calib, plan)
            assert rep["passed"]
            assert rep["min_link_z_m"] >= cfg.min_link_z_m
        q1 = build_q1_plan(cfg, calib)
        assert all(p.speed_rad_s <= MAX_STATIC_SWEEP_SPEED_RAD_S + 1e-9 for p in q1.pairs)


def test_lite6_tcp_speed_envelope_and_tier_monotonicity() -> None:
    cfg = load_robot_config("lite6")
    calib = load_kinematics_calibration(cfg.calibration_file)
    env = ArmKinematicEnv(cfg, calib)

    d1_high = build_d1_plan(cfg, calib, speed_tier="high")
    _, q1, qd1, _, _ = d1_high.sample_stream()
    assert env.max_tcp_speed(q1, qd1) <= cfg.max_tcp_speed_m_s + 0.01

    d2_peaks = []
    for tier in ("low", "med", "high"):
        plan = build_d2_plan(cfg, calib, speed_tier=tier)
        _, q, qd, _, _ = plan.sample_stream()
        v = env.max_tcp_speed(q, qd)
        assert v <= cfg.max_tcp_speed_m_s + 0.01
        d2_peaks.append(v)
    assert d2_peaks[0] < d2_peaks[1] < d2_peaks[2]
