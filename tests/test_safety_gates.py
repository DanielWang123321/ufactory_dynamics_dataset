"""Offline fail-closed unit tests for Gate 0-3 using a mocked XArmAPI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ufactory_dynamics_dataset.calibration import load_kinematics_calibration
from ufactory_dynamics_dataset.config import load_robot_config
from ufactory_dynamics_dataset.safety import (
    MotionApproval,
    SafetyGateError,
    authorize_real_motion,
    run_gate0_check,
    run_gate1_preflight,
    run_gate2_sdk_sim,
)
from ufactory_dynamics_dataset.trajectories import StaticPosePlan, build_d1_plan, build_s1_plan


class FakeXArmAPI:
    def __init__(self, robot: str = "xarm6", *, state: int = 2) -> None:
        cfg = load_robot_config(robot)
        self.cfg = cfg
        self.connected = True
        self.error_code = 0
        self.warn_code = 0
        self.state = state
        self.mode = 0
        self.axis = cfg.dof
        self.version = "v2.8.0"
        self.tcp_load = [0.0, [0.0, 0.0, 0.0]]
        self.tcp_offset = [0.0] * 6
        self.gravity_direction = [0.0, 0.0, -1.0]
        self.is_simulation_robot = False
        self.temperatures = [32.0] * cfg.dof
        self._report_tau_or_i = 0
        self._q_phys = np.zeros(cfg.dof, dtype=np.float64)
        self._q_sim = np.zeros(cfg.dof, dtype=np.float64)
        self.sim_drift_inject = 0.0
        self.stopped = False

    def get_robot_sn(self):
        return 0, self.cfg.expected_sn

    def get_err_warn_code(self):
        return 0, [self.error_code, self.warn_code]

    def get_state(self):
        return 0, self.state

    def get_report_tau_or_i(self):
        return 0, self._report_tau_or_i

    def get_servo_angle(self, is_radian=True):
        q = self._q_sim if self.is_simulation_robot else self._q_phys
        return 0, q.tolist()

    def motion_enable(self, enable=True):
        return 0

    def set_mode(self, mode):
        self.mode = int(mode)
        return 0

    def set_state(self, state):
        if int(state) == 4:
            self.state = 4
            self.stopped = True
        elif int(state) == 0:
            self.state = 2
        else:
            self.state = int(state)
        return 0

    def set_simulation_robot(self, on_off):
        self.is_simulation_robot = bool(on_off)
        if not on_off and self.sim_drift_inject != 0.0:
            self._q_phys[0] += self.sim_drift_inject
        return 0

    def set_self_collision_detection(self, on_off):
        return 0

    def set_servo_angle(self, angle, **kwargs):
        arr = np.asarray(angle[: self.cfg.dof], dtype=np.float64)
        if self.is_simulation_robot:
            self._q_sim = arr
        else:
            self._q_phys = arr
        return 0

    def set_servo_angle_j(self, angles, **kwargs):
        arr = np.asarray(angles[: self.cfg.dof], dtype=np.float64)
        if self.is_simulation_robot:
            self._q_sim = arr
        else:
            self._q_phys = arr
        return 0


def test_gate0_accepts_state5_and_rejects_faults() -> None:
    cfg5 = load_robot_config("xarm5")
    cal5 = load_kinematics_calibration(cfg5.calibration_file)
    arm5 = FakeXArmAPI("xarm5", state=5)
    snap = run_gate0_check(arm5, cfg5, cal5)
    assert snap.serial_number == cfg5.expected_sn

    cfg6 = load_robot_config("xarm6")
    cal6 = load_kinematics_calibration(cfg6.calibration_file)
    for mutate in (
        lambda a: setattr(a, "error_code", 1),
        lambda a: setattr(a, "warn_code", 14),
        lambda a: setattr(a, "state", 4),
        lambda a: setattr(a, "tcp_load", [1.0, [0.0, 0.0, 0.0]]),
        lambda a: setattr(a, "_report_tau_or_i", 1),
        lambda a: setattr(a, "is_simulation_robot", True),
    ):
        arm = FakeXArmAPI("xarm6")
        mutate(arm)
        with pytest.raises(SafetyGateError):
            run_gate0_check(arm, cfg6, cal6)


def test_gate1_rejects_overspeed_and_floor_violation() -> None:
    cfg = load_robot_config("xarm6")
    calib = load_kinematics_calibration(cfg.calibration_file)
    bad_speed = StaticPosePlan(
        regime="static_s1_20poses",
        robot="xarm6",
        poses=(("0", np.zeros(6)),),
        move_speed_rad_s=math.radians(45.0),
        move_acc_rad_s2=2.0,
        hold_wait_s=1.5,
        sample_duration_s=3.0,
        program_sha256="x",
        recipe_path="x",
    )
    with pytest.raises(SafetyGateError, match="40 deg/s"):
        run_gate1_preflight(cfg, calib, bad_speed)

    bad_floor = StaticPosePlan(
        regime="static_s1_20poses",
        robot="xarm6",
        poses=(("0", np.array([0.0, 1.5, 0.0, 0.0, 0.0, 0.0])),),
        move_speed_rad_s=math.radians(30.0),
        move_acc_rad_s2=2.0,
        hold_wait_s=1.5,
        sample_duration_s=3.0,
        program_sha256="y",
        recipe_path="y",
    )
    with pytest.raises(SafetyGateError):
        run_gate1_preflight(cfg, calib, bad_floor)


def test_gate2_and_gate3_fail_closed_contracts(tmp_path: Path) -> None:
    cfg = load_robot_config("xarm6")
    calib = load_kinematics_calibration(cfg.calibration_file)
    plan = build_s1_plan(cfg, pose_subset=["0", "1", "9"])
    pre = run_gate1_preflight(cfg, calib, plan)

    # Physical drift > 0.001 rad in Gate 2 must fail
    arm_drift = FakeXArmAPI("xarm6")
    arm_drift.sim_drift_inject = 0.005
    with pytest.raises(SafetyGateError, match="drift"):
        run_gate2_sdk_sim(arm_drift, cfg, calib, plan, preflight_report=pre)

    # Clean Gate 2 passes
    arm_ok = FakeXArmAPI("xarm6")
    sim_rep = run_gate2_sdk_sim(arm_ok, cfg, calib, plan, preflight_report=pre)
    assert sim_rep["passed"]

    # Direct instantiation of MotionApproval is blocked
    with pytest.raises(SafetyGateError, match="authorize_real_motion"):
        MotionApproval(
            robot="xarm6",
            serial_number=cfg.expected_sn,
            calibration_sha256=calib.sha256,
            program_sha256=plan.program_sha256,
            regime=plan.regime,
            speed_tier="static",
            issued_at_unix_s=0.0,
        )

    # Gate 3 refuses without confirm_real
    with pytest.raises(SafetyGateError, match="--confirm-real"):
        authorize_real_motion(
            arm_ok, cfg, calib, plan, confirm_real=False, preflight_report=pre, sdk_sim_report=sim_rep
        )

    # Gate 3 enforces low -> med tier progression for dynamic trajectories
    d1_med = build_d1_plan(cfg, calib, speed_tier="med")
    pre_d1 = run_gate1_preflight(cfg, calib, d1_med)
    sim_d1 = run_gate2_sdk_sim(arm_ok, cfg, calib, d1_med, preflight_report=pre_d1)
    with pytest.raises(SafetyGateError, match="requires a QA-PASS 'low'"):
        authorize_real_motion(
            arm_ok,
            cfg,
            calib,
            d1_med,
            confirm_real=True,
            preflight_report=pre_d1,
            sdk_sim_report=sim_d1,
            require_tier_progression=True,
            datasets_root=tmp_path,
        )

    approval = authorize_real_motion(
        arm_ok, cfg, calib, plan, confirm_real=True, preflight_report=pre, sdk_sim_report=sim_rep
    )
    assert approval.program_sha256 == plan.program_sha256
