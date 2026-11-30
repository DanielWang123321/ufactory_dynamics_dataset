"""Fail-closed hardware safety gates (Gate 0-3), offline trajectory preflight, and sdk-sim runner."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import (
    ArmKinematicEnv,
    CalibrationError,
    KinematicsCalibration,
    ToolEnvelopeSpec,
    get_robot_sn,
    read_tcp_offset,
)
from .config import DATASETS_ROOT, RobotConfig
from .trajectories import (
    MAX_STATIC_SWEEP_SPEED_RAD_S,
    DynamicTrajectoryPlan,
    StaticPosePlan,
    SweepPlan,
)

REPORT_STATE_IN_MOTION = 1
REPORT_STATE_SLEEPING = 2
REPORT_STATE_PAUSED = 3
REPORT_STATE_STOPPING = 4
REPORT_STATE_READY = 5
HEALTHY_STATES = frozenset({REPORT_STATE_IN_MOTION, REPORT_STATE_SLEEPING, REPORT_STATE_READY})

_ISSUER = object()


class SafetyGateError(RuntimeError):
    """Raised on any fail-closed Gate 0-3 hardware or preflight violation."""


@dataclass(frozen=True, init=False)
class MotionApproval:
    """Unforgeable token authorizing a real-robot acquisition run."""

    robot: str
    serial_number: str
    calibration_sha256: str
    program_sha256: str
    regime: str
    speed_tier: str
    issued_at_unix_s: float

    def __init__(
        self,
        *,
        robot: str,
        serial_number: str,
        calibration_sha256: str,
        program_sha256: str,
        regime: str,
        speed_tier: str,
        issued_at_unix_s: float,
        _issuer: object = None,
    ) -> None:
        if _issuer is not _ISSUER:
            raise SafetyGateError("MotionApproval must be issued by authorize_real_motion()")
        object.__setattr__(self, "robot", robot)
        object.__setattr__(self, "serial_number", serial_number)
        object.__setattr__(self, "calibration_sha256", calibration_sha256)
        object.__setattr__(self, "program_sha256", program_sha256)
        object.__setattr__(self, "regime", regime)
        object.__setattr__(self, "speed_tier", speed_tier)
        object.__setattr__(self, "issued_at_unix_s", float(issued_at_unix_s))


@dataclass(frozen=True)
class HardwareSnapshot:
    """Read-only hardware state captured by Gate 0."""

    serial_number: str
    firmware: str
    sdk_version: str
    q_initial: np.ndarray
    tcp_load: list[Any]
    tcp_offset: list[float]
    gravity_direction: list[float]
    report_tau_or_i: int
    is_simulation_robot: bool
    temperatures_c: list[float]


def emergency_stop(arm: Any) -> None:
    """Immediately stop the controller without clearing errors."""
    try:
        arm.set_state(REPORT_STATE_STOPPING)
    except Exception:
        pass


def read_err_warn_state(arm: Any) -> tuple[int, int, int]:
    """Read ``(error_code, warn_code, state)`` prioritizing live getter calls."""
    err_code = int(getattr(arm, "error_code", 0) or 0)
    warn_code = int(getattr(arm, "warn_code", 0) or 0)
    ew_getter = getattr(arm, "get_err_warn_code", None)
    if callable(ew_getter):
        res = ew_getter()
        if isinstance(res, tuple) and len(res) == 2 and int(res[0]) == 0:
            err_code, warn_code = int(res[1][0]), int(res[1][1])

    state = int(getattr(arm, "state", REPORT_STATE_STOPPING) or REPORT_STATE_STOPPING)
    st_getter = getattr(arm, "get_state", None)
    if callable(st_getter):
        res = st_getter()
        if isinstance(res, tuple) and len(res) == 2 and int(res[0]) == 0:
            state = int(res[1])
    return err_code, warn_code, state


def assert_controller_healthy(arm: Any) -> None:
    """Verify connection and healthy controller state without clearing faults."""
    if not bool(getattr(arm, "connected", False)):
        raise SafetyGateError("controller is not connected")
    err_code, warn_code, state = read_err_warn_state(arm)
    if err_code != 0 or warn_code != 0 or state == REPORT_STATE_STOPPING:
        raise SafetyGateError(
            f"controller unhealthy (err={err_code}, warn={warn_code}, state={state}); "
            "recover manually in UFACTORY Studio"
        )
    if state not in HEALTHY_STATES:
        raise SafetyGateError(f"unexpected controller state={state} (err={err_code}, warn={warn_code})")


def is_ft_sensor_enabled(arm: Any) -> bool:
    """Non-intrusively check cached controller F/T sensor enable state (avoids SERVO_R16B)."""
    raw_flag = getattr(arm, "ft_sensor_is_enable", None)
    if raw_flag is None:
        raw_flag = getattr(getattr(arm, "_arm", None), "ft_sensor_is_enable", False)
    return bool(raw_flag)


def read_ft_sensor_snapshot(arm: Any) -> dict[str, Any]:
    """Read F/T sensor enable state, identity, and controller load/zero config (read-only)."""
    inner = getattr(arm, "_arm", arm)
    enabled = bool(getattr(inner, "ft_sensor_is_enable", False))

    sn_res = inner.get_ft_sensor_sn()
    ver_res = inner.get_ft_sensor_version()
    mode_code, ft_mode = arm.get_ft_sensor_mode()
    err_code, ft_error = arm.get_ft_sensor_error()
    cfg_code, cfg_raw = arm.get_ft_sensor_config()

    if int(sn_res[0]) != 0 or int(ver_res[0]) != 0 or int(mode_code) != 0 or int(err_code) != 0:
        raise SafetyGateError(
            f"failed to query F/T sensor status: sn={sn_res}, ver={ver_res}, "
            f"mode={(mode_code, ft_mode)}, err={(err_code, ft_error)}"
        )

    cfg_dict: dict[str, Any] = {}
    if int(cfg_code) == 0 and isinstance(cfg_raw, (list, tuple)) and len(cfg_raw) >= 9:
        cfg_dict = {
            "ft_app_status": int(cfg_raw[0]),
            "ft_started": int(cfg_raw[1]),
            "ft_type": int(cfg_raw[2]),
            "ft_id": int(cfg_raw[3]),
            "ft_freq_hz": int(cfg_raw[4]),
            "ft_mass_kg": float(cfg_raw[5]),
            "ft_dir_bias": float(cfg_raw[6]),
            "ft_centroid_m": [float(v) for v in cfg_raw[7]],
            "ft_zero_wrench": [float(v) for v in cfg_raw[8]],
        }

    return {
        "enabled": enabled,
        "serial_number": str(sn_res[1] or "").strip().rstrip("\x00"),
        "firmware_version": str(ver_res[1] or "").strip().rstrip("\x00"),
        "mode": int(ft_mode),
        "error_code": ([int(v) for v in ft_error] if isinstance(ft_error, (list, tuple)) else int(ft_error)),
        "controller_ft_config": cfg_dict,
    }


def run_gate0_check(
    arm: Any,
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    *,
    expected_tcp_load: tuple[float, Sequence[float]] | None = None,
    require_ft_sensor: bool = False,
    forbid_ft_sensor: bool = False,
    max_tcp_offset_xyz_mm: float | None = None,
) -> HardwareSnapshot:
    """Gate 0: read-only identity, calibration binding, health, and payload/sensor verification."""
    assert_controller_healthy(arm)
    try:
        sn = get_robot_sn(arm)
    except CalibrationError as exc:
        raise SafetyGateError(str(exc)) from exc

    if sn != cfg.expected_sn or sn != calib.serial_number:
        raise SafetyGateError(
            f"Gate 0 SN mismatch: hw={sn!r}, cfg={cfg.expected_sn!r}, calib={calib.serial_number!r}"
        )
    if cfg.calibration_sha256 and calib.sha256 != cfg.calibration_sha256:
        raise SafetyGateError(
            f"Gate 0 calibration SHA-256 mismatch: {calib.sha256} != {cfg.calibration_sha256}"
        )
    axis = int(getattr(arm, "axis", cfg.dof) or cfg.dof)
    if axis != cfg.dof:
        raise SafetyGateError(f"Gate 0 DOF mismatch: hw={axis} != cfg={cfg.dof}")

    if bool(getattr(arm, "is_simulation_robot", False)):
        raise SafetyGateError("Gate 0: controller is already in simulation mode")

    load_raw = getattr(arm, "tcp_load", None)
    if not isinstance(load_raw, (list, tuple)) or len(load_raw) < 2:
        raise SafetyGateError(f"Gate 0 invalid tcp_load: {load_raw!r}")
    if expected_tcp_load is None:
        if abs(float(load_raw[0])) > 1e-6 or np.max(np.abs(np.asarray(load_raw[1], dtype=np.float64))) > 1e-4:
            raise SafetyGateError(f"Gate 0 bare-flange violated: tcp_load={load_raw!r}")
    else:
        exp_m, exp_com = expected_tcp_load
        com_diff = float(np.max(np.abs(np.asarray(load_raw[1], dtype=np.float64) - np.asarray(exp_com))))
        if abs(float(load_raw[0]) - float(exp_m)) > 0.02 or com_diff > 0.5:
            raise SafetyGateError(
                f"Gate 0 tcp_load mismatch: hw={load_raw!r} != expected={[float(exp_m), list(exp_com)]!r}"
            )

    if require_ft_sensor and forbid_ft_sensor:
        raise SafetyGateError("Gate 0 invalid configuration: require_ft_sensor and forbid_ft_sensor")
    if forbid_ft_sensor and is_ft_sensor_enabled(arm):
        raise SafetyGateError(
            "Gate 0: controller reports an enabled F/T sensor; "
            "disable/detach AI1500 before direct-payload capture"
        )
    if require_ft_sensor:
        ft_snap = read_ft_sensor_snapshot(arm)
        ft_err = ft_snap["error_code"]
        has_err = any(x != 0 for x in ft_err) if isinstance(ft_err, list) else int(ft_err) != 0
        if not ft_snap["enabled"] or has_err:
            raise SafetyGateError(f"Gate 0 F/T sensor unhealthy: enabled={ft_snap['enabled']}, err={ft_err}")

    grav = np.asarray(getattr(arm, "gravity_direction", [0.0, 0.0, -1.0]), dtype=np.float64)
    if grav.shape != (3,) or np.max(np.abs(grav - np.array([0.0, 0.0, -1.0]))) > 1e-4:
        raise SafetyGateError(f"Gate 0 gravity_direction must be [0, 0, -1], got {grav.tolist()}")

    code_ti, tau_or_i = arm.get_report_tau_or_i()
    if int(code_ti) != 0 or int(tau_or_i) != 0:
        raise SafetyGateError(
            f"Gate 0 report_tau_or_i must be 0 (torque Nm), got code={code_ti}, val={tau_or_i}"
        )

    code_q, angles = arm.get_servo_angle(is_radian=True)
    if int(code_q) != 0:
        raise SafetyGateError(f"Gate 0 get_servo_angle failed code={code_q}")
    q_init = np.asarray(angles[: cfg.dof], dtype=np.float64)
    tcp_offset = read_tcp_offset(arm).tolist()
    if max_tcp_offset_xyz_mm is not None:
        xyz_norm = float(np.linalg.norm(np.asarray(tcp_offset[:3], dtype=np.float64)))
        if xyz_norm > float(max_tcp_offset_xyz_mm):
            raise SafetyGateError(
                f"Gate 0 non-zero tcp_offset translation {tcp_offset[:3]} "
                f"(norm={xyz_norm:.2f} mm > {max_tcp_offset_xyz_mm:.2f} mm); clear residual tool tcp_offset"
            )

    temps_raw = getattr(arm, "temperatures", None)
    temps = [float(x) for x in temps_raw[: cfg.dof]] if temps_raw is not None else []
    import xarm

    return HardwareSnapshot(
        serial_number=sn,
        firmware=str(getattr(arm, "version", "unknown")),
        sdk_version=str(getattr(xarm, "__version__", getattr(arm, "version", "1.18.4"))),
        q_initial=q_init,
        tcp_load=[float(load_raw[0]), [float(x) for x in load_raw[1]]],
        tcp_offset=tcp_offset,
        gravity_direction=[float(x) for x in grav],
        report_tau_or_i=int(tau_or_i),
        is_simulation_robot=False,
        temperatures_c=temps,
    )


def _sample_linear_segment(q_a: np.ndarray, q_b: np.ndarray, speed_rad_s: float, dt_s: float) -> np.ndarray:
    dist = float(np.max(np.abs(q_b - q_a)))
    if dist < 1e-9:
        return q_a[None, :].copy()
    dur = dist / max(speed_rad_s, 1e-3)
    steps = max(2, int(math.ceil(dur / dt_s)) + 1)
    alphas = np.linspace(0.0, 1.0, steps)[:, None]
    return (1.0 - alphas) * q_a[None, :] + alphas * q_b[None, :]


def run_gate1_preflight(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    plan: StaticPosePlan | SweepPlan | DynamicTrajectoryPlan,
    *,
    q_initial: Sequence[float] | None = None,
    dt_s: float = 0.004,
    tool_envelope: ToolEnvelopeSpec | None = None,
    rest_pose_q: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Gate 1: offline dense preflight across initial transition, full trajectory, and rest pose return."""
    env = ArmKinematicEnv(cfg, calib, tool_envelope=tool_envelope)
    rest_q = (
        np.asarray(rest_pose_q, dtype=np.float64).reshape(cfg.dof)
        if rest_pose_q is not None
        else np.zeros(cfg.dof, dtype=np.float64)
    )
    q0 = np.asarray(q_initial, dtype=np.float64).reshape(cfg.dof) if q_initial is not None else rest_q.copy()
    chunks: list[np.ndarray] = []

    q_dyn_rne: np.ndarray | None = None
    qd_dyn_rne: np.ndarray | None = None
    qdd_dyn_rne: np.ndarray | None = None

    if isinstance(plan, StaticPosePlan):
        if plan.move_speed_rad_s > MAX_STATIC_SWEEP_SPEED_RAD_S + 1e-9:
            raise SafetyGateError(f"S-regime speed {plan.move_speed_rad_s:.4f} exceeds 40 deg/s ceiling")
        cur = q0
        for _, target in plan.poses:
            chunks.append(_sample_linear_segment(cur, target, plan.move_speed_rad_s, dt_s))
            cur = target
        chunks.append(_sample_linear_segment(cur, rest_q, plan.move_speed_rad_s, dt_s))
        max_vel_limit = MAX_STATIC_SWEEP_SPEED_RAD_S
        max_acc_limit = 5.0
        max_jerk_limit = cfg.jerk_limit_rad_s3
    elif isinstance(plan, SweepPlan):
        if plan.transition_speed_rad_s > MAX_STATIC_SWEEP_SPEED_RAD_S + 1e-9:
            raise SafetyGateError("Q-regime transition speed exceeds 40 deg/s ceiling")
        cur = q0
        for pair in plan.pairs:
            if pair.speed_rad_s > MAX_STATIC_SWEEP_SPEED_RAD_S + 1e-9:
                raise SafetyGateError(f"Q-regime pair {pair.name} exceeds 40 deg/s ceiling")
            chunks.append(_sample_linear_segment(cur, pair.q_low, plan.transition_speed_rad_s, dt_s))
            chunks.append(_sample_linear_segment(pair.q_low, pair.q_high, pair.speed_rad_s, dt_s))
            chunks.append(_sample_linear_segment(pair.q_high, pair.q_low, pair.speed_rad_s, dt_s))
            cur = pair.q_low
        chunks.append(_sample_linear_segment(cur, rest_q, plan.transition_speed_rad_s, dt_s))
        max_vel_limit = MAX_STATIC_SWEEP_SPEED_RAD_S
        max_acc_limit = 5.0
        max_jerk_limit = cfg.jerk_limit_rad_s3
    else:
        tier = cfg.speed_tiers[plan.speed_tier]
        chunks.append(_sample_linear_segment(q0, plan.q_start, MAX_STATIC_SWEEP_SPEED_RAD_S, dt_s))
        _, q_dyn, qd_dyn, qdd_dyn, _ = plan.sample_stream(dt_s)
        q_dyn_rne, qd_dyn_rne, qdd_dyn_rne = q_dyn, qd_dyn, qdd_dyn
        max_vel_obs = float(np.max(np.abs(qd_dyn)))
        max_acc_obs = float(np.max(np.abs(qdd_dyn)))
        qddd_dyn = np.diff(qdd_dyn, axis=0) / dt_s
        max_jerk_obs = float(np.max(np.abs(qddd_dyn))) if len(qddd_dyn) else 0.0
        if max_vel_obs > tier.max_vel_rad_s + 0.05:
            raise SafetyGateError(f"Gate 1 vel {max_vel_obs:.3f} > tier {tier.max_vel_rad_s:.3f}")
        if max_acc_obs > tier.max_acc_rad_s2 + 0.15:
            raise SafetyGateError(f"Gate 1 acc {max_acc_obs:.3f} > tier {tier.max_acc_rad_s2:.3f}")
        if max_jerk_obs > cfg.jerk_limit_rad_s3 + 1.0:
            raise SafetyGateError(f"Gate 1 jerk {max_jerk_obs:.3f} > limit {cfg.jerk_limit_rad_s3:.3f}")
        max_tcp_obs = env.max_tcp_speed(q_dyn, qd_dyn)
        if max_tcp_obs > cfg.max_tcp_speed_m_s + 0.02:
            raise SafetyGateError(
                f"Gate 1 TCP speed {max_tcp_obs:.3f} m/s > limit {cfg.max_tcp_speed_m_s:.3f} m/s"
            )
        chunks.append(q_dyn)
        chunks.append(_sample_linear_segment(plan.q_end, rest_q, MAX_STATIC_SWEEP_SPEED_RAD_S, dt_s))
        max_vel_limit = tier.max_vel_rad_s
        max_acc_limit = tier.max_acc_rad_s2
        max_jerk_limit = cfg.jerk_limit_rad_s3

    stream = np.vstack(chunks)
    min_self = float("inf")
    min_floor = float("inf")
    min_z = float("inf")

    for idx, q in enumerate(stream):
        res = env.evaluate_pose(q, limit_margin_rad=0.01)
        if not res["ok"]:
            raise SafetyGateError(f"Gate 1 sample {idx}/{len(stream)} failed: {res['reason']}")
        min_self = min(min_self, res["min_self_distance_m"])
        min_floor = min(min_floor, res["min_floor_distance_m"])
        min_z = min(min_z, res["min_link_z_m"])

    report: dict[str, Any] = {
        "passed": True,
        "samples_checked": int(len(stream)),
        "dt_s": dt_s,
        "min_self_distance_m": min_self,
        "min_floor_distance_m": min_floor,
        "min_link_z_m": min_z,
        "max_vel_limit_rad_s": max_vel_limit,
        "max_acc_limit_rad_s2": max_acc_limit,
        "max_jerk_limit_rad_s3": max_jerk_limit,
        "program_sha256": plan.program_sha256,
    }

    if (
        tool_envelope is not None
        and tool_envelope.mount_mode == "direct_flange"
        and tool_envelope.total_mass_kg > 0.0
    ):
        stride = max(1, int(round(0.02 / max(dt_s, 1e-4))))
        rne_stat = env.max_rne_torque_utilization(stream[::stride])
        best_rne = rne_stat
        if q_dyn_rne is not None and qd_dyn_rne is not None and qdd_dyn_rne is not None:
            rne_dyn = env.max_rne_torque_utilization(
                q_dyn_rne[::stride], qd_dyn_rne[::stride], qdd_dyn_rne[::stride]
            )
            if rne_dyn["max_utilization"] > best_rne["max_utilization"]:
                best_rne = rne_dyn
        report["peak_rne_torque_utilization"] = float(best_rne["max_utilization"])
        report["peak_rne_joint"] = int(best_rne["worst_joint"])
        report["peak_rne_torque_nm"] = float(best_rne["peak_torque_nm"])
        if float(best_rne["max_utilization"]) > tool_envelope.max_rne_torque_utilization:
            raise SafetyGateError(
                f"Gate 1 RNE torque utilization {best_rne['max_utilization'] * 100:.1f}% "
                f"(J{best_rne['worst_joint']}={best_rne['peak_torque_nm']:.2f} Nm) exceeds limit "
                f"{tool_envelope.max_rne_torque_utilization * 100:.1f}%"
            )

    return report


def _wait_for_simulation_flag(arm: Any, target: bool, timeout_s: float = 4.0) -> None:
    deadline = time.monotonic() + timeout_s
    while bool(getattr(arm, "is_simulation_robot", False)) != bool(target):
        if time.monotonic() >= deadline:
            emergency_stop(arm)
            raise SafetyGateError(f"is_simulation_robot did not switch to {target} within {timeout_s}s")
        time.sleep(0.05)


def switch_controller_mode(arm: Any, mode: int, *, timeout_s: float = 3.0) -> None:
    """Switch controller mode and enable motion state, failing closed on error."""
    err0, warn0, st0 = read_err_warn_state(arm)
    if err0 != 0 or warn0 != 0:
        emergency_stop(arm)
        raise SafetyGateError(
            f"refusing mode switch with active fault (err={err0}, warn={warn0}, state={st0})"
        )
    for label, op, wait_s in (
        ("motion_enable", lambda: arm.motion_enable(enable=True), 0.10),
        (f"set_mode({mode})", lambda: arm.set_mode(mode), 0.15),
        ("set_state(0)", lambda: arm.set_state(0), 0.25),
    ):
        code = int(op())
        if code != 0:
            emergency_stop(arm)
            raise SafetyGateError(f"{label} failed with SDK code={code}")
        time.sleep(wait_s)
    _wait_mode_state(arm, mode=mode, timeout_s=timeout_s)


def prime_servo_angle_j(
    arm: Any,
    angles: Sequence[float],
    *,
    retries: int = 10,
    retry_s: float = 0.02,
) -> None:
    """Send initial ``set_servo_angle_j`` until Mode 1 accepts the stream."""
    last_code = -1
    q_list = [float(x) for x in angles]
    for _ in range(retries):
        last_code = int(arm.set_servo_angle_j(angles=q_list, speed=0, mvacc=0, mvtime=0, is_radian=True))
        if last_code == 0:
            return
        time.sleep(retry_s)
    emergency_stop(arm)
    raise SafetyGateError(f"prime set_servo_angle_j failed after {retries} retries (code={last_code})")


def _wait_mode_state(arm: Any, *, mode: int, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    retried_state0 = False
    while time.monotonic() < deadline:
        err, warn, st = read_err_warn_state(arm)
        if err != 0 or warn != 0:
            emergency_stop(arm)
            raise SafetyGateError(
                f"controller fault while entering mode={mode} (err={err}, warn={warn}, state={st})"
            )
        if st == REPORT_STATE_STOPPING:
            if not retried_state0:
                retried_state0 = True
                arm.set_state(0)
                time.sleep(0.15)
                continue
            emergency_stop(arm)
            raise SafetyGateError(
                f"controller remained in STOP while entering mode={mode} (err={err}, warn={warn}, state={st})"
            )
        if int(getattr(arm, "mode", -1)) == mode and st in HEALTHY_STATES:
            return
        time.sleep(0.05)
    raise SafetyGateError(f"timeout waiting for mode={mode}")


def run_gate2_sdk_sim(
    arm: Any,
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    plan: StaticPosePlan | SweepPlan | DynamicTrajectoryPlan,
    *,
    preflight_report: dict[str, Any],
    expected_tcp_load: tuple[float, Sequence[float]] | None = None,
    require_ft_sensor: bool = False,
    forbid_ft_sensor: bool = False,
    max_tcp_offset_xyz_mm: float | None = None,
) -> dict[str, Any]:
    """Gate 2: execute full or representative trajectory inside controller simulation (sdk-sim)."""
    if not preflight_report.get("passed"):
        raise SafetyGateError("Gate 2 refused: Gate 1 preflight did not pass")
    snap = run_gate0_check(
        arm,
        cfg,
        calib,
        expected_tcp_load=expected_tcp_load,
        require_ft_sensor=require_ft_sensor,
        forbid_ft_sensor=forbid_ft_sensor,
        max_tcp_offset_xyz_mm=max_tcp_offset_xyz_mm,
    )
    q_phys_before = snap.q_initial.copy()

    def _check_code(label: str, code: int) -> None:
        if int(code) != 0:
            emergency_stop(arm)
            raise SafetyGateError(f"Gate 2 {label} failed with SDK code={code}")

    sim_active = False
    try:
        switch_controller_mode(arm, 0)
        _check_code("set_simulation_robot(True)", arm.set_simulation_robot(True))
        sim_active = True
        _wait_for_simulation_flag(arm, True)
        _check_code("set_self_collision_detection(True)", arm.set_self_collision_detection(True))
        _check_code("set_mode(0)", arm.set_mode(0))
        time.sleep(0.05)
        _check_code("set_state(0)", arm.set_state(0))
        time.sleep(0.05)

        steps_executed = 0
        if isinstance(plan, StaticPosePlan):
            for name, q in plan.poses:
                _check_code(
                    f"sim move S({name})",
                    arm.set_servo_angle(
                        angle=q.tolist(), speed=plan.move_speed_rad_s, mvacc=2.0, wait=True, is_radian=True
                    ),
                )
                assert_controller_healthy(arm)
                steps_executed += 1
        elif isinstance(plan, SweepPlan):
            for pair in plan.pairs:
                for label, q_target in (("low", pair.q_low), ("high", pair.q_high), ("back", pair.q_low)):
                    _check_code(
                        f"sim sweep {pair.name}:{label}",
                        arm.set_servo_angle(
                            angle=q_target.tolist(),
                            speed=plan.transition_speed_rad_s,
                            mvacc=2.0,
                            wait=True,
                            is_radian=True,
                        ),
                    )
                    assert_controller_healthy(arm)
                    steps_executed += 1
        else:
            # Preposition in Mode 0, then replay Mode 1 stream in controller simulation
            _check_code(
                "sim preposition",
                arm.set_servo_angle(
                    angle=plan.q_start.tolist(),
                    speed=MAX_STATIC_SWEEP_SPEED_RAD_S,
                    mvacc=2.0,
                    wait=True,
                    is_radian=True,
                ),
            )
            switch_controller_mode(arm, 1)
            prime_servo_angle_j(arm, plan.q_start.tolist())

            dt = plan.dt_s
            sim_dur = plan.fourier.period_s if plan.fourier is not None else plan.total_duration_s
            n_steps = int(round(sim_dur / dt))
            t0 = time.perf_counter()
            for step_i in range(n_steps + 1):
                t_eval = min(sim_dur, step_i * dt)
                q_cmd, _, _, _ = plan.evaluate(t_eval)
                code = arm.set_servo_angle_j(
                    angles=q_cmd.tolist(), speed=0, mvacc=0, mvtime=0, is_radian=True
                )
                if int(code) != 0:
                    emergency_stop(arm)
                    raise SafetyGateError(
                        f"Gate 2 sdk-sim set_servo_angle_j failed code={code} at step={step_i}"
                    )
                if (
                    int(getattr(arm, "error_code", 0) or 0) != 0
                    or int(getattr(arm, "warn_code", 0) or 0) != 0
                ):
                    emergency_stop(arm)
                    raise SafetyGateError(
                        f"Gate 2 sdk-sim fault err={arm.error_code} warn={arm.warn_code} at step={step_i}"
                    )
                steps_executed += 1
                t_target = t0 + (step_i + 1) * dt
                rem = t_target - time.perf_counter()
                if rem > 0.0005:
                    time.sleep(rem - 0.0003)
                while time.perf_counter() < t_target:
                    pass

            switch_controller_mode(arm, 0)

        # Return virtual robot to physical pre-sim pose before exiting simulation
        _check_code(
            "sim return to physical q_before",
            arm.set_servo_angle(
                angle=q_phys_before.tolist(),
                speed=MAX_STATIC_SWEEP_SPEED_RAD_S,
                mvacc=2.0,
                wait=True,
                is_radian=True,
            ),
        )
    finally:
        if sim_active:
            cleanup_errors: list[str] = []
            try:
                c_p = int(arm.set_state(REPORT_STATE_PAUSED))
                if c_p != 0:
                    cleanup_errors.append(f"set_state(3)={c_p}")
                c_d = int(arm.set_simulation_robot(False))
                if c_d != 0:
                    cleanup_errors.append(f"set_simulation_robot(False)={c_d}")
                _wait_for_simulation_flag(arm, False)
                time.sleep(0.15)
                arm.motion_enable(enable=True)
                time.sleep(0.05)
                arm.set_mode(0)
                time.sleep(0.10)
                arm.set_state(0)
                time.sleep(0.15)
            except Exception as exc:
                cleanup_errors.append(str(exc))
            if cleanup_errors:
                emergency_stop(arm)
                raise SafetyGateError("Gate 2 cleanup failed: " + "; ".join(cleanup_errors))

    time.sleep(0.3)
    assert_controller_healthy(arm)
    code_after, angles_after = arm.get_servo_angle(is_radian=True)
    if int(code_after) != 0:
        raise SafetyGateError(f"Gate 2 failed to read post-sim physical joints: code={code_after}")
    q_phys_after = np.asarray(angles_after[: cfg.dof], dtype=np.float64)
    drift = float(np.max(np.abs(q_phys_after - q_phys_before)))
    if drift > 1e-3:
        raise SafetyGateError(f"Gate 2 physical joint drift {drift:.6f} rad > 0.001 rad")

    return {
        "passed": True,
        "serial_number": snap.serial_number,
        "steps_executed": steps_executed,
        "physical_joint_drift_rad": drift,
        "program_sha256": plan.program_sha256,
    }


def has_passed_dataset(
    cfg: RobotConfig,
    regime: str,
    speed_tier: str,
    *,
    datasets_root=None,
    regime_root: Path | None = None,
    payload_id: str = "0kg",
) -> bool:
    """Return True when at least one QA-PASS dataset exists for ``(robot, payload, regime, speed_tier)``."""
    import json

    base_root = Path(datasets_root) if datasets_root is not None else DATASETS_ROOT
    if regime_root is not None:
        roots = [regime_root]
    else:
        roots = [base_root / f"{cfg.name}_{cfg.expected_sn}" / str(payload_id) / regime]
        if str(payload_id) == "0kg":
            roots.append(base_root / f"{cfg.name}_{cfg.expected_sn}" / regime)

    for root in roots:
        if not root.is_dir():
            continue
        for run_dir in root.iterdir():
            mpath = run_dir / "manifest.json"
            if not mpath.is_file():
                continue
            try:
                meta = json.loads(mpath.read_text(encoding="utf-8"))
            except Exception:
                continue
            if meta.get("qa_status") == "PASS" and meta.get("speed_tier") == speed_tier:
                return True
    return False


def authorize_real_motion(
    arm: Any,
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    plan: StaticPosePlan | SweepPlan | DynamicTrajectoryPlan,
    *,
    confirm_real: bool,
    preflight_report: dict[str, Any],
    sdk_sim_report: dict[str, Any],
    require_tier_progression: bool = True,
    datasets_root=None,
    regime_root: Path | None = None,
    payload_id: str = "0kg",
    expected_tcp_load: tuple[float, Sequence[float]] | None = None,
    require_ft_sensor: bool = False,
    forbid_ft_sensor: bool = False,
    max_tcp_offset_xyz_mm: float | None = None,
) -> MotionApproval:
    """Gate 3: issue unforgeable MotionApproval only after Gate 0-2 and --confirm-real."""
    if not confirm_real:
        raise SafetyGateError("Gate 3 refused: --confirm-real flag is required for physical robot motion")
    if not preflight_report.get("passed"):
        raise SafetyGateError("Gate 3 refused: Gate 1 preflight failed")
    if not sdk_sim_report.get("passed"):
        raise SafetyGateError("Gate 3 refused: Gate 2 sdk-sim failed")
    if (
        preflight_report.get("program_sha256") != plan.program_sha256
        or sdk_sim_report.get("program_sha256") != plan.program_sha256
    ):
        raise SafetyGateError("Gate 3 refused: program_sha256 mismatch across gates")

    tier = getattr(plan, "speed_tier", "static_or_sweep")
    if require_tier_progression and isinstance(plan, DynamicTrajectoryPlan):
        prior = {"med": "low", "high": "med"}.get(tier)
        if prior is not None and not has_passed_dataset(
            cfg,
            plan.regime,
            prior,
            datasets_root=datasets_root,
            regime_root=regime_root,
            payload_id=payload_id,
        ):
            raise SafetyGateError(
                f"Gate 3 refused: {plan.regime} tier={tier!r} requires a QA-PASS {prior!r} dataset first"
            )

    snap = run_gate0_check(
        arm,
        cfg,
        calib,
        expected_tcp_load=expected_tcp_load,
        require_ft_sensor=require_ft_sensor,
        forbid_ft_sensor=forbid_ft_sensor,
        max_tcp_offset_xyz_mm=max_tcp_offset_xyz_mm,
    )
    return MotionApproval(
        robot=cfg.name,
        serial_number=snap.serial_number,
        calibration_sha256=calib.sha256,
        program_sha256=plan.program_sha256,
        regime=plan.regime,
        speed_tier=tier,
        issued_at_unix_s=time.time(),
        _issuer=_ISSUER,
    )
