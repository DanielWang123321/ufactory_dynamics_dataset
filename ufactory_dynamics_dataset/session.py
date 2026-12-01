"""Controlled hardware acquisition sessions (Mode 0 static/sweep, Mode 1 dynamic, and firmware probe)."""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import KinematicsCalibration, ToolEnvelopeSpec, read_tcp_offset
from .cleaning import align_cmd_stream, clean_and_differentiate
from .config import (
    CONFIGS_ROOT,
    DATASETS_FT_ROOT,
    DATASETS_ROOT,
    REPO_ROOT,
    STAGING_FT_ROOT,
    STAGING_ROOT,
    RobotConfig,
)
from .qa import evaluate_dataset_qa, promote_staging_to_datasets
from .rt30000 import RT30000Recorder, packets_to_arrays
from .safety import (
    MotionApproval,
    SafetyGateError,
    assert_controller_healthy,
    authorize_real_motion,
    emergency_stop,
    is_ft_sensor_enabled,
    prime_servo_angle_j,
    read_err_warn_state,
    read_ft_sensor_snapshot,
    run_gate0_check,
    run_gate1_preflight,
    run_gate2_sdk_sim,
    switch_controller_mode,
)
from .schema import (
    DatasetManifest,
    LoadedDataset,
    build_columns_dict,
    build_datasets_index,
    make_run_id,
    save_dataset,
)
from .trajectories import (
    MAX_STATIC_SWEEP_SPEED_RAD_S,
    DynamicTrajectoryPlan,
    StaticPosePlan,
    SweepPlan,
)

FIRMWARE_SEMANTICS_PATH = CONFIGS_ROOT / "firmware_semantics.json"
FT_FIRMWARE_SEMANTICS_PATH = CONFIGS_ROOT / "ft_firmware_semantics.json"


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or None
    except Exception:
        return None


def _connect_arm(ip: str) -> Any:
    from xarm.wrapper import XArmAPI

    arm = XArmAPI(ip, is_radian=True)
    time.sleep(0.35)
    if not getattr(arm, "connected", False):
        raise ConnectionError(f"failed to connect XArmAPI at {ip}")
    return arm


def _rearm_if_clean_stop(arm: Any, *, confirm_real: bool) -> None:
    """Enable clean fault-free controller into ready Mode 0 state without ever clearing faults."""
    if not confirm_real:
        return
    err0, warn0, st0 = read_err_warn_state(arm)
    if err0 == 0 and warn0 == 0 and st0 in (3, 4, 5) and not bool(getattr(arm, "is_simulation_robot", False)):
        switch_controller_mode(arm, 0)


def _read_temperatures(arm: Any, dof: int) -> list[float]:
    temps = getattr(arm, "temperatures", None)
    if temps is None:
        return []
    return [float(x) for x in temps[:dof]]


def _move_mode0(
    arm: Any,
    q: Sequence[float],
    *,
    speed_rad_s: float,
    acc_rad_s2: float,
    recorder: RT30000Recorder | None = None,
) -> None:
    assert_controller_healthy(arm)
    code = int(
        arm.set_servo_angle(
            angle=[float(x) for x in q],
            speed=float(speed_rad_s),
            mvacc=float(acc_rad_s2),
            mvtime=0,
            wait=True,
            is_radian=True,
        )
    )
    if code != 0:
        emergency_stop(arm)
        raise RuntimeError(f"set_servo_angle failed code={code}")
    assert_controller_healthy(arm)
    if recorder is not None:
        recorder.check_healthy()


def _move_to_rest_pose(
    arm: Any,
    dof: int,
    target_q: Sequence[float],
    *,
    speed_rad_s: float | None = None,
) -> float:
    q_arr = np.asarray(target_q, dtype=np.float64).reshape(dof)
    spd = (
        float(speed_rad_s)
        if speed_rad_s is not None
        else min(math.radians(35.0), MAX_STATIC_SWEEP_SPEED_RAD_S)
    )
    switch_controller_mode(arm, 0)
    _move_mode0(arm, q_arr.tolist(), speed_rad_s=spd, acc_rad_s2=1.8)
    time.sleep(0.5)
    assert_controller_healthy(arm)
    code, angles = arm.get_servo_angle(is_radian=True)
    if int(code) != 0:
        raise RuntimeError(f"post-rest get_servo_angle failed code={code}")
    return float(np.max(np.abs(np.asarray(angles[:dof], dtype=np.float64) - q_arr)))


def _return_home(arm: Any, dof: int) -> float:
    return _move_to_rest_pose(arm, dof, [0.0] * dof)


def _load_firmware_notes(path: Path = FIRMWARE_SEMANTICS_PATH) -> dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"probed": False}


def _finalize_and_promote(
    cfg: RobotConfig,
    snap_dict: dict[str, Any],
    plan: StaticPosePlan | SweepPlan | DynamicTrajectoryPlan,
    calib: KinematicsCalibration,
    raw_arrays: dict[str, np.ndarray],
    *,
    run_id: str,
    speed_tier: str,
    temp_start: list[float],
    temp_end: list[float],
    write_npz: bool,
    max_csv_bytes: int = 9_500_000,
    target_hz: int = 250,
    staging_dir: Path | None = None,
    dest_dir: Path | None = None,
    ft_sensor_info: dict[str, Any] | None = None,
    payload_config: dict[str, Any] | None = None,
    payload_spec: ToolEnvelopeSpec | None = None,
    firmware_notes: dict[str, Any] | None = None,
) -> tuple[bool, Path]:
    cleaned = clean_and_differentiate(raw_arrays)
    cleaned["run_id"] = run_id  # passed temporarily for summary
    passed, summary, sampling_stats = evaluate_dataset_qa(
        cfg,
        plan.regime,
        cleaned,
        target_hz=target_hz,
        calib=calib,
        payload_spec=payload_spec,
    )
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
        cmd_q=cleaned.get("cmd_q"),
        cmd_qd=cleaned.get("cmd_qd"),
        cmd_qdd=cleaned.get("cmd_qdd"),
        ft_raw_force=cleaned.get("ft_raw_force"),
        ft_ext_force=cleaned.get("ft_ext_force"),
    )
    manifest = DatasetManifest(
        schema_version="1.0",
        robot_key=cfg.variant_key,
        robot_name=cfg.name,
        dof=cfg.dof,
        serial_number=cfg.expected_sn,
        firmware=snap_dict["firmware"],
        sdk_version=snap_dict["sdk_version"],
        calibration_path=str(cfg.calibration_file.relative_to(REPO_ROOT)),
        calibration_sha256=calib.sha256,
        controller_config=snap_dict["controller_config"],
        thermal_snapshot={"temp_start_c": temp_start, "temp_end_c": temp_end},
        regime=plan.regime,
        run_id=run_id,
        speed_tier=speed_tier,
        recipe_path=plan.recipe_path,
        program_sha256=plan.program_sha256,
        sampling_stats=sampling_stats,
        firmware_notes=firmware_notes if firmware_notes is not None else _load_firmware_notes(),
        qa_status=summary.qa_status,
        qa_checks=summary.qa_checks,
        git_sha=_git_sha(),
        ft_sensor_info=ft_sensor_info,
        payload_config=payload_config,
    )
    out_staging = (
        staging_dir
        if staging_dir is not None
        else STAGING_ROOT / f"{cfg.name}_{cfg.expected_sn}" / "0kg" / plan.regime / run_id
    )
    save_dataset(out_staging, manifest, summary, cols, write_npz=write_npz, max_csv_bytes=max_csv_bytes)
    if passed:
        dest = dest_dir if dest_dir is not None else cfg.payload_dataset_root("0kg") / plan.regime / run_id
        final_dir = promote_staging_to_datasets(out_staging, dest)
        return True, final_dir
    return False, out_staging


def _execute_plan_with_recorder(
    arm: Any,
    cfg: RobotConfig,
    plan: StaticPosePlan | SweepPlan | DynamicTrajectoryPlan,
    rec: RT30000Recorder,
) -> tuple[list[tuple[int, np.ndarray, np.ndarray, np.ndarray]], str, bool]:
    cmd_log: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    if isinstance(plan, StaticPosePlan):
        for pose_name, q in plan.poses:
            _move_mode0(
                arm,
                q,
                speed_rad_s=plan.move_speed_rad_s,
                acc_rad_s2=plan.move_acc_rad_s2,
                recorder=rec,
            )
            time.sleep(plan.hold_wait_s)
            rec.set_segment(pose_name)
            time.sleep(plan.sample_duration_s)
            rec.set_segment(None)
        speed_tier = "static_24poses" if plan.regime.startswith("ft_") else "static_le40deg"
        write_npz = False
    elif isinstance(plan, SweepPlan):
        for pair in plan.pairs:
            _move_mode0(
                arm, pair.q_low, speed_rad_s=plan.transition_speed_rad_s, acc_rad_s2=2.0, recorder=rec
            )
            time.sleep(0.5)
            rec.set_segment(f"{pair.name}_fwd")
            _move_mode0(
                arm,
                pair.q_high,
                speed_rad_s=pair.speed_rad_s,
                acc_rad_s2=pair.acc_rad_s2,
                recorder=rec,
            )
            rec.set_segment(None)
            time.sleep(0.5)
            rec.set_segment(f"{pair.name}_rev")
            _move_mode0(
                arm,
                pair.q_low,
                speed_rad_s=pair.speed_rad_s,
                acc_rad_s2=pair.acc_rad_s2,
                recorder=rec,
            )
            rec.set_segment(None)
        speed_tier = "quasistatic_2_5_10deg"
        write_npz = False
    else:
        _move_mode0(arm, plan.q_start, speed_rad_s=MAX_STATIC_SWEEP_SPEED_RAD_S, acc_rad_s2=2.0, recorder=rec)
        time.sleep(1.0)
        latest = rec.latest()
        if latest is None or float(np.max(np.abs(latest.actual_q[: cfg.dof] - plan.q_start))) > 0.005:
            raise SafetyGateError("pre-dynamic start pose settle error > 0.005 rad")

        switch_controller_mode(arm, 1)
        prime_servo_angle_j(arm, plan.q_start.tolist())

        dt = plan.dt_s
        n_steps = int(round(plan.total_duration_s / dt))
        t0 = time.perf_counter()
        cur_seg: str | None = None
        for step_i in range(n_steps + 1):
            t_eval = min(plan.total_duration_s, step_i * dt)
            q_cmd, qd_cmd, qdd_cmd, seg_name = plan.evaluate(t_eval)
            if seg_name != cur_seg:
                rec.set_segment(seg_name)
                cur_seg = seg_name
            send_ns = time.monotonic_ns()
            code = int(
                arm.set_servo_angle_j(angles=q_cmd.tolist(), speed=0, mvacc=0, mvtime=0, is_radian=True)
            )
            err, warn, st = (
                int(getattr(arm, "error_code", 0) or 0),
                int(getattr(arm, "warn_code", 0) or 0),
                int(getattr(arm, "state", 1) or 1),
            )
            if code != 0 or err != 0 or warn != 0 or st == 4:
                rec.set_segment(None)
                emergency_stop(arm)
                raise RuntimeError(
                    f"Mode 1 stream aborted at step={step_i}: code={code}, err={err}, warn={warn}, state={st}"
                )
            rec.check_healthy()
            cmd_log.append((send_ns, q_cmd, qd_cmd, qdd_cmd))

            t_target = t0 + (step_i + 1) * dt
            rem = t_target - time.perf_counter()
            if rem > 0.0005:
                time.sleep(rem - 0.0003)
            while time.perf_counter() < t_target:
                pass

        rec.set_segment(None)
        time.sleep(0.15)
        switch_controller_mode(arm, 0)
        speed_tier = plan.speed_tier
        write_npz = True
    return cmd_log, speed_tier, write_npz


def run_acquisition_pipeline(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    plan: StaticPosePlan | SweepPlan | DynamicTrajectoryPlan,
    *,
    ip: str | None = None,
    confirm_real: bool = False,
    dry_run: bool = False,
    require_tier_progression: bool = True,
) -> dict[str, Any]:
    """Execute Gate 0 -> Gate 1 -> Gate 2 (sdk-sim) -> Gate 3 -> real capture -> Gate 4 QA."""
    target_ip = ip or cfg.default_ip
    if dry_run:
        pre = run_gate1_preflight(cfg, calib, plan)
        return {"dry_run": True, "preflight": pre, "qa_passed": None}

    arm = _connect_arm(target_ip)
    try:
        _rearm_if_clean_stop(arm, confirm_real=confirm_real)
        snap = run_gate0_check(arm, cfg, calib)
        pre = run_gate1_preflight(cfg, calib, plan, q_initial=snap.q_initial)
        sim_rep = run_gate2_sdk_sim(arm, cfg, calib, plan, preflight_report=pre)
        approval: MotionApproval = authorize_real_motion(
            arm,
            cfg,
            calib,
            plan,
            confirm_real=confirm_real,
            preflight_report=pre,
            sdk_sim_report=sim_rep,
            require_tier_progression=require_tier_progression,
        )

        # Gate 3 approved; begin physical execution with TCP 30000 recorder
        temp_start = _read_temperatures(arm, cfg.dof)
        snap_dict = {
            "firmware": snap.firmware,
            "sdk_version": snap.sdk_version,
            "controller_config": {
                "tcp_load": snap.tcp_load,
                "tcp_offset": snap.tcp_offset,
                "gravity_direction": snap.gravity_direction,
                "report_tau_or_i": snap.report_tau_or_i,
                "is_simulation_robot": False,
            },
        }
        switch_controller_mode(arm, 0)

        with RT30000Recorder(target_ip) as rec:
            cmd_log, speed_tier, write_npz = _execute_plan_with_recorder(arm, cfg, plan, rec)
            records = rec.drain_records()

        home_err = _return_home(arm, cfg.dof)
        temp_end = _read_temperatures(arm, cfg.dof)
        raw_arrays = packets_to_arrays(records, dof=cfg.dof)
        if cmd_log:
            cmd_q, cmd_qd, cmd_qdd = align_cmd_stream(raw_arrays["host_mono_ns"], cmd_log, dof=cfg.dof)
            raw_arrays["cmd_q"] = cmd_q
            raw_arrays["cmd_qd"] = cmd_qd
            raw_arrays["cmd_qdd"] = cmd_qdd

        run_id = make_run_id(speed_tier if isinstance(plan, DynamicTrajectoryPlan) else plan.regime)
        qa_passed, out_dir = _finalize_and_promote(
            cfg,
            snap_dict,
            plan,
            calib,
            raw_arrays,
            run_id=run_id,
            speed_tier=speed_tier,
            temp_start=temp_start,
            temp_end=temp_end,
            write_npz=write_npz,
        )
        err_f, warn_f, st_f = read_err_warn_state(arm)
        return {
            "approval_program_sha256": approval.program_sha256,
            "preflight": pre,
            "sdk_sim": sim_rep,
            "qa_passed": qa_passed,
            "dataset_dir": str(out_dir),
            "home_err_rad": home_err,
            "final_state": {
                "err": err_f,
                "warn": warn_f,
                "state": st_f,
                "sim": bool(arm.is_simulation_robot),
            },
        }
    finally:
        arm.disconnect()


def _xcorr_lag_ms(sig_ref: np.ndarray, sig_cmp: np.ndarray, dt_ms: float) -> float:
    """Lag (ms) maximizing cross-correlation; positive means ``sig_cmp`` lags ``sig_ref``."""
    a = sig_ref - np.mean(sig_ref)
    b = sig_cmp - np.mean(sig_cmp)
    if float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return 0.0
    corr = np.correlate(b, a, mode="full")
    lags = np.arange(-len(a) + 1, len(a))
    best_lag = int(lags[int(np.argmax(corr))])
    return float(best_lag * dt_ms)


def run_firmware_semantics_probe(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    *,
    ip: str | None = None,
    confirm_real: bool = False,
) -> dict[str, Any]:
    """Run gentle ±8 deg Mode 0 + Mode 1 probe on one robot to calibrate firmware semantics."""
    from .trajectories import QuinticSegment

    target_ip = ip or cfg.default_ip
    center = np.asarray(cfg.center_q_rad, dtype=np.float64)
    delta = np.zeros(cfg.dof, dtype=np.float64)
    delta[1] = math.radians(8.0)
    delta[2] = -math.radians(8.0)

    seg_fwd = QuinticSegment("probe_m1_fwd", center, center + delta, 1.5, 0.2)
    seg_rev = QuinticSegment("probe_m1_rev", center + delta, center, 1.5, 0.2)
    plan_m1 = DynamicTrajectoryPlan(
        regime="probe_motion",
        robot=cfg.name,
        speed_tier="low",
        total_duration_s=seg_fwd.total_duration_s + seg_rev.total_duration_s,
        dt_s=0.004,
        q_start=center.copy(),
        q_end=center.copy(),
        program_sha256="probe_motion_v1",
        recipe_path="configs/robots.yaml",
        quintic_segments=(seg_fwd, seg_rev),
    )

    arm = _connect_arm(target_ip)
    try:
        _rearm_if_clean_stop(arm, confirm_real=confirm_real)
        snap = run_gate0_check(arm, cfg, calib)
        pre = run_gate1_preflight(cfg, calib, plan_m1, q_initial=snap.q_initial)
        sim_rep = run_gate2_sdk_sim(arm, cfg, calib, plan_m1, preflight_report=pre)
        authorize_real_motion(
            arm,
            cfg,
            calib,
            plan_m1,
            confirm_real=confirm_real,
            preflight_report=pre,
            sdk_sim_report=sim_rep,
            require_tier_progression=False,
        )

        switch_controller_mode(arm, 0)
        with RT30000Recorder(target_ip) as rec:
            _move_mode0(arm, center, speed_rad_s=math.radians(30.0), acc_rad_s2=1.5, recorder=rec)
            time.sleep(0.5)
            rec.set_segment("probe_mode0")
            _move_mode0(arm, center + delta, speed_rad_s=math.radians(15.0), acc_rad_s2=1.0, recorder=rec)
            _move_mode0(arm, center, speed_rad_s=math.radians(15.0), acc_rad_s2=1.0, recorder=rec)
            rec.set_segment(None)

            time.sleep(0.5)
            switch_controller_mode(arm, 1)
            prime_servo_angle_j(arm, center.tolist())
            t0 = time.perf_counter()
            n_steps = int(round(plan_m1.total_duration_s / 0.004))
            rec.set_segment("probe_mode1")
            for step_i in range(n_steps + 1):
                q_cmd, _, _, _ = plan_m1.evaluate(min(plan_m1.total_duration_s, step_i * 0.004))
                code = int(
                    arm.set_servo_angle_j(angles=q_cmd.tolist(), speed=0, mvacc=0, mvtime=0, is_radian=True)
                )
                if code != 0 or int(getattr(arm, "error_code", 0) or 0) != 0:
                    rec.set_segment(None)
                    emergency_stop(arm)
                    raise RuntimeError(f"probe Mode 1 failed code={code}, err={arm.error_code}")
                t_target = t0 + (step_i + 1) * 0.004
                rem = t_target - time.perf_counter()
                if rem > 0.0005:
                    time.sleep(rem - 0.0003)
                while time.perf_counter() < t_target:
                    pass
            rec.set_segment(None)
            switch_controller_mode(arm, 0)
            records = rec.drain_records()

        home_err = _return_home(arm, cfg.dof)
    finally:
        arm.disconnect()

    raw = packets_to_arrays(records, dof=cfg.dof)
    cleaned = clean_and_differentiate(raw)
    segs = cleaned["segment_id"]
    m0 = segs == "probe_mode0"
    m1 = segs == "probe_mode1"
    dt_ms = float(np.median(np.diff(cleaned["timestamp_us"][m1]))) * 1e-3
    lag_qd_ms = _xcorr_lag_ms(cleaned["qd_filt"][m1, 1], cleaned["actual_qd"][m1, 1], dt_ms)
    lag_qdd_ms = _xcorr_lag_ms(cleaned["qdd_filt"][m1, 1], cleaned["actual_qdd"][m1, 1], dt_ms)

    # Linear fit estimated_tau vs actual_current on J2 across combined probe
    c2 = cleaned["actual_current"][:, 1]
    t2 = cleaned["estimated_tau"][:, 1]
    if float(np.std(c2)) > 1e-6:
        slope, intercept = np.polyfit(c2, t2, 1)
        r2 = float(np.corrcoef(c2, t2)[0, 1] ** 2)
    else:
        slope, intercept, r2 = 0.0, 0.0, 0.0

    semantics = {
        "probed": True,
        "probed_robot": cfg.name,
        "probed_sn": cfg.expected_sn,
        "firmware": snap.firmware,
        "mode0_target_qd_max_abs": float(np.max(np.abs(cleaned["target_qd"][m0]))),
        "mode0_target_qdd_max_abs": float(np.max(np.abs(cleaned["target_qdd"][m0]))),
        "mode1_target_qd_max_abs": float(np.max(np.abs(cleaned["target_qd"][m1]))),
        "mode1_target_qdd_max_abs": float(np.max(np.abs(cleaned["target_qdd"][m1]))),
        "actual_qd_lag_vs_zero_phase_ms": lag_qd_ms,
        "actual_qdd_lag_vs_zero_phase_ms": lag_qdd_ms,
        "j2_tau_vs_current_slope_nm_per_a": float(slope),
        "j2_tau_vs_current_intercept_nm": float(intercept),
        "j2_tau_vs_current_r2": r2,
        "home_err_rad": home_err,
    }
    FIRMWARE_SEMANTICS_PATH.write_text(json.dumps(semantics, indent=2) + "\n", encoding="utf-8")
    return semantics


def _ensure_ft_sensor_enabled(arm: Any, *, timeout_s: float = 2.5) -> dict[str, Any]:
    """Ensure a healthy connected F/T sensor is enabled for 200 Hz reporting without clearing faults."""
    ft_snap = read_ft_sensor_snapshot(arm)
    ft_err = ft_snap["error_code"]
    has_err = any(x != 0 for x in ft_err) if isinstance(ft_err, list) else int(ft_err) != 0
    if has_err:
        raise SafetyGateError(f"refusing to enable F/T sensor with active error={ft_err}")
    started = bool(ft_snap["controller_ft_config"].get("ft_started", 0))
    if ft_snap["enabled"] and started:
        return ft_snap
    code = int(arm.set_ft_sensor_enable(1))
    if code != 0:
        raise SafetyGateError(f"set_ft_sensor_enable(1) failed code={code}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        time.sleep(0.1)
        ft_snap = read_ft_sensor_snapshot(arm)
        if ft_snap["enabled"] and bool(ft_snap["controller_ft_config"].get("ft_started", 0)):
            return ft_snap
    raise SafetyGateError(f"timeout waiting for F/T sensor enable; last snapshot={ft_snap!r}")


def _set_controller_tcp_load(
    arm: Any,
    mass_kg: float,
    com_mm: Sequence[float],
    *,
    timeout_s: float = 2.5,
) -> list[Any]:
    """Configure RAM ``tcp_load`` and wait until controller state reports sync."""
    switch_controller_mode(arm, 0)
    code = int(arm.set_tcp_load(float(mass_kg), [float(x) for x in com_mm], wait=True))
    if code != 0:
        emergency_stop(arm)
        raise SafetyGateError(f"set_tcp_load({mass_kg}, {list(com_mm)}) failed code={code}")
    arm.set_state(0)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        cur = getattr(arm, "tcp_load", None)
        if isinstance(cur, (list, tuple)) and len(cur) >= 2:
            com_diff = float(np.max(np.abs(np.asarray(cur[1], dtype=np.float64) - np.asarray(com_mm))))
            if abs(float(cur[0]) - float(mass_kg)) <= 0.02 and com_diff <= 0.5:
                return [float(cur[0]), [float(x) for x in cur[1]]]
        time.sleep(0.05)
    got_load = getattr(arm, "tcp_load", None)
    raise SafetyGateError(
        f"timeout waiting for tcp_load update to {[mass_kg, list(com_mm)]}; got {got_load!r}"
    )


def _sample_stationary_rt30000(ip: str, dof: int, duration_s: float = 0.8) -> dict[str, np.ndarray]:
    with RT30000Recorder(ip) as rec:
        rec.set_segment("stat_probe")
        time.sleep(duration_s)
        rec.set_segment(None)
        records = rec.drain_records()
    return packets_to_arrays(records, dof=dof, include_ft=True)


def probe_ft_tcp_load_semantics(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    spec_0kg: ToolEnvelopeSpec,
    *,
    ip: str | None = None,
    confirm_real: bool = False,
) -> dict[str, Any]:
    """Stationary probe checking whether ``set_tcp_load`` changes ``estimated_tau`` or F/T streams."""
    if not confirm_real:
        raise SafetyGateError("--probe-semantics requires --confirm-real")
    target_ip = ip or cfg.default_ip
    arm = _connect_arm(target_ip)
    try:
        _rearm_if_clean_stop(arm, confirm_real=True)
        assert_controller_healthy(arm)
        sn = get_robot_sn_safe(arm, cfg, calib)
        ft_info = read_ft_sensor_snapshot(arm)
        tcp_before = list(getattr(arm, "tcp_load", [0.0, [0.0, 0.0, 0.0]]))

        arr_before = _sample_stationary_rt30000(target_ip, cfg.dof, 0.8)
        tcp_after = _set_controller_tcp_load(arm, spec_0kg.total_mass_kg, spec_0kg.total_com_flange_mm)
        time.sleep(0.4)
        arr_after = _sample_stationary_rt30000(target_ip, cfg.dof, 0.8)

        tau_delta = np.abs(arr_after["estimated_tau"].mean(axis=0) - arr_before["estimated_tau"].mean(axis=0))
        cur_delta = np.abs(
            arr_after["actual_current"].mean(axis=0) - arr_before["actual_current"].mean(axis=0)
        )
        ft_raw_delta = np.abs(
            arr_after["ft_raw_force"].mean(axis=0) - arr_before["ft_raw_force"].mean(axis=0)
        )
        ft_ext_delta = np.abs(
            arr_after["ft_ext_force"].mean(axis=0) - arr_before["ft_ext_force"].mean(axis=0)
        )

        notes = {
            "probed": True,
            "probed_robot": cfg.name,
            "probed_sn": sn,
            "ft_sensor_sn": ft_info["serial_number"],
            "ft_sensor_firmware": ft_info["firmware_version"],
            "firmware": str(getattr(arm, "version", "unknown")),
            "tcp_load_before": [float(tcp_before[0]), [float(x) for x in tcp_before[1]]],
            "tcp_load_after": tcp_after,
            "rt30000_hz_before": float(1e6 / np.median(np.diff(arr_before["timestamp_us"]))),
            "rt30000_hz_after": float(1e6 / np.median(np.diff(arr_after["timestamp_us"]))),
            "estimated_tau_delta_per_joint_nm": np.round(tau_delta, 5).tolist(),
            "max_abs_estimated_tau_delta_nm": float(np.max(tau_delta)),
            "max_abs_actual_current_delta_a": float(np.max(cur_delta)),
            "max_abs_ft_raw_delta_n": float(np.max(ft_raw_delta[:3])),
            "max_abs_ft_ext_delta_n": float(np.max(ft_ext_delta[:3])),
            "tcp_load_affects_estimated_tau": bool(np.max(tau_delta) > 0.05),
            "tcp_load_affects_ft_raw": bool(np.max(ft_raw_delta) > 0.2),
        }
        FT_FIRMWARE_SEMANTICS_PATH.write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")
        return notes
    finally:
        arm.disconnect()


def get_robot_sn_safe(arm: Any, cfg: RobotConfig, calib: KinematicsCalibration) -> str:
    """Verify controller health and serial match before stationary parameter probe."""
    from .calibration import CalibrationError, get_robot_sn

    try:
        sn = get_robot_sn(arm)
    except CalibrationError as exc:
        raise SafetyGateError(str(exc)) from exc
    if sn != cfg.expected_sn or sn != calib.serial_number:
        raise SafetyGateError(f"SN mismatch: hw={sn!r}, cfg={cfg.expected_sn!r}")
    return sn


def run_ft_acquisition_pipeline(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    payload_spec: ToolEnvelopeSpec,
    plan: StaticPosePlan | DynamicTrajectoryPlan,
    *,
    ip: str | None = None,
    confirm_real: bool = False,
    dry_run: bool = False,
    require_tier_progression: bool = True,
) -> dict[str, Any]:
    """Execute collision-checked 200 Hz F/T sensor acquisition and park at safe vertical pose."""
    target_ip = ip or cfg.default_ip
    if dry_run:
        pre = run_gate1_preflight(
            cfg,
            calib,
            plan,
            dt_s=payload_spec.servo_dt_s,
            tool_envelope=payload_spec,
            rest_pose_q=payload_spec.park_q_rad,
        )
        return {"dry_run": True, "payload": payload_spec.payload_id, "preflight": pre, "qa_passed": None}

    if not confirm_real:
        raise SafetyGateError("F/T physical acquisition refused: --confirm-real flag is required")

    arm = _connect_arm(target_ip)
    try:
        _rearm_if_clean_stop(arm, confirm_real=confirm_real)
        assert_controller_healthy(arm)
        _set_controller_tcp_load(arm, payload_spec.total_mass_kg, payload_spec.total_com_flange_mm)
        ft_info = _ensure_ft_sensor_enabled(arm)
        exp_load = (payload_spec.total_mass_kg, payload_spec.total_com_flange_mm)
        sensor_sn = ft_info["serial_number"] or payload_spec.sensor_model
        unit_folder = f"{cfg.name}_{cfg.expected_sn}_{sensor_sn}"
        regime_dest_root = DATASETS_FT_ROOT / unit_folder / payload_spec.payload_id / plan.regime

        snap = run_gate0_check(arm, cfg, calib, expected_tcp_load=exp_load, require_ft_sensor=True)
        pre = run_gate1_preflight(
            cfg,
            calib,
            plan,
            q_initial=snap.q_initial,
            dt_s=payload_spec.servo_dt_s,
            tool_envelope=payload_spec,
            rest_pose_q=payload_spec.park_q_rad,
        )
        sim_rep = run_gate2_sdk_sim(
            arm,
            cfg,
            calib,
            plan,
            preflight_report=pre,
            expected_tcp_load=exp_load,
            require_ft_sensor=True,
        )
        approval: MotionApproval = authorize_real_motion(
            arm,
            cfg,
            calib,
            plan,
            confirm_real=confirm_real,
            preflight_report=pre,
            sdk_sim_report=sim_rep,
            require_tier_progression=require_tier_progression,
            regime_root=regime_dest_root,
            expected_tcp_load=exp_load,
            require_ft_sensor=True,
        )

        temp_start = _read_temperatures(arm, cfg.dof)
        snap_dict = {
            "firmware": snap.firmware,
            "sdk_version": snap.sdk_version,
            "controller_config": {
                "tcp_load": snap.tcp_load,
                "tcp_offset": snap.tcp_offset,
                "gravity_direction": snap.gravity_direction,
                "report_tau_or_i": snap.report_tau_or_i,
                "is_simulation_robot": False,
            },
        }
        switch_controller_mode(arm, 0)

        with RT30000Recorder(target_ip) as rec:
            cmd_log, speed_tier, write_npz = _execute_plan_with_recorder(arm, cfg, plan, rec)
            records = rec.drain_records()

        park_err = _move_to_rest_pose(
            arm,
            cfg.dof,
            payload_spec.park_q_rad,
            speed_rad_s=min(math.radians(30.0), MAX_STATIC_SWEEP_SPEED_RAD_S),
        )
        temp_end = _read_temperatures(arm, cfg.dof)
        raw_arrays = packets_to_arrays(records, dof=cfg.dof, include_ft=True)
        if cmd_log:
            cmd_q, cmd_qd, cmd_qdd = align_cmd_stream(raw_arrays["host_mono_ns"], cmd_log, dof=cfg.dof)
            raw_arrays["cmd_q"] = cmd_q
            raw_arrays["cmd_qd"] = cmd_qd
            raw_arrays["cmd_qdd"] = cmd_qdd

        run_id = make_run_id(speed_tier if isinstance(plan, DynamicTrajectoryPlan) else plan.regime)
        staging_dir = STAGING_FT_ROOT / unit_folder / payload_spec.payload_id / plan.regime / run_id
        dest_dir = regime_dest_root / run_id
        qa_passed, out_dir = _finalize_and_promote(
            cfg,
            snap_dict,
            plan,
            calib,
            raw_arrays,
            run_id=run_id,
            speed_tier=speed_tier,
            temp_start=temp_start,
            temp_end=temp_end,
            write_npz=write_npz,
            target_hz=payload_spec.target_hz,
            staging_dir=staging_dir,
            dest_dir=dest_dir,
            ft_sensor_info=ft_info,
            payload_config=payload_spec.to_manifest_dict(),
            firmware_notes=_load_firmware_notes(FT_FIRMWARE_SEMANTICS_PATH),
        )
        if qa_passed:
            build_datasets_index(DATASETS_FT_ROOT)
        err_f, warn_f, st_f = read_err_warn_state(arm)
        return {
            "approval_program_sha256": approval.program_sha256,
            "payload": payload_spec.payload_id,
            "preflight": pre,
            "sdk_sim": sim_rep,
            "qa_passed": qa_passed,
            "dataset_dir": str(out_dir),
            "park_err_rad": park_err,
            "final_state": {
                "err": err_f,
                "warn": warn_f,
                "state": st_f,
                "sim": bool(arm.is_simulation_robot),
            },
        }
    finally:
        arm.disconnect()


def run_payload_acquisition_pipeline(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    payload_spec: ToolEnvelopeSpec,
    plan: StaticPosePlan | SweepPlan | DynamicTrajectoryPlan,
    *,
    ip: str | None = None,
    confirm_real: bool = False,
    dry_run: bool = False,
    require_tier_progression: bool = True,
    write_csv: bool = False,
    rebuild_index: bool = True,
) -> dict[str, Any]:
    """Execute collision- and torque-checked 250 Hz direct-flange payload acquisition."""
    if payload_spec.mount_mode != "direct_flange":
        raise SafetyGateError(
            "run_payload_acquisition_pipeline requires mount_mode='direct_flange', "
            f"got {payload_spec.mount_mode!r}"
        )
    target_ip = ip or cfg.default_ip
    if dry_run:
        pre = run_gate1_preflight(
            cfg,
            calib,
            plan,
            dt_s=payload_spec.servo_dt_s,
            tool_envelope=payload_spec,
            rest_pose_q=payload_spec.park_q_rad,
        )
        return {"dry_run": True, "payload": payload_spec.payload_id, "preflight": pre, "qa_passed": None}

    if not confirm_real:
        raise SafetyGateError("direct-payload physical acquisition refused: --confirm-real flag is required")

    arm = _connect_arm(target_ip)
    try:
        _rearm_if_clean_stop(arm, confirm_real=confirm_real)
        assert_controller_healthy(arm)
        if is_ft_sensor_enabled(arm):
            raise SafetyGateError(
                "direct-payload acquisition refused: controller reports an enabled F/T sensor"
            )
        if payload_spec.max_tcp_offset_xyz_mm is not None:
            offset = read_tcp_offset(arm)
            xyz_norm = float(np.linalg.norm(offset[:3]))
            if xyz_norm > float(payload_spec.max_tcp_offset_xyz_mm):
                raise SafetyGateError(
                    f"direct-payload acquisition refused: non-zero tcp_offset translation "
                    f"{offset[:3].tolist()} (norm={xyz_norm:.2f} mm > "
                    f"{payload_spec.max_tcp_offset_xyz_mm:.2f} mm)"
                )

        _set_controller_tcp_load(arm, payload_spec.total_mass_kg, payload_spec.total_com_flange_mm)
        exp_load = (payload_spec.total_mass_kg, payload_spec.total_com_flange_mm)
        regime_dest_root = cfg.payload_dataset_root(payload_spec.payload_id) / plan.regime

        snap = run_gate0_check(
            arm,
            cfg,
            calib,
            expected_tcp_load=exp_load,
            forbid_ft_sensor=True,
            max_tcp_offset_xyz_mm=payload_spec.max_tcp_offset_xyz_mm,
        )
        pre = run_gate1_preflight(
            cfg,
            calib,
            plan,
            q_initial=snap.q_initial,
            dt_s=payload_spec.servo_dt_s,
            tool_envelope=payload_spec,
            rest_pose_q=payload_spec.park_q_rad,
        )
        sim_rep = run_gate2_sdk_sim(
            arm,
            cfg,
            calib,
            plan,
            preflight_report=pre,
            expected_tcp_load=exp_load,
            forbid_ft_sensor=True,
            max_tcp_offset_xyz_mm=payload_spec.max_tcp_offset_xyz_mm,
        )
        approval: MotionApproval = authorize_real_motion(
            arm,
            cfg,
            calib,
            plan,
            confirm_real=confirm_real,
            preflight_report=pre,
            sdk_sim_report=sim_rep,
            require_tier_progression=require_tier_progression,
            regime_root=regime_dest_root,
            payload_id=payload_spec.payload_id,
            expected_tcp_load=exp_load,
            forbid_ft_sensor=True,
            max_tcp_offset_xyz_mm=payload_spec.max_tcp_offset_xyz_mm,
        )

        temp_start = _read_temperatures(arm, cfg.dof)
        snap_dict = {
            "firmware": snap.firmware,
            "sdk_version": snap.sdk_version,
            "controller_config": {
                "tcp_load": snap.tcp_load,
                "tcp_offset": snap.tcp_offset,
                "gravity_direction": snap.gravity_direction,
                "report_tau_or_i": snap.report_tau_or_i,
                "is_simulation_robot": False,
            },
        }
        switch_controller_mode(arm, 0)

        with RT30000Recorder(target_ip) as rec:
            cmd_log, speed_tier, _ = _execute_plan_with_recorder(arm, cfg, plan, rec)
            records = rec.drain_records()

        rest_err = _move_to_rest_pose(arm, cfg.dof, payload_spec.park_q_rad)
        temp_end = _read_temperatures(arm, cfg.dof)
        raw_arrays = packets_to_arrays(records, dof=cfg.dof, include_ft=False)
        if cmd_log:
            cmd_q, cmd_qd, cmd_qdd = align_cmd_stream(raw_arrays["host_mono_ns"], cmd_log, dof=cfg.dof)
            raw_arrays["cmd_q"] = cmd_q
            raw_arrays["cmd_qd"] = cmd_qd
            raw_arrays["cmd_qdd"] = cmd_qdd

        run_id = make_run_id(speed_tier if isinstance(plan, DynamicTrajectoryPlan) else plan.regime)
        staging_dir = (
            STAGING_ROOT / f"{cfg.name}_{cfg.expected_sn}" / payload_spec.payload_id / plan.regime / run_id
        )
        dest_dir = regime_dest_root / run_id
        qa_passed, out_dir = _finalize_and_promote(
            cfg,
            snap_dict,
            plan,
            calib,
            raw_arrays,
            run_id=run_id,
            speed_tier=speed_tier,
            temp_start=temp_start,
            temp_end=temp_end,
            write_npz=True,
            max_csv_bytes=9_500_000 if write_csv else 0,
            target_hz=payload_spec.target_hz,
            staging_dir=staging_dir,
            dest_dir=dest_dir,
            payload_config=payload_spec.to_manifest_dict(),
            payload_spec=payload_spec,
        )
        if qa_passed and rebuild_index:
            build_datasets_index(DATASETS_ROOT)
        err_f, warn_f, st_f = read_err_warn_state(arm)
        return {
            "approval_program_sha256": approval.program_sha256,
            "payload": payload_spec.payload_id,
            "regime": plan.regime,
            "speed_tier": speed_tier,
            "preflight": pre,
            "sdk_sim": sim_rep,
            "qa_passed": qa_passed,
            "dataset_dir": str(out_dir),
            "home_err_rad": rest_err,
            "final_state": {
                "err": err_f,
                "warn": warn_f,
                "state": st_f,
                "sim": bool(arm.is_simulation_robot),
            },
        }
    finally:
        arm.disconnect()


def load_saved_dataset(run_dir: str) -> LoadedDataset:
    """Convenience re-export for CLI inspection."""
    from .schema import load_dataset

    return load_dataset(run_dir)
