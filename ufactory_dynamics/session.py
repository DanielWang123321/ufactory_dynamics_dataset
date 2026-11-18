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

from .calibration import KinematicsCalibration
from .cleaning import align_cmd_stream, clean_and_differentiate
from .config import CONFIGS_ROOT, REPO_ROOT, STAGING_ROOT, RobotConfig
from .qa import evaluate_dataset_qa, promote_staging_to_datasets
from .rt30000 import RT30000Recorder, packets_to_arrays
from .safety import (
    MotionApproval,
    SafetyGateError,
    assert_controller_healthy,
    authorize_real_motion,
    emergency_stop,
    prime_servo_angle_j,
    read_err_warn_state,
    run_gate0_check,
    run_gate1_preflight,
    run_gate2_sdk_sim,
    switch_controller_mode,
)
from .schema import DatasetManifest, LoadedDataset, build_columns_dict, make_run_id, save_dataset
from .trajectories import (
    MAX_STATIC_SWEEP_SPEED_RAD_S,
    DynamicTrajectoryPlan,
    StaticPosePlan,
    SweepPlan,
)

FIRMWARE_SEMANTICS_PATH = CONFIGS_ROOT / "firmware_semantics.json"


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
    """Re-arm controller from fault-free software STOP (err=0, warn=0, state=4) before Gate 0."""
    if not confirm_real:
        return
    err0, warn0, st0 = read_err_warn_state(arm)
    if err0 == 0 and warn0 == 0 and st0 == 4 and not bool(getattr(arm, "is_simulation_robot", False)):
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


def _return_home(arm: Any, dof: int) -> float:
    home = [0.0] * dof
    switch_controller_mode(arm, 0)
    _move_mode0(arm, home, speed_rad_s=min(math.radians(35.0), MAX_STATIC_SWEEP_SPEED_RAD_S), acc_rad_s2=2.0)
    time.sleep(0.5)
    assert_controller_healthy(arm)
    code, angles = arm.get_servo_angle(is_radian=True)
    if int(code) != 0:
        raise RuntimeError(f"post-home get_servo_angle failed code={code}")
    return float(np.max(np.abs(np.asarray(angles[:dof], dtype=np.float64))))


def _load_firmware_notes() -> dict[str, Any]:
    if FIRMWARE_SEMANTICS_PATH.is_file():
        try:
            return json.loads(FIRMWARE_SEMANTICS_PATH.read_text(encoding="utf-8"))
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
) -> tuple[bool, Path]:
    cleaned = clean_and_differentiate(raw_arrays)
    cleaned["run_id"] = run_id  # passed temporarily for summary
    passed, summary, sampling_stats = evaluate_dataset_qa(cfg, plan.regime, cleaned)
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
        firmware_notes=_load_firmware_notes(),
        qa_status=summary.qa_status,
        qa_checks=summary.qa_checks,
        git_sha=_git_sha(),
    )
    staging_dir = STAGING_ROOT / f"{cfg.name}_{cfg.expected_sn}" / plan.regime / run_id
    save_dataset(staging_dir, manifest, summary, cols, write_npz=write_npz)
    if passed:
        dest = cfg.dataset_root / plan.regime / run_id
        final_dir = promote_staging_to_datasets(staging_dir, dest)
        return True, final_dir
    return False, staging_dir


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
        cmd_log: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        switch_controller_mode(arm, 0)

        with RT30000Recorder(target_ip) as rec:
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
                speed_tier = "static_le40deg"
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
                _move_mode0(
                    arm, plan.q_start, speed_rad_s=MAX_STATIC_SWEEP_SPEED_RAD_S, acc_rad_s2=2.0, recorder=rec
                )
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
                        arm.set_servo_angle_j(
                            angles=q_cmd.tolist(), speed=0, mvacc=0, mvtime=0, is_radian=True
                        )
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
                            f"Mode 1 stream aborted at step={step_i}: "
                            f"code={code}, err={err}, warn={warn}, state={st}"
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


def load_saved_dataset(run_dir: str) -> LoadedDataset:
    """Convenience re-export for CLI inspection."""
    from .schema import load_dataset

    return load_dataset(run_dir)
