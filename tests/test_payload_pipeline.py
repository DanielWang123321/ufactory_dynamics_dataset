"""Offline unit tests for direct-flange 1kg/3kg payloads, safety gates, RNE torque limits, and S1 QA."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ufactory_dynamics_dataset.calibration import (
    ArmKinematicEnv,
    CalibrationError,
    load_direct_payload_spec,
    load_direct_payload_specs,
    load_kinematics_calibration,
    worst_direct_payload_spec,
)
from ufactory_dynamics_dataset.cleaning import clean_and_differentiate
from ufactory_dynamics_dataset.config import load_robot_config
from ufactory_dynamics_dataset.qa import evaluate_dataset_qa
from ufactory_dynamics_dataset.safety import (
    SafetyGateError,
    run_gate0_check,
    run_gate1_preflight,
)
from ufactory_dynamics_dataset.schema import (
    SCHEMA_VERSION,
    DatasetManifest,
    build_columns_dict,
    build_datasets_index,
    load_dataset,
    save_dataset,
)
from ufactory_dynamics_dataset.trajectories import (
    build_d1_plan,
    build_d2_plan,
    build_q1_plan,
    build_q2_plan,
    build_s1_plan,
    build_s2_plan,
)


class _FakeArm:
    def __init__(self, robot: str = "xarm6") -> None:
        cfg = load_robot_config(robot)
        self.cfg = cfg
        self.connected = True
        self.error_code = 0
        self.warn_code = 0
        self.state = 2
        self.mode = 0
        self.axis = cfg.dof
        self.version = "v2.8.2"
        self.tcp_load = [0.0, [0.0, 0.0, 0.0]]
        self.tcp_offset = [0.0] * 6
        self.gravity_direction = [0.0, 0.0, -1.0]
        self.is_simulation_robot = False
        self.ft_sensor_is_enable = False
        self.temperatures = [32.0] * cfg.dof

    def get_robot_sn(self):
        return 0, self.cfg.expected_sn

    def get_err_warn_code(self):
        return 0, [self.error_code, self.warn_code]

    def get_state(self):
        return 0, self.state

    def get_report_tau_or_i(self):
        return 0, 0

    def get_servo_angle(self, is_radian=True):
        return 0, [0.0] * self.cfg.dof


def test_direct_payload_config_and_lite6_fail_closed() -> None:
    assert load_direct_payload_specs("lite6") == {}
    for pid in ("1kg", "3kg"):
        with pytest.raises(CalibrationError, match="not allowed"):
            load_direct_payload_spec(pid, "lite6")

    for rname in ("xarm5", "xarm6", "xarm7", "uf850"):
        specs = load_direct_payload_specs(rname)
        assert set(specs) == {"1kg", "3kg"}
        s1 = specs["1kg"]
        s3 = specs["3kg"]
        assert s1.mount_mode == "direct_flange"
        assert s1.sensor_hull_stl is None
        assert s1.total_mass_kg == pytest.approx(1.0)
        assert s1.total_com_flange_mm == (0.0, 0.0, 13.0)
        assert s3.total_mass_kg == pytest.approx(3.0)
        assert s3.total_com_flange_mm == (0.0, 0.0, 21.0)
        assert worst_direct_payload_spec(rname).payload_id == "3kg"
        m1 = s1.to_manifest_dict()
        assert m1["mount_mode"] == "direct_flange"
        assert "sensor_model" not in m1
        assert m1["com_flange_mm"] == [0.0, 0.0, 13.0]


def test_direct_payload_3d_preflight_shared_trajectories_and_xarm7_s2_avoidance() -> None:
    for rname in ("xarm5", "xarm6", "xarm7", "uf850"):
        cfg = load_robot_config(rname)
        calib = load_kinematics_calibration(
            cfg.calibration_file, robot=cfg.name, serial_number=cfg.expected_sn
        )
        worst = worst_direct_payload_spec(cfg.name)

        s2_bare = build_s2_plan(cfg, calib)
        s2_pay = build_s2_plan(cfg, calib, tool_envelope=worst)
        assert s2_pay.program_sha256 == s2_bare.program_sha256
        if rname == "xarm7":
            assert cfg.trajectory_profile == "open_above_table"
            assert cfg.d2_same_spatial_path
            # Standard random FPS bare xarm7 S2 collides with 3kg cylinder and must fail closed
            std_cfg = replace(cfg, trajectory_profile="standard")
            s2_std_bare = build_s2_plan(std_cfg, calib)
            s2_std_pay = build_s2_plan(std_cfg, calib, tool_envelope=worst)
            assert s2_std_pay.program_sha256 != s2_std_bare.program_sha256
            with pytest.raises(SafetyGateError, match="self_dist"):
                run_gate1_preflight(
                    std_cfg, calib, s2_std_bare, dt_s=0.02, tool_envelope=worst, rest_pose_q=worst.park_q_rad
                )

        # Q1/Q2 reuse bare plans verbatim across all 4 arms
        assert (
            build_q1_plan(cfg, calib, tool_envelope=worst).program_sha256
            == build_q1_plan(cfg, calib).program_sha256
        )
        assert (
            build_q2_plan(cfg, calib, tool_envelope=worst).program_sha256
            == build_q2_plan(cfg, calib).program_sha256
        )
        d1_hi = build_d1_plan(cfg, calib, speed_tier="high", tool_envelope=worst)
        d2_hi = build_d2_plan(cfg, calib, speed_tier="high", tool_envelope=worst)
        assert d1_hi.program_sha256 == build_d1_plan(cfg, calib, speed_tier="high").program_sha256
        assert d2_hi.program_sha256 == build_d2_plan(cfg, calib, speed_tier="high").program_sha256

        if cfg.d2_same_spatial_path:
            d2_lo = build_d2_plan(cfg, calib, speed_tier="low", tool_envelope=worst)
            d2_md = build_d2_plan(cfg, calib, speed_tier="med", tool_envelope=worst)
            assert d2_lo.program_sha256 == build_d2_plan(cfg, calib, speed_tier="low").program_sha256
            assert d2_md.program_sha256 == build_d2_plan(cfg, calib, speed_tier="med").program_sha256
            assert d2_lo.fourier is not None and d2_md.fourier is not None and d2_hi.fourier is not None
            assert d2_lo.fourier.period_s > d2_md.fourier.period_s > d2_hi.fourier.period_s
            for s in np.linspace(0.0, 1.0, 40, endpoint=False):
                qh = d2_hi.evaluate(float(s * d2_hi.fourier.period_s))[0]
                ql = d2_lo.evaluate(float(s * d2_lo.fourier.period_s))[0]
                qm = d2_md.evaluate(float(s * d2_md.fourier.period_s))[0]
                assert np.allclose(ql, qh, atol=1e-9)
                assert np.allclose(qm, qh, atol=1e-9)

        for pid in ("1kg", "3kg"):
            spec = load_direct_payload_spec(pid, cfg.name)
            for plan in (build_s1_plan(cfg), s2_pay, d1_hi, d2_hi):
                rep = run_gate1_preflight(
                    cfg,
                    calib,
                    plan,
                    dt_s=0.02,
                    tool_envelope=spec,
                    rest_pose_q=spec.park_q_rad,
                )
                assert rep["passed"]
                assert rep["min_self_distance_m"] >= spec.min_self_distance_m
                assert rep["min_floor_distance_m"] >= spec.min_floor_distance_m
                assert 0.0 < rep["peak_rne_torque_utilization"] <= spec.max_rne_torque_utilization


def test_gate0_blocks_ft_sensor_and_nonzero_tcp_offset_xyz_but_allows_uf850_rotation() -> None:
    cfg6 = load_robot_config("xarm6")
    cal6 = load_kinematics_calibration(cfg6.calibration_file)
    spec6 = load_direct_payload_spec("1kg", "xarm6")
    exp_load = (spec6.total_mass_kg, spec6.total_com_flange_mm)

    arm_ok = _FakeArm("xarm6")
    arm_ok.tcp_load = [1.0, [0.0, 0.0, 13.0]]
    arm_ok.ft_sensor_is_enable = False
    snap = run_gate0_check(
        arm_ok,
        cfg6,
        cal6,
        expected_tcp_load=exp_load,
        forbid_ft_sensor=True,
        max_tcp_offset_xyz_mm=spec6.max_tcp_offset_xyz_mm,
    )
    assert snap.tcp_load == [1.0, [0.0, 0.0, 13.0]]

    arm_ft = _FakeArm("xarm6")
    arm_ft.tcp_load = [1.0, [0.0, 0.0, 13.0]]
    arm_ft.ft_sensor_is_enable = True
    with pytest.raises(SafetyGateError, match="enabled F/T sensor"):
        run_gate0_check(
            arm_ft,
            cfg6,
            cal6,
            expected_tcp_load=exp_load,
            forbid_ft_sensor=True,
            max_tcp_offset_xyz_mm=spec6.max_tcp_offset_xyz_mm,
        )

    arm_off = _FakeArm("xarm6")
    arm_off.tcp_load = [1.0, [0.0, 0.0, 13.0]]
    arm_off.tcp_offset = [0.0, 0.0, 58.6, 0.0, 0.0, 0.0]
    with pytest.raises(SafetyGateError, match="tcp_offset translation"):
        run_gate0_check(
            arm_off,
            cfg6,
            cal6,
            expected_tcp_load=exp_load,
            forbid_ft_sensor=True,
            max_tcp_offset_xyz_mm=spec6.max_tcp_offset_xyz_mm,
        )

    # UF850 retains pure factory rotation tcp_offset with zero translation and must pass
    cfg850 = load_robot_config("uf850")
    cal850 = load_kinematics_calibration(cfg850.calibration_file)
    spec850 = load_direct_payload_spec("3kg", "uf850")
    arm850 = _FakeArm("uf850")
    arm850.tcp_load = [3.0, [0.0, 0.0, 21.0]]
    arm850.tcp_offset = [0.0, 0.0, 0.0, 3.141593, -0.436332, 0.0]
    snap850 = run_gate0_check(
        arm850,
        cfg850,
        cal850,
        expected_tcp_load=(spec850.total_mass_kg, spec850.total_com_flange_mm),
        forbid_ft_sensor=True,
        max_tcp_offset_xyz_mm=spec850.max_tcp_offset_xyz_mm,
    )
    assert snap850.tcp_offset[:3] == [0.0, 0.0, 0.0]


def test_gate1_blocks_excessive_rne_torque_utilization() -> None:
    cfg = load_robot_config("xarm6")
    calib = load_kinematics_calibration(cfg.calibration_file)
    spec = load_direct_payload_spec("3kg", "xarm6")
    overloaded = replace(spec, external_mass_kg=40.0, total_mass_kg=40.0, max_rne_torque_utilization=0.85)
    plan = build_s1_plan(cfg)
    with pytest.raises(SafetyGateError, match="RNE torque utilization"):
        run_gate1_preflight(cfg, calib, plan, tool_envelope=overloaded, rest_pose_q=overloaded.park_q_rad)


def _build_synth_s1_arrays(
    cfg_name: str,
    *,
    true_mass_kg: float,
    com_flange_m: list[float],
    bare_tau_map: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    cfg = load_robot_config(cfg_name)
    calib = load_kinematics_calibration(cfg.calibration_file)
    env = ArmKinematicEnv(cfg, calib)
    plan = build_s1_plan(cfg)

    n_per = 100
    ts_parts, segs, q_rows, tau_rows = [], [], [], []
    t_cur = 1_000_000
    for name, q_pose in plan.poses:
        dt = np.full(n_per - 1, 4020, dtype=np.int64)
        ts_p = np.concatenate([[t_cur], t_cur + np.cumsum(dt)])
        ts_parts.append(ts_p)
        t_cur = int(ts_p[-1]) + 1_500_000
        segs.extend([name] * n_per)
        q_rows.append(np.repeat(q_pose[None, :], n_per, axis=0))
        dtau = env.payload_gravity_torque(q_pose, true_mass_kg, com_flange_m)
        tau_pose = bare_tau_map[name] + dtau
        tau_rows.append(np.repeat(tau_pose[None, :], n_per, axis=0))

    ts = np.concatenate(ts_parts)
    n_tot = len(ts)
    q_mat = np.vstack(q_rows)
    tau_mat = np.vstack(tau_rows)
    zeros = np.zeros((n_tot, cfg.dof), dtype=np.float64)
    return {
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
        "estimated_tau": tau_mat,
        "run_id": "synth_s1_payload",
    }


def test_loaded_s1_qa_validates_payload_mass_and_catches_wrong_weight(tmp_path: Path) -> None:
    cfg = load_robot_config("xarm6")
    calib = load_kinematics_calibration(cfg.calibration_file)
    spec_1kg = load_direct_payload_spec("1kg", "xarm6")
    plan = build_s1_plan(cfg)

    # Create synthetic bare 0kg summary under tmp_path/datasets/<unit>/0kg/static_s1_20poses/run0/
    bare_tau_map = {name: np.linspace(0.5, 3.0, cfg.dof) for name, _ in plan.poses}
    bare_run = tmp_path / f"{cfg.name}_{cfg.expected_sn}" / "0kg" / "static_s1_20poses" / "run0"
    bare_run.mkdir(parents=True)
    bare_summary = {
        "schema_version": SCHEMA_VERSION,
        "robot_name": cfg.name,
        "serial_number": cfg.expected_sn,
        "regime": "static_s1_20poses",
        "run_id": "run0",
        "qa_status": "PASS",
        "qa_checks": {},
        "segments": [
            {
                "segment_id": name,
                "tau_mean_nm": bare_tau_map[name].tolist(),
                "current_mean_a": [0.0] * cfg.dof,
            }
            for name, _ in plan.poses
        ],
    }
    (bare_run / "summary.json").write_text(json.dumps(bare_summary), encoding="utf-8")

    # 1. True 0.97 kg weight with 1kg spec -> PASS
    cleaned_ok = clean_and_differentiate(
        _build_synth_s1_arrays(
            "xarm6", true_mass_kg=0.97, com_flange_m=[0.0, 0.0, 0.013], bare_tau_map=bare_tau_map
        )
    )
    passed_ok, summary_ok, stats_ok = evaluate_dataset_qa(
        cfg,
        "static_s1_20poses",
        cleaned_ok,
        calib=calib,
        payload_spec=spec_1kg,
        bare_datasets_root=tmp_path,
    )
    assert passed_ok
    assert summary_ok.qa_checks["payload_s1_mass_check_passed"]
    assert "historical_s1_cross_check_passed" not in summary_ok.qa_checks
    chk = summary_ok.regime_metrics["payload_s1_gravity_check"]
    assert chk["estimated_payload_mass_kg"] == pytest.approx(0.97, abs=0.01)

    # 2. Wrong weight (3.0 kg physically mounted while expecting 1kg) -> FAIL
    cleaned_wrong = clean_and_differentiate(
        _build_synth_s1_arrays(
            "xarm6", true_mass_kg=3.0, com_flange_m=[0.0, 0.0, 0.021], bare_tau_map=bare_tau_map
        )
    )
    passed_wrong, summary_wrong, _ = evaluate_dataset_qa(
        cfg,
        "static_s1_20poses",
        cleaned_wrong,
        calib=calib,
        payload_spec=spec_1kg,
        bare_datasets_root=tmp_path,
    )
    assert not passed_wrong
    assert not summary_wrong.qa_checks["payload_s1_mass_check_passed"]

    # 3. NPZ-only save/load + unified INDEX.json roundtrip with 0kg and 1kg
    cols = build_columns_dict(
        dof=cfg.dof,
        timestamp_us=cleaned_ok["timestamp_us"],
        host_mono_ns=cleaned_ok["host_mono_ns"],
        segment_id=cleaned_ok["segment_id"],
        state=cleaned_ok["state"],
        mode=cleaned_ok["mode"],
        cmd_num=cleaned_ok["cmd_num"],
        target_q=cleaned_ok["target_q"],
        target_qd=cleaned_ok["target_qd"],
        target_qdd=cleaned_ok["target_qdd"],
        actual_q=cleaned_ok["actual_q"],
        actual_qd=cleaned_ok["actual_qd"],
        actual_qdd=cleaned_ok["actual_qdd"],
        actual_current=cleaned_ok["actual_current"],
        estimated_tau=cleaned_ok["estimated_tau"],
        qd_filt=cleaned_ok["qd_filt"],
        qdd_filt=cleaned_ok["qdd_filt"],
    )
    m_1kg = DatasetManifest(
        schema_version=SCHEMA_VERSION,
        robot_key=cfg.variant_key,
        robot_name=cfg.name,
        dof=cfg.dof,
        serial_number=cfg.expected_sn,
        firmware="v2.8.2",
        sdk_version="1.18.4",
        calibration_path="calibrations/xarm6_kinematics_L56A01.yaml",
        calibration_sha256=cfg.calibration_sha256,
        controller_config={"tcp_load": [1.0, [0.0, 0.0, 13.0]]},
        thermal_snapshot={"temp_start_c": [30.0] * 6, "temp_end_c": [31.0] * 6},
        regime="static_s1_20poses",
        run_id="run_1kg",
        speed_tier="static_le40deg",
        recipe_path="configs/dynamics_validation_pose.yaml",
        program_sha256="sha1",
        sampling_stats=stats_ok,
        firmware_notes={"probed": True},
        qa_status="PASS",
        qa_checks=summary_ok.qa_checks,
        payload_config=spec_1kg.to_manifest_dict(),
    )
    m_0kg = DatasetManifest.from_dict(
        {
            **m_1kg.to_dict(),
            "run_id": "run_0kg",
            "controller_config": {"tcp_load": [0.0, [0.0, 0.0, 0.0]]},
            "payload_config": None,
        }
    )
    ds_root = tmp_path / "unified_datasets"
    run_0 = ds_root / f"{cfg.name}_{cfg.expected_sn}" / "0kg" / "static_s1_20poses" / "run_0kg"
    run_1 = ds_root / f"{cfg.name}_{cfg.expected_sn}" / "1kg" / "static_s1_20poses" / "run_1kg"
    save_dataset(run_0, m_0kg, summary_ok, cols, write_npz=True, max_csv_bytes=0)
    save_dataset(run_1, m_1kg, summary_ok, cols, write_npz=True, max_csv_bytes=0)
    assert not (run_1 / "raw_timeseries.csv").exists()
    assert (run_1 / "raw_timeseries.npz").is_file()

    loaded_1 = load_dataset(run_1)
    assert loaded_1.ft_raw is None
    assert loaded_1.manifest.payload_config is not None
    assert loaded_1.manifest.payload_config["mount_mode"] == "direct_flange"

    idx = build_datasets_index(ds_root)
    assert idx["total_runs"] == 2
    assert idx["robots"]["xarm6"]["payloads"] == ["0kg", "1kg"]
    assert [r["payload_id"] for r in idx["runs"]] == ["0kg", "1kg"]
