"""CLI entry points for calibration sync, RT30000 probing, preflight, collection, and QA."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from .calibration import (
    ToolEnvelopeSpec,
    export_kinematics_calibration,
    load_direct_payload_spec,
    load_direct_payload_specs,
    load_ft_payload_spec,
    load_ft_payload_specs,
    load_kinematics_calibration,
    verify_calibration_with_controller,
    worst_direct_payload_spec,
)
from .cleaning import clean_and_differentiate
from .config import (
    CONFIGS_ROOT,
    DATASETS_FT_ROOT,
    DATASETS_ROOT,
    ROBOT_NAMES,
    RobotConfig,
    clear_config_cache,
    load_robot_config,
)
from .qa import evaluate_dataset_qa, promote_staging_to_datasets
from .rt30000 import probe_rt30000
from .safety import assert_controller_healthy, run_gate0_check, run_gate1_preflight
from .schema import DatasetManifest, build_datasets_index, load_dataset, save_dataset
from .session import (
    _connect_arm,
    probe_ft_tcp_load_semantics,
    run_acquisition_pipeline,
    run_firmware_semantics_probe,
    run_ft_acquisition_pipeline,
    run_payload_acquisition_pipeline,
)
from .trajectories import (
    build_d1_plan,
    build_d2_plan,
    build_ft_d2_plan,
    build_ft_static_plan,
    build_q1_plan,
    build_q2_plan,
    build_s1_plan,
    build_s2_plan,
)


def _selected_robots(robot_arg: str) -> list[str]:
    if robot_arg == "all":
        return list(ROBOT_NAMES)
    return [load_robot_config(robot_arg).name]


def _update_robot_sha_in_config(robot_name: str, digest: str) -> None:
    cfg_path = CONFIGS_ROOT / "robots.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    data["robots"][robot_name]["calibration_sha256"] = digest
    cfg_path.write_text(yaml.safe_dump(data, default_flow_style=False, sort_keys=False), encoding="utf-8")
    clear_config_cache()


def cli_calib_sync(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="calib-sync")
    parser.add_argument("--robot", choices=(*ROBOT_NAMES, "all"), required=True)
    parser.add_argument("--ip", default=None)
    parser.add_argument(
        "--export", action="store_true", help="export calibration YAML from controller (read-only)"
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="verify SN, SHA-256, and read-only FK accuracy"
    )
    args = parser.parse_args(argv)

    all_ok = True
    for rname in _selected_robots(args.robot):
        cfg = load_robot_config(rname)
        ip = args.ip or cfg.default_ip
        if args.export:
            out_file, digest = export_kinematics_calibration(cfg, ip=ip)
            _update_robot_sha_in_config(cfg.name, digest)
            cfg = load_robot_config(cfg.name)
            print(f"[EXPORT] {cfg.name} -> {out_file} (sha256={digest})")
        calib = load_kinematics_calibration(
            cfg.calibration_file,
            robot=cfg.name,
            serial_number=cfg.expected_sn,
            expected_sha256=cfg.calibration_sha256 or None,
        )
        if args.verify_only or args.export:
            arm = _connect_arm(ip)
            try:
                assert_controller_healthy(arm)
                snap = run_gate0_check(arm, cfg, calib)
                fk_rep = verify_calibration_with_controller(arm, cfg, calib)
            finally:
                arm.disconnect()
            status = "PASS" if fk_rep["passed"] else "FAIL"
            all_ok = all_ok and fk_rep["passed"]
            print(
                f"[{status}] {cfg.name} ({ip}) SN={snap.serial_number} sha256={calib.sha256[:12]}... "
                f"max_pos_err={fk_rep['max_pos_error_mm']:.4f} mm, "
                f"max_rpy_err={fk_rep['max_rpy_error_deg']:.4f} deg"
            )
    return 0 if all_ok else 1


def cli_rt_probe(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rt-probe")
    parser.add_argument("--robot", choices=(*ROBOT_NAMES, "all"), required=True)
    parser.add_argument("--ip", default=None)
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--probe-motion", action="store_true")
    parser.add_argument("--confirm-real", action="store_true")
    args = parser.parse_args(argv)

    if args.probe_motion:
        if args.robot == "all":
            parser.error("--probe-motion requires a single robot")
        cfg = load_robot_config(args.robot)
        calib = load_kinematics_calibration(
            cfg.calibration_file,
            robot=cfg.name,
            serial_number=cfg.expected_sn,
            expected_sha256=cfg.calibration_sha256 or None,
        )
        rep = run_firmware_semantics_probe(cfg, calib, ip=args.ip, confirm_real=args.confirm_real)
        print(json.dumps(rep, indent=2))
        return 0

    for rname in _selected_robots(args.robot):
        cfg = load_robot_config(rname)
        ip = args.ip or cfg.default_ip
        rep = probe_rt30000(ip, duration_s=args.duration)
        print(
            f"[RT30000] {cfg.name} ({ip}): packets={rep['packets']}, bytes={rep['packet_bytes']}, "
            f"hz_med={rep['hz_median']:.1f}, dt_us(min/med/p99/max)="
            f"{rep['dt_us_min']}/{rep['dt_us_median']:.0f}/{rep['dt_us_p99']:.0f}/{rep['dt_us_max']}, "
            f"non_mono={rep['non_monotonic_count']}"
        )
    return 0


def _build_plan_for_regime(
    cfg: RobotConfig,
    calib: Any,
    regime: str,
    *,
    tier: str = "low",
    poses: Sequence[str] | None = None,
    tool_envelope: ToolEnvelopeSpec | None = None,
) -> Any:
    if regime == "s1":
        return build_s1_plan(cfg, pose_subset=poses)
    if regime == "s2":
        return build_s2_plan(cfg, calib, tool_envelope=tool_envelope)
    if regime == "q1":
        return build_q1_plan(cfg, calib, tool_envelope=tool_envelope)
    if regime == "q2":
        return build_q2_plan(cfg, calib, tool_envelope=tool_envelope)
    if regime == "d1":
        return build_d1_plan(cfg, calib, speed_tier=tier, tool_envelope=tool_envelope)
    if regime == "d2":
        return build_d2_plan(cfg, calib, speed_tier=tier, tool_envelope=tool_envelope)
    raise ValueError(f"unsupported regime: {regime!r}")


def cli_traj_preflight(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="traj-preflight")
    parser.add_argument("--robot", choices=(*ROBOT_NAMES, "all"), required=True)
    parser.add_argument("--regime", choices=("s1", "s2", "q1", "q2", "d1", "d2", "all"), default="all")
    parser.add_argument("--tier", choices=("low", "med", "high"), default="high")
    parser.add_argument(
        "--ft",
        action="store_true",
        help="run 3D collision preflight across all configured F/T payload envelopes (0kg, 1kg, 3kg)",
    )
    parser.add_argument(
        "--payload",
        default=None,
        help="run 3D collision & RNE torque preflight for direct-flange payload(s) (e.g. 1kg, 3kg, or all)",
    )
    args = parser.parse_args(argv)
    if args.ft and args.payload is not None:
        parser.error("--ft and --payload are mutually exclusive")

    if args.ft:
        for rname in _selected_robots(args.robot):
            cfg = load_robot_config(rname)
            calib = load_kinematics_calibration(
                cfg.calibration_file,
                robot=cfg.name,
                serial_number=cfg.expected_sn,
                expected_sha256=cfg.calibration_sha256 or None,
            )
            specs = load_ft_payload_specs(cfg.name)
            ft_plans = (
                ("ft_static_24poses", "static_24poses", build_ft_static_plan(cfg, calib)),
                ("ft_dynamic_d2_fourier", "low", build_ft_d2_plan(cfg, calib, speed_tier="low")),
                ("ft_dynamic_d2_fourier", "med", build_ft_d2_plan(cfg, calib, speed_tier="med")),
            )
            for pid, spec in specs.items():
                for reg, tier, plan in ft_plans:
                    rep = run_gate1_preflight(
                        cfg,
                        calib,
                        plan,
                        dt_s=spec.servo_dt_s,
                        tool_envelope=spec,
                        rest_pose_q=spec.park_q_rad,
                    )
                    print(
                        f"[FT PREFLIGHT PASS] {cfg.name} [{pid}] {reg}({tier}): "
                        f"samples={rep['samples_checked']}, "
                        f"min_self={rep['min_self_distance_m'] * 1000:.1f} mm, "
                        f"min_floor={rep['min_floor_distance_m'] * 1000:.1f} mm, "
                        f"min_z={rep['min_link_z_m'] * 1000:.1f} mm"
                    )
        return 0

    regimes = ("s1", "s2", "q1", "q2", "d1", "d2") if args.regime == "all" else (args.regime,)
    if args.payload is not None:
        for rname in _selected_robots(args.robot):
            cfg = load_robot_config(rname)
            calib = load_kinematics_calibration(
                cfg.calibration_file,
                robot=cfg.name,
                serial_number=cfg.expected_sn,
                expected_sha256=cfg.calibration_sha256 or None,
            )
            allowed_specs = load_direct_payload_specs(cfg.name)
            if not allowed_specs:
                if args.robot == "all" and args.payload == "all":
                    print(f"[PAYLOAD PREFLIGHT SKIP] {cfg.name}: no allowed direct payloads configured")
                    continue
                load_direct_payload_spec(args.payload, cfg.name)  # raises CalibrationError
            selected_specs = (
                allowed_specs
                if args.payload == "all"
                else {args.payload: load_direct_payload_spec(args.payload, cfg.name)}
            )
            worst_env = worst_direct_payload_spec(cfg.name)
            for pid, spec in selected_specs.items():
                for reg in regimes:
                    tiers = (
                        ("low", "med", "high")
                        if (reg in ("d1", "d2") and args.regime == "all")
                        else (args.tier,)
                    )
                    for t in tiers:
                        plan = _build_plan_for_regime(cfg, calib, reg, tier=t, tool_envelope=worst_env)
                        rep = run_gate1_preflight(
                            cfg,
                            calib,
                            plan,
                            dt_s=spec.servo_dt_s,
                            tool_envelope=spec,
                            rest_pose_q=spec.park_q_rad,
                        )
                        util_pct = rep.get("peak_rne_torque_utilization", 0.0) * 100.0
                        worst_j = rep.get("peak_rne_joint", 0)
                        print(
                            f"[PAYLOAD PREFLIGHT PASS] {cfg.name} [{pid}] {reg}({t}): "
                            f"samples={rep['samples_checked']}, "
                            f"min_self={rep['min_self_distance_m'] * 1000:.1f} mm, "
                            f"min_floor={rep['min_floor_distance_m'] * 1000:.1f} mm, "
                            f"min_z={rep['min_link_z_m'] * 1000:.1f} mm, "
                            f"peak_rne={util_pct:.1f}% (J{worst_j})"
                        )
        return 0

    for rname in _selected_robots(args.robot):
        cfg = load_robot_config(rname)
        calib = load_kinematics_calibration(
            cfg.calibration_file,
            robot=cfg.name,
            serial_number=cfg.expected_sn,
            expected_sha256=cfg.calibration_sha256 or None,
        )
        for reg in regimes:
            tiers = ("low", "med", "high") if (reg in ("d1", "d2") and args.regime == "all") else (args.tier,)
            for t in tiers:
                plan = _build_plan_for_regime(cfg, calib, reg, tier=t)
                rep = run_gate1_preflight(cfg, calib, plan)
                print(
                    f"[PREFLIGHT PASS] {cfg.name} {reg}({t}): samples={rep['samples_checked']}, "
                    f"min_self={rep['min_self_distance_m'] * 1000:.1f} mm, "
                    f"min_floor={rep['min_floor_distance_m'] * 1000:.1f} mm, "
                    f"min_z={rep['min_link_z_m'] * 1000:.1f} mm"
                )
    return 0


def _run_collect(
    *,
    robot: str,
    regime: str,
    tier: str = "low",
    poses: Sequence[str] | None = None,
    ip: str | None = None,
    confirm_real: bool = False,
    dry_run: bool = False,
    skip_tier_check: bool = False,
) -> int:
    cfg = load_robot_config(robot)
    calib = load_kinematics_calibration(
        cfg.calibration_file,
        robot=cfg.name,
        serial_number=cfg.expected_sn,
        expected_sha256=cfg.calibration_sha256 or None,
    )
    plan = _build_plan_for_regime(cfg, calib, regime, tier=tier, poses=poses)
    rep = run_acquisition_pipeline(
        cfg,
        calib,
        plan,
        ip=ip,
        confirm_real=confirm_real,
        dry_run=dry_run,
        require_tier_progression=not skip_tier_check,
    )
    print(json.dumps(rep, indent=2))
    if dry_run:
        return 0
    return 0 if rep.get("qa_passed") else 1


def cli_collect_static(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="collect-static")
    parser.add_argument("--robot", choices=ROBOT_NAMES, required=True)
    parser.add_argument("--regime", choices=("s1", "s2"), required=True)
    parser.add_argument(
        "--poses", default=None, help="comma-separated S1 pose IDs for smoke testing, e.g. 0,1,9"
    )
    parser.add_argument("--ip", default=None)
    parser.add_argument("--confirm-real", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    pose_list = [p.strip() for p in args.poses.split(",") if p.strip()] if args.poses else None
    return _run_collect(
        robot=args.robot,
        regime=args.regime,
        poses=pose_list,
        ip=args.ip,
        confirm_real=args.confirm_real,
        dry_run=args.dry_run,
    )


def cli_collect_sweep(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="collect-sweep")
    parser.add_argument("--robot", choices=ROBOT_NAMES, required=True)
    parser.add_argument("--regime", choices=("q1", "q2"), required=True)
    parser.add_argument("--ip", default=None)
    parser.add_argument("--confirm-real", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    return _run_collect(
        robot=args.robot,
        regime=args.regime,
        ip=args.ip,
        confirm_real=args.confirm_real,
        dry_run=args.dry_run,
    )


def cli_collect_dynamic(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="collect-dynamic")
    parser.add_argument("--robot", choices=ROBOT_NAMES, required=True)
    parser.add_argument("--regime", choices=("d1", "d2"), required=True)
    parser.add_argument("--tier", choices=("low", "med", "high"), required=True)
    parser.add_argument("--ip", default=None)
    parser.add_argument("--confirm-real", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    return _run_collect(
        robot=args.robot,
        regime=args.regime,
        tier=args.tier,
        ip=args.ip,
        confirm_real=args.confirm_real,
        dry_run=args.dry_run,
    )


def cli_collect_ft(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="collect-ft")
    parser.add_argument("--robot", choices=ROBOT_NAMES, required=True)
    parser.add_argument("--payload", choices=("0kg", "1kg", "3kg"), required=True)
    parser.add_argument("--regime", choices=("ft_s1", "ft_d2", "all"), default="all")
    parser.add_argument("--tier", choices=("low", "med", "all"), default="all")
    parser.add_argument(
        "--poses",
        default=None,
        help="comma-separated F/T pose IDs for smoke testing, e.g. ft_p00_zp,ft_p01_zn",
    )
    parser.add_argument("--ip", default=None)
    parser.add_argument(
        "--probe-semantics",
        action="store_true",
        help="stationary check of set_tcp_load impact on estimated_tau and F/T readings (no motion)",
    )
    parser.add_argument("--confirm-real", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-tier-check", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_robot_config(args.robot)
    calib = load_kinematics_calibration(
        cfg.calibration_file,
        robot=cfg.name,
        serial_number=cfg.expected_sn,
        expected_sha256=cfg.calibration_sha256 or None,
    )
    payload_spec = load_ft_payload_spec(args.payload, cfg.name)

    if args.probe_semantics:
        rep = probe_ft_tcp_load_semantics(
            cfg, calib, payload_spec, ip=args.ip, confirm_real=args.confirm_real
        )
        print(json.dumps(rep, indent=2))
        return 0

    pose_list = [p.strip() for p in args.poses.split(",") if p.strip()] if args.poses else None
    plans: list[Any] = []
    if args.regime in ("ft_s1", "all"):
        plans.append(build_ft_static_plan(cfg, calib, pose_subset=pose_list))
    if args.regime in ("ft_d2", "all"):
        tiers = ("low", "med") if args.tier == "all" else (args.tier,)
        for tier in tiers:
            plans.append(build_ft_d2_plan(cfg, calib, speed_tier=tier))

    reports: list[dict[str, Any]] = []
    for plan in plans:
        rep = run_ft_acquisition_pipeline(
            cfg,
            calib,
            payload_spec,
            plan,
            ip=args.ip,
            confirm_real=args.confirm_real,
            dry_run=args.dry_run,
            require_tier_progression=not args.skip_tier_check,
        )
        reports.append(rep)
        if not args.dry_run and not rep.get("qa_passed"):
            print(json.dumps({"reports": reports}, indent=2))
            return 1

    print(json.dumps(reports[0] if len(reports) == 1 else {"reports": reports}, indent=2))
    return 0


def cli_collect_payload(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="collect-payload")
    parser.add_argument("--robot", choices=ROBOT_NAMES, required=True)
    parser.add_argument(
        "--payload", required=True, help="direct-flange payload id from configs/payloads.yaml"
    )
    parser.add_argument("--regime", choices=("s1", "s2", "q1", "q2", "d1", "d2", "all"), default="all")
    parser.add_argument("--tier", choices=("low", "med", "high", "all"), default="all")
    parser.add_argument(
        "--poses",
        default=None,
        help="comma-separated S1 pose IDs for smoke testing, e.g. 0,1,9",
    )
    parser.add_argument("--ip", default=None)
    parser.add_argument("--confirm-real", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-tier-check", action="store_true")
    parser.add_argument("--csv", action="store_true", help="also emit raw_timeseries.csv when below 9.5 MB")
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="skip rebuilding datasets/INDEX.json after each run (for parallel multi-arm acquisition)",
    )
    args = parser.parse_args(argv)

    cfg = load_robot_config(args.robot)
    calib = load_kinematics_calibration(
        cfg.calibration_file,
        robot=cfg.name,
        serial_number=cfg.expected_sn,
        expected_sha256=cfg.calibration_sha256 or None,
    )
    payload_spec = load_direct_payload_spec(args.payload, cfg.name)
    worst_env = worst_direct_payload_spec(cfg.name)

    pose_list = [p.strip() for p in args.poses.split(",") if p.strip()] if args.poses else None
    regimes = ("s1", "s2", "q1", "q2", "d1", "d2") if args.regime == "all" else (args.regime,)
    plans: list[Any] = []
    for reg in regimes:
        if reg in ("d1", "d2"):
            tiers = ("low", "med", "high") if args.tier == "all" else (args.tier,)
            for t in tiers:
                plans.append(_build_plan_for_regime(cfg, calib, reg, tier=t, tool_envelope=worst_env))
        else:
            plans.append(
                _build_plan_for_regime(
                    cfg,
                    calib,
                    reg,
                    poses=pose_list if reg == "s1" else None,
                    tool_envelope=worst_env,
                )
            )

    reports: list[dict[str, Any]] = []
    for plan in plans:
        rep = run_payload_acquisition_pipeline(
            cfg,
            calib,
            payload_spec,
            plan,
            ip=args.ip,
            confirm_real=args.confirm_real,
            dry_run=args.dry_run,
            require_tier_progression=not args.skip_tier_check,
            write_csv=args.csv,
            rebuild_index=not args.no_index,
        )
        reports.append(rep)
        if not args.dry_run and not rep.get("qa_passed"):
            print(json.dumps({"reports": reports}, indent=2))
            return 1

    print(json.dumps(reports[0] if len(reports) == 1 else {"reports": reports}, indent=2))
    return 0


def cli_dataset_qa(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dataset-qa")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--promote", action="store_true", help="promote PASS staging run into datasets/")
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="validate subset smoke runs without requiring full 20 S1 / 24 FT S1 poses",
    )
    args = parser.parse_args(argv)
    if args.promote and args.allow_subset:
        parser.error("--promote cannot be combined with --allow-subset")

    ds = load_dataset(args.run_dir, require_pass=False)
    cfg = load_robot_config(ds.manifest.robot_name)
    calib = load_kinematics_calibration(
        cfg.calibration_file,
        robot=cfg.name,
        serial_number=cfg.expected_sn,
        expected_sha256=cfg.calibration_sha256 or None,
    )
    raw: dict[str, Any] = {
        "timestamp_us": ds.columns["timestamp_us"],
        "host_mono_ns": ds.columns["host_mono_ns"],
        "segment_id": ds.columns["segment_id"],
        "state": ds.columns["state"],
        "mode": ds.columns["mode"],
        "cmd_num": ds.columns["cmd_num"],
        "target_q": ds.target_q,
        "target_qd": ds.target_qd,
        "target_qdd": ds.target_qdd,
        "actual_q": ds.q,
        "actual_qd": ds.qd_raw,
        "actual_qdd": ds.qdd_raw,
        "actual_current": ds.actual_current,
        "estimated_tau": ds.estimated_tau,
    }
    if ds.cmd_q is not None:
        raw["cmd_q"] = ds.cmd_q
    if ds.ft_raw is not None and ds.ft_ext is not None:
        raw["ft_raw_force"] = ds.ft_raw
        raw["ft_ext_force"] = ds.ft_ext
    cleaned = clean_and_differentiate(raw)
    cleaned["run_id"] = ds.manifest.run_id
    target_hz = int(ds.manifest.sampling_stats.get("target_hz", 250))
    payload_spec: ToolEnvelopeSpec | None = None
    if (
        ds.ft_raw is None
        and ds.manifest.payload_config
        and ds.manifest.payload_config.get("mount_mode") == "direct_flange"
        and "payload_id" in ds.manifest.payload_config
    ):
        payload_spec = load_direct_payload_spec(str(ds.manifest.payload_config["payload_id"]), cfg.name)
    passed, summary, sampling_stats = evaluate_dataset_qa(
        cfg,
        ds.manifest.regime,
        cleaned,
        allow_subset=args.allow_subset,
        target_hz=target_hz,
        calib=calib,
        payload_spec=payload_spec,
    )

    if args.promote and passed:
        manifest_dict = ds.manifest.to_dict()
        manifest_dict["qa_status"] = "PASS"
        manifest_dict["qa_checks"] = summary.qa_checks
        manifest_dict["sampling_stats"] = sampling_stats
        new_manifest = DatasetManifest.from_dict(manifest_dict)
        cols = dict(ds.columns)
        for j in range(cfg.dof):
            cols[f"qd_filt_J{j + 1}_rad_s"] = cleaned["qd_filt"][:, j]
            cols[f"qdd_filt_J{j + 1}_rad_s2"] = cleaned["qdd_filt"][:, j]
        save_dataset(
            args.run_dir,
            new_manifest,
            summary,
            cols,
            write_npz=(args.run_dir / "raw_timeseries.npz").is_file(),
            max_csv_bytes=9_500_000 if (args.run_dir / "raw_timeseries.csv").is_file() else 0,
        )
        if (
            ds.ft_raw is not None
            and ds.manifest.ft_sensor_info
            and ds.manifest.payload_config
            and "payload_id" in ds.manifest.payload_config
        ):
            sensor_sn = ds.manifest.ft_sensor_info.get("serial_number", "ft")
            pid = str(ds.manifest.payload_config["payload_id"])
            dest = (
                DATASETS_FT_ROOT
                / f"{cfg.name}_{cfg.expected_sn}_{sensor_sn}"
                / pid
                / ds.manifest.regime
                / ds.manifest.run_id
            )
        elif payload_spec is not None:
            dest = cfg.payload_dataset_root(payload_spec.payload_id) / ds.manifest.regime / ds.manifest.run_id
        else:
            dest = cfg.payload_dataset_root("0kg") / ds.manifest.regime / ds.manifest.run_id
        if args.run_dir.resolve() != dest.resolve():
            final = promote_staging_to_datasets(args.run_dir, dest)
            print(f"[PROMOTED] {final}")
    print(json.dumps(summary.to_dict(), indent=2))
    return 0 if passed else 1


def cli_dataset_index(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dataset-index")
    parser.add_argument("--datasets-root", type=Path, default=DATASETS_ROOT)
    args = parser.parse_args(argv)
    index = build_datasets_index(args.datasets_root)
    print(json.dumps({"total_runs": index["total_runs"], "robots": index["robots"]}, indent=2))
    return 0


if __name__ == "__main__":
    print(
        "Use dedicated subcommands: calib-sync, rt-probe, traj-preflight, "
        "collect-*, dataset-qa, dataset-index",
        file=sys.stderr,
    )
    raise SystemExit(2)
