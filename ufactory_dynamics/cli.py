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
    export_kinematics_calibration,
    load_kinematics_calibration,
    verify_calibration_with_controller,
)
from .cleaning import clean_and_differentiate
from .config import (
    CONFIGS_ROOT,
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
from .session import _connect_arm, run_acquisition_pipeline, run_firmware_semantics_probe
from .trajectories import (
    build_d1_plan,
    build_d2_plan,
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
) -> Any:
    if regime == "s1":
        return build_s1_plan(cfg, pose_subset=poses)
    if regime == "s2":
        return build_s2_plan(cfg, calib)
    if regime == "q1":
        return build_q1_plan(cfg, calib)
    if regime == "q2":
        return build_q2_plan(cfg, calib)
    if regime == "d1":
        return build_d1_plan(cfg, calib, speed_tier=tier)
    if regime == "d2":
        return build_d2_plan(cfg, calib, speed_tier=tier)
    raise ValueError(f"unsupported regime: {regime!r}")


def cli_traj_preflight(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="traj-preflight")
    parser.add_argument("--robot", choices=(*ROBOT_NAMES, "all"), required=True)
    parser.add_argument("--regime", choices=("s1", "s2", "q1", "q2", "d1", "d2", "all"), default="all")
    parser.add_argument("--tier", choices=("low", "med", "high"), default="high")
    args = parser.parse_args(argv)

    regimes = ("s1", "s2", "q1", "q2", "d1", "d2") if args.regime == "all" else (args.regime,)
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


def cli_dataset_qa(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dataset-qa")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--promote", action="store_true", help="promote PASS staging run into datasets/")
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="validate subset smoke runs without requiring full 20 S1 poses (cannot combine with --promote)",
    )
    args = parser.parse_args(argv)
    if args.promote and args.allow_subset:
        parser.error("--promote cannot be combined with --allow-subset")

    ds = load_dataset(args.run_dir, require_pass=False)
    cfg = load_robot_config(ds.manifest.robot_name)
    raw = {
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
    cleaned = clean_and_differentiate(raw)
    cleaned["run_id"] = ds.manifest.run_id
    passed, summary, sampling_stats = evaluate_dataset_qa(
        cfg, ds.manifest.regime, cleaned, allow_subset=args.allow_subset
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
        )
        dest = cfg.dataset_root / ds.manifest.regime / ds.manifest.run_id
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
