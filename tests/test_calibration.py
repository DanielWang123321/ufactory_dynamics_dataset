"""Offline unit tests for Schema v1 calibrations, POE reconstruction, and preflight XMLs."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from ufactory_dynamics_dataset.calibration import (
    ArmKinematicEnv,
    CalibrationError,
    decode_kinematics_payload,
    decode_poe_kinematics_payload,
    load_kinematics_calibration,
    matrix_to_rpy,
)
from ufactory_dynamics_dataset.config import ROBOT_NAMES, load_robot_config


def test_all_five_calibrations_and_preflight_models_valid() -> None:
    for rname in ROBOT_NAMES:
        cfg = load_robot_config(rname)
        calib = load_kinematics_calibration(
            cfg.calibration_file,
            robot=cfg.name,
            serial_number=cfg.expected_sn,
            expected_sha256=cfg.calibration_sha256,
        )
        assert calib.robot_key == cfg.name
        env = ArmKinematicEnv(cfg, calib)
        res = env.evaluate_pose(np.asarray(cfg.center_q_rad))
        assert res["ok"], f"{rname} center_q failed: {res}"


def test_calibration_fail_closed_checks() -> None:
    cfg = load_robot_config("xarm6")
    with pytest.raises(CalibrationError, match="SHA-256"):
        load_kinematics_calibration(cfg.calibration_file, expected_sha256="0" * 64)
    with pytest.raises(CalibrationError, match="serial_number"):
        load_kinematics_calibration(cfg.calibration_file, serial_number="WRONG_SERIAL_0000")
    with pytest.raises(CalibrationError, match="robot_key"):
        load_kinematics_calibration(cfg.calibration_file, robot="lite6")


def test_port502_degeneracy_guard_and_poe_roundtrip() -> None:
    import struct

    # Build a synthetic degenerate port-502 packet (>2m offset) -> must raise
    bad_vals = [0.0] * 42
    bad_vals[7] = -31.9366
    pkt = bytearray(11)
    pkt[8] = 1
    pkt[9] = 5
    pkt[10] = 5
    pkt.extend(struct.pack("<42f", *bad_vals))
    with pytest.raises(CalibrationError, match="parallel-axis degeneracy"):
        decode_kinematics_payload(bytes(pkt), serial_number="XF130505D43A02")

    # Build exact nominal POE screws from xarm5_preflight.xml and check exact roundtrip
    cfg = load_robot_config("xarm5")
    model = mujoco.MjModel.from_xml_path(str(cfg.preflight_xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    screws = []
    for i in range(1, cfg.dof + 1):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")
        bid = int(model.jnt_bodyid[jid])
        w = data.xmat[bid].reshape(3, 3) @ model.jnt_axis[jid]
        p = data.xpos[bid]
        v = -np.cross(w, p)
        screws.append(np.concatenate([w, v]).tolist())

    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    homes = np.eye(4, dtype=np.float64)
    homes[:3, :3] = data.site_xmat[sid].reshape(3, 3)
    homes[:3, 3] = data.site_xpos[sid]

    payload = decode_poe_kinematics_payload(screws, homes.tolist(), cfg=cfg, serial_number=cfg.expected_sn)
    for i in range(1, cfg.dof + 1):
        bid = int(model.jnt_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")])
        j = payload["joints"][f"joint{i}"]
        np.testing.assert_allclose([j["x"], j["y"], j["z"]], model.body_pos[bid], atol=1e-6)
        nom_rpy = matrix_to_rpy(
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            )
            if np.allclose(model.body_quat[bid], [1, 0, 0, 0])
            else data.xmat[bid].reshape(3, 3)
        )
        assert nom_rpy.shape == (3,)
