"""Per-unit kinematic calibration loader, POE/502 exporter, and read-only FK verifier."""

from __future__ import annotations

import hashlib
import math
import socket
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from .config import CONFIGS_ROOT, REPO_ROOT, RobotConfig, canonical_robot_name

_CALIBRATION_ROOT_KEYS = frozenset({"schema_version", "robot_key", "serial_number", "units", "joints"})
_JOINT_AXIS_KEYS = frozenset({"x", "y", "z", "roll", "pitch", "yaw"})


class CalibrationError(ValueError):
    """Raised when kinematic calibration is missing, malformed, or mismatches hardware."""


@dataclass(frozen=True)
class KinematicsCalibration:
    """Validated per-unit schema-v1 kinematic calibration."""

    schema_version: int
    robot_key: str
    raw_robot_key: str
    serial_number: str
    position_unit: str
    angle_unit: str
    joints: dict[str, dict[str, float]]
    source_path: Path
    sha256: str


def rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert extrinsic XYZ roll-pitch-yaw (rad) to quaternion ``[w, x, y, z]``."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    quat = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )
    return quat / np.linalg.norm(quat)


def quat_wxyz_to_rpy(quat: Sequence[float]) -> np.ndarray:
    """Convert quaternion ``[w, x, y, z]`` to extrinsic XYZ roll-pitch-yaw (rad)."""
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    q = q / np.linalg.norm(q)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi * 0.5, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert roll-pitch-yaw (rad) to rotation matrix ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(rot: np.ndarray) -> np.ndarray:
    """Extract extrinsic XYZ roll-pitch-yaw (rad) from a 3x3 rotation matrix."""
    quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(rot, dtype=np.float64).reshape(9))
    return quat_wxyz_to_rpy(quat)


def _pose_to_se3(pose_mm_rad: Sequence[float]) -> np.ndarray:
    arr = np.asarray(pose_mm_rad, dtype=np.float64).reshape(6)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rpy_to_matrix(float(arr[3]), float(arr[4]), float(arr[5]))
    mat[:3, 3] = arr[:3]
    return mat


def _se3_to_pose(mat: np.ndarray) -> np.ndarray:
    rpy = matrix_to_rpy(mat[:3, :3])
    return np.array([mat[0, 3], mat[1, 3], mat[2, 3], rpy[0], rpy[1], rpy[2]], dtype=np.float64)


def flange_m_quat_to_tcp_mm_rpy(
    pos_m: Sequence[float],
    quat_wxyz: Sequence[float],
    tcp_offset_mm_rad: Sequence[float] | None = None,
) -> np.ndarray:
    """Convert flange ``(pos_m, quat_wxyz)`` to controller TCP ``[mm, rad]``."""
    pos_mm = np.asarray(pos_m, dtype=np.float64).reshape(3) * 1000.0
    rpy = quat_wxyz_to_rpy(quat_wxyz)
    flange = np.concatenate([pos_mm, rpy])
    if tcp_offset_mm_rad is None:
        return flange
    return _se3_to_pose(_pose_to_se3(flange) @ _pose_to_se3(tcp_offset_mm_rad))


def _validate_joints(joints: Mapping[str, Any], *, dof: int, source: str) -> dict[str, dict[str, float]]:
    expected = tuple(f"joint{i}" for i in range(1, dof + 1))
    actual = set(map(str, joints.keys()))
    if actual != set(expected):
        raise CalibrationError(f"{source}: joint keys mismatch; expected={expected}, got={sorted(actual)}")
    validated: dict[str, dict[str, float]] = {}
    for name in expected:
        entry = joints[name]
        if not isinstance(entry, Mapping) or set(map(str, entry.keys())) != _JOINT_AXIS_KEYS:
            raise CalibrationError(f"{source}: {name} must contain {sorted(_JOINT_AXIS_KEYS)}")
        axis_map: dict[str, float] = {}
        for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
            val = entry[axis]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise CalibrationError(f"{source}: {name}.{axis} must be finite numeric")
            fval = float(val)
            limit = 2.0 if axis in ("x", "y", "z") else 2.0 * math.pi
            if abs(fval) > limit:
                raise CalibrationError(f"{source}: {name}.{axis}={fval} exceeds ±{limit}")
            axis_map[axis] = fval
        validated[name] = axis_map
    return validated


def _expected_dof(robot_key: str) -> int:
    return {"xarm5": 5, "xarm6": 6, "xarm7": 7, "lite6": 6, "uf850": 6}[robot_key]


def load_kinematics_calibration(
    yaml_path: str | Path,
    *,
    robot: str | None = None,
    serial_number: str | None = None,
    expected_sha256: str | None = None,
) -> KinematicsCalibration:
    """Load and strictly validate a schema-v1 kinematic calibration YAML file."""
    path = Path(yaml_path).expanduser().resolve()
    if not path.is_file():
        raise CalibrationError(f"calibration YAML not found: {path}")
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise CalibrationError(
            f"{path}: calibration SHA-256 mismatch ({digest} != expected {expected_sha256})"
        )
    data = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(data, Mapping) or set(map(str, data.keys())) != _CALIBRATION_ROOT_KEYS:
        raise CalibrationError(f"{path}: invalid root fields")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise CalibrationError(f"{path}: schema_version must be 1")

    raw_key = str(data["robot_key"]).strip()
    robot_key = canonical_robot_name(raw_key)
    if robot is not None and robot_key != canonical_robot_name(robot):
        raise CalibrationError(f"{path}: robot_key {robot_key!r} != requested {robot!r}")

    file_sn = str(data["serial_number"]).strip()
    if len(file_sn) < 8:
        raise CalibrationError(f"{path}: invalid serial_number {file_sn!r}")
    if serial_number is not None and file_sn != serial_number.strip():
        raise CalibrationError(f"{path}: serial_number {file_sn!r} != hardware {serial_number!r}")

    units = data["units"]
    if not isinstance(units, Mapping) or units.get("position") != "m" or units.get("angle") != "rad":
        raise CalibrationError(f"{path}: units must be position='m' and angle='rad'")

    joints = _validate_joints(data["joints"], dof=_expected_dof(robot_key), source=str(path))
    return KinematicsCalibration(
        schema_version=1,
        robot_key=robot_key,
        raw_robot_key=raw_key,
        serial_number=file_sn,
        position_unit="m",
        angle_unit="rad",
        joints=joints,
        source_path=path,
        sha256=digest,
    )


def apply_calibration_to_model(
    model: mujoco.MjModel,
    calibration: KinematicsCalibration,
    data: mujoco.MjData | None = None,
) -> None:
    """Patch a MuJoCo preflight model in-place with per-unit joint origin calibration."""
    dof = _expected_dof(calibration.robot_key)
    for idx in range(1, dof + 1):
        jname = f"joint{idx}"
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            raise CalibrationError(f"preflight model missing {jname!r}")
        bid = int(model.jnt_bodyid[jid])
        p = calibration.joints[jname]
        model.body_pos[bid] = (p["x"], p["y"], p["z"])
        model.body_quat[bid] = rpy_to_quat_wxyz(p["roll"], p["pitch"], p["yaw"])
    mujoco.mj_forward(model, data if data is not None else mujoco.MjData(model))


@dataclass(frozen=True)
class ToolEnvelopeSpec:
    """Rigid end-effector sensor and/or payload collision and inertia envelope specification."""

    payload_id: str
    description: str
    sensor_model: str | None
    sensor_mass_kg: float
    sensor_length_m: float
    sensor_radius_m: float
    sensor_com_flange_mm: tuple[float, float, float]
    sensor_hull_stl: Path | None
    external_mass_kg: float
    payload_height_m: float
    payload_radius_m: float
    com_sensor_output_mm: tuple[float, float, float]
    total_mass_kg: float
    total_com_flange_mm: tuple[float, float, float]
    radial_pad_m: float
    axial_pad_m: float
    min_self_distance_m: float
    min_floor_distance_m: float
    park_q_rad: tuple[float, ...]
    target_hz: int
    servo_dt_s: float
    mount_mode: str = "ft_sensor"
    diaginertia_kg_m2: tuple[float, float, float] | None = None
    measured_mass_ref_kg: float | None = None
    max_rne_torque_utilization: float = 0.85
    max_tcp_offset_xyz_mm: float | None = None

    def to_manifest_dict(self) -> dict[str, Any]:
        """Return simulator-agnostic JSON-serializable payload config metadata."""
        if self.mount_mode == "direct_flange":
            out: dict[str, Any] = {
                "mount_mode": "direct_flange",
                "payload_id": self.payload_id,
                "description": self.description,
                "nominal_mass_kg": self.external_mass_kg,
                "payload_height_m": self.payload_height_m,
                "payload_diameter_m": 2.0 * self.payload_radius_m,
                "com_flange_mm": list(self.total_com_flange_mm),
                "total_flange_mass_kg": self.total_mass_kg,
                "total_flange_com_mm": list(self.total_com_flange_mm),
                "radial_pad_m": self.radial_pad_m,
                "axial_pad_m": self.axial_pad_m,
                "min_self_distance_m": self.min_self_distance_m,
                "min_floor_distance_m": self.min_floor_distance_m,
                "park_q_deg": np.round(np.rad2deg(self.park_q_rad), 4).tolist(),
                "target_hz": self.target_hz,
                "servo_dt_s": self.servo_dt_s,
            }
            if self.measured_mass_ref_kg is not None:
                out["measured_mass_ref_kg"] = self.measured_mass_ref_kg
            if self.diaginertia_kg_m2 is not None:
                out["diaginertia_kg_m2"] = list(self.diaginertia_kg_m2)
            return out
        return {
            "payload_id": self.payload_id,
            "description": self.description,
            "sensor_model": self.sensor_model,
            "sensor_mass_kg": self.sensor_mass_kg,
            "sensor_length_m": self.sensor_length_m,
            "external_mass_kg": self.external_mass_kg,
            "payload_height_m": self.payload_height_m,
            "payload_diameter_m": 2.0 * self.payload_radius_m,
            "com_sensor_output_mm": list(self.com_sensor_output_mm),
            "total_flange_mass_kg": self.total_mass_kg,
            "total_flange_com_mm": list(self.total_com_flange_mm),
            "radial_pad_m": self.radial_pad_m,
            "axial_pad_m": self.axial_pad_m,
            "min_self_distance_m": self.min_self_distance_m,
            "min_floor_distance_m": self.min_floor_distance_m,
            "park_q_deg": np.round(np.rad2deg(self.park_q_rad), 4).tolist(),
            "target_hz": self.target_hz,
            "servo_dt_s": self.servo_dt_s,
        }


def _solid_cylinder_diaginertia(
    mass_kg: float, radius_m: float, height_m: float
) -> tuple[float, float, float]:
    if mass_kg <= 0.0:
        return (0.0, 0.0, 0.0)
    if radius_m <= 0.0 or height_m <= 0.0:
        return (1e-6, 1e-6, 1e-6)
    ixx = mass_kg * (3.0 * radius_m * radius_m + height_m * height_m) / 12.0
    izz = 0.5 * mass_kg * radius_m * radius_m
    return (float(ixx), float(ixx), float(izz))


def load_direct_payload_specs(
    robot_name: str,
    *,
    config_path: Path | None = None,
) -> dict[str, ToolEnvelopeSpec]:
    """Load allowed direct-flange payload envelopes for ``robot_name`` from ``configs/payloads.yaml``."""
    rname = canonical_robot_name(robot_name)
    path = Path(config_path) if config_path else CONFIGS_ROOT / "payloads.yaml"
    if not path.is_file():
        raise CalibrationError(f"direct payload config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    robots_map = raw.get("robots", {})
    if rname not in robots_map:
        raise CalibrationError(f"robot {rname!r} missing from {path}")
    rob_cfg = robots_map[rname]
    rated_kg = float(rob_cfg["rated_payload_kg"])
    allowed = [str(item) for item in rob_cfg.get("allowed_payloads", [])]
    dof = _expected_dof(rname)
    park_deg = rob_cfg.get("park_q_deg", [0.0] * dof)
    if len(park_deg) != dof:
        raise CalibrationError(f"{path}: {rname}.park_q_deg length {len(park_deg)} != dof {dof}")
    park_rad = tuple(float(v) for v in np.deg2rad(park_deg))

    sampling = raw["sampling"]
    env_cfg = raw["safety_envelope"]
    payloads_raw = raw["payloads"]

    out: dict[str, ToolEnvelopeSpec] = {}
    for pid in allowed:
        if pid not in payloads_raw:
            raise CalibrationError(f"{path}: allowed payload {pid!r} for {rname!r} not defined")
        pdata = payloads_raw[pid]
        mass_kg = float(pdata["nominal_mass_kg"])
        if mass_kg > rated_kg + 1e-9:
            raise CalibrationError(
                f"{path}: payload {pid!r} ({mass_kg:.3f} kg) exceeds "
                f"{rname!r} rated payload ({rated_kg:.3f} kg)"
            )
        diam_m = float(pdata["cylinder_diameter_m"])
        height_m = float(pdata["cylinder_height_m"])
        radius_m = 0.5 * diam_m
        com_mm = tuple(float(v) for v in pdata["com_flange_mm"])
        diag_raw = pdata.get("diaginertia_kg_m2")
        diag = (
            tuple(float(v) for v in diag_raw)
            if diag_raw is not None
            else _solid_cylinder_diaginertia(mass_kg, radius_m, height_m)
        )
        meas_ref = pdata.get("measured_mass_ref_kg")
        out[pid] = ToolEnvelopeSpec(
            payload_id=pid,
            description=str(pdata["description"]),
            sensor_model=None,
            sensor_mass_kg=0.0,
            sensor_length_m=0.0,
            sensor_radius_m=0.0,
            sensor_com_flange_mm=(0.0, 0.0, 0.0),
            sensor_hull_stl=None,
            external_mass_kg=mass_kg,
            payload_height_m=height_m,
            payload_radius_m=radius_m,
            com_sensor_output_mm=com_mm,
            total_mass_kg=mass_kg,
            total_com_flange_mm=com_mm,
            radial_pad_m=float(env_cfg["radial_pad_m"]),
            axial_pad_m=float(env_cfg["axial_pad_m"]),
            min_self_distance_m=float(env_cfg["min_self_distance_m"]),
            min_floor_distance_m=float(env_cfg["min_floor_distance_m"]),
            park_q_rad=park_rad,
            target_hz=int(sampling["target_hz"]),
            servo_dt_s=float(sampling["servo_dt_s"]),
            mount_mode="direct_flange",
            diaginertia_kg_m2=diag,
            measured_mass_ref_kg=float(meas_ref) if meas_ref is not None else None,
            max_rne_torque_utilization=float(env_cfg.get("max_rne_torque_utilization", 0.85)),
            max_tcp_offset_xyz_mm=float(env_cfg.get("max_tcp_offset_xyz_mm", 1.0)),
        )
    return out


def load_direct_payload_spec(
    payload_id: str,
    robot_name: str,
    *,
    config_path: Path | None = None,
) -> ToolEnvelopeSpec:
    """Return one validated direct-flange :class:`ToolEnvelopeSpec`, failing closed if disallowed."""
    rname = canonical_robot_name(robot_name)
    specs = load_direct_payload_specs(rname, config_path=config_path)
    if payload_id not in specs:
        allowed = tuple(specs)
        raise CalibrationError(
            f"direct payload {payload_id!r} is not allowed for {rname!r}; allowed={allowed}"
        )
    return specs[payload_id]


def worst_direct_payload_spec(
    robot_name: str,
    *,
    config_path: Path | None = None,
) -> ToolEnvelopeSpec:
    """Return the largest-envelope allowed direct payload for ``robot_name``."""
    specs = load_direct_payload_specs(robot_name, config_path=config_path)
    if not specs:
        raise CalibrationError(f"no direct payloads are allowed for {robot_name!r}")
    return max(specs.values(), key=lambda s: (s.payload_radius_m, s.payload_height_m, s.total_mass_kg))


def load_ft_payload_specs(
    robot_name: str = "xarm6",
    *,
    config_path: Path | None = None,
) -> dict[str, ToolEnvelopeSpec]:
    """Load all F/T sensor payload envelopes for ``robot_name`` from ``configs/ft_payloads.yaml``."""
    rname = canonical_robot_name(robot_name)
    path = Path(config_path) if config_path else CONFIGS_ROOT / "ft_payloads.yaml"
    if not path.is_file():
        raise CalibrationError(f"F/T payload config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sensor = raw["sensor"]
    env_cfg = raw["safety_envelope"]
    park_map = env_cfg["park_q_deg"]
    if rname not in park_map:
        raise CalibrationError(f"park_q_deg missing robot {rname!r} in {path}")
    park_rad = tuple(float(v) for v in np.deg2rad(park_map[rname]))
    stl_path = (REPO_ROOT / str(sensor["collision_stl"])).resolve()
    if not stl_path.is_file():
        raise CalibrationError(f"F/T sensor collision STL not found: {stl_path}")

    out: dict[str, ToolEnvelopeSpec] = {}
    for pid, pdata in raw["payloads"].items():
        key = str(pid)
        diam_m = float(pdata["cylinder_diameter_m"])
        out[key] = ToolEnvelopeSpec(
            payload_id=key,
            description=str(pdata["description"]),
            sensor_model=str(sensor["model"]),
            sensor_mass_kg=float(sensor["mass_kg"]),
            sensor_length_m=float(sensor["length_m"]),
            sensor_radius_m=float(sensor["radius_m"]),
            sensor_com_flange_mm=tuple(float(v) for v in sensor["com_flange_mm"]),
            sensor_hull_stl=stl_path,
            external_mass_kg=float(pdata["external_mass_kg"]),
            payload_height_m=float(pdata["cylinder_height_m"]),
            payload_radius_m=0.5 * diam_m,
            com_sensor_output_mm=tuple(float(v) for v in pdata["com_sensor_output_mm"]),
            total_mass_kg=float(pdata["total_flange_mass_kg"]),
            total_com_flange_mm=tuple(float(v) for v in pdata["total_flange_com_mm"]),
            radial_pad_m=float(env_cfg["radial_pad_m"]),
            axial_pad_m=float(env_cfg["axial_pad_m"]),
            min_self_distance_m=float(env_cfg["min_self_distance_m"]),
            min_floor_distance_m=float(env_cfg["min_floor_distance_m"]),
            park_q_rad=park_rad,
            target_hz=int(sensor["target_hz"]),
            servo_dt_s=float(sensor["servo_dt_s"]),
        )
    return out


def load_ft_payload_spec(
    payload_id: str,
    robot_name: str = "xarm6",
    *,
    config_path: Path | None = None,
) -> ToolEnvelopeSpec:
    """Return one validated :class:`ToolEnvelopeSpec` for ``payload_id``."""
    specs = load_ft_payload_specs(robot_name, config_path=config_path)
    if payload_id not in specs:
        raise CalibrationError(f"unknown F/T payload_id {payload_id!r}; expected {tuple(specs)}")
    return specs[payload_id]


class ArmKinematicEnv:
    """Self-contained kinematic, floor-clearance, and self-collision evaluator."""

    def __init__(
        self,
        cfg: RobotConfig,
        calib: KinematicsCalibration,
        *,
        query_margin: float = 0.08,
        tool_envelope: ToolEnvelopeSpec | None = None,
    ) -> None:
        self.cfg = cfg
        self.calib = calib
        self.tool_envelope = tool_envelope
        self._extra_tip_site_ids: list[int] = []
        self._spec_for_dyn: mujoco.MjSpec | None = None
        self._dyn_model: mujoco.MjModel | None = None
        self._dyn_data: mujoco.MjData | None = None

        if tool_envelope is None:
            self.model = mujoco.MjModel.from_xml_path(str(cfg.preflight_xml))
            self.data = mujoco.MjData(self.model)
            apply_calibration_to_model(self.model, calib, self.data)
            active = self.model.geom_contype.astype(bool) | self.model.geom_conaffinity.astype(bool)
            self.model.geom_margin[active] = float(query_margin)
        else:
            spec = mujoco.MjSpec.from_file(str(cfg.preflight_xml))
            flange_body = spec.body(f"link{cfg.dof}")
            has_cyl = tool_envelope.payload_height_m > 0.0 and tool_envelope.payload_radius_m > 0.0

            if tool_envelope.mount_mode == "direct_flange" or tool_envelope.sensor_hull_stl is None:
                com_m = [v * 1e-3 for v in tool_envelope.total_com_flange_mm]
                diag = (
                    tool_envelope.diaginertia_kg_m2
                    if tool_envelope.diaginertia_kg_m2 is not None
                    else _solid_cylinder_diaginertia(
                        tool_envelope.total_mass_kg,
                        tool_envelope.payload_radius_m,
                        tool_envelope.payload_height_m,
                    )
                )
                body_kwargs: dict[str, Any] = {"name": "payload_body", "pos": [0.0, 0.0, 0.0]}
                if tool_envelope.total_mass_kg > 0.0:
                    body_kwargs.update(
                        mass=float(tool_envelope.total_mass_kg),
                        ipos=com_m,
                        inertia=[float(v) for v in diag],
                        explicitinertial=True,
                    )
                pay_body = flange_body.add_body(**body_kwargs)
                if has_cyl:
                    r_eff = tool_envelope.payload_radius_m + tool_envelope.radial_pad_m
                    h_half_eff = 0.5 * (tool_envelope.payload_height_m + tool_envelope.axial_pad_m)
                    pay_body.add_geom(
                        name="payload_col",
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        pos=[0.0, 0.0, h_half_eff],
                        size=[r_eff, h_half_eff, 0.0],
                        contype=1,
                        conaffinity=1,
                        mass=0.0,
                        density=0.0,
                    )
                    pay_body.add_site(name="payload_tip_site", pos=[0.0, 0.0, 2.0 * h_half_eff])
            else:
                spec.add_mesh(name="ft_sensor_hull", file=str(tool_envelope.sensor_hull_stl))
                ft_body = flange_body.add_body(name="ft_sensor_base", pos=[0.0, 0.0, 0.0])
                ft_body.add_geom(
                    name="ft_sensor_col",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname="ft_sensor_hull",
                    contype=1,
                    conaffinity=1,
                )
                ft_body.add_site(name="ft_tip_site", pos=[0.0, 0.0, tool_envelope.sensor_length_m])
                if has_cyl:
                    r_eff = tool_envelope.payload_radius_m + tool_envelope.radial_pad_m
                    h_half_eff = 0.5 * (tool_envelope.payload_height_m + tool_envelope.axial_pad_m)
                    pay_body = ft_body.add_body(
                        name="payload_body", pos=[0.0, 0.0, tool_envelope.sensor_length_m]
                    )
                    pay_body.add_geom(
                        name="payload_col",
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        pos=[0.0, 0.0, h_half_eff],
                        size=[r_eff, h_half_eff, 0.0],
                        contype=1,
                        conaffinity=1,
                    )
                    pay_body.add_site(name="payload_tip_site", pos=[0.0, 0.0, 2.0 * h_half_eff])

            self._spec_for_dyn = spec.copy()
            margin_val = max(float(query_margin), 0.15)
            for geom in spec.geoms:
                geom.margin = margin_val
            self.model = spec.compile()
            self.data = mujoco.MjData(self.model)
            apply_calibration_to_model(self.model, calib, self.data)
            active = self.model.geom_contype.astype(bool) | self.model.geom_conaffinity.astype(bool)
            self.model.geom_margin[active] = margin_val
            for sname in ("ft_tip_site", "payload_tip_site"):
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, sname)
                if sid >= 0:
                    self._extra_tip_site_ids.append(sid)

        self.dof = cfg.dof
        self.q_lo = np.array([self.model.jnt_range[i, 0] for i in range(self.dof)], dtype=np.float64)
        self.q_hi = np.array([self.model.jnt_range[i, 1] for i in range(self.dof)], dtype=np.float64)
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        self.world_body_id = 0
        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link_base")
        self.moving_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"link{i}")
            for i in range(2, self.dof + 1)
        ]

    def fk_site(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Compute calibrated ``attachment_site`` ``(pos_m, quat_wxyz)``."""
        self.data.qpos[: self.dof] = np.asarray(q, dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)
        quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.site_id])
        return self.data.site_xpos[self.site_id].copy(), quat

    def evaluate_pose(
        self,
        q: Sequence[float],
        *,
        limit_margin_rad: float = 0.01,
    ) -> dict[str, Any]:
        """Evaluate joint limit margins, self-collision distance, floor distance, and link heights."""
        arr = np.asarray(q, dtype=np.float64).reshape(self.dof)
        if not np.all(np.isfinite(arr)):
            return {"ok": False, "reason": "non-finite joint coordinates"}
        if np.any(arr < self.q_lo + limit_margin_rad) or np.any(arr > self.q_hi - limit_margin_rad):
            return {"ok": False, "reason": "joint limit margin violated"}

        self.data.qpos[: self.dof] = arr
        mujoco.mj_forward(self.model, self.data)

        min_self = float("inf")
        min_floor = float("inf")
        for idx in range(self.data.ncon):
            contact = self.data.contact[idx]
            b1 = int(self.model.geom_bodyid[contact.geom[0]])
            b2 = int(self.model.geom_bodyid[contact.geom[1]])
            pair = frozenset((b1, b2))
            if pair == frozenset((self.base_body_id, self.world_body_id)):
                continue
            dist = float(contact.dist)
            if self.world_body_id in (b1, b2):
                min_floor = min(min_floor, dist)
            else:
                min_self = min(min_self, dist)

        site_z = float(self.data.site_xpos[self.site_id, 2])
        tip_zs = [site_z] + [float(self.data.site_xpos[sid, 2]) for sid in self._extra_tip_site_ids]
        min_tip_z = min(tip_zs)
        links_z = min(float(self.data.xpos[bid, 2]) for bid in self.moving_body_ids)
        min_z = min(min_tip_z, links_z)
        if self.tool_envelope is not None:
            min_floor = min(min_floor, min_tip_z)
            min_self_req = max(self.cfg.min_self_distance_m, self.tool_envelope.min_self_distance_m)
            min_floor_req = max(self.cfg.min_floor_distance_m, self.tool_envelope.min_floor_distance_m)
        else:
            min_self_req = self.cfg.min_self_distance_m
            min_floor_req = self.cfg.min_floor_distance_m

        reasons: list[str] = []
        if min_self < min_self_req:
            reasons.append(f"self_dist={min_self:.4f} m < {min_self_req:.4f} m")
        if min_floor < min_floor_req:
            reasons.append(f"floor_dist={min_floor:.4f} m < {min_floor_req:.4f} m")
        if min_z < self.cfg.min_link_z_m:
            reasons.append(f"min_link_z={min_z:.4f} m < {self.cfg.min_link_z_m:.4f} m")

        return {
            "ok": not reasons,
            "reason": "; ".join(reasons),
            "min_self_distance_m": min_self,
            "min_floor_distance_m": min_floor,
            "min_link_z_m": min_z,
            "ee_z_m": min_tip_z if self.tool_envelope is not None else site_z,
        }

    def max_tcp_speed(self, q_traj: np.ndarray, qd_traj: np.ndarray) -> float:
        """Compute peak Cartesian speed (m/s) of ``attachment_site`` and tip site along a trajectory."""
        q_arr = np.atleast_2d(np.asarray(q_traj, dtype=np.float64))
        qd_arr = np.atleast_2d(np.asarray(qd_traj, dtype=np.float64))
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        site_ids = [self.site_id]
        if self._extra_tip_site_ids:
            site_ids.append(self._extra_tip_site_ids[-1])
        v_max = 0.0
        for qi, qdi in zip(q_arr, qd_arr):
            self.data.qpos[: self.dof] = qi[: self.dof]
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            for sid in site_ids:
                mujoco.mj_jacSite(self.model, self.data, jacp, None, sid)
                v = float(np.linalg.norm(jacp[:, : self.dof] @ qdi[: self.dof]))
                if v > v_max:
                    v_max = v
        return v_max

    def payload_gravity_torque(
        self,
        q: Sequence[float],
        mass_kg: float,
        com_flange_m: Sequence[float],
    ) -> np.ndarray:
        """Pure-kinematics gravity torque ``-J_com(q)^T (m * g)`` of a flange-mounted payload."""
        self.data.qpos[: self.dof] = np.asarray(q, dtype=np.float64).reshape(self.dof)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        p_site = self.data.site_xpos[self.site_id]
        rot_site = self.data.site_xmat[self.site_id].reshape(3, 3)
        p_com = p_site + rot_site @ np.asarray(com_flange_m, dtype=np.float64).reshape(3)
        flange_bid = int(self.model.site_bodyid[self.site_id])
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(self.model, self.data, jacp, None, p_com, flange_bid)
        f_grav = np.array([0.0, 0.0, -9.80665 * float(mass_kg)], dtype=np.float64)
        return -(jacp[:, : self.dof].T @ f_grav)

    def _ensure_dyn_model(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        if self._dyn_model is None or self._dyn_data is None:
            if self._spec_for_dyn is not None:
                m_dyn = self._spec_for_dyn.copy().compile()
            else:
                m_dyn = mujoco.MjModel.from_xml_path(str(self.cfg.preflight_xml))
            d_dyn = mujoco.MjData(m_dyn)
            apply_calibration_to_model(m_dyn, self.calib, d_dyn)
            m_dyn.dof_damping[:] = 0.0
            m_dyn.dof_frictionloss[:] = 0.0
            m_dyn.opt.disableflags |= (
                mujoco.mjtDisableBit.mjDSBL_CONTACT
                | mujoco.mjtDisableBit.mjDSBL_LIMIT
                | mujoco.mjtDisableBit.mjDSBL_ACTUATION
            )
            self._dyn_model = m_dyn
            self._dyn_data = d_dyn
        return self._dyn_model, self._dyn_data

    def max_rne_torque_utilization(
        self,
        q_traj: np.ndarray,
        qd_traj: np.ndarray | None = None,
        qdd_traj: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compute peak rigid-body RNE torque utilization against ``cfg.effort_limits_nm``."""
        m_dyn, d_dyn = self._ensure_dyn_model()
        q_arr = np.atleast_2d(np.asarray(q_traj, dtype=np.float64))
        n_pts = len(q_arr)
        qd_arr = (
            np.zeros((n_pts, self.dof), dtype=np.float64)
            if qd_traj is None
            else np.atleast_2d(np.asarray(qd_traj, dtype=np.float64))
        )
        qdd_arr = (
            np.zeros((n_pts, self.dof), dtype=np.float64)
            if qdd_traj is None
            else np.atleast_2d(np.asarray(qdd_traj, dtype=np.float64))
        )
        limits = np.asarray(self.cfg.effort_limits_nm, dtype=np.float64)
        peak_torques = np.zeros(self.dof, dtype=np.float64)
        max_util = 0.0
        worst_joint = 1
        peak_torque_worst = 0.0

        for qi, qdi, qddi in zip(q_arr, qd_arr, qdd_arr):
            d_dyn.qpos[: self.dof] = qi[: self.dof]
            d_dyn.qvel[: self.dof] = qdi[: self.dof]
            d_dyn.qacc[: self.dof] = qddi[: self.dof]
            mujoco.mj_inverse(m_dyn, d_dyn)
            tau = np.abs(d_dyn.qfrc_inverse[: self.dof])
            peak_torques = np.maximum(peak_torques, tau)
            util = tau / limits
            u_max = float(np.max(util))
            if u_max > max_util:
                max_util = u_max
                j_idx = int(np.argmax(util))
                worst_joint = j_idx + 1
                peak_torque_worst = float(tau[j_idx])

        return {
            "max_utilization": max_util,
            "worst_joint": worst_joint,
            "peak_torque_nm": peak_torque_worst,
            "peak_torques_nm": np.round(peak_torques, 4).tolist(),
        }


def get_robot_sn(arm: Any) -> str:
    """Read and validate the controller serial number."""
    code, sn = arm.get_robot_sn()
    sn_text = str(sn or "").strip().rstrip("\x00")
    if int(code) != 0 or len(sn_text) < 8:
        raise CalibrationError(f"failed to read valid SN from arm (code={code}, sn={sn!r})")
    return sn_text


def read_tcp_offset(arm: Any) -> np.ndarray:
    """Read 6-DOF controller ``tcp_offset`` without modifying it."""
    raw = getattr(arm, "tcp_offset", None)
    if raw is None:
        return np.zeros(6, dtype=np.float64)
    arr = np.asarray(raw, dtype=np.float64).reshape(6)
    if not np.all(np.isfinite(arr)):
        raise CalibrationError(f"invalid controller tcp_offset: {raw!r}")
    return arr.copy()


def _robot_name_from_firmware(dof: int, robot_type: int) -> str:
    if dof == 6 and robot_type == 9:
        return "lite6"
    if dof == 6 and robot_type == 12:
        return "uf850"
    if dof in (5, 6, 7):
        return f"xarm{dof}"
    raise CalibrationError(f"unsupported firmware descriptor dof={dof}, type={robot_type}")


def fetch_kinematics_bytes(robot_ip: str, timeout: float = 10.0) -> bytes:
    """Read 179-byte factory kinematics register block from port 502."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect((robot_ip, 502))
        sock.sendall(bytes([0x00, 0x01, 0x00, 0x02, 0x00, 0x01, 0x08]))
        return sock.recv(179)


def decode_kinematics_payload(recv_data: bytes, *, serial_number: str) -> tuple[str, dict[str, Any]]:
    """Decode port-502 179-byte kinematics payload into Schema v1 YAML dict."""
    if len(recv_data) != 179 or not recv_data[8]:
        raise CalibrationError(f"invalid port-502 kinematics response len={len(recv_data)}")
    robot_dof = int(recv_data[9])
    robot_type = int(recv_data[10])
    robot_name = _robot_name_from_firmware(robot_dof, robot_type)
    params = struct.unpack("<42f", recv_data[11:])
    joints: dict[str, dict[str, float]] = {}
    for i in range(robot_dof):
        jname = f"joint{i + 1}"
        jmap: dict[str, float] = {}
        for axis_idx, axis in enumerate(("x", "y", "z", "roll", "pitch", "yaw")):
            val = float(params[i * 6 + axis_idx])
            if axis in ("x", "y", "z") and abs(val) > 2.0:
                raise CalibrationError(
                    f"port-502 {jname}.{axis}={val:.4f} m exceeds ±2.0 m (parallel-axis degeneracy); "
                    "use POE calibration export"
                )
            jmap[axis] = val
        joints[jname] = jmap
    validated = _validate_joints(joints, dof=robot_dof, source="port-502")
    payload = {
        "schema_version": 1,
        "robot_key": f"{robot_name}_1305" if robot_name.startswith("xarm") else robot_name,
        "serial_number": serial_number,
        "units": {"position": "m", "angle": "rad"},
        "joints": validated,
    }
    return robot_name, payload


def _normalize_screw(screw: Sequence[float], label: str) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(screw, dtype=np.float64).reshape(6)
    wn = float(np.linalg.norm(arr[:3]))
    if wn < 0.5 or not np.all(np.isfinite(arr)):
        raise CalibrationError(f"invalid POE screw {label}")
    return arr[:3] / wn, arr[3:6] / wn


def _align_rotation_axis(rot_nom: np.ndarray, local_axis: np.ndarray, world_axis: np.ndarray) -> np.ndarray:
    a = np.asarray(rot_nom, dtype=np.float64) @ (
        np.asarray(local_axis, dtype=np.float64) / np.linalg.norm(local_axis)
    )
    w = np.asarray(world_axis, dtype=np.float64) / np.linalg.norm(world_axis)
    v = np.cross(a, w)
    s = float(np.linalg.norm(v))
    c = float(np.clip(np.dot(a, w), -1.0, 1.0))
    if s < 1e-12:
        if c >= 0.0:
            return np.asarray(rot_nom, dtype=np.float64).copy()
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(a[0])) <= 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(a, ref)
        u /= float(np.linalg.norm(u))
        return (2.0 * np.outer(u, u) - np.eye(3)) @ np.asarray(rot_nom, dtype=np.float64)
    k = v / s
    km = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return (np.eye(3) + s * km + (1.0 - c) * (km @ km)) @ np.asarray(rot_nom, dtype=np.float64)


def fetch_poe_kinematics_from_arm(arm: Any) -> tuple[list[list[float]], list[list[float]]]:
    """Read raw POE screw axes and 4x4 home matrix from controller (read-only)."""
    target = getattr(arm, "_arm", arm)
    code, poe = target.read_poe_from_end()
    if int(code) != 0 or not isinstance(poe, (tuple, list)) or len(poe) != 2:
        raise CalibrationError(f"read_poe_from_end() failed: code={code}")
    screws = [[float(v) for v in row] for row in poe[0]]
    homes = [[float(v) for v in row] for row in poe[1]]
    return screws, homes


def decode_poe_kinematics_payload(
    screws: Sequence[Sequence[float]],
    homes: Sequence[Sequence[float]],
    *,
    cfg: RobotConfig,
    serial_number: str,
) -> dict[str, Any]:
    """Reconstruct schema-v1 body-anchored joint origins from POE screws + home matrix."""
    dof = cfg.dof
    home_mat = np.asarray(homes, dtype=np.float64)
    if home_mat.shape != (4, 4) or not np.all(np.isfinite(home_mat)):
        raise CalibrationError("POE home matrix must be finite 4x4")
    u, _, vt = np.linalg.svd(home_mat[:3, :3])
    rot_m = u @ vt
    if float(np.linalg.det(rot_m)) < 0.0:
        u[:, -1] *= -1.0
        rot_m = u @ vt

    model = mujoco.MjModel.from_xml_path(str(cfg.preflight_xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    last_bid = int(model.jnt_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{dof}")])
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    rot_nom_last = data.xmat[last_bid].reshape(3, 3).copy()
    rot_nom_site = data.site_xmat[site_id].reshape(3, 3).copy()
    rot_target_last = rot_m @ (rot_nom_last.T @ rot_nom_site).T
    pos_site_in_last = rot_nom_last.T @ (data.site_xpos[site_id] - data.xpos[last_bid])

    world_transforms: list[np.ndarray] = [np.eye(4, dtype=np.float64)]
    for i in range(1, dof + 1):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")
        bid = int(model.jnt_bodyid[jid])
        local_axis = np.asarray(model.jnt_axis[jid], dtype=np.float64)
        rot_nom = data.xmat[bid].reshape(3, 3).copy()
        pos_nom = data.xpos[bid].copy()

        w, v = _normalize_screw(screws[i - 1], f"joint{i}")
        p0 = np.cross(w, v)
        if i == 1 and dof >= 2:
            w2, v2 = _normalize_screw(screws[1], "joint2")
            p2_0 = np.cross(w2, v2)
            p_anchor = np.array([pos_nom[0], pos_nom[1], p2_0[2]], dtype=np.float64)
            rot_base = rot_nom
        elif i < dof:
            p_anchor = pos_nom
            rot_base = rot_nom
        else:
            p_anchor = home_mat[:3, 3] - rot_target_last @ pos_site_in_last
            rot_base = rot_target_last

        t_world = np.eye(4, dtype=np.float64)
        t_world[:3, :3] = _align_rotation_axis(rot_base, local_axis, w)
        t_world[:3, 3] = p0 + float(np.dot(p_anchor - p0, w)) * w
        world_transforms.append(t_world)

    joints_raw: dict[str, dict[str, float]] = {}
    for i in range(1, dof + 1):
        rot_p = world_transforms[i - 1][:3, :3]
        rot_rel = rot_p.T @ world_transforms[i][:3, :3]
        pos_rel = rot_p.T @ (world_transforms[i][:3, 3] - world_transforms[i - 1][:3, 3])
        rpy = matrix_to_rpy(rot_rel)
        joints_raw[f"joint{i}"] = {
            "x": float(pos_rel[0]),
            "y": float(pos_rel[1]),
            "z": float(pos_rel[2]),
            "roll": float(rpy[0]),
            "pitch": float(rpy[1]),
            "yaw": float(rpy[2]),
        }

    validated = _validate_joints(joints_raw, dof=dof, source="poe")
    return {
        "schema_version": 1,
        "robot_key": cfg.variant_key,
        "serial_number": serial_number.strip(),
        "units": {"position": "m", "angle": "rad"},
        "joints": validated,
    }


def export_kinematics_calibration(cfg: RobotConfig, *, ip: str | None = None) -> tuple[Path, str]:
    """Read-only export of schema-v1 kinematics calibration YAML for ``cfg``."""
    from xarm.wrapper import XArmAPI

    target_ip = ip or cfg.default_ip
    arm = XArmAPI(target_ip, is_radian=True)
    try:
        sn = get_robot_sn(arm)
        if sn != cfg.expected_sn:
            raise CalibrationError(f"{target_ip}: hardware SN {sn!r} != expected {cfg.expected_sn!r}")
        if cfg.calibration_mode == "poe":
            screws, homes = fetch_poe_kinematics_from_arm(arm)
            payload = decode_poe_kinematics_payload(screws, homes, cfg=cfg, serial_number=sn)
        else:
            recv_data = fetch_kinematics_bytes(target_ip)
            _, payload = decode_kinematics_payload(recv_data, serial_number=sn)
    finally:
        arm.disconnect()

    cfg.calibration_file.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(payload, default_flow_style=False, allow_unicode=True, sort_keys=False)
    cfg.calibration_file.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(cfg.calibration_file.read_bytes()).hexdigest()
    return cfg.calibration_file, digest


def _angle_diff_deg(a_rad: float, b_rad: float) -> float:
    diff = (float(a_rad) - float(b_rad) + math.pi) % (2.0 * math.pi) - math.pi
    return abs(diff) * 180.0 / math.pi


def _validation_poses(robot_name: str, current_q: np.ndarray) -> list[tuple[str, np.ndarray]]:
    dof = _expected_dof(robot_name)
    ready_map = {
        "lite6": np.deg2rad([0.0, 9.9, 31.8, 0.0, 21.9, 0.0]),
        "xarm5": np.array([0.0, -0.5, -0.8, 0.5, 0.0]),
        "xarm6": np.array([0.0, -0.8, -1.2, 1.0, 0.3, 0.0]),
        "xarm7": np.array([0.0, -0.5, 0.0, 0.6, 0.0, 0.5, 0.0]),
        "uf850": np.array([0.0, -0.5, 0.0, 0.0, 0.5, 0.0]),
    }
    poses: list[tuple[str, np.ndarray]] = [
        ("home", np.zeros(dof, dtype=np.float64)),
        ("ready", np.asarray(ready_map[robot_name], dtype=np.float64)),
        (
            "pose_a",
            np.asarray([0.5, -0.3, 0.0, 0.0, 0.3, *([0.0] * max(0, dof - 5))], dtype=np.float64)[:dof],
        ),
    ]
    if dof >= 6:
        pose_b = (
            [0.0, 0.2, 0.6, 0.5, 0.5, 0.0]
            if robot_name == "lite6"
            else [0.0, -0.5, -0.1, 0.5, 0.5, 0.0, *([0.0] * max(0, dof - 6))]
        )
        poses.append(("pose_b", np.asarray(pose_b, dtype=np.float64)[:dof]))
    poses.append(("current", np.asarray(current_q, dtype=np.float64).reshape(dof).copy()))
    return poses


def verify_calibration_with_controller(
    arm: Any,
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    *,
    pos_tol_mm: float = 1.0,
    rpy_tol_deg: float = 0.5,
) -> dict[str, Any]:
    """Read-only FK cross-validation between calibrated preflight model and controller FK."""
    sn = get_robot_sn(arm)
    if sn != calib.serial_number or sn != cfg.expected_sn:
        raise CalibrationError(
            f"SN mismatch: hw={sn!r}, calib={calib.serial_number!r}, cfg={cfg.expected_sn!r}"
        )

    code_q, angles = arm.get_servo_angle(is_radian=True)
    if int(code_q) != 0:
        raise CalibrationError(f"get_servo_angle failed code={code_q}")
    current_q = np.asarray(angles[: cfg.dof], dtype=np.float64)
    tcp_offset = read_tcp_offset(arm)
    env = ArmKinematicEnv(cfg, calib)

    rows: list[dict[str, Any]] = []
    max_pos = 0.0
    max_rpy = 0.0
    for name, q in _validation_poses(cfg.name, current_q):
        code_fk, sdk_pose = arm.get_forward_kinematics(
            q.tolist(), input_is_radian=True, return_is_radian=True
        )
        if int(code_fk) != 0:
            raise CalibrationError(f"get_forward_kinematics({name}) failed code={code_fk}")
        sdk_tcp = np.asarray(sdk_pose[:6], dtype=np.float64)
        pos_m, quat = env.fk_site(q)
        local_tcp = flange_m_quat_to_tcp_mm_rpy(pos_m, quat, tcp_offset)
        pos_err = float(np.linalg.norm(local_tcp[:3] - sdk_tcp[:3]))
        rpy_err = float(max(_angle_diff_deg(a, b) for a, b in zip(local_tcp[3:6], sdk_tcp[3:6])))
        max_pos = max(max_pos, pos_err)
        max_rpy = max(max_rpy, rpy_err)
        rows.append(
            {
                "pose": name,
                "pos_error_mm": pos_err,
                "rpy_error_deg": rpy_err,
                "passed": bool(pos_err < pos_tol_mm and rpy_err < rpy_tol_deg),
            }
        )

    passed = bool(max_pos < pos_tol_mm and max_rpy < rpy_tol_deg)
    return {
        "robot": cfg.name,
        "serial_number": sn,
        "calibration_sha256": calib.sha256,
        "tcp_offset_mm_rad": tcp_offset.tolist(),
        "max_pos_error_mm": max_pos,
        "max_rpy_error_deg": max_rpy,
        "passed": passed,
        "poses": rows,
    }
