"""Repository paths and typed per-robot configuration loader."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_ROOT = REPO_ROOT / "assets"
CALIBRATIONS_ROOT = REPO_ROOT / "calibrations"
CONFIGS_ROOT = REPO_ROOT / "configs"
DATASETS_ROOT = REPO_ROOT / "datasets"
DATASETS_FT_ROOT = REPO_ROOT / "datasets_ft"
DATASETS_FT_STATIC_ROOT = REPO_ROOT / "datasets_ft_static"
STAGING_ROOT = REPO_ROOT / "runs_staging"
STAGING_FT_ROOT = STAGING_ROOT / "ft"

ROBOT_NAMES = ("xarm5", "xarm6", "xarm7", "lite6", "uf850")
_ALIASES = {
    "xarm5": "xarm5",
    "xarm5_1305": "xarm5",
    "xarm6": "xarm6",
    "xarm6_1305": "xarm6",
    "xarm7": "xarm7",
    "xarm7_1305": "xarm7",
    "lite6": "lite6",
    "uf850": "uf850",
}


@dataclass(frozen=True)
class SpeedTier:
    """Velocity and acceleration limits for one dynamic speed tier."""

    name: str
    max_vel_deg_s: float
    max_acc_rad_s2: float

    @property
    def max_vel_rad_s(self) -> float:
        return float(np.deg2rad(self.max_vel_deg_s))


@dataclass(frozen=True)
class RobotConfig:
    """Static hardware, calibration, and safety envelope config for one arm model."""

    name: str
    dof: int
    variant_key: str
    default_ip: str
    expected_sn: str
    calibration_file: Path
    calibration_sha256: str
    calibration_mode: str
    effort_limits_nm: tuple[float, ...]
    center_q_rad: tuple[float, ...]
    speed_tiers: dict[str, SpeedTier]
    jerk_limit_rad_s3: float
    min_self_distance_m: float
    min_floor_distance_m: float
    min_link_z_m: float
    max_tcp_speed_m_s: float = 0.85
    d2_same_spatial_path: bool = False
    trajectory_profile: str = "standard"

    @property
    def preflight_xml(self) -> Path:
        return ASSETS_ROOT / self.name / f"{self.name}_preflight.xml"

    @property
    def dataset_root(self) -> Path:
        return DATASETS_ROOT / f"{self.name}_{self.expected_sn}"

    def payload_dataset_root(self, payload_id: str = "0kg") -> Path:
        return self.dataset_root / str(payload_id)


def canonical_robot_name(robot: str) -> str:
    """Resolve canonical robot name (e.g. ``xarm6_1305`` -> ``xarm6``)."""
    cleaned = (robot or "").strip().lower()
    if cleaned not in _ALIASES:
        raise ValueError(f"Unknown robot {robot!r}; expected one of {ROBOT_NAMES}")
    return _ALIASES[cleaned]


def _parse_robot_entry(name: str, raw: dict[str, Any]) -> RobotConfig:
    tiers: dict[str, SpeedTier] = {}
    for tier_name, tier_raw in raw["speed_tiers"].items():
        tiers[str(tier_name)] = SpeedTier(
            name=str(tier_name),
            max_vel_deg_s=float(tier_raw["max_vel_deg_s"]),
            max_acc_rad_s2=float(tier_raw["max_acc_rad_s2"]),
        )
    center_rad = tuple(float(v) for v in np.deg2rad(raw["center_q_deg"]))
    trajectory_profile = str(raw.get("trajectory_profile", "standard"))
    if trajectory_profile not in ("standard", "open_above_table"):
        raise ValueError(
            f"Unknown trajectory_profile {trajectory_profile!r} for {name}; "
            "expected 'standard' or 'open_above_table'"
        )
    return RobotConfig(
        name=name,
        dof=int(raw["dof"]),
        variant_key=str(raw["variant_key"]),
        default_ip=str(raw["default_ip"]),
        expected_sn=str(raw["expected_sn"]),
        calibration_file=REPO_ROOT / str(raw["calibration_file"]),
        calibration_sha256=str(raw.get("calibration_sha256", "")),
        calibration_mode=str(raw["calibration_mode"]),
        effort_limits_nm=tuple(float(v) for v in raw["effort_limits_nm"]),
        center_q_rad=center_rad,
        speed_tiers=tiers,
        jerk_limit_rad_s3=float(raw["jerk_limit_rad_s3"]),
        min_self_distance_m=float(raw["min_self_distance_m"]),
        min_floor_distance_m=float(raw["min_floor_distance_m"]),
        min_link_z_m=float(raw["min_link_z_m"]),
        max_tcp_speed_m_s=float(raw.get("max_tcp_speed_m_s", 0.85)),
        d2_same_spatial_path=bool(raw.get("d2_same_spatial_path", False)),
        trajectory_profile=trajectory_profile,
    )


@lru_cache(maxsize=1)
def load_all_robot_configs(config_path: Path | None = None) -> dict[str, RobotConfig]:
    """Load all robot configs from ``configs/robots.yaml``."""
    path = Path(config_path) if config_path else CONFIGS_ROOT / "robots.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    robots_raw = data["robots"]
    return {name: _parse_robot_entry(name, robots_raw[name]) for name in ROBOT_NAMES}


def load_robot_config(robot: str, config_path: Path | None = None) -> RobotConfig:
    """Return typed config for a canonical or variant robot name."""
    name = canonical_robot_name(robot)
    if config_path is not None:
        return load_all_robot_configs(config_path)[name]
    return load_all_robot_configs()[name]


def clear_config_cache() -> None:
    """Clear cached robot config (e.g. after updating SHA-256 on disk)."""
    load_all_robot_configs.cache_clear()
