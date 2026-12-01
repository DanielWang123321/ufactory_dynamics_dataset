"""Trajectory generators for S1/S2 static, Q1/Q2 quasi-static sweep, and D1/D2 dynamic excitation."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml

from .calibration import ArmKinematicEnv, KinematicsCalibration, ToolEnvelopeSpec, load_ft_payload_spec
from .config import CONFIGS_ROOT, RobotConfig

MAX_STATIC_SWEEP_SPEED_RAD_S = math.radians(40.0)
FOURIER_PERIOD_S = 10.0
FOURIER_HARMONICS = 5
FOURIER_CYCLES = 3
DEFAULT_SERVO_DT_S = 0.004
FT_SERVO_DT_S = 0.005


def compute_program_sha256(payload: Any) -> str:
    """Deterministic SHA-256 over a serialized trajectory specification."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class StaticPosePlan:
    """S1 or S2 static multi-pose hold plan."""

    regime: str
    robot: str
    poses: tuple[tuple[str, np.ndarray], ...]
    move_speed_rad_s: float
    move_acc_rad_s2: float
    hold_wait_s: float
    sample_duration_s: float
    program_sha256: str
    recipe_path: str


@dataclass(frozen=True)
class SweepPair:
    """One bidirectional constant-speed quasi-static sweep pair."""

    name: str
    speed_deg_s: float
    q_low: np.ndarray
    q_high: np.ndarray
    speed_rad_s: float
    acc_rad_s2: float


@dataclass(frozen=True)
class SweepPlan:
    """Q1 or Q2 quasi-static bidirectional sweep plan."""

    regime: str
    robot: str
    center_q: np.ndarray
    pairs: tuple[SweepPair, ...]
    transition_speed_rad_s: float
    program_sha256: str
    recipe_path: str


@dataclass(frozen=True)
class QuinticSegment:
    """Analytical quintic polynomial joint-space segment."""

    name: str
    q_start: np.ndarray
    q_end: np.ndarray
    move_duration_s: float
    hold_duration_s: float

    @property
    def total_duration_s(self) -> float:
        return self.move_duration_s + self.hold_duration_s

    def evaluate(self, local_t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        if local_t >= self.move_duration_s:
            zeros = np.zeros_like(self.q_start)
            return self.q_end.copy(), zeros, zeros, f"{self.name}_hold"
        t = max(0.0, float(local_t))
        dur = self.move_duration_s
        s = t / dur
        delta = self.q_end - self.q_start
        s2 = s * s
        s3 = s2 * s
        pos = self.q_start + delta * (10.0 * s3 - 15.0 * s3 * s + 6.0 * s3 * s2)
        vel = delta * ((30.0 * s2 - 60.0 * s3 + 30.0 * s2 * s2) / dur)
        acc = delta * ((60.0 * s - 180.0 * s2 + 120.0 * s3) / (dur * dur))
        return pos, vel, acc, self.name


@dataclass(frozen=True)
class FourierCoeffs:
    """5-harmonic periodic excitation coefficients with exact zero boundary derivatives."""

    center_q: np.ndarray
    period_s: float
    a: np.ndarray  # shape (dof, 5)
    b: np.ndarray  # shape (dof, 5)
    cycles: int


@dataclass(frozen=True)
class DynamicTrajectoryPlan:
    """Continuous C2 trajectory plan for Mode 1 servo streaming (D1 or D2)."""

    regime: str
    robot: str
    speed_tier: str
    total_duration_s: float
    dt_s: float
    q_start: np.ndarray
    q_end: np.ndarray
    program_sha256: str
    recipe_path: str
    quintic_segments: tuple[QuinticSegment, ...] = ()
    fourier: FourierCoeffs | None = None

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Evaluate analytical ``(q, qd, qdd, segment_id)`` at ``t`` seconds."""
        t_clamped = float(np.clip(t, 0.0, self.total_duration_s))
        if self.quintic_segments:
            elapsed = 0.0
            for seg in self.quintic_segments:
                end_t = elapsed + seg.total_duration_s
                if t_clamped <= end_t or seg is self.quintic_segments[-1]:
                    return seg.evaluate(t_clamped - elapsed)
                elapsed = end_t
        assert self.fourier is not None
        fc = self.fourier
        omega = 2.0 * math.pi / fc.period_s
        cycle_idx = min(fc.cycles - 1, int(t_clamped // fc.period_s))
        tau = t_clamped - cycle_idx * fc.period_s
        q = fc.center_q.copy()
        qd = np.zeros_like(q)
        qdd = np.zeros_like(q)
        for k in range(1, FOURIER_HARMONICS + 1):
            kw = k * omega
            sin_k = math.sin(kw * tau)
            cos_k = math.cos(kw * tau)
            ak = fc.a[:, k - 1]
            bk = fc.b[:, k - 1]
            q += (ak / kw) * sin_k - (bk / kw) * cos_k
            qd += ak * cos_k + bk * sin_k
            qdd += -ak * kw * sin_k + bk * kw * cos_k
        return q, qd, qdd, f"cycle_{cycle_idx}"

    def sample_stream(
        self, dt_s: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Sample dense ``(times, q, qd, qdd, segment_ids)`` along the trajectory."""
        step = self.dt_s if dt_s is None else float(dt_s)
        n_steps = int(round(self.total_duration_s / step))
        times = np.linspace(0.0, self.total_duration_s, n_steps + 1, dtype=np.float64)
        qs, qds, qdds, segs = [], [], [], []
        for tv in times:
            q, qd, qdd, seg = self.evaluate(float(tv))
            qs.append(q)
            qds.append(qd)
            qdds.append(qdd)
            segs.append(seg)
        return times, np.vstack(qs), np.vstack(qds), np.vstack(qdds), segs


def _lerp_deg(a_deg: Sequence[float], b_deg: Sequence[float], alpha: float) -> np.ndarray:
    a = np.deg2rad(np.asarray(a_deg, dtype=np.float64))
    b = np.deg2rad(np.asarray(b_deg, dtype=np.float64))
    return a + float(alpha) * (b - a)


def load_s1_pose_list(robot_name: str) -> list[tuple[str, np.ndarray]]:
    """Expand ``configs/dynamics_validation_pose.yaml`` into 20 round-trip poses ``'0'..'19'``."""
    yaml_path = CONFIGS_ROOT / "dynamics_validation_pose.yaml"
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    points = data[robot_name]["points"]
    home_a, end_a, _, end_b, _ = points
    expanded: list[np.ndarray] = []
    for end_pt in (end_a, end_b):
        for k in range(1, 6):
            expanded.append(_lerp_deg(home_a, end_pt, k / 5.0))
        for k in range(4, -1, -1):
            expanded.append(_lerp_deg(home_a, end_pt, k / 5.0))
    return [(str(i), q) for i, q in enumerate(expanded)]


def build_s1_plan(
    cfg: RobotConfig,
    *,
    pose_subset: Sequence[str] | None = None,
) -> StaticPosePlan:
    """Build S1 20-pose (or subset) static hold validation plan."""
    all_poses = load_s1_pose_list(cfg.name)
    if pose_subset is not None:
        wanted = set(pose_subset)
        selected = [(name, q) for name, q in all_poses if name in wanted]
        if len(selected) != len(wanted):
            raise ValueError(f"unknown S1 pose id(s) in {sorted(wanted)}")
    else:
        selected = all_poses
    spec = {
        "regime": "static_s1_20poses",
        "robot": cfg.name,
        "poses": [[n, np.round(q, 8).tolist()] for n, q in selected],
        "speed": MAX_STATIC_SWEEP_SPEED_RAD_S,
    }
    return StaticPosePlan(
        regime="static_s1_20poses",
        robot=cfg.name,
        poses=tuple((n, q) for n, q in selected),
        move_speed_rad_s=MAX_STATIC_SWEEP_SPEED_RAD_S,
        move_acc_rad_s2=2.0,
        hold_wait_s=1.5,
        sample_duration_s=3.0,
        program_sha256=compute_program_sha256(spec),
        recipe_path="configs/dynamics_validation_pose.yaml",
    )


def _transition_safe(env: ArmKinematicEnv, q_a: np.ndarray, q_b: np.ndarray, steps: int = 12) -> bool:
    for alpha in np.linspace(0.0, 1.0, steps):
        q = (1.0 - float(alpha)) * q_a + float(alpha) * q_b
        if not env.evaluate_pose(q)["ok"]:
            return False
    return True


def _plan_clears_tool_envelope(
    cfg: RobotConfig,
    env_tool: ArmKinematicEnv,
    plan: StaticPosePlan | SweepPlan | DynamicTrajectoryPlan,
) -> bool:
    """Return True if a bare-arm plan satisfies 3D clearance and TCP speed limits under ``env_tool``."""
    rest_q = (
        np.asarray(env_tool.tool_envelope.park_q_rad, dtype=np.float64)
        if env_tool.tool_envelope is not None
        else np.zeros(cfg.dof, dtype=np.float64)
    )
    if isinstance(plan, StaticPosePlan):
        cur = rest_q
        for _, target in plan.poses:
            if not _transition_safe(env_tool, cur, target, steps=20):
                return False
            cur = target
        return _transition_safe(env_tool, cur, rest_q, steps=20)
    if isinstance(plan, SweepPlan):
        cur = rest_q
        for pair in plan.pairs:
            if not _transition_safe(env_tool, cur, pair.q_low, steps=16):
                return False
            if not _transition_safe(env_tool, pair.q_low, pair.q_high, steps=16):
                return False
            cur = pair.q_low
        return _transition_safe(env_tool, cur, rest_q, steps=16)
    if not _transition_safe(env_tool, rest_q, plan.q_start, steps=20):
        return False
    if not _transition_safe(env_tool, plan.q_end, rest_q, steps=20):
        return False
    _, q_dyn, qd_dyn, _, _ = plan.sample_stream(0.02)
    if not all(env_tool.evaluate_pose(row, limit_margin_rad=0.01)["ok"] for row in q_dyn):
        return False
    return env_tool.max_tcp_speed(q_dyn, qd_dyn) <= cfg.max_tcp_speed_m_s + 0.01


_XARM7_OPEN_S2_POSES_DEG: tuple[tuple[float, ...], ...] = (
    # Layer 1: Upright/slightly-back shoulder (J2=-25), sweep elbow J4 (45->100->155) & wrist J6
    (0.0, -25.0, 0.0, 45.0, 0.0, -50.0, 0.0),
    (0.0, -25.0, 0.0, 45.0, 0.0, 55.0, 0.0),
    (0.0, -25.0, 0.0, 100.0, 0.0, 55.0, 0.0),
    (0.0, -25.0, 0.0, 100.0, 0.0, -55.0, 0.0),
    (0.0, -25.0, 0.0, 155.0, 0.0, -55.0, 0.0),
    (0.0, -25.0, 0.0, 155.0, 0.0, 55.0, 0.0),
    # Layer 2: J3=+55 arm-angle redundancy & J5 wrist roll (+/-70)
    (0.0, -35.0, 55.0, 140.0, 70.0, 55.0, -45.0),
    (0.0, -35.0, 55.0, 95.0, 70.0, -55.0, -45.0),
    (0.0, -35.0, 55.0, 60.0, -70.0, -55.0, 45.0),
    (0.0, -35.0, 55.0, 100.0, -70.0, 60.0, 45.0),
    # Layer 3: Deep backward lean (J2=-70, negative J2 gravity moment arm)
    (0.0, -70.0, 35.0, 85.0, -45.0, 60.0, 0.0),
    (0.0, -70.0, 0.0, 70.0, 0.0, 65.0, 0.0),
    (0.0, -70.0, 0.0, 70.0, 0.0, -55.0, 0.0),
    (0.0, -70.0, 0.0, 125.0, 0.0, -60.0, 0.0),
    (0.0, -70.0, 0.0, 125.0, 0.0, 65.0, 0.0),
    (0.0, -70.0, -35.0, 90.0, 45.0, 60.0, 0.0),
    # Layer 4: Symmetric negative J3=-55 redundancy & J5 roll
    (0.0, -35.0, -55.0, 60.0, 70.0, 55.0, -45.0),
    (0.0, -35.0, -55.0, 100.0, 70.0, -55.0, -45.0),
    (0.0, -35.0, -55.0, 145.0, -70.0, -50.0, 45.0),
    (0.0, -35.0, -55.0, 105.0, -70.0, 55.0, 45.0),
    # Layer 5: Forward-tilted shoulder (J2=+20..+55, J4>=95) -> strong positive J2/J4 gravity torque
    (0.0, 20.0, -35.0, 105.0, -55.0, 55.0, 0.0),
    (0.0, 45.0, -35.0, 115.0, -55.0, -55.0, 0.0),
    (0.0, 55.0, 0.0, 120.0, 0.0, -60.0, 0.0),
    (0.0, 55.0, 0.0, 120.0, 0.0, 60.0, 0.0),
    (0.0, 55.0, 0.0, 155.0, 0.0, 65.0, 0.0),
    (0.0, 55.0, 0.0, 155.0, 0.0, -55.0, 0.0),
    (0.0, 45.0, 35.0, 115.0, 55.0, -55.0, 0.0),
    (0.0, 25.0, 35.0, 95.0, 55.0, 60.0, 0.0),
    # Layer 6: J1=+/-60 deg symmetry check (verifies table level / zero gravity tilt)
    (60.0, -40.0, 0.0, 95.0, 0.0, 50.0, 0.0),
    (-60.0, -40.0, 0.0, 95.0, 0.0, -50.0, 0.0),
)


def _build_open_above_table_s2_plan(
    cfg: RobotConfig,
    env: ArmKinematicEnv,
    *,
    count: int,
    recipe: str,
    tool_envelope: ToolEnvelopeSpec | None,
) -> StaticPosePlan:
    """Build structured 6-layer gravity sweep S2 plan for open-above-table profile."""
    if cfg.name != "xarm7":
        raise ValueError(f"open_above_table S2 profile is only defined for xarm7, got {cfg.name!r}")
    start_q = (
        np.asarray(tool_envelope.park_q_rad, dtype=np.float64)
        if tool_envelope is not None
        else np.zeros(cfg.dof, dtype=np.float64)
    )
    raw = _XARM7_OPEN_S2_POSES_DEG[: min(count, len(_XARM7_OPEN_S2_POSES_DEG))]
    selected = [np.deg2rad(np.asarray(row, dtype=np.float64)) for row in raw]
    cur = start_q
    for idx, q in enumerate(selected):
        if not _transition_safe(env, cur, q, steps=20):
            raise RuntimeError(f"open_above_table S2 pose {idx} or transition is unsafe for {cfg.name}")
        cur = q
    if not _transition_safe(env, cur, start_q, steps=20):
        raise RuntimeError(f"open_above_table S2 return transition to rest pose is unsafe for {cfg.name}")

    poses = tuple((f"s2_{i:02d}", q) for i, q in enumerate(selected))
    spec: dict[str, Any] = {
        "regime": "static_s2_grid",
        "robot": cfg.name,
        "profile": "open_above_table",
        "poses": [[n, np.round(q, 8).tolist()] for n, q in poses],
    }
    if tool_envelope is not None:
        spec["payload_envelope"] = tool_envelope.payload_id
    return StaticPosePlan(
        regime="static_s2_grid",
        robot=cfg.name,
        poses=poses,
        move_speed_rad_s=MAX_STATIC_SWEEP_SPEED_RAD_S,
        move_acc_rad_s2=2.0,
        hold_wait_s=1.5,
        sample_duration_s=3.0,
        program_sha256=compute_program_sha256(spec),
        recipe_path=recipe,
    )


def build_s2_plan(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    *,
    count: int = 30,
    seed: int = 20261117,
    tool_envelope: ToolEnvelopeSpec | None = None,
) -> StaticPosePlan:
    """Build S2 stratified workspace static coverage plan with collision-free transitions."""
    if tool_envelope is not None:
        bare_plan = build_s2_plan(cfg, calib, count=count, seed=seed, tool_envelope=None)
        env = ArmKinematicEnv(cfg, calib, tool_envelope=tool_envelope)
        if _plan_clears_tool_envelope(cfg, env, bare_plan):
            return bare_plan
        start_q = np.asarray(tool_envelope.park_q_rad, dtype=np.float64)
        min_self_s2 = max(cfg.min_self_distance_m, tool_envelope.min_self_distance_m)
        min_floor_s2 = max(0.08, tool_envelope.min_floor_distance_m)
        recipe = "configs/payloads.yaml"
    else:
        env = ArmKinematicEnv(cfg, calib)
        start_q = np.zeros(cfg.dof, dtype=np.float64)
        min_self_s2 = max(cfg.min_self_distance_m, 0.0045 if cfg.name == "lite6" else 0.015)
        min_floor_s2 = 0.08
        recipe = "configs/robots.yaml"

    if cfg.trajectory_profile == "open_above_table":
        return _build_open_above_table_s2_plan(
            cfg, env, count=count, recipe=recipe, tool_envelope=tool_envelope
        )

    rng = np.random.default_rng(seed + cfg.dof * 31 + sum(ord(c) for c in cfg.name))
    lo = np.maximum(env.q_lo + 0.15, -2.4)
    hi = np.minimum(env.q_hi - 0.15, 2.4)
    if cfg.name == "lite6":
        lo[2] = max(lo[2], 0.18)

    candidates: list[np.ndarray] = []
    for _ in range(12000 if tool_envelope is not None else 8000):
        q = rng.uniform(lo, hi)
        res = env.evaluate_pose(q, limit_margin_rad=0.10)
        if not res["ok"]:
            continue
        if res["ee_z_m"] < 0.14 or res["min_floor_distance_m"] < min_floor_s2:
            continue
        if res["min_self_distance_m"] < min_self_s2:
            continue
        candidates.append(q)
        if len(candidates) >= count * 8:
            break

    if len(candidates) < count:
        raise RuntimeError(f"failed to sample {count} safe S2 poses for {cfg.name} (got {len(candidates)})")

    selected: list[np.ndarray] = []
    remaining = list(candidates)
    cur = start_q.copy()
    step_cnt = 20 if tool_envelope is not None else 12
    while len(selected) < count and remaining:
        remaining.sort(key=lambda q: float(np.linalg.norm(q - cur)))
        picked_idx = None
        is_last = len(selected) == count - 1
        for idx, cand in enumerate(remaining):
            if not _transition_safe(env, cur, cand, steps=step_cnt):
                continue
            if (
                tool_envelope is not None
                and is_last
                and not _transition_safe(env, cand, start_q, steps=step_cnt)
            ):
                continue
            picked_idx = idx
            break
        if picked_idx is None:
            break
        nxt = remaining.pop(picked_idx)
        selected.append(nxt)
        cur = nxt

    if len(selected) < count:
        raise RuntimeError(f"could not chain {count} safe S2 poses for {cfg.name} (chained {len(selected)})")

    poses = tuple((f"s2_{i:02d}", q) for i, q in enumerate(selected))
    spec: dict[str, Any] = {
        "regime": "static_s2_grid",
        "robot": cfg.name,
        "seed": seed,
        "poses": [[n, np.round(q, 8).tolist()] for n, q in poses],
    }
    if tool_envelope is not None:
        spec["payload_envelope"] = tool_envelope.payload_id
    return StaticPosePlan(
        regime="static_s2_grid",
        robot=cfg.name,
        poses=poses,
        move_speed_rad_s=MAX_STATIC_SWEEP_SPEED_RAD_S,
        move_acc_rad_s2=2.0,
        hold_wait_s=1.5,
        sample_duration_s=3.0,
        program_sha256=compute_program_sha256(spec),
        recipe_path=recipe,
    )


def _build_open_above_table_q1_plan(
    cfg: RobotConfig,
    env: ArmKinematicEnv,
    *,
    recipe: str,
    tool_envelope: ToolEnvelopeSpec | None,
) -> SweepPlan:
    """Build wide-stroke single-axis constant-speed sweeps (2, 5, 15, 35 deg/s) for open profile."""
    if cfg.name != "xarm7":
        raise ValueError(f"open_above_table Q1 profile is only defined for xarm7, got {cfg.name!r}")
    center = np.asarray(cfg.center_q_rad, dtype=np.float64)
    j2_base = np.deg2rad(np.array([0.0, -15.0, 0.0, 120.0, 0.0, 15.0, 0.0], dtype=np.float64))
    acc_rad = math.radians(60.0)

    # (joint_idx, base_q, list of (speed_deg_s, lo_deg, hi_deg))
    joint_specs: tuple[tuple[int, np.ndarray, tuple[tuple[float, float, float], ...]], ...] = (
        (0, center, ((2.0, -6.0, 6.0), (5.0, -15.0, 15.0), (15.0, -75.0, 75.0), (35.0, -135.0, 135.0))),
        (1, j2_base, ((2.0, -21.0, -9.0), (5.0, -30.0, 0.0), (15.0, -55.0, 45.0), (35.0, -70.0, 60.0))),
        (2, center, ((2.0, -6.0, 6.0), (5.0, -15.0, 15.0), (15.0, -75.0, 75.0), (35.0, -110.0, 110.0))),
        (3, center, ((2.0, 89.0, 101.0), (5.0, 80.0, 110.0), (15.0, 45.0, 155.0), (35.0, 40.0, 165.0))),
        (4, center, ((2.0, -6.0, 6.0), (5.0, -15.0, 15.0), (15.0, -75.0, 75.0), (35.0, -110.0, 110.0))),
        (5, center, ((2.0, 9.0, 21.0), (5.0, 0.0, 30.0), (15.0, -65.0, 75.0), (35.0, -75.0, 85.0))),
        (6, center, ((2.0, -6.0, 6.0), (5.0, -15.0, 15.0), (15.0, -75.0, 75.0), (35.0, -135.0, 135.0))),
    )

    pairs: list[SweepPair] = []
    for j, base_q, tiers in joint_specs:
        for speed_deg, lo_deg, hi_deg in tiers:
            mid = 0.5 * math.radians(lo_deg + hi_deg)
            half = 0.5 * math.radians(hi_deg - lo_deg)
            while True:
                q_lo = base_q.copy()
                q_hi = base_q.copy()
                q_lo[j] = mid - half
                q_hi[j] = mid + half
                if _transition_safe(env, q_lo, q_hi, steps=24):
                    break
                half *= 0.85
                if half < math.radians(5.0):
                    raise RuntimeError(
                        f"cannot find safe open Q1 sweep for {cfg.name} J{j + 1} {speed_deg}deg"
                    )
            pairs.append(
                SweepPair(
                    name=f"J{j + 1}_{int(speed_deg)}deg",
                    speed_deg_s=speed_deg,
                    q_low=q_lo,
                    q_high=q_hi,
                    speed_rad_s=math.radians(speed_deg),
                    acc_rad_s2=acc_rad,
                )
            )

    spec: dict[str, Any] = {
        "regime": "quasistatic_q1",
        "robot": cfg.name,
        "profile": "open_above_table",
        "pairs": [
            [p.name, p.speed_deg_s, np.round(p.q_low, 8).tolist(), np.round(p.q_high, 8).tolist()]
            for p in pairs
        ],
    }
    if tool_envelope is not None:
        spec["payload_envelope"] = tool_envelope.payload_id
    return SweepPlan(
        regime="quasistatic_q1",
        robot=cfg.name,
        center_q=center,
        pairs=tuple(pairs),
        transition_speed_rad_s=MAX_STATIC_SWEEP_SPEED_RAD_S,
        program_sha256=compute_program_sha256(spec),
        recipe_path=recipe,
    )


def build_q1_plan(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    *,
    tool_envelope: ToolEnvelopeSpec | None = None,
) -> SweepPlan:
    """Build Q1 single-axis bidirectional constant-speed sweeps."""
    if tool_envelope is not None:
        bare_plan = build_q1_plan(cfg, calib, tool_envelope=None)
        env = ArmKinematicEnv(cfg, calib, tool_envelope=tool_envelope)
        if _plan_clears_tool_envelope(cfg, env, bare_plan):
            return bare_plan
        recipe = "configs/payloads.yaml"
    else:
        env = ArmKinematicEnv(cfg, calib)
        recipe = "configs/robots.yaml"
    if cfg.trajectory_profile == "open_above_table":
        return _build_open_above_table_q1_plan(cfg, env, recipe=recipe, tool_envelope=tool_envelope)
    center = np.asarray(cfg.center_q_rad, dtype=np.float64)
    pairs: list[SweepPair] = []
    acc_rad = math.radians(60.0)
    tiers = ((2.0, 6.0), (5.0, 15.0), (10.0, 15.0))

    for j in range(cfg.dof):
        for speed_deg, amp_deg in tiers:
            amp_rad = math.radians(amp_deg)
            q_lo = center.copy()
            q_hi = center.copy()
            q_lo[j] -= amp_rad
            q_hi[j] += amp_rad
            # Shrink symmetrically if approaching limit or collision
            while not (_transition_safe(env, center, q_lo) and _transition_safe(env, center, q_hi)):
                amp_rad *= 0.8
                if amp_rad < math.radians(5.0):
                    raise RuntimeError(f"cannot find safe Q1 sweep range for {cfg.name} J{j + 1}")
                q_lo = center.copy()
                q_hi = center.copy()
                q_lo[j] -= amp_rad
                q_hi[j] += amp_rad
            pairs.append(
                SweepPair(
                    name=f"J{j + 1}_{int(speed_deg)}deg",
                    speed_deg_s=speed_deg,
                    q_low=q_lo,
                    q_high=q_hi,
                    speed_rad_s=math.radians(speed_deg),
                    acc_rad_s2=acc_rad,
                )
            )

    spec: dict[str, Any] = {
        "regime": "quasistatic_q1",
        "robot": cfg.name,
        "pairs": [
            [p.name, p.speed_deg_s, np.round(p.q_low, 8).tolist(), np.round(p.q_high, 8).tolist()]
            for p in pairs
        ],
    }
    if tool_envelope is not None:
        spec["payload_envelope"] = tool_envelope.payload_id
    return SweepPlan(
        regime="quasistatic_q1",
        robot=cfg.name,
        center_q=center,
        pairs=tuple(pairs),
        transition_speed_rad_s=MAX_STATIC_SWEEP_SPEED_RAD_S,
        program_sha256=compute_program_sha256(spec),
        recipe_path=recipe,
    )


def _build_open_above_table_q2_plan(
    cfg: RobotConfig,
    env: ArmKinematicEnv,
    *,
    recipe: str,
    tool_envelope: ToolEnvelopeSpec | None,
) -> SweepPlan:
    """Build high/low gravity-load friction contrast pairs + wide coupled multi-axis Q2 sweeps."""
    if cfg.name != "xarm7":
        raise ValueError(f"open_above_table Q2 profile is only defined for xarm7, got {cfg.name!r}")
    center = np.asarray(cfg.center_q_rad, dtype=np.float64)
    acc_rad = math.radians(60.0)
    pairs: list[SweepPair] = []

    # Part 1: High-load vs low-load posture contrast on J4, J2, and J6 to decouple load-dependent friction
    contrast_specs: tuple[tuple[str, tuple[float, ...], int, float, float, float], ...] = (
        # J4 elbow: upright/back low-torque posture vs forward-extended high-torque posture
        ("J4_lowload_5deg", (0.0, -35.0, 0.0, 100.0, 0.0, 15.0, 0.0), 3, 75.0, 125.0, 5.0),
        ("J4_lowload_25deg", (0.0, -35.0, 0.0, 100.0, 0.0, 15.0, 0.0), 3, 40.0, 160.0, 25.0),
        ("J4_highload_5deg", (0.0, 45.0, 0.0, 130.0, 0.0, 15.0, 0.0), 3, 105.0, 155.0, 5.0),
        ("J4_highload_25deg", (0.0, 45.0, 0.0, 130.0, 0.0, 15.0, 0.0), 3, 95.0, 175.0, 25.0),
        # J2 shoulder: folded short lever-arm (J4=65) vs extended long lever-arm (J4=155)
        ("J2_shortarm_5deg", (0.0, -35.0, 0.0, 65.0, 0.0, 15.0, 0.0), 1, -55.0, -15.0, 5.0),
        ("J2_shortarm_25deg", (0.0, -35.0, 0.0, 65.0, 0.0, 15.0, 0.0), 1, -70.0, 0.0, 25.0),
        ("J2_longarm_5deg", (0.0, -15.0, 0.0, 155.0, 0.0, 15.0, 0.0), 1, -40.0, 10.0, 5.0),
        ("J2_longarm_25deg", (0.0, -15.0, 0.0, 155.0, 0.0, 15.0, 0.0), 1, -65.0, 45.0, 25.0),
        # J6 wrist: vertical arm (low gravity torque on J6) vs horizontal forearm (max gravity torque)
        ("J6_lowload_10deg", (0.0, 0.0, 0.0, 165.0, 0.0, 0.0, 0.0), 5, -40.0, 40.0, 10.0),
        ("J6_lowload_35deg", (0.0, 0.0, 0.0, 165.0, 0.0, 0.0, 0.0), 5, -75.0, 85.0, 35.0),
        ("J6_highload_10deg", (0.0, 20.0, 0.0, 105.0, 0.0, 0.0, 0.0), 5, -40.0, 40.0, 10.0),
        ("J6_highload_35deg", (0.0, 20.0, 0.0, 105.0, 0.0, 0.0, 0.0), 5, -75.0, 85.0, 35.0),
    )

    for name, base_deg, j_idx, lo_deg, hi_deg, speed_deg in contrast_specs:
        base_q = np.deg2rad(np.asarray(base_deg, dtype=np.float64))
        mid = 0.5 * math.radians(lo_deg + hi_deg)
        half = 0.5 * math.radians(hi_deg - lo_deg)
        while True:
            q_lo = base_q.copy()
            q_hi = base_q.copy()
            q_lo[j_idx] = mid - half
            q_hi[j_idx] = mid + half
            if _transition_safe(env, q_lo, q_hi, steps=24):
                break
            half *= 0.85
            if half < math.radians(5.0):
                raise RuntimeError(f"cannot find safe open Q2 sweep {name} for {cfg.name}")
        pairs.append(
            SweepPair(
                name=name,
                speed_deg_s=speed_deg,
                q_low=q_lo,
                q_high=q_hi,
                speed_rad_s=math.radians(speed_deg),
                acc_rad_s2=acc_rad,
            )
        )

    # Part 2: Wide coupled multi-axis diagonal sweeps (all 7 joints moving simultaneously)
    direction = np.array([1.0, -0.75, 1.0, -0.85, 1.0, -0.85, 1.0], dtype=np.float64)
    coupled_tiers = ((2.0, 10.0), (5.0, 20.0), (15.0, 35.0), (30.0, 45.0))
    for speed_deg, amp_deg in coupled_tiers:
        amp_rad = math.radians(amp_deg)
        q_lo = center - amp_rad * direction
        q_hi = center + amp_rad * direction
        while not _transition_safe(env, q_lo, q_hi, steps=24):
            amp_rad *= 0.85
            if amp_rad < math.radians(5.0):
                raise RuntimeError(f"cannot find safe open Q2 coupled sweep for {cfg.name}")
            q_lo = center - amp_rad * direction
            q_hi = center + amp_rad * direction
        pairs.append(
            SweepPair(
                name=f"coupled_{int(speed_deg)}deg",
                speed_deg_s=speed_deg,
                q_low=q_lo,
                q_high=q_hi,
                speed_rad_s=math.radians(speed_deg),
                acc_rad_s2=acc_rad,
            )
        )

    spec: dict[str, Any] = {
        "regime": "quasistatic_q2",
        "robot": cfg.name,
        "profile": "open_above_table",
        "pairs": [
            [p.name, p.speed_deg_s, np.round(p.q_low, 8).tolist(), np.round(p.q_high, 8).tolist()]
            for p in pairs
        ],
    }
    if tool_envelope is not None:
        spec["payload_envelope"] = tool_envelope.payload_id
    return SweepPlan(
        regime="quasistatic_q2",
        robot=cfg.name,
        center_q=center,
        pairs=tuple(pairs),
        transition_speed_rad_s=MAX_STATIC_SWEEP_SPEED_RAD_S,
        program_sha256=compute_program_sha256(spec),
        recipe_path=recipe,
    )


def build_q2_plan(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    *,
    tool_envelope: ToolEnvelopeSpec | None = None,
) -> SweepPlan:
    """Build Q2 coupled / multi-load bidirectional constant-speed sweeps."""
    if tool_envelope is not None:
        bare_plan = build_q2_plan(cfg, calib, tool_envelope=None)
        env = ArmKinematicEnv(cfg, calib, tool_envelope=tool_envelope)
        if _plan_clears_tool_envelope(cfg, env, bare_plan):
            return bare_plan
        recipe = "configs/payloads.yaml"
    else:
        env = ArmKinematicEnv(cfg, calib)
        recipe = "configs/robots.yaml"
    if cfg.trajectory_profile == "open_above_table":
        return _build_open_above_table_q2_plan(cfg, env, recipe=recipe, tool_envelope=tool_envelope)
    center = np.asarray(cfg.center_q_rad, dtype=np.float64)
    direction = np.array([1.0 if k % 2 == 0 else -1.0 for k in range(cfg.dof)], dtype=np.float64)
    acc_rad = math.radians(60.0)
    tiers = ((2.0, 10.0), (5.0, 18.0), (10.0, 18.0))
    pairs: list[SweepPair] = []

    for speed_deg, amp_deg in tiers:
        amp_rad = math.radians(amp_deg)
        q_lo = center - amp_rad * direction
        q_hi = center + amp_rad * direction
        while not (_transition_safe(env, q_lo, q_hi, steps=20)):
            amp_rad *= 0.85
            if amp_rad < math.radians(5.0):
                raise RuntimeError(f"cannot find safe Q2 coupled sweep for {cfg.name}")
            q_lo = center - amp_rad * direction
            q_hi = center + amp_rad * direction
        pairs.append(
            SweepPair(
                name=f"coupled_{int(speed_deg)}deg",
                speed_deg_s=speed_deg,
                q_low=q_lo,
                q_high=q_hi,
                speed_rad_s=math.radians(speed_deg),
                acc_rad_s2=acc_rad,
            )
        )

    spec: dict[str, Any] = {
        "regime": "quasistatic_q2",
        "robot": cfg.name,
        "pairs": [
            [p.name, p.speed_deg_s, np.round(p.q_low, 8).tolist(), np.round(p.q_high, 8).tolist()]
            for p in pairs
        ],
    }
    if tool_envelope is not None:
        spec["payload_envelope"] = tool_envelope.payload_id
    return SweepPlan(
        regime="quasistatic_q2",
        robot=cfg.name,
        center_q=center,
        pairs=tuple(pairs),
        transition_speed_rad_s=MAX_STATIC_SWEEP_SPEED_RAD_S,
        program_sha256=compute_program_sha256(spec),
        recipe_path=recipe,
    )


def _quintic_min_duration(delta_q: np.ndarray, max_vel: float, max_acc: float, max_jerk: float) -> float:
    dmax = float(np.max(np.abs(delta_q)))
    if dmax < 1e-9:
        return 0.6
    t_v = 1.875 * dmax / max_vel
    t_a = math.sqrt((10.0 / math.sqrt(3.0)) * dmax / max_acc)
    t_j = (60.0 * dmax / max_jerk) ** (1.0 / 3.0)
    return max(0.6, t_v, t_a, t_j)


def build_d1_plan(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    *,
    speed_tier: str,
    tool_envelope: ToolEnvelopeSpec | None = None,
) -> DynamicTrajectoryPlan:
    """Build D1 multi-speed analytical quintic PTP dynamic trajectory."""
    tier = cfg.speed_tiers[speed_tier]
    if tool_envelope is not None:
        bare_plan = build_d1_plan(cfg, calib, speed_tier=speed_tier, tool_envelope=None)
        env = ArmKinematicEnv(cfg, calib, tool_envelope=tool_envelope)
        if _plan_clears_tool_envelope(cfg, env, bare_plan):
            return bare_plan
        recipe = "configs/payloads.yaml"
    else:
        env = ArmKinematicEnv(cfg, calib)
        recipe = "configs/robots.yaml"
    center = np.asarray(cfg.center_q_rad, dtype=np.float64)
    if cfg.trajectory_profile == "open_above_table":
        offsets_deg = [
            np.array([45.0, 32.0, -35.0, 38.0, 35.0, 40.0, 45.0])[: cfg.dof],
            np.array([-45.0, -30.0, 35.0, -38.0, -35.0, -40.0, -45.0])[: cfg.dof],
            np.array([48.0, -28.0, 38.0, -30.0, 40.0, -35.0, 38.0])[: cfg.dof],
            np.array([-40.0, 32.0, -32.0, 35.0, -35.0, 38.0, -40.0])[: cfg.dof],
        ]
    else:
        offsets_deg = [
            np.array([22.0, 18.0, -18.0, 25.0, 20.0, 25.0, 25.0])[: cfg.dof],
            np.array([-24.0, -16.0, 18.0, -25.0, -20.0, -25.0, -25.0])[: cfg.dof],
            np.array([26.0, -15.0, 20.0, -20.0, 22.0, -20.0, 20.0])[: cfg.dof],
            np.array([-20.0, 18.0, -16.0, 22.0, -18.0, 22.0, -22.0])[: cfg.dof],
        ]
    waypoints = [center]
    for off in offsets_deg:
        scale = 1.0
        while scale >= 0.35:
            cand = center + np.deg2rad(off) * scale
            if _transition_safe(env, waypoints[-1], cand, steps=20):
                waypoints.append(cand)
                break
            scale *= 0.85
        else:
            raise RuntimeError(f"cannot place safe D1 waypoint for {cfg.name}")
    waypoints.append(center)

    segments: list[QuinticSegment] = []
    total_dur = 0.0
    for idx in range(len(waypoints) - 1):
        qs = waypoints[idx]
        qe = waypoints[idx + 1]
        dur = _quintic_min_duration(qe - qs, tier.max_vel_rad_s, tier.max_acc_rad_s2, cfg.jerk_limit_rad_s3)
        # Round up to exact 4 ms grid
        dur = math.ceil(dur / DEFAULT_SERVO_DT_S) * DEFAULT_SERVO_DT_S
        hold = 0.4
        seg = QuinticSegment(
            name=f"d1_seg{idx}",
            q_start=qs,
            q_end=qe,
            move_duration_s=dur,
            hold_duration_s=hold,
        )
        ts_chk = np.linspace(0.0, dur, max(9, int(dur / 0.02) + 1), dtype=np.float64)
        q_chk = np.vstack([seg.evaluate(float(tv))[0] for tv in ts_chk])
        qd_chk = np.vstack([seg.evaluate(float(tv))[1] for tv in ts_chk])
        v_tcp = env.max_tcp_speed(q_chk, qd_chk)
        tcp_cap = (
            0.82 * cfg.max_tcp_speed_m_s
            if (cfg.trajectory_profile == "open_above_table" and tool_envelope is None)
            else cfg.max_tcp_speed_m_s
        )
        if v_tcp > tcp_cap:
            dur = math.ceil((dur * (v_tcp / tcp_cap) * 1.01) / DEFAULT_SERVO_DT_S)
            dur *= DEFAULT_SERVO_DT_S
            seg = QuinticSegment(
                name=f"d1_seg{idx}",
                q_start=qs,
                q_end=qe,
                move_duration_s=dur,
                hold_duration_s=hold,
            )
        segments.append(seg)
        total_dur += seg.total_duration_s

    spec: dict[str, Any] = {
        "regime": "dynamic_d1_ptp",
        "robot": cfg.name,
        "speed_tier": speed_tier,
        "segments": [
            [s.name, np.round(s.q_start, 8).tolist(), np.round(s.q_end, 8).tolist(), s.move_duration_s]
            for s in segments
        ],
    }
    if tool_envelope is not None:
        spec["payload_envelope"] = tool_envelope.payload_id
    return DynamicTrajectoryPlan(
        regime="dynamic_d1_ptp",
        robot=cfg.name,
        speed_tier=speed_tier,
        total_duration_s=total_dur,
        dt_s=DEFAULT_SERVO_DT_S,
        q_start=center.copy(),
        q_end=center.copy(),
        program_sha256=compute_program_sha256(spec),
        recipe_path=recipe,
        quintic_segments=tuple(segments),
    )


def _solve_fourier_b4_b5(b123: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve 2x2 boundary constraints so q(0)=q(T)=q0 and qdd(0)=qdd(T)=0."""
    rhs1 = -(b123[:, 0] / 1.0 + b123[:, 1] / 2.0 + b123[:, 2] / 3.0)
    rhs2 = -(1.0 * b123[:, 0] + 2.0 * b123[:, 1] + 3.0 * b123[:, 2])
    # [1/4, 1/5; 4, 5] -> det = 5/4 - 4/5 = 0.45
    inv_det = 1.0 / 0.45
    b4 = inv_det * (5.0 * rhs1 - 0.2 * rhs2)
    b5 = inv_det * (-4.0 * rhs1 + 0.25 * rhs2)
    return b4, b5


def _eval_fourier_arrays(
    center: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    period_s: float,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    omega = 2.0 * math.pi / period_s
    q = np.broadcast_to(center, (len(times), len(center))).copy()
    qd = np.zeros_like(q)
    qdd = np.zeros_like(q)
    qddd = np.zeros_like(q)
    for k in range(1, FOURIER_HARMONICS + 1):
        kw = k * omega
        wt = kw * times[:, None]
        s = np.sin(wt)
        c = np.cos(wt)
        ak = a[:, k - 1][None, :]
        bk = b[:, k - 1][None, :]
        q += (ak / kw) * s - (bk / kw) * c
        qd += ak * c + bk * s
        qdd += -ak * kw * s + bk * kw * c
        qddd += -ak * (kw * kw) * c - bk * (kw * kw) * s
    return q, qd, qdd, qddd


def _synthesize_d2_fourier_plan(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    *,
    env: ArmKinematicEnv,
    regime: str,
    recipe_path: str,
    speed_tier: str,
    cycles: int,
    dt_s: float,
    seed_base: int,
    max_excursion_rad: float,
    transition_start_q: np.ndarray | None = None,
) -> DynamicTrajectoryPlan:
    """Shared solver for 5-harmonic C2 periodic Fourier excitation plans."""
    tier = cfg.speed_tiers[speed_tier]
    center = np.asarray(cfg.center_q_rad, dtype=np.float64)
    if transition_start_q is not None and not _transition_safe(env, transition_start_q, center, steps=25):
        raise RuntimeError(f"unsafe transition to dynamic start pose for {cfg.name} ({regime})")
    high_tier = cfg.speed_tiers["high"]
    period = FOURIER_PERIOD_S
    times_probe = np.linspace(0.0, period, 250, endpoint=False)
    rng = np.random.default_rng(seed_base + cfg.dof * 100)

    best_score = -1.0
    best_ab: tuple[np.ndarray, np.ndarray] | None = None

    for _ in range(32):
        a14 = rng.uniform(-1.0, 1.0, size=(cfg.dof, 4))
        a5 = -np.sum(a14, axis=1, keepdims=True)
        a_raw = np.hstack([a14, a5])

        b13 = rng.uniform(-1.0, 1.0, size=(cfg.dof, 3))
        b4, b5 = _solve_fourier_b4_b5(b13)
        b_raw = np.column_stack([b13, b4, b5])

        _, qd_raw, _, _ = _eval_fourier_arrays(np.zeros(cfg.dof), a_raw, b_raw, period, times_probe)
        per_joint_scale = np.maximum(np.max(np.abs(qd_raw), axis=0), 1e-6)
        a_norm = a_raw / per_joint_scale[:, None]
        b_norm = b_raw / per_joint_scale[:, None]

        q_u, qd_u, qdd_u, qddd_u = _eval_fourier_arrays(
            np.zeros(cfg.dof), a_norm, b_norm, period, times_probe
        )
        alpha_high = min(
            high_tier.max_vel_rad_s / float(np.max(np.abs(qd_u))),
            high_tier.max_acc_rad_s2 / float(np.max(np.abs(qdd_u))),
            cfg.jerk_limit_rad_s3 / float(np.max(np.abs(qddd_u))),
            max_excursion_rad / float(np.max(np.abs(q_u))),
        )
        safe_scale = alpha_high
        for _shrink in range(6):
            q_cand = center[None, :] + safe_scale * q_u
            if all(env.evaluate_pose(row, limit_margin_rad=0.05)["ok"] for row in q_cand[::2]):
                break
            safe_scale *= 0.85
        else:
            continue

        feat = np.hstack(
            [qd_u / np.maximum(qd_u.std(axis=0), 1e-6), qdd_u / np.maximum(qdd_u.std(axis=0), 1e-6)]
        )
        svals = np.linalg.svd(feat, compute_uv=False)
        score = float(svals[-1]) * safe_scale
        if score > best_score:
            best_score = score
            best_ab = (a_norm, b_norm)

    if best_ab is None:
        raise RuntimeError(f"failed to synthesize safe D2 Fourier excitation for {cfg.name} ({regime})")

    a_norm, b_norm = best_ab
    q_u, qd_u, qdd_u, qddd_u = _eval_fourier_arrays(np.zeros(cfg.dof), a_norm, b_norm, period, times_probe)
    alpha = min(
        tier.max_vel_rad_s / float(np.max(np.abs(qd_u))),
        tier.max_acc_rad_s2 / float(np.max(np.abs(qdd_u))),
        cfg.jerk_limit_rad_s3 / float(np.max(np.abs(qddd_u))),
        max_excursion_rad / float(np.max(np.abs(q_u))),
    )
    for _ in range(8):
        q_cand = center[None, :] + alpha * q_u
        if all(env.evaluate_pose(row, limit_margin_rad=0.05)["ok"] for row in q_cand):
            break
        alpha *= 0.85

    tier_tcp_cap = {"low": 0.62, "med": 0.82, "high": 1.00}.get(speed_tier, 1.0) * cfg.max_tcp_speed_m_s
    for _ in range(3):
        v_tcp = env.max_tcp_speed(center[None, :] + alpha * q_u, alpha * qd_u)
        if v_tcp <= tier_tcp_cap:
            break
        alpha *= (tier_tcp_cap / v_tcp) * 0.99

    a_scaled = a_norm * alpha
    b_scaled = b_norm * alpha
    fc = FourierCoeffs(center_q=center, period_s=period, a=a_scaled, b=b_scaled, cycles=int(cycles))
    spec = {
        "regime": regime,
        "robot": cfg.name,
        "speed_tier": speed_tier,
        "period_s": period,
        "cycles": int(cycles),
        "dt_s": dt_s,
        "a": np.round(a_scaled, 8).tolist(),
        "b": np.round(b_scaled, 8).tolist(),
    }
    if regime == "dynamic_d2_fourier":
        spec.pop("dt_s", None)
    return DynamicTrajectoryPlan(
        regime=regime,
        robot=cfg.name,
        speed_tier=speed_tier,
        total_duration_s=period * int(cycles),
        dt_s=float(dt_s),
        q_start=center.copy(),
        q_end=center.copy(),
        program_sha256=compute_program_sha256(spec),
        recipe_path=recipe_path,
        fourier=fc,
    )


def _time_scale_fourier_plan(
    cfg: RobotConfig,
    env: ArmKinematicEnv,
    high_plan: DynamicTrajectoryPlan,
    *,
    speed_tier: str,
    recipe_path: str,
) -> DynamicTrajectoryPlan:
    """Time-scale a reference ``high`` Fourier curve so ``low/med/high`` share the exact 3D path."""
    fc_h = high_plan.fourier
    if fc_h is None:
        raise ValueError("expected Fourier plan for time scaling")
    tier = cfg.speed_tiers[speed_tier]
    tier_tcp_cap = {"low": 0.62, "med": 0.82, "high": 1.00}.get(speed_tier, 1.0) * cfg.max_tcp_speed_m_s

    dt_s = float(high_plan.dt_s)
    n_one = max(2, int(round(fc_h.period_s / dt_s)))
    times_one = np.linspace(0.0, fc_h.period_s, n_one, endpoint=False)
    q_1, qd_1, qdd_1, qddd_1 = _eval_fourier_arrays(fc_h.center_q, fc_h.a, fc_h.b, fc_h.period_s, times_one)
    v_j_max = float(np.max(np.abs(qd_1)))
    a_j_max = float(np.max(np.abs(qdd_1)))
    j_max = float(np.max(np.abs(qddd_1)))
    v_tcp_max = env.max_tcp_speed(q_1, qd_1)

    lam = max(
        1.0,
        v_j_max / max(tier.max_vel_rad_s, 1e-6),
        math.sqrt(a_j_max / max(tier.max_acc_rad_s2, 1e-6)),
        (j_max / max(cfg.jerk_limit_rad_s3, 1e-6)) ** (1.0 / 3.0),
        v_tcp_max / max(tier_tcp_cap, 1e-6),
    )
    new_period = round(math.ceil((fc_h.period_s * lam) / 0.2) * 0.2, 6)
    actual_lam = new_period / fc_h.period_s
    a_scaled = fc_h.a / actual_lam
    b_scaled = fc_h.b / actual_lam
    fc = FourierCoeffs(
        center_q=fc_h.center_q.copy(),
        period_s=new_period,
        a=a_scaled,
        b=b_scaled,
        cycles=int(fc_h.cycles),
    )
    spec = {
        "regime": high_plan.regime,
        "robot": cfg.name,
        "speed_tier": speed_tier,
        "period_s": new_period,
        "cycles": int(fc.cycles),
        "a": np.round(a_scaled, 8).tolist(),
        "b": np.round(b_scaled, 8).tolist(),
    }
    return DynamicTrajectoryPlan(
        regime=high_plan.regime,
        robot=cfg.name,
        speed_tier=speed_tier,
        total_duration_s=new_period * int(fc.cycles),
        dt_s=dt_s,
        q_start=high_plan.q_start.copy(),
        q_end=high_plan.q_end.copy(),
        program_sha256=compute_program_sha256(spec),
        recipe_path=recipe_path,
        fourier=fc,
    )


def _synthesize_open_above_table_d2_fourier_plan(
    cfg: RobotConfig,
    *,
    env: ArmKinematicEnv,
    recipe_path: str,
    speed_tier: str,
    cycles: int,
    dt_s: float,
    transition_start_q: np.ndarray | None = None,
) -> DynamicTrajectoryPlan:
    """High-energy wide-excursion 5-harmonic Fourier solver for open-above-table profile."""
    tier = cfg.speed_tiers[speed_tier]
    center = np.asarray(cfg.center_q_rad, dtype=np.float64)
    if transition_start_q is not None and not _transition_safe(env, transition_start_q, center, steps=25):
        raise RuntimeError(f"unsafe transition to dynamic start pose for {cfg.name} (open_above_table D2)")

    period = FOURIER_PERIOD_S
    times_probe = np.linspace(0.0, period, 240, endpoint=False)
    rng = np.random.default_rng(20261201)

    max_vel = min(tier.max_vel_rad_s, math.radians(150.0))
    max_acc = tier.max_acc_rad_s2
    max_jerk = cfg.jerk_limit_rad_s3
    max_exc_vec = np.deg2rad(np.array([85.0, 52.0, 65.0, 55.0, 75.0, 60.0, 80.0], dtype=np.float64))[
        : cfg.dof
    ]
    joint_weight = np.array([1.45, 0.95, 1.0, 1.0, 1.1, 1.0, 1.15], dtype=np.float64)[: cfg.dof]
    tier_tcp_cap = {"low": 0.62, "med": 0.82, "high": 0.96}.get(speed_tier, 0.96) * cfg.max_tcp_speed_m_s

    best_score = -1.0
    best_params: tuple[np.ndarray, np.ndarray] | None = None

    for _ in range(140):
        a14 = rng.uniform(-1.0, 1.0, size=(cfg.dof, 4))
        a5 = -np.sum(a14, axis=1, keepdims=True)
        a_raw = np.hstack([a14, a5])

        b13 = rng.uniform(-1.0, 1.0, size=(cfg.dof, 3))
        b4, b5 = _solve_fourier_b4_b5(b13)
        b_raw = np.column_stack([b13, b4, b5])

        _, qd_raw, _, _ = _eval_fourier_arrays(np.zeros(cfg.dof), a_raw, b_raw, period, times_probe)
        p_scale = np.maximum(np.max(np.abs(qd_raw), axis=0), 1e-6)
        a_norm = (a_raw / p_scale[:, None]) * joint_weight[:, None]
        b_norm = (b_raw / p_scale[:, None]) * joint_weight[:, None]

        q_u, qd_u, qdd_u, qddd_u = _eval_fourier_arrays(
            np.zeros(cfg.dof), a_norm, b_norm, period, times_probe
        )
        exc_ratio = float(np.min(max_exc_vec / np.maximum(np.max(np.abs(q_u), axis=0), 1e-6)))
        alpha = min(
            max_vel / float(np.max(np.abs(qd_u))),
            max_acc / float(np.max(np.abs(qdd_u))),
            max_jerk / float(np.max(np.abs(qddd_u))),
            exc_ratio,
        )
        ok = False
        for _shrink in range(6):
            q_c = center[None, :] + alpha * q_u
            if all(
                (r := env.evaluate_pose(row, limit_margin_rad=0.08))["ok"]
                and r["min_self_distance_m"] >= 0.020
                and r["min_floor_distance_m"] >= 0.10
                for row in q_c[::3]
            ):
                ok = True
                break
            alpha *= 0.88
        if not ok:
            continue

        v_tcp = env.max_tcp_speed(center[None, :] + alpha * q_u[::2], alpha * qd_u[::2])
        if v_tcp > tier_tcp_cap:
            alpha *= (tier_tcp_cap / v_tcp) * 0.98

        q_s = alpha * q_u
        qd_s = alpha * qd_u
        qdd_s = alpha * qdd_u
        feat = np.hstack(
            [
                q_s / max(float(np.std(q_s)), 1e-6),
                qd_s / max(float(np.std(qd_s)), 1e-6),
                qdd_s / max(float(np.std(qdd_s)), 1e-6),
            ]
        )
        svals = np.linalg.svd(feat, compute_uv=False)
        cond_score = float(svals[-1] / max(svals[0], 1e-6))
        energy_score = float(np.mean(np.std(qd_s, axis=0)) * np.mean(np.std(qdd_s, axis=0)))
        score = cond_score * energy_score
        if score > best_score:
            best_score = score
            best_params = (a_norm * alpha, b_norm * alpha)

    if best_params is None:
        raise RuntimeError(f"failed to synthesize open_above_table D2 Fourier trajectory for {cfg.name}")

    a_scaled, b_scaled = best_params
    # Final dense verification against exact limits on the servo dt grid
    n_dense = max(2, int(round(period / dt_s)))
    t_dense = np.linspace(0.0, period, n_dense, endpoint=False)
    q_d, qd_d, qdd_d, qddd_d = _eval_fourier_arrays(center, a_scaled, b_scaled, period, t_dense)
    overshoot = max(
        1.0,
        float(np.max(np.abs(qd_d))) / max(tier.max_vel_rad_s, 1e-6),
        float(np.max(np.abs(qdd_d))) / max(tier.max_acc_rad_s2, 1e-6),
        float(np.max(np.abs(qddd_d))) / max(cfg.jerk_limit_rad_s3, 1e-6),
        env.max_tcp_speed(q_d[::4], qd_d[::4]) / max(tier_tcp_cap, 1e-6),
    )
    if overshoot > 1.0:
        shrink = 0.995 / overshoot
        a_scaled = a_scaled * shrink
        b_scaled = b_scaled * shrink

    fc = FourierCoeffs(center_q=center, period_s=period, a=a_scaled, b=b_scaled, cycles=int(cycles))
    spec = {
        "regime": "dynamic_d2_fourier",
        "robot": cfg.name,
        "profile": "open_above_table",
        "speed_tier": speed_tier,
        "period_s": period,
        "cycles": int(cycles),
        "center_q": np.round(center, 8).tolist(),
        "a": np.round(a_scaled, 8).tolist(),
        "b": np.round(b_scaled, 8).tolist(),
    }
    return DynamicTrajectoryPlan(
        regime="dynamic_d2_fourier",
        robot=cfg.name,
        speed_tier=speed_tier,
        total_duration_s=period * int(cycles),
        dt_s=float(dt_s),
        q_start=center.copy(),
        q_end=center.copy(),
        program_sha256=compute_program_sha256(spec),
        recipe_path=recipe_path,
        fourier=fc,
    )


def build_d2_plan(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    *,
    speed_tier: str,
    cycles: int = FOURIER_CYCLES,
    tool_envelope: ToolEnvelopeSpec | None = None,
) -> DynamicTrajectoryPlan:
    """Build D2 5-harmonic conditioned Fourier periodic excitation trajectory."""
    if tool_envelope is not None:
        bare_plan = build_d2_plan(cfg, calib, speed_tier=speed_tier, cycles=cycles, tool_envelope=None)
        env_tool = ArmKinematicEnv(cfg, calib, tool_envelope=tool_envelope)
        if _plan_clears_tool_envelope(cfg, env_tool, bare_plan):
            return bare_plan
        if cfg.d2_same_spatial_path and speed_tier != "high":
            high_plan = build_d2_plan(
                cfg, calib, speed_tier="high", cycles=cycles, tool_envelope=tool_envelope
            )
            return _time_scale_fourier_plan(
                cfg,
                env_tool,
                high_plan,
                speed_tier=speed_tier,
                recipe_path="configs/payloads.yaml",
            )
        if cfg.trajectory_profile == "open_above_table":
            return _synthesize_open_above_table_d2_fourier_plan(
                cfg,
                env=env_tool,
                recipe_path="configs/payloads.yaml",
                speed_tier=speed_tier,
                cycles=cycles,
                dt_s=DEFAULT_SERVO_DT_S,
                transition_start_q=np.asarray(tool_envelope.park_q_rad, dtype=np.float64),
            )
        return _synthesize_d2_fourier_plan(
            cfg,
            calib,
            env=env_tool,
            regime="dynamic_d2_fourier",
            recipe_path="configs/payloads.yaml",
            speed_tier=speed_tier,
            cycles=cycles,
            dt_s=DEFAULT_SERVO_DT_S,
            seed_base=20261117,
            max_excursion_rad=0.48,
            transition_start_q=np.asarray(tool_envelope.park_q_rad, dtype=np.float64),
        )
    env_bare = ArmKinematicEnv(cfg, calib)
    if cfg.d2_same_spatial_path and speed_tier != "high":
        high_plan = build_d2_plan(cfg, calib, speed_tier="high", cycles=cycles, tool_envelope=None)
        return _time_scale_fourier_plan(
            cfg,
            env_bare,
            high_plan,
            speed_tier=speed_tier,
            recipe_path="configs/robots.yaml",
        )
    if cfg.trajectory_profile == "open_above_table":
        return _synthesize_open_above_table_d2_fourier_plan(
            cfg,
            env=env_bare,
            recipe_path="configs/robots.yaml",
            speed_tier=speed_tier,
            cycles=cycles,
            dt_s=DEFAULT_SERVO_DT_S,
        )
    return _synthesize_d2_fourier_plan(
        cfg,
        calib,
        env=env_bare,
        regime="dynamic_d2_fourier",
        recipe_path="configs/robots.yaml",
        speed_tier=speed_tier,
        cycles=cycles,
        dt_s=DEFAULT_SERVO_DT_S,
        seed_base=20261117,
        max_excursion_rad=0.48,
    )


def build_ft_static_plan(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    *,
    count: int = 24,
    seed: int = 20261118,
    pose_subset: Sequence[str] | None = None,
) -> StaticPosePlan:
    """Build 24-pose multi-orientation F/T plan cleared against the worst-case 3 kg payload envelope."""
    if count < 6:
        raise ValueError("build_ft_static_plan requires count >= 6")
    worst_spec = load_ft_payload_spec("3kg", cfg.name)
    worst_env = ArmKinematicEnv(cfg, calib, tool_envelope=worst_spec)
    park_q = np.asarray(worst_spec.park_q_rad, dtype=np.float64)
    if not worst_env.evaluate_pose(park_q, limit_margin_rad=0.05)["ok"]:
        raise RuntimeError(f"unsafe F/T park pose for {cfg.name}")

    rng = np.random.default_rng(seed)
    lo = np.maximum(worst_env.q_lo + 0.15, -2.5)
    hi = np.minimum(worst_env.q_hi - 0.15, 2.5)
    pool_q: list[np.ndarray] = []
    pool_g: list[np.ndarray] = []
    world_g = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    for _ in range(25000):
        q = rng.uniform(lo, hi)
        if cfg.name == "xarm6":
            q[1] = rng.uniform(-1.35, 0.25)
            q[2] = rng.uniform(-2.10, -0.20)
        res = worst_env.evaluate_pose(q, limit_margin_rad=0.12)
        if not res["ok"]:
            continue
        rot = worst_env.data.site_xmat[worst_env.site_id].reshape(3, 3)
        pool_q.append(q)
        pool_g.append(rot.T @ world_g)

    if len(pool_q) < count:
        raise RuntimeError(f"failed to sample {count} safe F/T poses for {cfg.name} (got {len(pool_q)})")
    g_pool = np.vstack(pool_g)

    targets: list[tuple[str, np.ndarray]] = [
        ("ft_p00_zp", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
        ("ft_p01_zn", np.array([0.0, 0.0, -1.0], dtype=np.float64)),
        ("ft_p02_xp", np.array([1.0, 0.0, 0.0], dtype=np.float64)),
        ("ft_p03_xn", np.array([-1.0, 0.0, 0.0], dtype=np.float64)),
        ("ft_p04_yp", np.array([0.0, 1.0, 0.0], dtype=np.float64)),
        ("ft_p05_yn", np.array([0.0, -1.0, 0.0], dtype=np.float64)),
    ]
    n_fib = count - 6
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_fib):
        y = 1.0 - (i + 0.5) * (2.0 / max(n_fib, 1))
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        vec = np.array([math.cos(theta) * r, y, math.sin(theta) * r], dtype=np.float64)
        targets.append((f"ft_p{6 + i:02d}_fib{i:02d}", vec))

    selected_full: list[tuple[str, np.ndarray]] = []
    used: set[int] = set()
    cur = park_q
    for t_idx, (label, tgt) in enumerate(targets):
        dots = g_pool @ tgt
        order = np.argsort(-dots)
        picked: tuple[int, np.ndarray] | None = None
        for idx in order[:250]:
            idx_i = int(idx)
            if idx_i in used:
                continue
            cand = pool_q[idx_i]
            if not _transition_safe(worst_env, cur, cand, steps=25):
                continue
            if t_idx == len(targets) - 1 and not _transition_safe(worst_env, cand, park_q, steps=25):
                continue
            picked = (idx_i, cand)
            break
        if picked is None:
            raise RuntimeError(f"could not chain collision-free F/T pose {label} for {cfg.name}")
        used.add(picked[0])
        selected_full.append((label, picked[1]))
        cur = picked[1]

    if pose_subset is not None:
        wanted = set(pose_subset)
        selected = [(n, q) for n, q in selected_full if n in wanted]
        if len(selected) != len(wanted):
            raise ValueError(f"unknown F/T pose id(s) in {sorted(wanted)}")
    else:
        selected = selected_full

    move_speed = math.radians(30.0)
    spec = {
        "regime": "ft_static_24poses",
        "robot": cfg.name,
        "envelope": "3kg",
        "poses": [[n, np.round(q, 8).tolist()] for n, q in selected],
        "speed": move_speed,
    }
    return StaticPosePlan(
        regime="ft_static_24poses",
        robot=cfg.name,
        poses=tuple(selected),
        move_speed_rad_s=move_speed,
        move_acc_rad_s2=1.5,
        hold_wait_s=1.5,
        sample_duration_s=2.5,
        program_sha256=compute_program_sha256(spec),
        recipe_path="configs/ft_payloads.yaml",
    )


def build_ft_d2_plan(
    cfg: RobotConfig,
    calib: KinematicsCalibration,
    *,
    speed_tier: str,
    cycles: int = FOURIER_CYCLES,
    dt_s: float = FT_SERVO_DT_S,
) -> DynamicTrajectoryPlan:
    """Build 200 Hz F/T Fourier periodic plan cleared against the worst-case 3 kg payload envelope."""
    worst_spec = load_ft_payload_spec("3kg", cfg.name)
    worst_env = ArmKinematicEnv(cfg, calib, tool_envelope=worst_spec)
    return _synthesize_d2_fourier_plan(
        cfg,
        calib,
        env=worst_env,
        regime="ft_dynamic_d2_fourier",
        recipe_path="configs/ft_payloads.yaml",
        speed_tier=speed_tier,
        cycles=cycles,
        dt_s=dt_s,
        seed_base=20261118,
        max_excursion_rad=0.42,
        transition_start_q=np.asarray(worst_spec.park_q_rad, dtype=np.float64),
    )
