"""Simulator-agnostic Dataset Schema v1 definition, validation, and I/O."""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import DATASETS_ROOT, REPO_ROOT

SCHEMA_VERSION = "1.0"
FORBIDDEN_PREFIXES = ("mujoco_", "genesis_")
VALID_QA_STATUSES = frozenset({"PASS", "FAIL"})
FT_RAW_COLS = (
    "ft_raw_fx_n",
    "ft_raw_fy_n",
    "ft_raw_fz_n",
    "ft_raw_tx_nm",
    "ft_raw_ty_nm",
    "ft_raw_tz_nm",
)
FT_EXT_COLS = (
    "ft_ext_fx_n",
    "ft_ext_fy_n",
    "ft_ext_fz_n",
    "ft_ext_tx_nm",
    "ft_ext_ty_nm",
    "ft_ext_tz_nm",
)


class SchemaError(ValueError):
    """Raised when a dataset violates Schema v1 or simulator-agnostic rules."""


def assert_no_forbidden_keys(obj: Any, *, context: str = "") -> None:
    """Reject any key, column, or string identifier coupling simulator prefixes."""
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            kstr = str(key).lower()
            if any(kstr.startswith(prefix) for prefix in FORBIDDEN_PREFIXES):
                raise SchemaError(f"{context}: forbidden simulator-coupled field {key!r}")
            assert_no_forbidden_keys(value, context=f"{context}.{key}" if context else str(key))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_no_forbidden_keys(item, context=f"{context}[{idx}]")
    elif isinstance(obj, str):
        sval = obj.lower()
        if any(sval.startswith(prefix) for prefix in FORBIDDEN_PREFIXES):
            raise SchemaError(f"{context}: forbidden simulator-coupled identifier {obj!r}")


def expected_columns(dof: int, *, include_cmd: bool = False, include_ft: bool = False) -> list[str]:
    """Return canonical Schema v1 column names in fixed deterministic order."""
    cols = ["timestamp_us", "host_mono_ns", "segment_id", "state", "mode", "cmd_num"]
    groups = [
        ("target_q", "rad"),
        ("target_qd", "rad_s"),
        ("target_qdd", "rad_s2"),
        ("actual_q", "rad"),
        ("actual_qd", "rad_s"),
        ("actual_qdd", "rad_s2"),
        ("actual_current", "a"),
        ("estimated_tau", "nm"),
        ("qd_filt", "rad_s"),
        ("qdd_filt", "rad_s2"),
    ]
    if include_cmd:
        groups.extend(
            [
                ("cmd_q", "rad"),
                ("cmd_qd", "rad_s"),
                ("cmd_qdd", "rad_s2"),
            ]
        )
    for prefix, unit in groups:
        for i in range(1, dof + 1):
            cols.append(f"{prefix}_J{i}_{unit}")
    if include_ft:
        cols.extend(FT_RAW_COLS)
        cols.extend(FT_EXT_COLS)
    return cols


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_run_id(prefix: str = "") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}" if prefix else stamp


@dataclass(frozen=True)
class DatasetManifest:
    """Metadata header stored in ``manifest.json``."""

    schema_version: str
    robot_key: str
    robot_name: str
    dof: int
    serial_number: str
    firmware: str
    sdk_version: str
    calibration_path: str
    calibration_sha256: str
    controller_config: dict[str, Any]
    thermal_snapshot: dict[str, Any]
    regime: str
    run_id: str
    speed_tier: str
    recipe_path: str
    program_sha256: str
    sampling_stats: dict[str, Any]
    firmware_notes: dict[str, Any]
    qa_status: str
    qa_checks: dict[str, Any] = field(default_factory=dict)
    created_at_utc: str = field(default_factory=utc_now_iso)
    git_sha: str | None = None
    ft_sensor_info: dict[str, Any] | None = None
    payload_config: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if payload.get("ft_sensor_info") is None:
            payload.pop("ft_sensor_info", None)
        if payload.get("payload_config") is None:
            payload.pop("payload_config", None)
        assert_no_forbidden_keys(payload, context="manifest")
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DatasetManifest:
        assert_no_forbidden_keys(raw, context="manifest")
        if str(raw.get("schema_version")) != SCHEMA_VERSION:
            raise SchemaError(f"unsupported schema_version: {raw.get('schema_version')!r}")
        qa_status = str(raw.get("qa_status", ""))
        if qa_status not in VALID_QA_STATUSES:
            raise SchemaError(f"invalid qa_status: {qa_status!r}")
        return cls(
            schema_version=str(raw["schema_version"]),
            robot_key=str(raw["robot_key"]),
            robot_name=str(raw["robot_name"]),
            dof=int(raw["dof"]),
            serial_number=str(raw["serial_number"]),
            firmware=str(raw["firmware"]),
            sdk_version=str(raw["sdk_version"]),
            calibration_path=str(raw["calibration_path"]),
            calibration_sha256=str(raw["calibration_sha256"]),
            controller_config=dict(raw["controller_config"]),
            thermal_snapshot=dict(raw["thermal_snapshot"]),
            regime=str(raw["regime"]),
            run_id=str(raw["run_id"]),
            speed_tier=str(raw["speed_tier"]),
            recipe_path=str(raw["recipe_path"]),
            program_sha256=str(raw["program_sha256"]),
            sampling_stats=dict(raw["sampling_stats"]),
            firmware_notes=dict(raw["firmware_notes"]),
            qa_status=qa_status,
            qa_checks=dict(raw.get("qa_checks", {})),
            created_at_utc=str(raw.get("created_at_utc", "")),
            git_sha=raw.get("git_sha"),
            ft_sensor_info=dict(raw["ft_sensor_info"]) if raw.get("ft_sensor_info") is not None else None,
            payload_config=dict(raw["payload_config"]) if raw.get("payload_config") is not None else None,
        )


@dataclass(frozen=True)
class DatasetSummary:
    """Per-run and per-segment QA summary stored in ``summary.json``."""

    schema_version: str
    robot_name: str
    serial_number: str
    regime: str
    run_id: str
    qa_status: str
    qa_checks: dict[str, Any]
    segments: list[dict[str, Any]]
    regime_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        assert_no_forbidden_keys(payload, context="summary")
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DatasetSummary:
        assert_no_forbidden_keys(raw, context="summary")
        if str(raw.get("schema_version")) != SCHEMA_VERSION:
            raise SchemaError(f"unsupported summary schema_version: {raw.get('schema_version')!r}")
        return cls(
            schema_version=str(raw["schema_version"]),
            robot_name=str(raw["robot_name"]),
            serial_number=str(raw["serial_number"]),
            regime=str(raw["regime"]),
            run_id=str(raw["run_id"]),
            qa_status=str(raw["qa_status"]),
            qa_checks=dict(raw["qa_checks"]),
            segments=[dict(item) for item in raw["segments"]],
            regime_metrics=dict(raw.get("regime_metrics", {})),
        )


@dataclass(frozen=True)
class LoadedDataset:
    """In-memory view of a validated real-robot dataset run."""

    run_dir: Path
    manifest: DatasetManifest
    summary: DatasetSummary
    columns: dict[str, np.ndarray]

    @property
    def dof(self) -> int:
        return self.manifest.dof

    @property
    def timestamp_us(self) -> np.ndarray:
        return self.columns["timestamp_us"]

    @property
    def segment_id(self) -> np.ndarray:
        return self.columns["segment_id"]

    def _stack(self, prefix: str, unit: str) -> np.ndarray | None:
        first = f"{prefix}_J1_{unit}"
        if first not in self.columns:
            return None
        return np.column_stack([self.columns[f"{prefix}_J{i}_{unit}"] for i in range(1, self.dof + 1)])

    @property
    def q(self) -> np.ndarray:
        arr = self._stack("actual_q", "rad")
        assert arr is not None
        return arr

    @property
    def qd_raw(self) -> np.ndarray:
        arr = self._stack("actual_qd", "rad_s")
        assert arr is not None
        return arr

    @property
    def qdd_raw(self) -> np.ndarray:
        arr = self._stack("actual_qdd", "rad_s2")
        assert arr is not None
        return arr

    @property
    def qd_filt(self) -> np.ndarray:
        arr = self._stack("qd_filt", "rad_s")
        assert arr is not None
        return arr

    @property
    def qdd_filt(self) -> np.ndarray:
        arr = self._stack("qdd_filt", "rad_s2")
        assert arr is not None
        return arr

    @property
    def estimated_tau(self) -> np.ndarray:
        arr = self._stack("estimated_tau", "nm")
        assert arr is not None
        return arr

    @property
    def actual_current(self) -> np.ndarray:
        arr = self._stack("actual_current", "a")
        assert arr is not None
        return arr

    @property
    def target_q(self) -> np.ndarray:
        arr = self._stack("target_q", "rad")
        assert arr is not None
        return arr

    @property
    def target_qd(self) -> np.ndarray:
        arr = self._stack("target_qd", "rad_s")
        assert arr is not None
        return arr

    @property
    def target_qdd(self) -> np.ndarray:
        arr = self._stack("target_qdd", "rad_s2")
        assert arr is not None
        return arr

    @property
    def cmd_q(self) -> np.ndarray | None:
        return self._stack("cmd_q", "rad")

    @property
    def cmd_qd(self) -> np.ndarray | None:
        return self._stack("cmd_qd", "rad_s")

    @property
    def cmd_qdd(self) -> np.ndarray | None:
        return self._stack("cmd_qdd", "rad_s2")

    @property
    def ft_raw(self) -> np.ndarray | None:
        if FT_RAW_COLS[0] not in self.columns:
            return None
        return np.column_stack([self.columns[col] for col in FT_RAW_COLS])

    @property
    def ft_ext(self) -> np.ndarray | None:
        if FT_EXT_COLS[0] not in self.columns:
            return None
        return np.column_stack([self.columns[col] for col in FT_EXT_COLS])


def _validate_columns_dict(columns: Mapping[str, np.ndarray], dof: int) -> list[str]:
    assert_no_forbidden_keys(list(columns.keys()), context="columns")
    has_cmd = any(k.startswith("cmd_q_J1_") for k in columns)
    has_ft = FT_RAW_COLS[0] in columns
    req = expected_columns(dof, include_cmd=has_cmd, include_ft=has_ft)
    missing = [c for c in req if c not in columns]
    if missing:
        raise SchemaError(f"missing required Schema v1 columns: {missing[:6]}")
    lengths = {len(columns[c]) for c in req}
    if len(lengths) != 1 or next(iter(lengths)) == 0:
        raise SchemaError(f"inconsistent or empty column lengths: {lengths}")
    return req


def _format_cell(col: str, val: Any) -> str:
    if col in ("timestamp_us", "host_mono_ns", "state", "mode", "cmd_num"):
        return str(int(val))
    if col == "segment_id":
        return str(val)
    fval = float(val)
    if not np.isfinite(fval):
        raise SchemaError(f"non-finite value in column {col!r}: {fval!r}")
    return f"{fval:.7g}"


def save_dataset(
    run_dir: str | Path,
    manifest: DatasetManifest,
    summary: DatasetSummary,
    columns: Mapping[str, np.ndarray],
    *,
    write_npz: bool = False,
    max_csv_bytes: int = 9_500_000,
) -> Path:
    """Write validated Schema v1 ``manifest.json``, ``summary.json``, CSV, and/or NPZ.

    Keeps individual dataset files below ``max_csv_bytes`` by falling back to compressed
    ``raw_timeseries.npz`` (with identical Schema v1 column keys) for high-frame-count runs.
    """
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols_order = _validate_columns_dict(columns, manifest.dof)

    n_rows = len(columns[cols_order[0]])
    est_csv_bytes = n_rows * (len(cols_order) * 9 + 16)
    emit_csv = est_csv_bytes <= max_csv_bytes
    emit_npz = bool(write_npz or not emit_csv)

    m_dict = manifest.to_dict()
    s_dict = summary.to_dict()
    m_dict["sampling_stats"]["storage_format"] = (
        "csv+npz" if (emit_csv and emit_npz) else ("csv" if emit_csv else "npz")
    )

    (out / "manifest.json").write_text(json.dumps(m_dict, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(s_dict, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if emit_csv:
        col_arrays = [columns[c] for c in cols_order]
        with (out / "raw_timeseries.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols_order)
            for idx in range(n_rows):
                writer.writerow([_format_cell(c, arr[idx]) for c, arr in zip(cols_order, col_arrays)])

    if emit_npz:
        npz_payload: dict[str, np.ndarray] = {}
        for c in cols_order:
            arr = np.asarray(columns[c])
            if c == "segment_id":
                npz_payload[c] = arr.astype(str)
            elif c in ("timestamp_us", "host_mono_ns", "state", "mode", "cmd_num"):
                npz_payload[c] = arr.astype(np.int64)
            else:
                npz_payload[c] = arr.astype(np.float64)
        np.savez_compressed(out / "raw_timeseries.npz", **npz_payload)
    return out


def _load_csv_columns(csv_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            raise SchemaError(f"empty CSV: {csv_path}")
        assert_no_forbidden_keys(header, context=str(csv_path))
        buffers: list[list[Any]] = [[] for _ in header]
        int_cols = {"timestamp_us", "host_mono_ns", "state", "mode", "cmd_num"}
        for row in reader:
            if len(row) != len(header):
                raise SchemaError(f"malformed row length in {csv_path}")
            for i, (col, cell) in enumerate(zip(header, row)):
                if col == "segment_id":
                    buffers[i].append(cell)
                elif col in int_cols:
                    buffers[i].append(int(cell))
                else:
                    buffers[i].append(float(cell))
    out: dict[str, np.ndarray] = {}
    int_cols = {"timestamp_us", "host_mono_ns", "state", "mode", "cmd_num"}
    for col, vals in zip(header, buffers):
        if col == "segment_id":
            out[col] = np.asarray(vals, dtype=str)
        elif col in int_cols:
            out[col] = np.asarray(vals, dtype=np.int64)
        else:
            out[col] = np.asarray(vals, dtype=np.float64)
    return out


def load_dataset(run_dir: str | Path, *, require_pass: bool = True) -> LoadedDataset:
    """Load and validate a Schema v1 dataset run directory."""
    path = Path(run_dir)
    manifest_path = path / "manifest.json"
    summary_path = path / "summary.json"
    if not manifest_path.is_file() or not summary_path.is_file():
        raise SchemaError(f"incomplete dataset directory (missing manifest or summary): {path}")

    manifest = DatasetManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
    summary = DatasetSummary.from_dict(json.loads(summary_path.read_text(encoding="utf-8")))
    if require_pass and manifest.qa_status != "PASS":
        raise SchemaError(f"dataset {path} did not pass QA (qa_status={manifest.qa_status!r})")

    npz_path = path / "raw_timeseries.npz"
    csv_path = path / "raw_timeseries.csv"
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as archive:
            columns = {k: archive[k] for k in archive.files}
    elif csv_path.is_file():
        columns = _load_csv_columns(csv_path)
    else:
        raise SchemaError(f"missing raw_timeseries.csv/.npz in {path}")

    _validate_columns_dict(columns, manifest.dof)
    return LoadedDataset(run_dir=path, manifest=manifest, summary=summary, columns=columns)


def build_columns_dict(
    *,
    dof: int,
    timestamp_us: Sequence[int] | np.ndarray,
    host_mono_ns: Sequence[int] | np.ndarray,
    segment_id: Sequence[str] | np.ndarray,
    state: Sequence[int] | np.ndarray,
    mode: Sequence[int] | np.ndarray,
    cmd_num: Sequence[int] | np.ndarray,
    target_q: np.ndarray,
    target_qd: np.ndarray,
    target_qdd: np.ndarray,
    actual_q: np.ndarray,
    actual_qd: np.ndarray,
    actual_qdd: np.ndarray,
    actual_current: np.ndarray,
    estimated_tau: np.ndarray,
    qd_filt: np.ndarray,
    qdd_filt: np.ndarray,
    cmd_q: np.ndarray | None = None,
    cmd_qd: np.ndarray | None = None,
    cmd_qdd: np.ndarray | None = None,
    ft_raw_force: np.ndarray | None = None,
    ft_ext_force: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Assemble Schema v1 column dictionary from aligned arrays."""
    cols: dict[str, np.ndarray] = {
        "timestamp_us": np.asarray(timestamp_us, dtype=np.int64),
        "host_mono_ns": np.asarray(host_mono_ns, dtype=np.int64),
        "segment_id": np.asarray(segment_id, dtype=str),
        "state": np.asarray(state, dtype=np.int64),
        "mode": np.asarray(mode, dtype=np.int64),
        "cmd_num": np.asarray(cmd_num, dtype=np.int64),
    }
    matrices: list[tuple[str, str, np.ndarray]] = [
        ("target_q", "rad", target_q),
        ("target_qd", "rad_s", target_qd),
        ("target_qdd", "rad_s2", target_qdd),
        ("actual_q", "rad", actual_q),
        ("actual_qd", "rad_s", actual_qd),
        ("actual_qdd", "rad_s2", actual_qdd),
        ("actual_current", "a", actual_current),
        ("estimated_tau", "nm", estimated_tau),
        ("qd_filt", "rad_s", qd_filt),
        ("qdd_filt", "rad_s2", qdd_filt),
    ]
    if cmd_q is not None and cmd_qd is not None and cmd_qdd is not None:
        matrices.extend(
            [
                ("cmd_q", "rad", cmd_q),
                ("cmd_qd", "rad_s", cmd_qd),
                ("cmd_qdd", "rad_s2", cmd_qdd),
            ]
        )
    for prefix, unit, mat in matrices:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != dof:
            raise SchemaError(f"{prefix} expected shape (N, {dof}), got {arr.shape}")
        for idx in range(dof):
            cols[f"{prefix}_J{idx + 1}_{unit}"] = arr[:, idx]
    if ft_raw_force is not None and ft_ext_force is not None:
        for label, ft_mat, ft_cols in (
            ("ft_raw_force", ft_raw_force, FT_RAW_COLS),
            ("ft_ext_force", ft_ext_force, FT_EXT_COLS),
        ):
            arr = np.asarray(ft_mat, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 6:
                raise SchemaError(f"{label} expected shape (N, 6), got {arr.shape}")
            for idx, cname in enumerate(ft_cols):
                cols[cname] = arr[:, idx]
    return cols


def _resolve_manifest_payload_id(manifest: DatasetManifest) -> str | None:
    if manifest.payload_config and "payload_id" in manifest.payload_config:
        return str(manifest.payload_config["payload_id"])
    tcp_load = manifest.controller_config.get("tcp_load")
    if isinstance(tcp_load, (list, tuple)) and len(tcp_load) >= 1:
        try:
            if abs(float(tcp_load[0])) <= 1e-6:
                return "0kg"
        except (TypeError, ValueError):
            pass
    return None


def build_datasets_index(datasets_root: Path | None = None) -> dict[str, Any]:
    """Validate all QA-PASS datasets under ``datasets_root`` and atomically write ``INDEX.json``."""
    root = Path(datasets_root) if datasets_root is not None else DATASETS_ROOT
    root.mkdir(parents=True, exist_ok=True)
    root_resolved = root.resolve()
    lock_key = hashlib.sha256(str(root_resolved).encode("utf-8")).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"ufactory_dynamics_index_{lock_key}.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            return _build_datasets_index_locked(root, root_resolved)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _build_datasets_index_locked(root: Path, root_resolved: Path) -> dict[str, Any]:
    repo_resolved = REPO_ROOT.resolve()
    anchor = repo_resolved if root_resolved.is_relative_to(repo_resolved) else root_resolved.parent

    loaded_runs: list[LoadedDataset] = []
    for manifest_path in sorted(root.rglob("manifest.json")):
        loaded_runs.append(load_dataset(manifest_path.parent, require_pass=True))

    loaded_runs.sort(
        key=lambda ds: (
            ds.manifest.robot_name,
            _resolve_manifest_payload_id(ds.manifest) or "",
            ds.manifest.regime,
            ds.manifest.speed_tier,
            ds.manifest.run_id,
        )
    )

    robots_summary: dict[str, dict[str, Any]] = {}
    robot_payloads: dict[str, set[str]] = {}
    runs_list: list[dict[str, Any]] = []
    for ds in loaded_runs:
        m = ds.manifest
        pid = _resolve_manifest_payload_id(m)
        files: dict[str, dict[str, Any]] = {}
        for fpath in sorted(p for p in ds.run_dir.iterdir() if p.is_file()):
            files[fpath.name] = {
                "sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
                "size_bytes": int(fpath.stat().st_size),
            }

        rob_entry = robots_summary.setdefault(
            m.robot_name,
            {
                "robot_name": m.robot_name,
                "robot_key": m.robot_key,
                "serial_number": m.serial_number,
                "dof": m.dof,
                "calibration_path": m.calibration_path,
                "calibration_sha256": m.calibration_sha256,
                "run_count": 0,
                "payloads": [],
            },
        )
        rob_entry["run_count"] += 1
        if pid is not None:
            robot_payloads.setdefault(m.robot_name, set()).add(pid)

        run_item: dict[str, Any] = {
            "robot_name": m.robot_name,
            "robot_key": m.robot_key,
            "serial_number": m.serial_number,
            "dof": m.dof,
            "regime": m.regime,
            "speed_tier": m.speed_tier,
            "run_id": m.run_id,
            "path": str(ds.run_dir.resolve().relative_to(anchor)),
            "frame_count": int(len(ds.timestamp_us)),
            "actual_hz_median": float(m.sampling_stats.get("actual_hz_median", 0.0)),
            "storage_format": str(m.sampling_stats.get("storage_format", "")),
            "qa_status": m.qa_status,
            "program_sha256": m.program_sha256,
            "calibration_sha256": m.calibration_sha256,
            "files": files,
        }
        if pid is not None:
            run_item["payload_id"] = pid
        if m.ft_sensor_info and "serial_number" in m.ft_sensor_info:
            run_item["ft_sensor_sn"] = str(m.ft_sensor_info["serial_number"])
        runs_list.append(run_item)

    for rname, rob_entry in robots_summary.items():
        rob_entry["payloads"] = sorted(robot_payloads.get(rname, set()))

    index_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": utc_now_iso(),
        "total_runs": len(runs_list),
        "robots": robots_summary,
        "runs": runs_list,
    }
    assert_no_forbidden_keys(index_payload, context="index")
    payload_text = json.dumps(index_payload, indent=2, allow_nan=False) + "\n"
    tmp_path = root / f".INDEX.json.{os.getpid()}.tmp"
    try:
        tmp_path.write_text(payload_text, encoding="utf-8")
        os.replace(tmp_path, root / "INDEX.json")
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return index_payload
