"""Offline checks, index, per-channel statistics and release for stationary F/T holds."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from .config import DATASETS_FT_STATIC_ROOT, REPO_ROOT
from .schema import FT_EXT_COLS, FT_RAW_COLS

CHANNELS = FT_RAW_COLS + FT_EXT_COLS
HEADER = ("timestamp_us", "elapsed_s", *CHANNELS)


def _measure(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    data = path.read_bytes()
    rows = csv.reader(io.StringIO(data.decode("ascii")), strict=True)
    if next(rows, None) != list(HEADER):
        raise ValueError(f"{path}: unexpected CSV columns")
    times, readings = [], []
    for i, row in enumerate(rows, 2):
        if len(row) != len(HEADER):
            raise ValueError(f"{path}:{i}: wrong column count")
        t = int(row[0])
        if t < 0 or (times and t <= times[-1]):
            raise ValueError(f"{path}:{i}: timestamps must increase")
        times.append(t)
        if float(row[1]) != (t - times[0]) / 1_000_000:
            raise ValueError(f"{path}:{i}: elapsed_s disagrees with timestamp_us")
        readings.append(list(map(float, row[2:])))
    x = np.asarray(readings)
    if len(times) < 2 or not np.isfinite(x).all():
        raise ValueError(f"{path}: need at least two frames and all finite readings")
    span = (times[-1] - times[0]) / 1_000_000
    dt = np.diff(times)
    info = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "frames": len(times),
        "first_timestamp_us": times[0],
        "last_timestamp_us": times[-1],
        "span_s": span,
        "mean_rate_hz": round((len(times) - 1) / span, 6),
        "interval_us": {"min": int(dt.min()), "median": float(np.median(dt)), "max": int(dt.max())},
    }
    return info, x.mean(axis=0), x.std(axis=0, ddof=1)


def _session(folder: Path, summary: io.StringIO) -> dict:
    writer = csv.writer(summary, lineterminator="\n")
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    if set(meta) != {"robot", "sensor", "controller_firmware", "holds"} or not meta["holds"]:
        raise ValueError(f"{folder}: unexpected session fields or empty session")
    session = folder.relative_to(folder.parent.parent).as_posix()
    seen = set()
    baselines = {}
    previous_end = -1
    previous_start = None
    for hold in meta["holds"]:
        if set(hold) != {"file", "host_started_at", "nominal_mass_g", "baseline"}:
            raise ValueError(f"{folder}: unexpected hold fields")
        name, mass, ref = hold["file"], hold["nominal_mass_g"], hold["baseline"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.csv", name) or name in seen:
            raise ValueError(f"{folder}: invalid or duplicate CSV name {name!r}")
        seen.add(name)
        path = folder / name
        start = datetime.fromisoformat(hold["host_started_at"])
        if start.tzinfo is None or (previous_start and start <= previous_start):
            raise ValueError(f"{path}: expected chronological start times with time zones")
        previous_start = start
        if type(mass) not in (int, float) or not math.isfinite(mass) or mass < 0:
            raise ValueError(f"{path}: invalid nominal_mass_g")
        if (mass == 0 and ref is not None) or (mass > 0 and ref not in baselines):
            raise ValueError(f"{path}: only loaded holds must name an earlier 0 g baseline in this session")
        info, mean, sd = _measure(path)
        if info["first_timestamp_us"] <= previous_end:
            raise ValueError(f"{path}: overlapping holds or controller clock reset")
        previous_end = info["last_timestamp_us"]
        hold.update(info)
        if mass == 0:
            baselines[name] = (mean, previous_end)
            deltas = [""] * len(CHANNELS)
        else:
            reference, end = baselines[ref]
            hold["baseline_gap_s"] = (info["first_timestamp_us"] - end) / 1_000_000
            deltas = [f"{delta:.9f}" for delta in mean - reference]
        for i, channel in enumerate(CHANNELS):
            writer.writerow([session, name, mass, ref, channel, f"{mean[i]:.9f}", f"{sd[i]:.9f}", deltas[i]])
    return {"path": session, **meta}


def build_release(root: Path, *, write: bool = False, archive: Path | None = None) -> dict:
    """Validate saved outputs by default. Package only guides, metadata, outputs and indexed holds."""
    root = root.resolve()
    summary = io.StringIO()
    summary.write("session,file,nominal_mass_g,baseline,channel,mean,sample_sd,delta_mean\n")
    files = {root / "README.md", root / "README_ZH.md"}
    sessions = []
    for path in sorted(root.glob("*/*/session.json")):
        folder = path.parent
        session = _session(folder, summary)
        files.update([path, folder / "README.md"])
        files.update(folder / hold["file"] for hold in session["holds"])
        sessions.append(session)
    if not sessions:
        raise ValueError(f"{root}: missing sessions")
    extra = set(root.rglob("*.csv")) - files - {root / "summary.csv"}
    if extra:
        raise ValueError(f"Unindexed CSV files: {sorted(extra)}")
    index = {"format": "ft_static", "version": 1, "sessions": sessions}
    outputs = {
        root / "INDEX.json": (json.dumps(index, indent=2, ensure_ascii=False) + "\n").encode(),
        root / "summary.csv": summary.getvalue().encode(),
    }
    for path in files | outputs.keys():
        if path.resolve() != path or (path not in outputs and not path.is_file()):
            raise ValueError(f"Missing file or symlink: {path}")
    for path, data in outputs.items():
        if write:
            path.write_bytes(data)
        elif not path.is_file() or path.read_bytes() != data:
            raise ValueError(f"{path}: stale or missing, review the inputs before running with --write")
    if archive:
        archive.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(archive, "w") as z:
            for path in sorted(files | outputs.keys()):
                entry = ZipInfo(path.relative_to(root.parent).as_posix())
                entry.external_attr = 0o100644 << 16
                z.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate INDEX.json and summary.csv")
    parser.add_argument("--zip", action="store_true", help="Package the validated dataset under dist/")
    args = parser.parse_args()
    archive = REPO_ROOT / "dist" / "ufactory_ft_static.zip" if args.zip else None
    index = build_release(DATASETS_FT_STATIC_ROOT, write=args.write, archive=archive)
    count = sum(len(s["holds"]) for s in index["sessions"])
    print(f"Sessions: {len(index['sessions'])}, validated holds: {count}")
    if archive:
        print(archive)


if __name__ == "__main__":
    main()
