"""Offline coverage for stationary CSV releases, including repeated weights and baselines."""

import csv
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from ufactory_dynamics_dataset.config import DATASETS_FT_STATIC_ROOT
from ufactory_dynamics_dataset.ft_static import HEADER, build_release


def _session(root: Path, date: str, masses: list[int]) -> Path:
    folder = root / "ai1500_xarm7" / f"{date}_120000"
    folder.mkdir(parents=True)
    for guide in (root / "README.md", root / "README_ZH.md", folder / "README.md"):
        guide.write_text("Test session\n")
    holds = []
    baseline = None
    for i, mass in enumerate(masses):
        name = f"{mass}g_{i}.csv"
        with (folder / name).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            for j in range(3):
                writer.writerow([i * 100_000 + j * 5000, j * 0.005, *([i + j] * 12)])
        holds.append(
            {
                "file": name,
                "nominal_mass_g": mass,
                "baseline": baseline if mass else None,
                "host_started_at": f"{date}T12:00:{i:02d}+08:00",
            }
        )
        if mass == 0:
            baseline = name
    meta = {"sensor": "AI1500", "robot": "xArm 7", "controller_firmware": "2.8.2", "holds": holds}
    (folder / "session.json").write_text(json.dumps(meta))
    return folder


def test_archived_hold_checksums_and_statistics() -> None:
    build_release(DATASETS_FT_STATIC_ROOT)


def test_repeats_and_release_contents(tmp_path: Path) -> None:
    root = tmp_path / "datasets_ft_static"
    folder = _session(root, "20260101", [0, 5, 10, 20, 0, 5])
    _session(root, "20260102", [0, 5])
    (folder / "before.json").write_text("private")
    (folder / "rt30000.bin").write_bytes(b"private")
    index = build_release(root, write=True)
    holds = index["sessions"][0]["holds"]
    assert holds[1]["baseline"] == "0g_0.csv"
    assert holds[5]["baseline"] == "0g_4.csv"
    assert holds[5]["baseline_gap_s"] == 0.09
    with (root / "summary.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["channel"] == "ft_ext_fz_n"]
    assert [float(r["delta_mean"]) if r["delta_mean"] else None for r in rows] == [
        None,
        1,
        2,
        3,
        None,
        1,
        None,
        1,
    ]
    assert all(float(r["sample_sd"]) == 1 for r in rows)
    archive = tmp_path / "test.zip"
    build_release(root, archive=archive)
    with ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(Path(name).name not in {"before.json", "rt30000.bin"} for name in z.namelist())
        assert z.read("datasets_ft_static/INDEX.json") == (root / "INDEX.json").read_bytes()
        assert (
            z.read((folder / "5g_5.csv").relative_to(tmp_path).as_posix())
            == (folder / "5g_5.csv").read_bytes()
        )
    (folder / "5g_5.csv").write_bytes((folder / "5g_5.csv").read_bytes().replace(b"\r\n", b"\n"))
    with pytest.raises(ValueError, match="stale"):
        build_release(root)


@pytest.mark.parametrize("reference", [None, "5g_1.csv", "../0g_0.csv", "0g_3.csv"])
def test_reference_must_be_earlier_and_local(tmp_path: Path, reference: str | None) -> None:
    folder = _session(tmp_path, "20260101", [0, 5, 10, 0])
    manifest = folder / "session.json"
    meta = json.loads(manifest.read_text())
    meta["holds"][2]["baseline"] = reference
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="baseline"):
        build_release(tmp_path, write=True)


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [("5000,0.005", "0,0.005", "timestamps"), ("0.005", "0.006", "elapsed_s"), (",1,1", ",nan,1", "finite")],
)
def test_bad_recordings(tmp_path: Path, old: str, new: str, error: str) -> None:
    path = _session(tmp_path, "20260101", [0]) / "0g_0.csv"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError, match=error):
        build_release(tmp_path, write=True)
