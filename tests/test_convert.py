from pathlib import Path

import pytest

from pdsliceleak import convert


def make_tree(root: Path):
    """IDA layout with empty .dcm files: one 3-file series, one single-file scan, one empty folder."""
    a = root / "PPMI" / "100018" / "3D_T2_FLAIR" / "2021-02-02_09_56_58.0" / "I1497587"
    b = root / "PPMI" / "100890" / "3D_T2_FLAIR" / "2021-03-29_09_18_55.0" / "I1493050"
    c = root / "PPMI" / "100999" / "3D_T2_FLAIR" / "2021-05-01_10_00_00.0" / "I1500000"
    for d in (a, b, c):
        d.mkdir(parents=True)
    for i in range(3):
        (a / f"slice_{i}.dcm").touch()
    (b / "volume.dcm").touch()
    (b / "notes.txt").touch()
    return a, b


def test_find_series_and_modes(tmp_path):
    a, b = make_tree(tmp_path)
    found = {s.image_id: s for s in convert.find_series(tmp_path)}
    assert set(found) == {"1497587", "1493050"}  # empty folder skipped
    s1, s2 = found["1497587"], found["1493050"]
    assert (s1.subject, s1.mode, s1.n_files, s1.name) == ("100018", "series", 3, "sub-100018_I1497587")
    assert (s2.subject, s2.mode, s2.n_files) == ("100890", "single", 1)
    assert s2.acq_date == "2021-03-29_09_18_55.0" and s2.description == "3D_T2_FLAIR"


def test_dcm2niix_command_per_mode(tmp_path):
    pytest.importorskip("dcm2niix")
    a, b = make_tree(tmp_path)
    found = {s.mode: s for s in convert.find_series(tmp_path)}
    series_cmd = convert.dcm2niix_command(found["series"], tmp_path / "out")
    single_cmd = convert.dcm2niix_command(found["single"], tmp_path / "out")
    assert series_cmd[-1] == str(a) and "-s" not in series_cmd
    assert single_cmd[-3:] == ["-s", "y", str(b / "volume.dcm")]
    assert "-f" in series_cmd and series_cmd[series_cmd.index("-f") + 1] == "sub-100018_I1497587"
