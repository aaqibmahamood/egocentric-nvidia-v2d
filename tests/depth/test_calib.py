"""Camera rig loading from the dataset's calibration file."""

import json
from pathlib import Path

import numpy as np
import pytest

from v2d_t3.depth.calib import CalibrationError, RowAlignment, load_rig, summarise_alignment

REPO = Path(__file__).resolve().parents[2]
CALIBRATION = REPO / "data/v2d/track_3/public/meta/camera_calibration.json"


def _calibration(tmp_path: Path, drop: str) -> Path:
    cam = {"camera": "ego", "distortion_coefficients": [0.0] * 14, "resolution": [8, 6]}
    cam["intrinsic_matrix"] = np.eye(3).tolist()
    cams = {name: dict(cam, extrinsics_to_stereo_left=np.eye(4).tolist()) for name in "abc"}
    del cams[drop]["extrinsics_to_stereo_left"]
    data = {"cameras": cams, "stereo_pairs": [{"camera": "ego", "left": "b", "right": "c"}]}
    path = tmp_path / "camera_calibration.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_reference_stereo_camera_may_omit_its_extrinsics(tmp_path: Path) -> None:
    """The extrinsics' reference camera is itself, so the identity is right."""
    rig = load_rig(_calibration(tmp_path, "b"))
    assert np.allclose(rig.cameras["b"].to_stereo_left, np.eye(4))


def test_non_stereo_camera_without_extrinsics_is_rejected(tmp_path: Path) -> None:
    """A colour camera without extrinsics fails instead of sitting on the reference camera."""
    with pytest.raises(CalibrationError, match=r"found \['a'\]"):
        load_rig(_calibration(tmp_path, "a"))


def test_two_cameras_without_extrinsics_are_rejected(tmp_path: Path) -> None:
    """Only one camera can be the reference."""
    path = _calibration(tmp_path, "b")
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["cameras"]["c"]["extrinsics_to_stereo_left"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CalibrationError, match="exactly one"):
        load_rig(path)


def test_dataset_calibration_loads() -> None:
    """The shipped ego rig (pair declared swapped) loads; the colour camera has real extrinsics."""
    if not CALIBRATION.exists():
        pytest.skip("dataset not downloaded")
    rig = load_rig(CALIBRATION)
    assert (rig.stereo_left, rig.stereo_right) == ("ego_cam_c", "ego_cam_b")
    assert np.allclose(rig.cameras["ego_cam_b"].to_stereo_left, np.eye(4))
    assert not np.allclose(rig.cameras["ego_cam_a"].to_stereo_left, np.eye(4))


def test_alignment_summary_skips_frames_without_matches() -> None:
    """A frame with no surviving match does not turn the medians into NaN."""
    rows = [RowAlignment(40, 0.5, 1.0, 30.0), RowAlignment(0, np.nan, np.nan, np.nan)]
    summary = summarise_alignment(rows)
    assert summary["median_abs_dy_px"] == 0.5 and summary["frames_with_matches"] == 1


def test_alignment_summary_without_any_match_raises() -> None:
    """No matches anywhere is a failed check, not a NaN report."""
    with pytest.raises(CalibrationError, match="no feature matches"):
        summarise_alignment([RowAlignment(0, np.nan, np.nan, np.nan)])
