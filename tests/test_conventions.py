"""Quaternion order, transforms, depth encoding and roster conventions."""

import json

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from v2d_t3 import conventions as cv


def test_quaternion_reorder_round_trip():
    """Reordering w-first to w-last and back is the identity."""
    q_wxyz = np.array([0.9, 0.1, -0.3, 0.2])
    q_xyzw = cv.wxyz_to_xyzw(q_wxyz)
    assert np.allclose(q_xyzw, [0.1, -0.3, 0.2, 0.9])
    assert np.allclose(cv.xyzw_to_wxyz(q_xyzw), q_wxyz)


def test_pose_matrix_round_trip_matches_scipy():
    """Pose-to-matrix conversion agrees with SciPy and round-trips."""
    rot = Rotation.from_euler("xyz", [10, -40, 75], degrees=True)
    q_xyzw = rot.as_quat()
    pose_wxyz = np.r_[[0.1, -0.2, 0.6], cv.xyzw_to_wxyz(q_xyzw)]
    matrix = cv.pose7_wxyz_to_matrix(pose_wxyz)
    assert np.allclose(matrix[:3, :3], rot.as_matrix())
    back = cv.matrix_to_pose7_xyzw(matrix)
    assert np.allclose(back[:3], pose_wxyz[:3])
    assert np.isclose(abs(np.dot(back[3:], q_xyzw)), 1.0)


def test_swapped_quaternion_order_is_detected():
    """Reading w-last quaternions as w-first gives a different rotation."""
    rot = Rotation.from_euler("z", 90, degrees=True)
    q_xyzw = rot.as_quat()
    wrong = cv.pose7_wxyz_to_matrix(np.r_[[0, 0, 0], q_xyzw])
    assert not np.allclose(wrong[:3, :3], rot.as_matrix())


def test_invert_composes_to_identity():
    """A rigid transform times its inverse is the identity."""
    matrix = cv.pose7_wxyz_to_matrix(
        np.r_[[0.3, 1.0, -2.0], [0.7, 0.1, 0.5, -0.2] / np.linalg.norm([0.7, 0.1, 0.5, -0.2])]
    )
    assert np.allclose(matrix @ cv.invert(matrix), np.eye(4))


def test_batched_shapes():
    """Conversions keep any leading batch shape."""
    poses = np.tile(np.r_[[0, 0, 0], [1, 0, 0, 0]], (5, 2, 1))
    assert cv.pose7_wxyz_to_matrix(poses).shape == (5, 2, 4, 4)
    assert cv.matrix_to_pose7_xyzw(cv.pose7_wxyz_to_matrix(poses)).shape == (5, 2, 7)


def test_depth_png_matches_pipeline_formula():
    """Depth encodes as floor(65535 / (depth + 1)), the pipeline's formula."""
    depth = np.array([[0.5, 1.0, 3.0]])
    pixel = cv.encode_depth_png(depth)
    assert pixel.dtype == np.uint16
    assert np.array_equal(pixel, (65535.0 / (depth + 1.0)).astype(np.uint16))
    assert np.allclose(cv.decode_depth_png(pixel), depth, rtol=1e-3)


def test_depth_png_invalid_is_zero_and_decodes_to_nan():
    """Invalid depth encodes to 0 and decodes to NaN."""
    pixel = cv.encode_depth_png(np.array([np.nan, -1.0, 0.0, np.inf]))
    assert np.array_equal(pixel, [0, 0, 0, 0])
    assert np.isnan(cv.decode_depth_png(pixel)).all()


def test_load_roster(tmp_path):
    """The kit roster maps scored episodes to object names in slot order."""
    path = tmp_path / "roster.json"
    path.write_text(json.dumps({"_comment": [], "episodes": {"3": ["white_pot", "wooden_spoon"]}}))
    assert cv.load_roster(path) == {3: ["white_pot", "wooden_spoon"]}


@pytest.mark.parametrize("bad", [[1, 0, 0], [[1, 0, 0, 0, 0]]])
def test_bad_quaternion_shapes_raise(bad):
    """A pose without seven components is rejected."""
    with pytest.raises((ValueError, IndexError)):
        cv.pose7_wxyz_to_matrix(np.r_[[0, 0, 0], np.ravel(bad)][None, :6])


def test_depth_png_file_round_trip_readable_by_pillow(tmp_path):
    """Written depth PNGs are 16-bit files other readers decode the same."""
    depth = np.array([[0.5, np.nan], [1.25, 2.0]])
    path = tmp_path / "d.png"
    cv.write_depth_png(path, depth)
    back = cv.read_depth_png(path)
    assert np.isnan(back[0, 1])
    assert np.allclose(back[[0, 1, 1], [0, 0, 1]], [0.5, 1.25, 2.0], rtol=1e-3)
    via_pillow = np.array(Image.open(path))  # how the pipeline's DepthImage.load reads it
    assert via_pillow.dtype.kind in "ui" and via_pillow.max() > 30000
