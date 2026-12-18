"""Frame-0 table height, stacking and base completion of a floating mesh."""

import numpy as np
import pytest

from v2d_t3.meshes.support import (
    first_table_sample,
    read_obj_vertices,
    rests_on_other,
    stretch_down,
    table_height,
    write_obj_vertices,
)

UP = np.array([0.0, 0.0, 1.0])


def test_stretch_keeps_the_top_and_lowers_the_bottom() -> None:
    """Every vertex moves down in proportion to its depth below the top."""
    vertices = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.1, 0.0, 0.05]])
    out = stretch_down(vertices, UP, 0.02)
    assert out[:, 2] == pytest.approx([-0.02, 0.1, 0.04])
    assert out[:, :2] == pytest.approx(vertices[:, :2])


def test_table_lies_opposite_the_gravity_vector_from_the_camera() -> None:
    """The table point is the camera position minus the gravity direction times the distance."""
    camera_to_world = np.eye(4)
    camera_to_world[2, 3] = 1.5
    sample = {"gravity": {"vector_camera": [0.0, 0.0, 2.0]}, "table_distance_m": 0.5}
    assert table_height(sample, camera_to_world) == pytest.approx(1.0)


def test_earliest_sample_is_the_table_at_frame_zero() -> None:
    """The earliest sample is used; no sample fails loudly."""
    calibration = {"samples": [{"frame_index": 15}, {"frame_index": 0}]}
    assert first_table_sample(calibration)["frame_index"] == 0
    with pytest.raises(ValueError):
        first_table_sample({"samples": []})


def test_box_on_top_of_another_is_stacked_and_side_by_side_is_not() -> None:
    """Only overlapping footprints with the bottom at the other's top count as stacked."""
    pot = np.array([[0.0, 0.0, 0.0], [0.2, 0.2, 0.1]])
    lid = np.array([[0.02, 0.02, 0.105], [0.18, 0.18, 0.12]])
    cup = np.array([[0.3, 0.0, 0.0], [0.4, 0.1, 0.15]])
    assert rests_on_other(lid, [pot], 0.03)
    assert not rests_on_other(cup, [pot], 0.03)
    assert not rests_on_other(pot, [lid], 0.03)


def test_obj_vertices_are_replaced_and_other_lines_kept(tmp_path) -> None:
    """Vertex positions change in place; materials, colours, uvs and faces are kept."""
    path = tmp_path / "mesh.obj"
    path.write_text(
        "mtllib m.mtl\nv 0 0 0\nv 1 2 3 0.5 0.5 0.5\nvt 0 1\nf 1 2 2\n", encoding="utf-8"
    )
    vertices = read_obj_vertices(path)
    write_obj_vertices(path, vertices + 1.0)
    assert read_obj_vertices(path) == pytest.approx(vertices + 1.0)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert (
        lines[0] == "mtllib m.mtl"
        and lines[2].endswith("0.5 0.5 0.5")
        and lines[3:]
        == [
            "vt 0 1",
            "f 1 2 2",
        ]
    )
    with pytest.raises(ValueError):
        write_obj_vertices(path, np.zeros((3, 3)))
