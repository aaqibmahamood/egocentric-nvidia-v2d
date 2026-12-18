"""Clear-frame choice, the size consensus and the OBJ rescale."""

import numpy as np
import pytest

from v2d_t3.reconstruction.object_scale import (
    clear_frames,
    consensus_scale,
    long_axis_span,
    needs_rescale,
    rescale_obj,
    table_height,
)


def test_clear_frames_skip_hands_and_small_masks():
    """Frames with a hand nearby or a small mask are not chosen; the rest are spread out."""
    areas = np.full(100, 1000.0)
    areas[40:60] = 200.0
    hand = np.zeros(100, bool)
    hand[0:10] = True
    chosen = clear_frames(areas, hand, 0.5, 5)
    assert len(chosen) == 5
    assert all(10 <= t < 40 or t >= 60 for t in chosen)
    assert chosen[0] == 10 and chosen[-1] == 99


def test_clear_frames_fall_back_to_the_largest_masks():
    """With every frame touched by a hand, the largest masks are used."""
    areas = np.arange(20, dtype=float)
    chosen = clear_frames(areas, np.ones(20, bool), 0.5, 3)
    assert chosen == [17, 18, 19]


def test_consensus_is_the_median_and_change_is_relative():
    """The sweeper's 2.0 outlier does not move the median; a 10 percent move applies."""
    assert consensus_scale([2.0, 1.33, 1.24, 1.16, 1.09]) == pytest.approx(1.24)
    assert needs_rescale(2.0, 1.24, 0.10)
    assert not needs_rescale(1.38, 1.41, 0.10)


def test_rescale_obj_scales_vertices_only(tmp_path):
    """Vertex lines are multiplied; faces and materials are copied."""
    src = tmp_path / "in.obj"
    src.write_text("mtllib m.mtl\nv 1 2 3\nvt 0.5 0.5\nf 1 1 1\n", encoding="utf-8")
    rescale_obj(src, tmp_path / "out.obj", 0.5)
    lines = (tmp_path / "out.obj").read_text(encoding="utf-8").splitlines()
    assert lines == ["mtllib m.mtl", "v 0.500000 1.000000 1.500000", "vt 0.5 0.5", "f 1 1 1"]


def test_long_axis_span_measures_a_box_and_ignores_strays():
    """A 30 x 6 x 3 cm box reads about 30 cm along its main axis; far stray points do not count."""
    rng = np.random.default_rng(3)
    box = rng.uniform([-0.15, -0.03, -0.015], [0.15, 0.03, 0.015], size=(4000, 3))
    strays = rng.uniform(-1.0, 1.0, size=(20, 3))
    span = long_axis_span(np.vstack([box, strays]))
    assert 0.27 < span < 0.31


def test_long_axis_span_needs_points():
    """Too few points is an error, not a silent zero."""
    with pytest.raises(ValueError):
        long_axis_span(np.zeros((5, 3)))


def test_table_height_is_the_dominant_surface():
    """A table of many points wins over fewer, higher object points and a few strays."""
    rng = np.random.default_rng(0)
    table = rng.normal(0.70, 0.003, 4000)
    objects = rng.uniform(0.72, 0.90, 1500)
    strays = rng.uniform(-1.0, 2.0, 50)
    assert abs(table_height(np.r_[table, objects, strays]) - 0.70) < 0.002


def test_table_height_needs_points():
    """An empty point set has no table."""
    with pytest.raises(ValueError, match="no table"):
        table_height(np.array([]))
