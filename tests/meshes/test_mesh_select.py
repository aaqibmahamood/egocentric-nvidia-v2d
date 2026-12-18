"""View sets, pointmaps, the per-face renderer and the mesh pick rule."""

import numpy as np
import pytest

from v2d_t3.meshes.mesh_select import (
    JudgeFrame,
    best_placement,
    judge,
    pick,
    pointmap,
    render_depth,
    usable_frames,
    view_sets,
)

K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
SHAPE = (100, 100)


def square(z: float, half: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a camera-facing square at depth ``z`` as two triangles."""
    v = np.array([[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]])
    return v, np.array([[0, 1, 2], [0, 2, 3]])


def test_render_fills_a_square_at_its_depth():
    """A 0.2 m square at 1 m covers the expected 20 x 20 pixel block at depth 1."""
    v, f = square(1.0, 0.1)
    zbuf = render_depth(v, f, K, SHAPE)
    drawn = np.isfinite(zbuf)
    assert abs(drawn.sum() - 21 * 21) <= 2 * 21
    assert np.allclose(zbuf[drawn], 1.0)


def test_render_keeps_overlaps_and_the_nearest_face():
    """Two overlapping squares draw their union, not their XOR, with the near one on top."""
    far_v, far_f = square(2.0, 0.2)
    near_v, near_f = square(1.0, 0.05)
    v = np.vstack([far_v, near_v])
    f = np.vstack([far_f, near_f + 4])
    zbuf = render_depth(v, f, K, SHAPE)
    assert np.isfinite(zbuf[50, 50]) and zbuf[50, 50] == pytest.approx(1.0)
    assert zbuf[50, 42] == pytest.approx(2.0)


def test_render_skips_faces_behind_the_camera():
    """A face with a vertex behind the camera is not drawn."""
    v, f = square(-1.0, 0.1)
    assert not np.isfinite(render_depth(v, f, K, SHAPE)).any()


def test_judge_scores_a_perfect_fit():
    """A mesh rendered at its own mask and depth scores IoU 1 and zero residual."""
    v, f = square(1.0, 0.2)
    zbuf = render_depth(v, f, K, SHAPE)
    mask = np.isfinite(zbuf)
    frame = JudgeFrame(np.eye(4), mask, np.ones(SHAPE, bool), np.where(mask, 1.0, np.nan))
    iou, residual = judge(v, f, [frame], K)
    assert iou == pytest.approx(1.0)
    assert residual == pytest.approx(0.0)


def test_judge_ignores_hand_pixels():
    """Silhouette pixels under a hand do not count against the candidate."""
    v, f = square(1.0, 0.2)
    mask = np.isfinite(render_depth(v, f, K, SHAPE))
    hand = np.zeros(SHAPE, bool)
    hand[:, :50] = True
    occluded = mask & ~hand
    frame = JudgeFrame(np.eye(4), occluded, ~hand, np.full(SHAPE, np.nan))
    iou, residual = judge(v, f, [frame], K)
    assert iou == pytest.approx(1.0)
    assert np.isnan(residual)


def test_pick_keeps_the_tracked_mesh_below_the_margin():
    """A candidate that beats the tracked mesh by less than the margin is not taken."""
    ious = np.array([0.540, 0.557, 0.543])
    residuals = np.array([4.1, 4.0, 3.9])
    assert pick(ious, residuals, depth_gate_cm=0.5, min_gain=0.02) == 0


def test_pick_takes_the_best_iou_inside_the_depth_gate():
    """The highest IoU wins among candidates within the gate of the best residual."""
    ious = np.array([0.57, 0.70, 0.62, 0.60])
    residuals = np.array([1.5, 2.2, 1.3, 1.4])
    assert pick(ious, residuals, depth_gate_cm=0.5, min_gain=0.02) == 2


def test_pick_without_any_residual_uses_iou_alone():
    """With no depth residual anywhere, the gate passes every candidate."""
    ious = np.array([0.5, 0.6, 0.7])
    residuals = np.full(3, np.nan)
    assert pick(ious, residuals, depth_gate_cm=0.5, min_gain=0.02) == 2


def test_usable_frames_drop_invalid_and_small_masks():
    """Invalid frames and masks under the ratio of the median area are dropped."""
    valid = np.array([True, True, False, True, True])
    areas = np.array([100.0, 40.0, 100.0, 90.0, 110.0])
    assert usable_frames(valid, areas, 0.5).tolist() == [0, 3, 4]


def test_view_sets_interleave_over_the_whole_span():
    """Two sets of six span the usable frames and never share a frame."""
    sets = view_sets(np.arange(0, 300, 2), views=6, sets=2)
    assert [len(s) for s in sets] == [6, 6]
    assert sets[0][0] == 0 and sets[1][-1] >= 270
    assert not set(sets[0]) & set(sets[1])


def test_view_sets_reject_too_few_frames():
    """Fewer usable frames than views times sets is an error."""
    with pytest.raises(ValueError):
        view_sets(np.arange(5), views=6, sets=2)


def test_pointmap_back_projects_and_masks():
    """The principal point maps to (0, 0, z); pixels far from the mask are NaN."""
    depth = np.full(SHAPE, 2.0)
    mask = np.zeros(SHAPE, bool)
    mask[45:56, 45:56] = True
    pm = pointmap(depth, mask, K, margin_px=5)
    assert np.allclose(pm[:, 50, 50], [0.0, 0.0, 2.0])
    assert np.isnan(pm[2, 0, 0])
    assert np.isfinite(pm[2, 42, 50])


def test_best_placement_is_the_highest_iou_seed():
    """A candidate chosen on its mean IoU is written with its best-fitting placement."""
    placements = [np.zeros((3, 3)), np.ones((3, 3)), np.full((3, 3), 2.0)]
    assert best_placement(placements, np.array([0.55, 0.85, 0.84])) == 1


def test_best_placement_ties_keep_the_first_seed():
    """Equal IoUs keep the first seed, so an unambiguous candidate is written as before."""
    assert best_placement([np.zeros(1), np.ones(1)], np.array([0.7, 0.7])) == 0


def test_best_placement_rejects_mismatched_scores():
    """Placements and scores must pair up."""
    with pytest.raises(ValueError, match="2 placements for 3 scores"):
        best_placement([np.zeros(1), np.ones(1)], np.array([0.1, 0.2, 0.3]))


def test_view_sets_use_each_frame_once_when_there_is_no_spare():
    """Exactly views x sets usable frames give every frame once, no duplicate."""
    sets = view_sets(np.arange(12), 6, 2)
    flat = [t for s in sets for t in s]
    assert sorted(flat) == list(range(12))


def test_view_sets_spacing_unchanged_with_spare_frames():
    """With more usable frames the interleaved spacing is as before."""
    assert view_sets(np.arange(0, 100, 10), 2, 2) == [[0, 40], [20, 70]]
