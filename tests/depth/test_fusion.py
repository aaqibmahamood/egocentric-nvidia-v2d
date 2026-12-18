"""Stereo and monocular depth fusion."""

import numpy as np
import pytest

from v2d_t3.depth.fusion import frame_scale, fuse, smooth_scales


def test_frame_scale_recovers_monocular_bias():
    """The per-frame ratio undoes a uniform monocular scale error."""
    rng = np.random.default_rng(0)
    truth = rng.uniform(0.4, 1.2, size=(100, 100))
    mono = truth * 1.12
    stereo = truth.copy()
    stereo[:, :40] = np.nan  # stereo misses part of the view
    s = frame_scale(stereo, mono, (0.1, 3.0), min_anchors=100)
    assert np.isclose(s.ratio, 1 / 1.12)
    assert s.anchors == 6000


def test_frame_scale_ignores_excluded_pixels():
    """Excluded pixels such as hands do not bias the ratio."""
    truth = np.full((50, 50), 0.8)
    mono = truth * 1.1
    stereo = truth.copy()
    hand = np.zeros_like(truth, dtype=bool)
    hand[:, :30] = True
    stereo[hand] = 0.3  # a hand much nearer than its monocular depth suggests
    s = frame_scale(stereo, mono, (0.1, 3.0), exclude=hand, min_anchors=100)
    assert np.isclose(s.ratio, 1 / 1.1)


def test_too_few_anchors_gives_nan_and_smoothing_fills_it():
    """A frame without enough anchors takes its neighbours' ratio."""
    s = frame_scale(np.full((10, 10), np.nan), np.ones((10, 10)), (0.1, 3.0), min_anchors=100)
    assert np.isnan(s.ratio)
    smoothed = smooth_scales(np.array([0.9, np.nan, 0.9, 0.9, 0.9]), window=3)
    assert np.allclose(smoothed, 0.9)


def test_smoothing_rejects_a_single_outlier():
    """Temporal smoothing removes a single outlying frame."""
    ratios = np.array([0.88, 0.89, 0.60, 0.88, 0.89])
    assert smooth_scales(ratios, window=3)[2] == pytest.approx(0.88)


def test_fuse_keeps_stereo_and_fills_holes():
    """Fusion keeps stereo depth and fills its holes from rescaled mono depth."""
    stereo = np.array([[1.0, np.nan]])
    mono = np.array([[2.0, 2.0]])
    fused, filled = fuse(stereo, mono, 0.5)
    assert np.allclose(fused, [[1.0, 1.0]])
    assert filled.tolist() == [[False, True]]


def test_no_anchors_anywhere_raises():
    """A track with no usable frame fails loudly."""
    with pytest.raises(ValueError):
        smooth_scales(np.array([np.nan, np.nan]), window=3)
