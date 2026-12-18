"""Fuse sparse metric stereo depth with dense monocular depth of unknown scale.

Per frame the scale is the median of stereo / mono over pixels valid in both, inside the
depth window and outside excluded pixels such as hands. Scales are median-filtered over time
and frames with too few anchors take their neighbours' value. Fused depth keeps stereo where
it exists and the rescaled monocular depth elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter


@dataclass(frozen=True)
class FrameScale:
    """Stereo-to-monocular depth ratio of one frame, NaN with too few anchors."""

    ratio: float
    anchors: int
    spread: float  # interquartile range of the ratio, relative to the median


def frame_scale(
    stereo: np.ndarray,
    mono: np.ndarray,
    window: tuple[float, float],
    *,
    min_anchors: int,
    exclude: np.ndarray | None = None,
) -> FrameScale:
    """Return the median stereo / mono ratio over valid anchor pixels."""
    valid = np.isfinite(stereo) & np.isfinite(mono) & (mono > 0)
    valid &= (stereo > window[0]) & (stereo < window[1])
    if exclude is not None:
        valid &= ~exclude
    count = int(valid.sum())
    if count < min_anchors:
        return FrameScale(float("nan"), count, float("nan"))
    ratio = stereo[valid] / mono[valid]
    q1, med, q3 = np.percentile(ratio, [25, 50, 75])
    return FrameScale(float(med), count, float((q3 - q1) / med))


def smooth_scales(ratios: np.ndarray, window: int) -> np.ndarray:
    """Median-filter per-frame ratios over time after filling gaps from valid neighbours."""
    ratios = np.asarray(ratios, dtype=np.float64)
    valid = np.isfinite(ratios)
    if not valid.any():
        raise ValueError("no frame has enough stereo anchors to set the monocular scale")
    filled = np.interp(np.arange(len(ratios)), np.flatnonzero(valid), ratios[valid])
    return median_filter(filled, size=window, mode="nearest")


def fuse(stereo: np.ndarray, mono: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Return fused depth and the mask of pixels filled from the monocular estimate."""
    fused = np.where(np.isfinite(stereo), stereo, scale * mono)
    filled = ~np.isfinite(stereo) & np.isfinite(mono)
    return fused, filled
