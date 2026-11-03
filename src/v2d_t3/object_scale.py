"""Object size from several clear frames: oversize gate, frame choice, consensus and rescale.

The pipeline sizes an object from one frame. A frame where the mask is partial, or where a
hand touches the object, can leave the size off by half, and the tracker then fits the wrong
size by pose rather than by distance, so the error cannot be read off the track afterwards.
The gate compares the mesh's long axis with the object's long axis seen in stereo depth; only
an oversized mesh is re-estimated, because a hidden handle or rim makes the depth length an
underestimate and an undersize alarm unreliable. A squat or wide object hides its oversize from
that length (the visible cloud's main axis is a diagonal), but not from the table: the tracker
places an oversized mesh farther from the camera, which seen from above is into the table, so
a frame-0 bottom far below the table seen in stereo depth also triggers the estimate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Points beyond this percentile of the distance to the median are dropped as stray depth.
SPAN_INLIER_PERCENTILE = 95
# The span is read between these percentiles along the main axis, so single points cannot set it.
SPAN_LOW, SPAN_HIGH = 2, 98
# Table height: the most common world height in bins of this size, refined by the median within
# the band around it.
TABLE_BIN_M = 0.002
TABLE_BAND_M = 0.01


def long_axis_span(points: np.ndarray) -> float:
    """Return the extent of a point cloud along its main axis, robust to stray points."""
    if len(points) < 10:
        raise ValueError(f"need at least 10 points for a span, got {len(points)}")
    centred = points - np.median(points, axis=0)
    radius = np.linalg.norm(centred, axis=1)
    centred = centred[radius <= np.percentile(radius, SPAN_INLIER_PERCENTILE)]
    axis = np.linalg.svd(centred - centred.mean(axis=0), full_matrices=False)[2][0]
    projected = centred @ axis
    return float(np.percentile(projected, SPAN_HIGH) - np.percentile(projected, SPAN_LOW))


def table_height(heights: np.ndarray) -> float:
    """Return the height of the dominant horizontal surface among world-frame point heights."""
    if len(heights) == 0:
        raise ValueError("no table point")
    bins = np.arange(heights.min(), heights.max() + 2 * TABLE_BIN_M, TABLE_BIN_M)
    counts, edges = np.histogram(heights, bins=bins)
    mode = edges[int(np.argmax(counts))] + TABLE_BIN_M / 2
    return float(np.median(heights[np.abs(heights - mode) < TABLE_BAND_M]))


def clear_frames(
    areas: np.ndarray, hand_near: np.ndarray, min_area_ratio: float, count: int
) -> list[int]:
    """Return up to ``count`` evenly spaced frames with a large mask and no hand nearby.

    ``areas`` is the object mask area per frame (0 where absent); ``hand_near`` is True where a
    hand mask comes within the margin of the object mask. Large means at least
    ``min_area_ratio`` of the median non-zero area. Falls back to the largest masks when fewer
    than ``count`` frames are clear.
    """
    seen = areas > 0
    if not seen.any():
        raise ValueError("no frame has an object mask")
    large = seen & (areas >= min_area_ratio * np.median(areas[seen]))
    usable = np.flatnonzero(large & ~hand_near)
    if len(usable) < count:
        usable = np.argsort(-areas)[:count]
        usable = np.sort(usable[areas[usable] > 0])
    if len(usable) <= count:
        return [int(t) for t in usable]
    positions = np.linspace(0, len(usable) - 1, count)
    return sorted({int(usable[int(round(p))]) for p in positions})


def consensus_scale(scales: list[float]) -> float:
    """Return the median of the per-frame scales."""
    if not scales:
        raise ValueError("no per-frame scale")
    return float(np.median(scales))


def needs_rescale(old: float, new: float, min_change: float) -> bool:
    """Return whether the consensus differs from the pipeline's scale by at least the threshold."""
    return abs(new / old - 1.0) >= min_change


def rescale_obj(source: Path, target: Path, factor: float) -> None:
    """Write ``source`` with every vertex multiplied by ``factor``; other lines copied as is."""
    lines = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            parts = line.split()
            xyz = [f"{float(p) * factor:.6f}" for p in parts[1:4]]
            line = " ".join(["v", *xyz, *parts[4:]])
        lines.append(line)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
