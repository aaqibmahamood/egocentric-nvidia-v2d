"""Vertical hand-object alignment of a merged reference.

The hand and the object are reconstructed separately, so a hand can float above the object it
holds while the object moves, and a policy then has no grasp to follow. For each hand, the
object it grips is the one its two nearest fingertips are closest to as the object starts to
move. When those fingertips are farther than ``trigger_gap_m`` from the surface in that grasp
window, the hand is moved vertically by the median height gap, held while the object moves and
ramped to zero over ``smooth_frames`` before and after. The move never takes a hand under the
table top, and a hand whose gap a vertical move does not close is left as it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from v2d_t3.config import HandAlign
from v2d_t3.conventions import wxyz_to_xyzw

TIP_SUFFIX = "tip_site"


def surface_points(mesh_path: str, count: int) -> np.ndarray:
    """Return ``count`` points spread over the mesh surface, in the mesh frame."""
    points, _ = trimesh.sample.sample_surface_even(
        trimesh.load(mesh_path, force="mesh"), count, seed=0
    )
    return np.asarray(points, dtype=np.float64)


@dataclass(frozen=True)
class Grip:
    """One hand's view of one object: the grasp window, the motion and the surface it sees."""

    median_gap_m: float
    moving: np.ndarray
    grasp: np.ndarray
    vectors: np.ndarray
    surface: np.ndarray


def nearest_tips(
    tips: np.ndarray, surface: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return each frame's mean distance and mean tip-to-surface vector of the nearest tips.

    ``tips`` is (frames, tips, 3) and ``surface`` is (frames, points, 3), both in the world.
    """
    gaps = np.empty(len(tips))
    vectors = np.empty((len(tips), 3))
    for t, (tip, points) in enumerate(zip(tips, surface, strict=True)):
        offset = points[None, :, :] - tip[:, None, :]
        dist = np.linalg.norm(offset, axis=2)
        nearest = dist.argmin(axis=1)
        per_tip = dist[np.arange(len(tip)), nearest]
        chosen = np.argsort(per_tip)[:count]
        gaps[t] = per_tip[chosen].mean()
        vectors[t] = offset[chosen, nearest[chosen]].mean(axis=0)
    return gaps, vectors


def moving_frames(position: np.ndarray, window: int, travel_m: float) -> np.ndarray:
    """Return the frames where the object travels more than ``travel_m`` within ``window``."""
    last = len(position) - 1
    frames = np.arange(len(position))
    ahead = np.linalg.norm(position[np.minimum(frames + window, last)] - position, axis=1)
    behind = np.linalg.norm(position - position[np.maximum(frames - window, 0)], axis=1)
    return (ahead > travel_m) | (behind > travel_m)


def _window(moving: np.ndarray, smooth_frames: int) -> np.ndarray:
    """Return 1 across the moving frames, ramping linearly to 0 over ``smooth_frames`` outside."""
    frames = np.arange(len(moving))
    first, last = np.flatnonzero(moving)[[0, -1]]
    away = np.maximum(first - frames, frames - last)
    return np.clip(1.0 - away / smooth_frames, 0.0, 1.0)


def tip_frames(row: dict[str, Any], side: str) -> tuple[np.ndarray, np.ndarray]:
    """Return one hand's robot task frames (frames, frames, 7) and its fingertip indices."""
    frames = np.asarray(row[f"robot_{side}_frames"], dtype=np.float64)
    names = row[f"{side}_robot_frame_names"]
    tips = np.array([i for i, n in enumerate(names) if n.endswith(TIP_SUFFIX)])
    if tips.size == 0:
        raise ValueError(f"{side} hand has no task frame ending in {TIP_SUFFIX!r}")
    return frames, tips


def _grip(
    tips: np.ndarray,
    position: np.ndarray,
    rotation: np.ndarray,
    points: np.ndarray,
    align: HandAlign,
) -> Grip | None:
    """Return the hand's grip on one body, or None when the body never moves."""
    moving = moving_frames(position, align.smooth_frames, align.move_m)
    if not moving.any():
        return None
    grasp = np.zeros_like(moving)
    first = int(np.flatnonzero(moving)[0])
    grasp[first : first + align.grasp_frames] = True
    grasp &= moving
    turn = Rotation.from_quat(wxyz_to_xyzw(rotation))
    surface = np.stack([turn[t].apply(points) for t in range(len(tips))]) + position[:, None, :]
    gaps, vectors = nearest_tips(tips, surface, align.nearest_tips)
    return Grip(float(np.median(gaps[grasp])), moving, grasp, vectors, surface)


def _smooth(values: np.ndarray, frames: int) -> np.ndarray:
    """Return ``values`` averaged over ``frames`` (odd) with the ends held."""
    half = frames // 2
    padded = np.pad(values, half, mode="edge")
    return np.convolve(padded, np.ones(2 * half + 1) / (2 * half + 1), mode="valid")


def hand_shift(
    row: dict[str, Any], side: str, meshes: list[np.ndarray], align: HandAlign, reach: np.ndarray
) -> tuple[np.ndarray, str]:
    """Return one hand's per-frame vertical shift and a one-word outcome.

    ``reach`` is how far each frame's lowest task frame may still move down before it is
    ``table_margin_m`` under the table top; the shift never goes below it.

    Outcomes: ``none`` (no object moves), ``close`` (already within the trigger),
    ``unresolved`` (a vertical move does not close the gap) and ``aligned``.
    """
    frames, tips_at = tip_frames(row, side)
    tips = frames[:, tips_at, :3]
    position = np.asarray(row["object_body_position"], dtype=np.float64)
    rotation = np.asarray(row["object_body_wxyz"], dtype=np.float64)
    grips = [
        _grip(tips, position[:, b], rotation[:, b], points, align)
        for b, points in enumerate(meshes)
    ]
    grips = [g for g in grips if g is not None]
    zero = np.zeros(len(tips))
    if not grips:
        return zero, "none"
    grip = min(grips, key=lambda g: g.median_gap_m)
    if grip.median_gap_m <= align.trigger_gap_m:
        return zero, "close"
    height = float(np.median(grip.vectors[grip.grasp, 2]))
    shift = np.clip(height, -align.max_shift_m, align.max_shift_m) * _window(
        grip.moving, align.smooth_frames
    )
    floored = np.maximum(shift, -reach)
    if not np.array_equal(floored, shift):
        shift = np.maximum(_smooth(floored, align.smooth_frames), -reach)
    moved = tips.copy()
    moved[:, :, 2] += shift[:, None]
    after, _ = nearest_tips(moved, grip.surface, align.nearest_tips)
    if float(np.median(after[grip.grasp])) > align.trigger_gap_m:
        return zero, "unresolved"
    return shift, "aligned"
