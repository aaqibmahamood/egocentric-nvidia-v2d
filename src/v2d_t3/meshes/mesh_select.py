"""Choose an object mesh by how well it explains the video: view sets, pointmaps and a judge.

Candidates are rendered at the tracked object-to-camera poses. A candidate is scored by the
mean IoU of its silhouette with the object mask over pixels no hand covers, and by the median
distance between its rendered depth and the stereo depth inside both. No scan is involved.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# The chosen mesh (in the tracked body frame) and the selection report, in each object folder.
SELECTED_MESH = "mesh_selected.obj"
SELECTION_REPORT = "mesh_selection.json"
# Frames with fewer pixels where silhouette, mask and depth meet give no depth residual.
MIN_DEPTH_PIXELS = 500
MIN_CAMERA_DEPTH_M = 1e-3


@dataclass(frozen=True)
class JudgeFrame:
    """One judged frame: object-to-camera pose, object mask, pixels off the hands, depth."""

    object_to_camera: np.ndarray
    mask: np.ndarray
    keep: np.ndarray
    depth_m: np.ndarray


def usable_frames(valid: np.ndarray, areas: np.ndarray, min_area_ratio: float) -> np.ndarray:
    """Return the tracked frames whose mask covers at least the ratio of the median area."""
    seen = valid & (areas > 0)
    if not seen.any():
        raise ValueError("no tracked frame has an object mask")
    return np.flatnonzero(seen & (areas >= min_area_ratio * np.median(areas[seen])))


def view_sets(usable: np.ndarray, views: int, sets: int) -> list[list[int]]:
    """Split ``views * sets`` evenly spaced usable frames into interleaved sets.

    Set ``k`` takes every ``sets``-th position starting at ``k``, so the sets cover the same
    span of the video with frames shifted by a fraction of the spacing.
    """
    needed = views * sets
    if len(usable) < needed:
        raise ValueError(f"need {needed} usable frames, have {len(usable)}")
    # One spare position spreads the sets over the span; with no spare frame each is used once.
    positions = np.linspace(0, len(usable) - 1, needed + 1 if len(usable) > needed else needed)
    return [[int(usable[int(round(p))]) for p in positions[k::sets][:views]] for k in range(sets)]


def pointmap(depth_m: np.ndarray, mask: np.ndarray, K: np.ndarray, margin_px: int) -> np.ndarray:
    """Return a (3, H, W) camera-frame pointmap, NaN beyond ``margin_px`` of the mask."""
    kernel = np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8)
    near = cv2.dilate(mask.astype(np.uint8), kernel) > 0
    depth = np.where(near & np.isfinite(depth_m) & (depth_m > 0), depth_m, np.nan)
    v, u = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    x = (u - K[0, 2]) * depth / K[0, 0]
    y = (v - K[1, 2]) * depth / K[1, 1]
    return np.stack([x, y, depth]).astype(np.float32)


def render_depth(
    points_cam: np.ndarray, faces: np.ndarray, K: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    """Render per-face depth far to near; return metres, inf where nothing is drawn.

    Each face is filled on its own because a single multi-polygon fill XORs overlaps. Faces
    with a vertex at or behind the camera are skipped.
    """
    zbuf = np.full(shape, np.inf)
    z = points_cam[:, 2]
    front = (z[faces] > MIN_CAMERA_DEPTH_M).all(axis=1)
    faces = faces[front]
    pixels = points_cam @ K.T
    uv = np.round(pixels[:, :2] / np.maximum(pixels[:, 2:3], MIN_CAMERA_DEPTH_M)).astype(np.int32)
    face_z = z[faces].mean(axis=1)
    for i in np.argsort(-face_z):
        cv2.fillConvexPoly(zbuf, uv[faces[i]], float(face_z[i]))
    return zbuf


def silhouette_iou(zbuf: np.ndarray, mask: np.ndarray, keep: np.ndarray) -> float:
    """Return the IoU of a rendered silhouette (finite ``zbuf``) and a mask on ``keep`` pixels."""
    silhouette = np.isfinite(zbuf)
    union = ((mask | silhouette) & keep).sum()
    return float((mask & silhouette & keep).sum() / union) if union else 0.0


def judge(
    vertices: np.ndarray, faces: np.ndarray, frames: list[JudgeFrame], K: np.ndarray
) -> tuple[float, float]:
    """Return the mean silhouette IoU and the mean depth residual (cm, NaN if none)."""
    ious, residuals = [], []
    for frame in frames:
        pose = frame.object_to_camera
        zbuf = render_depth(vertices @ pose[:3, :3].T + pose[:3, 3], faces, K, frame.mask.shape)
        silhouette = np.isfinite(zbuf)
        ious.append(silhouette_iou(zbuf, frame.mask, frame.keep))
        both = frame.mask & silhouette & frame.keep & np.isfinite(frame.depth_m)
        if both.sum() >= MIN_DEPTH_PIXELS:
            residuals.append(100.0 * np.median(np.abs(zbuf[both] - frame.depth_m[both])))
    residual = float(np.mean(residuals)) if residuals else float("nan")
    return float(np.mean(ious)), residual


def best_placement(placements: list[np.ndarray], ious: np.ndarray) -> int:
    """Return the index of the placement with the highest IoU (the first on ties)."""
    if len(placements) != len(ious) or not placements:
        raise ValueError(f"{len(placements)} placements for {len(ious)} scores")
    return int(np.argmax(ious))


def pick(ious: np.ndarray, residuals: np.ndarray, depth_gate_cm: float, min_gain: float) -> int:
    """Return the chosen index; index 0 is the tracked mesh, kept unless a candidate wins.

    Candidates whose depth residual exceeds the best candidate residual by more than the gate
    are dropped; the highest IoU among the rest wins if it beats the tracked mesh's IoU by at
    least ``min_gain``. Candidates without a residual pass the gate only if none has one.
    """
    candidate_res = residuals[1:]
    if np.isfinite(candidate_res).any():
        eligible = candidate_res <= np.nanmin(candidate_res) + depth_gate_cm
    else:
        eligible = np.ones(len(candidate_res), dtype=bool)
    if not eligible.any():
        return 0
    best = 1 + int(np.argmax(np.where(eligible, ious[1:], -np.inf)))
    return best if ious[best] - ious[0] >= min_gain else 0
