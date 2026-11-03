"""Conventions shared by every stage: quaternion order, transforms, depth encoding, rosters.

Transforms are 4x4 float64 matrices named ``<to>_T_<from>``. Quaternions are converted
only here. See docs/conventions.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

DEPTH_PNG_MAX = 65535.0


def episode_id(index: int) -> str:
    """Return the dataset's name for an episode, ``episode_XXXXXX``."""
    return f"episode_{index:06d}"


def wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    """Reorder quaternions from w-first to w-last along the last axis."""
    q = np.asarray(q, dtype=np.float64)
    return q[..., [1, 2, 3, 0]]


def xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    """Reorder quaternions from w-last to w-first along the last axis."""
    q = np.asarray(q, dtype=np.float64)
    return q[..., [3, 0, 1, 2]]


def pose7_wxyz_to_matrix(pose: np.ndarray) -> np.ndarray:
    """Convert ``[x, y, z, qw, qx, qy, qz]`` poses of any leading shape to 4x4 matrices."""
    pose = np.asarray(pose, dtype=np.float64)
    out = np.zeros((*pose.shape[:-1], 4, 4))
    out[..., :3, :3] = (
        Rotation.from_quat(wxyz_to_xyzw(pose[..., 3:]).reshape(-1, 4))
        .as_matrix()
        .reshape(*pose.shape[:-1], 3, 3)
    )
    out[..., :3, 3] = pose[..., :3]
    out[..., 3, 3] = 1.0
    return out


def matrix_to_pose7_xyzw(matrix: np.ndarray) -> np.ndarray:
    """Convert 4x4 matrices of any leading shape to ``[x, y, z, qx, qy, qz, qw]`` poses."""
    matrix = np.asarray(matrix, dtype=np.float64)
    lead = matrix.shape[:-2]
    quat = Rotation.from_matrix(matrix[..., :3, :3].reshape(-1, 3, 3)).as_quat()
    return np.concatenate([matrix[..., :3, 3], quat.reshape(*lead, 4)], axis=-1)


def invert(matrix: np.ndarray) -> np.ndarray:
    """Invert rigid 4x4 transforms without a general matrix inverse."""
    matrix = np.asarray(matrix, dtype=np.float64)
    out = np.zeros_like(matrix)
    rot_t = np.swapaxes(matrix[..., :3, :3], -1, -2)
    out[..., :3, :3] = rot_t
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", rot_t, matrix[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def encode_depth_png(depth_m: np.ndarray) -> np.ndarray:
    """Encode metres as the pipeline's uint16 inverse depth; invalid depth becomes 0."""
    depth_m = np.asarray(depth_m, dtype=np.float64)
    valid = np.isfinite(depth_m) & (depth_m > 0)
    pixel = np.zeros(depth_m.shape, dtype=np.uint16)
    pixel[valid] = np.clip(DEPTH_PNG_MAX / (depth_m[valid] + 1.0), 0, DEPTH_PNG_MAX).astype(
        np.uint16
    )
    return pixel


def decode_depth_png(pixel: np.ndarray) -> np.ndarray:
    """Decode the pipeline's uint16 inverse depth to metres; pixel 0 becomes NaN."""
    pixel = np.asarray(pixel, dtype=np.float64)
    depth = np.full(pixel.shape, np.nan)
    valid = pixel > 0
    depth[valid] = DEPTH_PNG_MAX / pixel[valid] - 1.0
    return depth


def load_roster(path: Path) -> dict[int, list[str]]:
    """Map scored episode index to object names in slot order from the kit's roster file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(k): list(v) for k, v in data["episodes"].items()}


def write_depth_png(path: Path, depth_m: np.ndarray) -> None:
    """Write metres as the pipeline's 16-bit inverse-depth PNG."""
    if not cv2.imwrite(str(path), encode_depth_png(depth_m)):
        raise OSError(f"cannot write {path}")


def read_depth_png(path: Path) -> np.ndarray:
    """Read the pipeline's 16-bit inverse-depth PNG as metres, NaN where invalid."""
    pixel = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixel is None or pixel.dtype != np.uint16:
        raise OSError(f"{path} is missing or not a 16-bit PNG")
    return decode_depth_png(pixel)
