"""Metric depth for the colour camera from the ego stereo pair.

Per frame: rectify the pair with the factory calibration, compute SGBM disparity on the
rectified left image, reproject to 3D, move the points into the undistorted colour camera
with the factory extrinsics and splat them with a z-buffer. Depth error grows as Z^2 / (f B)
per pixel of disparity, so a depth window bounds what is kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from v2d_t3.depth.calib import Camera, Rig, StereoRect, stereo_rectify

SGBM_FIXED_POINT_SCALE = 16.0
# Smoothness penalties per OpenCV's guidance: P1 = 8 and P2 = 32 times channels * block^2.
SGBM_P1_FACTOR = 8
SGBM_P2_FACTOR = 32
MIN_INVERSE_DEPTH = 1e-6


@dataclass(frozen=True)
class SgbmParams:
    """Semi-global block matching settings and the depth window kept from it."""

    num_disparities: int
    block_size: int
    uniqueness_ratio: int
    speckle_window: int
    speckle_range: int
    disp12_max_diff: int
    min_depth_m: float
    max_depth_m: float

    def matcher(self) -> cv2.StereoSGBM:
        """Build the OpenCV matcher for single-channel images."""
        area = self.block_size**2
        return cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.num_disparities,
            blockSize=self.block_size,
            P1=SGBM_P1_FACTOR * area,
            P2=SGBM_P2_FACTOR * area,
            disp12MaxDiff=self.disp12_max_diff,
            uniquenessRatio=self.uniqueness_ratio,
            speckleWindowSize=self.speckle_window,
            speckleRange=self.speckle_range,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )


def colour_pinhole(cam: Camera, focal_scale: float) -> np.ndarray:
    """Return K for the undistorted colour image: scaled focal, centred principal point."""
    focal = cam.K[0, 0] * focal_scale
    return np.array(
        [
            [focal, 0.0, (cam.width - 1) / 2.0],
            [0.0, focal, (cam.height - 1) / 2.0],
            [0.0, 0.0, 1.0],
        ]
    )


class StereoDepth:
    """Convert stereo frames to metric depth in the undistorted colour camera."""

    def __init__(
        self, rig: Rig, colour: str, colour_intrinsics: np.ndarray, params: SgbmParams
    ) -> None:
        self.rig = rig
        self.left: Camera = rig.cameras[rig.stereo_left]
        self.colour: Camera = rig.cameras[colour]
        self.colour_intrinsics = colour_intrinsics
        self.params = params
        self.rect: StereoRect = stereo_rectify(
            self.left, rig.cameras[rig.stereo_right], rig.left_to_right
        )
        self.matcher = params.matcher()
        left_T_rect = np.eye(4)
        left_T_rect[:3, :3] = self.rect.rotation_left_to_rect.T
        colour_T_left = np.linalg.inv(self.colour.to_stereo_left) @ self.left.to_stereo_left
        self.colour_T_rect = colour_T_left @ left_T_rect

    def disparity(self, img_left: np.ndarray, img_right: np.ndarray) -> np.ndarray:
        """Return disparity in pixels on the rectified left image, NaN where unmatched."""
        rect_left = cv2.remap(_gray(img_left), *self.rect.map_left, cv2.INTER_LINEAR)
        rect_right = cv2.remap(_gray(img_right), *self.rect.map_right, cv2.INTER_LINEAR)
        disp = self.matcher.compute(rect_left, rect_right).astype(np.float32)
        disp /= SGBM_FIXED_POINT_SCALE
        disp[disp <= 0] = np.nan
        return disp

    def points_rect(self, disp: np.ndarray) -> np.ndarray:
        """Return (N, 3) points in the rectified-left frame inside the depth window."""
        xyz = cv2.reprojectImageTo3D(
            np.nan_to_num(disp, nan=-1.0), self.rect.disparity_to_depth, handleMissingValues=True
        )
        pts = xyz.reshape(-1, 3)
        z = pts[:, 2]
        keep = np.isfinite(z) & (z > self.params.min_depth_m) & (z < self.params.max_depth_m)
        keep &= np.isfinite(disp.reshape(-1))
        return pts[keep].astype(np.float64)

    def colour_depth(
        self, img_left: np.ndarray, img_right: np.ndarray, fill_px: int = 2
    ) -> np.ndarray:
        """Return metric depth in metres in the undistorted colour image, NaN where unknown."""
        pts = self.points_rect(self.disparity(img_left, img_right))
        pts = pts @ self.colour_T_rect[:3, :3].T + self.colour_T_rect[:3, 3]
        shape = (self.colour.height, self.colour.width)
        return splat_depth(pts, self.colour_intrinsics, shape, fill_px)


def splat_depth(
    points: np.ndarray, K: np.ndarray, shape: tuple[int, int], fill_px: int = 2
) -> np.ndarray:
    """Project camera-frame points with a z-buffer and close holes up to ``fill_px`` wide."""
    h, w = shape
    z = points[:, 2]
    front = z > 0
    points, z = points[front], z[front]
    u = np.round(K[0, 0] * points[:, 0] / z + K[0, 2]).astype(np.int64)
    v = np.round(K[1, 1] * points[:, 1] / z + K[1, 2]).astype(np.int64)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[inside], v[inside], z[inside]
    depth = np.full(h * w, np.inf)
    np.minimum.at(depth, v * w + u, z)
    depth = depth.reshape(h, w)
    depth[~np.isfinite(depth)] = 0.0
    if fill_px > 0:
        kernel = np.ones((2 * fill_px + 1, 2 * fill_px + 1), np.uint8)
        # Closing on inverse depth fills small gaps without growing far surfaces over near ones.
        inv = np.where(depth > 0, 1.0 / np.maximum(depth, MIN_INVERSE_DEPTH), 0.0)
        closed = cv2.morphologyEx(inv.astype(np.float32), cv2.MORPH_CLOSE, kernel)
        filled = (depth == 0) & (closed > 0)
        depth[filled] = 1.0 / closed[filled]
    depth[depth == 0] = np.nan
    return depth


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
