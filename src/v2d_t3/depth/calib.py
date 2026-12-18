"""Factory calibration of the ego rig: intrinsics, distortion and stereo rectification.

The calibration file holds OAK factory values: 3x3 intrinsics, 14 OpenCV distortion
coefficients ``(k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tx ty)``, camera-to-stereo-left extrinsics
and the stereo pair. ``Camera.rotated_180`` re-expresses a camera for an image turned by
180 degrees; ``v2d-check-calibration`` measures which form matches the released frames.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

DISTORTION_TERMS = 14
ODD_TERMS = (2, 3, 8, 9, 10, 11, 12, 13)  # p1 p2 s1 s2 s3 s4 tx ty
ORB_FEATURES = 4000
GROSS_ROW_OFFSET_PX = 40.0


class CalibrationError(ValueError):
    """The calibration file does not describe the expected rig."""


@dataclass(frozen=True)
class Camera:
    """One camera's factory intrinsics, distortion and pose in the stereo-left frame."""

    name: str
    width: int
    height: int
    K: np.ndarray
    dist: np.ndarray
    to_stereo_left: np.ndarray  # 4x4, this camera's frame to the stereo-left frame

    def rotated_180(self) -> Camera:
        """Return the camera as seen in images rotated by 180 degrees."""
        K = self.K.copy()
        K[0, 2] = self.width - 1 - K[0, 2]
        K[1, 2] = self.height - 1 - K[1, 2]
        dist = self.dist.copy()
        dist[list(ODD_TERMS)] *= -1
        flip = np.diag([-1.0, -1.0, 1.0, 1.0])
        return replace(self, K=K, dist=dist, to_stereo_left=flip @ self.to_stereo_left @ flip)


@dataclass(frozen=True)
class Rig:
    """The cameras of one device and its stereo pair."""

    cameras: dict[str, Camera]
    stereo_left: str
    stereo_right: str
    left_to_right: np.ndarray  # 4x4, left-camera points into the right camera frame


def _camera(path: Path, name: str, raw: dict) -> Camera:
    dist = np.asarray(raw["distortion_coefficients"], dtype=np.float64)
    if dist.shape != (DISTORTION_TERMS,):
        raise CalibrationError(
            f"{path}: {name} has {dist.shape} distortion coefficients, expected 14"
        )
    width, height = raw["resolution"]
    to_stereo_left = np.asarray(raw.get("extrinsics_to_stereo_left", np.eye(4)), dtype=np.float64)
    K = np.asarray(raw["intrinsic_matrix"], dtype=np.float64)
    return Camera(name, int(width), int(height), K, dist, to_stereo_left)


def load_rig(path: Path, device: str = "ego") -> Rig:
    """Load one device's cameras and stereo pair from camera_calibration.json."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raws = {name: raw for name, raw in data["cameras"].items() if raw["camera"] == device}
    pair = next((p for p in data["stereo_pairs"] if p["camera"] == device), None)
    if pair is None:
        raise CalibrationError(f"{path}: no stereo pair for device {device!r}")
    # The extrinsics' reference camera omits them (its own pose is the identity); any other
    # camera without them would silently sit on the reference camera.
    reference = [name for name, raw in raws.items() if "extrinsics_to_stereo_left" not in raw]
    if len(reference) != 1 or reference[0] not in (pair["left"], pair["right"]):
        raise CalibrationError(
            f"{path}: device {device!r} needs exactly one stereo camera without "
            f"extrinsics_to_stereo_left, found {reference}"
        )
    cams = {name: _camera(Path(path), name, raw) for name, raw in raws.items()}
    if "left_to_right" in pair:
        left_to_right = np.asarray(pair["left_to_right"], dtype=np.float64)
    else:
        left_to_right = (
            np.linalg.inv(cams[pair["right"]].to_stereo_left) @ cams[pair["left"]].to_stereo_left
        )
    return Rig(cams, pair["left"], pair["right"], left_to_right)


def undistort_maps(cam: Camera, alpha: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return remap tables and the new K for an undistorted image of the same size.

    ``alpha`` 0 keeps only valid pixels, 1 keeps every source pixel.
    """
    size = (cam.width, cam.height)
    new_k, _ = cv2.getOptimalNewCameraMatrix(cam.K, cam.dist, size, alpha, size)
    map1, map2 = cv2.initUndistortRectifyMap(cam.K, cam.dist, None, new_k, size, cv2.CV_32FC1)
    return map1, map2, new_k


@dataclass(frozen=True)
class StereoRect:
    """Rectification maps and matrices for a stereo pair."""

    map_left: tuple[np.ndarray, np.ndarray]
    map_right: tuple[np.ndarray, np.ndarray]
    rotation_left_to_rect: np.ndarray
    disparity_to_depth: np.ndarray


def stereo_rectify(
    left: Camera, right: Camera, left_to_right: np.ndarray, alpha: float = 0.0
) -> StereoRect:
    """Rectify the pair so that matching points share an image row."""
    size = (left.width, left.height)
    rotation = np.ascontiguousarray(left_to_right[:3, :3])
    translation = np.ascontiguousarray(left_to_right[:3, 3]).reshape(3, 1)
    rect_left, rect_right, proj_left, proj_right, disp_to_depth, _, _ = cv2.stereoRectify(
        left.K,
        left.dist,
        right.K,
        right.dist,
        size,
        rotation,
        translation,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=alpha,
    )
    map_left = cv2.initUndistortRectifyMap(
        left.K, left.dist, rect_left, proj_left, size, cv2.CV_32FC1
    )
    map_right = cv2.initUndistortRectifyMap(
        right.K, right.dist, rect_right, proj_right, size, cv2.CV_32FC1
    )
    return StereoRect(map_left, map_right, rect_left, disp_to_depth)


@dataclass(frozen=True)
class RowAlignment:
    """Row and column offsets between ORB matches after rectification, in pixels."""

    matches: int
    median_abs_dy: float
    p90_abs_dy: float
    median_dx: float


def row_alignment_px(
    rect: StereoRect, img_left: np.ndarray, img_right: np.ndarray, max_matches: int = 400
) -> RowAlignment:
    """Measure how well rectified rows line up, from the best ORB matches."""
    rect_left = _gray(cv2.remap(img_left, *rect.map_left, cv2.INTER_LINEAR))
    rect_right = _gray(cv2.remap(img_right, *rect.map_right, cv2.INTER_LINEAR))
    orb = cv2.ORB_create(ORB_FEATURES)
    keys_left, desc_left = orb.detectAndCompute(rect_left, None)
    keys_right, desc_right = orb.detectAndCompute(rect_right, None)
    if desc_left is None or desc_right is None:
        return RowAlignment(0, float("nan"), float("nan"), float("nan"))
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(desc_left, desc_right)
    matches = sorted(matches, key=lambda m: m.distance)[:max_matches]
    offsets = np.array(
        [np.subtract(keys_left[m.queryIdx].pt, keys_right[m.trainIdx].pt) for m in matches]
    ).reshape(-1, 2)
    keep = np.abs(offsets[:, 1]) < GROSS_ROW_OFFSET_PX
    if not keep.any():
        return RowAlignment(0, float("nan"), float("nan"), float("nan"))
    dy, dx = np.abs(offsets[keep, 1]), offsets[keep, 0]
    return RowAlignment(
        int(keep.sum()),
        float(np.median(dy)),
        float(np.percentile(dy, 90)),
        float(np.median(dx)),
    )


def summarise_alignment(rows: list[RowAlignment]) -> dict[str, float | int]:
    """Return median row offsets over the frames with matches; raise when no frame has any."""
    matched = [r for r in rows if r.matches > 0]
    if not matched:
        raise CalibrationError(f"no feature matches in any of {len(rows)} frames")
    return {
        "median_abs_dy_px": float(np.median([r.median_abs_dy for r in matched])),
        "p90_abs_dy_px": float(np.median([r.p90_abs_dy for r in matched])),
        "median_dx_px": float(np.median([r.median_dx for r in matched])),
        "matches": int(sum(r.matches for r in matched)),
        "frames_with_matches": len(matched),
    }


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
