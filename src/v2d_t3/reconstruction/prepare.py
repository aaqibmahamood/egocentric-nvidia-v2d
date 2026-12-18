"""Prepare the pipeline's input folders for one episode before its reconstruction runs.

The egocentric pipeline skips any step whose outputs already exist. Written once per episode
under ``<out>/_shared``: the undistorted colour video with factory intrinsics (``anycalib/``),
its frames (``frames/``), stereo depth (``stereo_depth/``), fused metric depth with per-frame
intrinsics (``depth/``, ``intrinsics/``, ``intrinsics_stable.json``) once the pipeline's MoGe
has run, and table-plane gravity in GeoCalib's format (``geocalib/``). ``link_object`` links
the shared folders into each object's output directory.
"""

from __future__ import annotations

import csv
import errno
import json
import os
import shutil
import subprocess
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from v2d_t3.conventions import read_depth_png, write_depth_png
from v2d_t3.depth.calib import Camera, Rig, load_rig
from v2d_t3.depth.fusion import FrameScale, frame_scale, fuse, smooth_scales
from v2d_t3.depth.stereo import StereoDepth, colour_pinhole
from v2d_t3.geometry import Plane, ransac_plane
from v2d_t3.process import run_logged

if TYPE_CHECKING:
    from v2d_t3.config import RigConfig

SHARED_LINKS = ("anycalib", "frames", "depth", "intrinsics", "intrinsics_stable.json", "geocalib")
H264_CRF = 12
CALIBRATION_FILE = "public/meta/camera_calibration.json"


@dataclass(frozen=True)
class TableGravityParams:
    """Sampling and acceptance of table planes fitted in stereo depth."""

    every_n_frames: int
    max_depth_m: float
    min_points: int
    sample_points: int
    ransac_threshold_m: float
    min_inlier_fraction: float
    distance_tolerance_m: float
    seed: int


def video_path(dataset_root: Path, split: str, camera: str, episode: int) -> Path:
    """Return the dataset path of one camera's video for an episode."""
    folder = "public" if split == "public" else "evaluation"
    return (
        Path(dataset_root)
        / folder
        / "videos/chunk-000"
        / f"observation.images.{camera}"
        / f"episode_{episode:06d}.mp4"
    )


def read_frame(path: Path, index: int) -> np.ndarray:
    """Return one BGR frame of a video."""
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {index} of {path}")
    return image


def _intrinsics_dict(K: np.ndarray, width: int, height: int) -> dict[str, float | int]:
    return {
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "width": int(width),
        "height": int(height),
    }


class VideoWriter:
    """Write BGR frames as near-lossless H.264 through ffmpeg, or mp4v when it is missing."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        self._stack = ExitStack()
        self._process: subprocess.Popen | None = None
        self._fallback: cv2.VideoWriter | None = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._fallback = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
            return
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24"]
        cmd += ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264"]
        cmd += ["-crf", str(H264_CRF), "-preset", "medium", "-pix_fmt", "yuv420p", str(path)]
        self._process = self._stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE))

    def write(self, frame: np.ndarray) -> None:
        """Append one frame."""
        if self._process is not None:
            self._process.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self._fallback.write(frame)

    def close(self) -> None:
        """Finish the file, raising if ffmpeg failed."""
        if self._process is None:
            self._fallback.release()
            return
        self._stack.close()
        if self._process.returncode != 0:
            raise RuntimeError("ffmpeg failed while writing the undistorted video")


def _write_intrinsics(anycalib: Path, colour: Camera, K: np.ndarray) -> None:
    files = {
        "undistorted_intrinsics.json": _intrinsics_dict(K, colour.width, colour.height),
        "intrinsics.json": _intrinsics_dict(colour.K, colour.width, colour.height),
        "distortion.json": {"model": "opencv", "params": colour.dist.tolist()},
    }
    for name, payload in files.items():
        (anycalib / name).write_text(json.dumps(payload, indent=4), encoding="utf-8")


def prepare_inputs(
    dataset_root: Path,
    split: str,
    episode: int,
    shared: Path,
    rig_cfg: RigConfig,
    rig: Rig | None = None,
) -> dict[str, Any]:
    """Write the undistorted video, frames, intrinsics and stereo depth; skip if done."""
    rig = rig or load_rig(Path(dataset_root) / CALIBRATION_FILE)
    colour = rig.cameras[rig_cfg.colour_camera]
    K = colour_pinhole(colour, rig_cfg.undistort_focal_scale)
    for name in ("anycalib", "frames", "stereo_depth"):
        (shared / name).mkdir(parents=True, exist_ok=True)
    _write_intrinsics(shared / "anycalib", colour, K)
    done_marker = shared / "prepare_inputs.done"
    if done_marker.exists() and (shared / "anycalib/undistorted.mp4").exists():
        return json.loads(done_marker.read_text(encoding="utf-8"))
    cameras = (rig_cfg.colour_camera, rig.stereo_left, rig.stereo_right)
    videos = [video_path(dataset_root, split, cam, episode) for cam in cameras]
    stereo = StereoDepth(rig, rig_cfg.colour_camera, K, rig_cfg.sgbm)
    valid_fraction = _convert_frames(videos, colour, K, stereo, shared)
    if not valid_fraction:
        raise RuntimeError(f"episode {episode}: no frames read")
    summary = {
        "episode": episode,
        "frames": len(valid_fraction),
        "colour_K": K.tolist(),
        "stereo_valid_fraction_median": float(np.median(valid_fraction)),
    }
    done_marker.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def check_frame_count(read: int, expected: dict[Path, int]) -> None:
    """Raise unless every video holds exactly the number of frames that were read."""
    wrong = {str(path): count for path, count in expected.items() if count != read}
    if wrong:
        raise RuntimeError(f"read {read} frames, but the videos hold {wrong}")


def _convert_frames(
    videos: list[Path], colour: Camera, K: np.ndarray, stereo: StereoDepth, shared: Path
) -> list[float]:
    """Undistort colour frames and compute stereo depth for every frame of the episode."""
    size = (colour.width, colour.height)
    map1, map2 = cv2.initUndistortRectifyMap(colour.K, colour.dist, None, K, size, cv2.CV_32FC1)
    captures = [cv2.VideoCapture(str(v)) for v in videos]
    expected = {
        v: int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for v, c in zip(videos, captures, strict=True)
    }
    writer = VideoWriter(
        shared / "anycalib/undistorted.mp4", *size, captures[0].get(cv2.CAP_PROP_FPS)
    )
    valid_fraction: list[float] = []
    try:
        while True:
            reads = [cap.read() for cap in captures]
            if not all(ok for ok, _ in reads):
                break
            (_, raw_colour), (_, left), (_, right) = reads
            image = cv2.remap(raw_colour, map1, map2, cv2.INTER_LINEAR)
            writer.write(image)
            name = f"{len(valid_fraction):06d}.png"
            cv2.imwrite(str(shared / "frames" / name), image)
            depth = stereo.colour_depth(left, right)
            write_depth_png(shared / "stereo_depth" / name, depth)
            valid_fraction.append(float(np.isfinite(depth).mean()))
        check_frame_count(len(valid_fraction), expected)
    finally:
        writer.close()
        for cap in captures:
            cap.release()
    return valid_fraction


def run_pipeline_moge(
    shared: Path, pipeline_root: Path, python: str, timeout_s: float, dev: bool = False
) -> None:
    """Run the pipeline's MoGe container on the undistorted video with factory intrinsics."""
    moge = shared / "moge"
    if (moge / "depth").is_dir() and any((moge / "depth").iterdir()):
        return
    recon = Path(pipeline_root) / "reconstruction"
    cmd = [
        python,
        "-m",
        "v2d.moge.docker.run_video_to_depth",
        "--video_path",
        str((shared / "anycalib/undistorted.mp4").resolve()),
        "--depth_folder",
        str((moge / "depth").resolve()),
        "--intrinsics_folder",
        str((moge / "intrinsics").resolve()),
        "--weights_path",
        str((recon / "data/weights/moge").resolve()),
        "--input_intrinsics_path",
        str((shared / "anycalib/undistorted_intrinsics.json").resolve()),
    ]
    if dev:
        cmd.append("--dev")
    run_logged(cmd, shared / "moge.log", timeout_s, cwd=recon)


def fuse_depth(shared: Path, rig_cfg: RigConfig) -> dict[str, Any]:
    """Write depth/, intrinsics/ and intrinsics_stable.json from stereo and MoGe depth."""
    stereo_dir, moge_dir = shared / "stereo_depth", shared / "moge/depth"
    names = sorted(p.name for p in stereo_dir.glob("*.png"))
    if not names or sorted(p.name for p in moge_dir.glob("*.png")) != names:
        raise RuntimeError(f"{shared}: stereo and MoGe frame lists differ or are empty")
    scales = [
        frame_scale(
            read_depth_png(stereo_dir / name),
            read_depth_png(moge_dir / name),
            rig_cfg.depth_window_m,
            min_anchors=rig_cfg.min_scale_anchors,
        )
        for name in names
    ]
    smooth = smooth_scales(np.array([s.ratio for s in scales]), rig_cfg.scale_smoothing_frames)
    filled = _write_fused(shared, names, smooth)
    _write_fusion_table(shared / "fusion.csv", names, scales, smooth, filled)
    summary = {
        "frames": len(names),
        "median_ratio": float(np.median(smooth)),
        "ratio_range": [float(smooth.min()), float(smooth.max())],
        "median_filled_fraction": float(np.median(filled)),
    }
    (shared / "fusion.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def _write_fused(shared: Path, names: list[str], smooth: np.ndarray) -> list[float]:
    """Write fused depth and per-frame intrinsics; return the filled fraction per frame."""
    depth_dir, intr_dir = shared / "depth", shared / "intrinsics"
    depth_dir.mkdir(exist_ok=True)
    intr_dir.mkdir(exist_ok=True)
    intrinsics = (shared / "anycalib/undistorted_intrinsics.json").read_text(encoding="utf-8")
    filled_fraction = []
    for name, scale in zip(names, smooth, strict=True):
        stereo = read_depth_png(shared / "stereo_depth" / name)
        mono = read_depth_png(shared / "moge/depth" / name)
        fused, filled = fuse(stereo, mono, float(scale))
        write_depth_png(depth_dir / name, fused)
        (intr_dir / name.replace(".png", ".json")).write_text(intrinsics, encoding="utf-8")
        filled_fraction.append(float(filled.mean()))
    (shared / "intrinsics_stable.json").write_text(intrinsics, encoding="utf-8")
    return filled_fraction


def _write_fusion_table(
    path: Path,
    names: list[str],
    scales: list[FrameScale],
    smooth: np.ndarray,
    filled: list[float],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "raw_ratio", "smoothed_ratio", "anchors", "iqr_rel", "filled"])
        for name, scale, smoothed, fraction in zip(names, scales, smooth, filled, strict=True):
            writer.writerow(
                [name[:-4], scale.ratio, smoothed, scale.anchors, scale.spread, fraction]
            )


def hardlink_tree(target: Path, link: Path) -> None:
    """Hard-link a file or a directory tree at ``link``; a no-op when ``link`` already exists."""
    # Containers mount each object folder alone, so a symlink out of it dangles inside them.
    if link.exists() or link.is_symlink():
        return
    if target.is_dir():
        link.mkdir()
        for child in sorted(target.iterdir()):
            hardlink_tree(child, link / child.name)
        return
    try:
        os.link(target, link)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(target, link)


def link_object(shared: Path, object_dir: Path) -> None:
    """Hard-link the shared inputs into an object's pipeline output directory."""
    object_dir.mkdir(parents=True, exist_ok=True)
    for name in SHARED_LINKS:
        target = shared / name
        if not target.exists():
            raise FileNotFoundError(f"{target} missing; prepare the episode first")
        hardlink_tree(target, object_dir / name)


def _backproject(depth: np.ndarray, K: np.ndarray, max_depth_m: float) -> np.ndarray:
    v, u = np.nonzero(np.isfinite(depth) & (depth < max_depth_m))
    z = depth[v, u]
    return np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]


def _table_planes(
    shared: Path, K: np.ndarray, params: TableGravityParams
) -> list[tuple[int, Plane]]:
    """Fit the dominant plane in every sampled frame with enough near points."""
    names = sorted(p.name for p in (shared / "stereo_depth").glob("*.png"))
    planes = []
    for name in names[:: params.every_n_frames]:
        depth = read_depth_png(shared / "stereo_depth" / name)
        pts = _backproject(depth, K, params.max_depth_m)
        if len(pts) < params.min_points:
            continue
        rng = np.random.default_rng(params.seed)
        sample = pts[rng.choice(len(pts), min(params.sample_points, len(pts)), replace=False)]
        plane = ransac_plane(sample, threshold_m=params.ransac_threshold_m, seed=params.seed)
        if plane.inlier_fraction >= params.min_inlier_fraction:
            planes.append((int(name[:-4]), plane))
    return planes


def write_table_gravity(shared: Path, params: TableGravityParams) -> dict[str, Any]:
    """Write geocalib/*.json from table-plane normals in stereo depth, in GeoCalib's format.

    The pipeline averages per-frame up vectors (OpenCV camera axes) through the SLAM poses.
    A frame counts when its plane distance agrees with the median, which rejects hands or
    arms fitted as the table.
    """
    geocalib = shared / "geocalib"
    calibration = geocalib / "calibration.json"
    if calibration.exists():
        return json.loads(calibration.read_text(encoding="utf-8"))["table_gravity"]
    intr = json.loads((shared / "anycalib/undistorted_intrinsics.json").read_text("utf-8"))
    K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]])
    planes = _table_planes(shared, K, params)
    if not planes:
        raise RuntimeError(f"{shared}: no frame gave a usable table plane")
    median_distance = float(np.median([p.offset for _, p in planes]))
    kept = [
        (f, p) for f, p in planes if abs(p.offset - median_distance) < params.distance_tolerance_m
    ]
    mean_up = np.mean([p.normal for _, p in kept], axis=0)
    gravity = {
        "model": "table_plane",
        "weights": "none",
        "camera_model": "pinhole",
        "vector_camera": (mean_up / np.linalg.norm(mean_up)).tolist(),
        "num_samples": len(kept),
    }
    summary = {
        "samples": len(kept),
        "rejected": len(planes) - len(kept),
        "median_table_distance_m": median_distance,
    }
    pinhole = {"model": "pinhole", "params": []}
    samples = [
        {
            "frame_index": f,
            "gravity": {"vector_camera": p.normal.tolist()},
            "table_distance_m": p.offset,
            "inlier_fraction": p.inlier_fraction,
        }
        for f, p in kept
    ]
    document = {
        "model": "table_plane",
        "weights": "none",
        "camera_model": "pinhole",
        "intrinsics": intr,
        "distortion": pinhole,
        "gravity": gravity,
        "samples": samples,
        "table_gravity": summary,
    }
    geocalib.mkdir(parents=True, exist_ok=True)
    for name, payload in (
        ("intrinsics.json", intr),
        ("distortion.json", pinhole),
        ("gravity.json", gravity),
        ("calibration.json", document),
    ):
        (geocalib / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return summary
