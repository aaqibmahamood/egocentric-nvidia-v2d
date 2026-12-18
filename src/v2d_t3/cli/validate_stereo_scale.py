"""Validate stereo metric scale and table-plane gravity against public scans and mocap.

For single-object public episodes at a few frames: stereo depth in the undistorted colour
camera, RANSAC table plane, the largest cluster of points above the table, and a scale-sweep
ICP of the public scan onto that cluster. Metric depth fits at scale 1. The fit's rotation
with the mocap pose gives the true up direction in the camera, compared with the table normal.

Usage: v2d-validate-stereo-scale --out outputs/validation/stereo_scale.json [--episodes 39 41]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import trimesh
from scipy import ndimage

from v2d_t3.cli.options import add_report_options, configure_logging, write_report
from v2d_t3.config import load_episodes, load_paths, load_rig_config
from v2d_t3.conventions import episode_id, pose7_wxyz_to_matrix
from v2d_t3.depth.calib import load_rig
from v2d_t3.depth.stereo import StereoDepth, colour_pinhole
from v2d_t3.geometry import Plane, ScaleSweepParams, icp_scale_sweep, ransac_plane
from v2d_t3.reconstruction.prepare import CALIBRATION_FILE, read_frame, video_path
from v2d_t3.scoring.proxy_score import load_scan

logger = logging.getLogger(__name__)
FRAMES = (0, 40)
MODEL_POINTS = 20000
CLOUD_POINTS = 2500
SEED = 0
TABLE_MAX_DEPTH_M = 1.2
TABLE_BAND_M = 0.006
OBJECT_HEIGHT_RANGE_M = (0.008, 0.45)
MIN_OBJECT_POINTS = 50
VOXEL_M = 0.01
GOOD_FIT_RESIDUAL_MM = 4.0
SWEEP = ScaleSweepParams(
    coarse_step=0.1,
    fine_step=0.01,
    scale_range=(0.8, 1.25),
    starts=48,
    iterations=30,
    trim=0.9,
    seed=SEED,
)


def backproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Return (N, 3) camera-frame points of every finite depth pixel."""
    v, u = np.nonzero(np.isfinite(depth))
    z = depth[v, u]
    return np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]


def object_cluster(points: np.ndarray, plane: Plane) -> np.ndarray:
    """Return the largest voxel-connected cluster of points standing on the table."""
    height = plane.signed_distance(points)
    table = points[np.abs(height) < TABLE_BAND_M]
    centre = table.mean(0)
    radius = np.percentile(np.linalg.norm(table - centre, axis=1), 95)
    lateral = points - np.outer(height, plane.normal)
    low, high = OBJECT_HEIGHT_RANGE_M
    above = (height > low) & (height < high)
    above &= np.linalg.norm(lateral - centre, axis=1) < radius
    candidates = points[above]
    if len(candidates) < MIN_OBJECT_POINTS:
        raise RuntimeError("no object points above the table")
    keys = np.floor(candidates / VOXEL_M).astype(np.int64)
    keys -= keys.min(0)
    grid = np.zeros(keys.max(0) + 1, dtype=bool)
    grid[tuple(keys.T)] = True
    labels, count = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    point_labels = labels[tuple(keys.T)]
    sizes = np.bincount(point_labels, minlength=count + 1)
    sizes[0] = 0
    return candidates[point_labels == sizes.argmax()]


def fit_frame(
    stereo: StereoDepth, K: np.ndarray, images: tuple[np.ndarray, np.ndarray], model: np.ndarray
) -> tuple[Plane, np.ndarray, Any]:
    """Fit the table plane and the scan to one frame's stereo depth."""
    pts = backproject(stereo.colour_depth(*images), K)
    plane = ransac_plane(pts[pts[:, 2] < TABLE_MAX_DEPTH_M], threshold_m=TABLE_BAND_M)
    cluster = object_cluster(pts, plane)
    rng = np.random.default_rng(SEED)
    sample = cluster[rng.choice(len(cluster), min(CLOUD_POINTS, len(cluster)), replace=False)]
    fit, _ = icp_scale_sweep(model, sample, SWEEP)
    return plane, cluster, fit


def validate_episode(root: Path, episode: int, stereo: StereoDepth, K: np.ndarray) -> list[dict]:
    """Return one result row per validated frame of a single-object public episode."""
    table = pq.read_table(root / "public/data/chunk-000" / f"{episode_id(episode)}.parquet")
    name = json.loads(table.schema.metadata[b"objects"])[0]
    frames = table.column("observation.objects").to_pylist()
    scan = trimesh.Trimesh(*load_scan(root / "public/mesh", name))
    model = np.asarray(scan.sample(MODEL_POINTS, seed=SEED))
    rows = []
    for frame in FRAMES:
        images = tuple(
            read_frame(video_path(root, "public", camera, episode), frame)
            for camera in (stereo.rig.stereo_left, stereo.rig.stereo_right)
        )
        plane, cluster, fit = fit_frame(stereo, K, images, model)
        world_T_object = pose7_wxyz_to_matrix(np.asarray(frames[frame][0]["pose"]))
        up_camera = fit.rotation @ world_T_object[:3, :3].T @ np.array([0.0, 0.0, 1.0])
        tilt = np.degrees(np.arccos(np.clip(abs(up_camera @ plane.normal), -1, 1)))
        rows.append(
            {
                "episode": episode,
                "frame": frame,
                "object": name,
                "scale": fit.scale,
                "residual_mm": 1000 * fit.residual_m,
                "cluster_points": len(cluster),
                "table_inliers": plane.inlier_fraction,
                "normal_vs_mocap_up_deg": float(tilt),
                "table_distance_m": plane.offset,
            }
        )
        logger.info(f"{rows[-1]}")
    return rows


def main() -> int:
    """Validate the chosen single-object public episodes and write the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_report_options(parser)
    args = parser.parse_args()
    configure_logging()
    root, rig_cfg = load_paths().dataset_root, load_rig_config()
    single = [e for e in load_episodes().select("public", args.episodes) if len(e.objects) == 1]
    rig = load_rig(root / CALIBRATION_FILE)
    K = colour_pinhole(rig.cameras[rig_cfg.colour_camera], rig_cfg.undistort_focal_scale)
    stereo = StereoDepth(rig, rig_cfg.colour_camera, K, rig_cfg.sgbm)
    rows = [row for ep in single for row in validate_episode(root, ep.episode_index, stereo, K)]
    scales = np.array([r["scale"] for r in rows])
    good = np.array([r["residual_mm"] for r in rows]) < GOOD_FIT_RESIDUAL_MM
    summary = {
        "median_scale_all": float(np.median(scales)),
        "median_scale_good_fit": float(np.median(scales[good])) if good.any() else None,
        "good_fits": int(good.sum()),
        "fits": len(rows),
        "median_tilt_deg": float(np.median([r["normal_vs_mocap_up_deg"] for r in rows])),
    }
    write_report(args.out, {"summary": summary, "rows": rows}, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
