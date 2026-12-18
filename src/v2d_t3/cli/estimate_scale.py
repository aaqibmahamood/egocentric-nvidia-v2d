"""Re-estimate each tracked object's size from several clear frames and prepare a re-track.

Needs ``v2d-run-reconstruction``. Per object: compare the sized mesh's long axis with the
object's long axis in stereo depth over its large-mask frames, and its frame-0 bottom with the
table in frame-0 stereo depth; unless the mesh is longer than ``oversize_ratio`` times the
depth length or its bottom lies more than ``sink_trigger_m`` below the table, stop there.
Otherwise choose ``frames`` frames with a large object mask and no hand nearby; run the
pipeline's FoundationPose size search on each (the same search it ran on the reference frame
alone); take the median. When it differs from the pipeline's size by at least ``min_change``,
write ``scale.json`` and ``mesh_scaled.obj`` at the new size and remove the tracking outputs,
so the next ``v2d-run-reconstruction`` re-tracks with it. ``scale_estimate.json`` records the
per-frame sizes either way.

Usage: v2d-estimate-scale --split public --episodes 18 [--objects mini_sweeper]
Environment: PIPELINE_PYTHON.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

from v2d_t3.cli.build_mesh_candidates import BUNDLE, OBJECT_TRACK, intrinsics, read_mask
from v2d_t3.cli.options import (
    configure_logging,
    object_episode_parser,
    pipeline_python,
    selected_objects,
)
from v2d_t3.config import (
    Paths,
    ScaleEstimationConfig,
    load_episodes,
    load_paths,
    load_pipeline_config,
)
from v2d_t3.conventions import read_depth_png
from v2d_t3.meshes.mesh_select import SELECTED_MESH, SELECTION_REPORT
from v2d_t3.process import run_logged
from v2d_t3.reconstruction.object_scale import (
    clear_frames,
    consensus_scale,
    long_axis_span,
    needs_rescale,
    rescale_obj,
    table_height,
)

logger = logging.getLogger(__name__)
# The gate reads every third large-mask frame, needs this many depth pixels, and caps the points.
GATE_FRAME_STEP = 3
GATE_MIN_PIXELS = 200
GATE_MAX_POINTS = 3000
# Table points: frame-0 stereo depth in this window, this far from every object and hand mask.
TABLE_DEPTH_M = (0.2, 0.9)
TABLE_MASK_MARGIN_PX = 20
FP_WEIGHTS = "reconstruction/data/weights/foundation_pose"
ESTIMATE = "scale_estimate.json"
# Outputs computed from the sized mesh; removed so the pipeline re-tracks with the new size.
TRACKING_OUTPUTS = ("poses", "poses_smoothed", "result", "result_slam", BUNDLE)


def invalidate_sized_outputs(object_dir: Path) -> list[str]:
    """Remove what was made with the old size: tracking outputs and the mesh selection.

    A selected mesh sits in the old tracked body frame and size; left in place, the post-process
    would copy it over the re-tracked bundle's mesh. Returns the names removed.
    """
    removed = []
    for name in TRACKING_OUTPUTS:
        if (object_dir / name).is_dir():
            shutil.rmtree(object_dir / name)
            removed.append(name)
    for name in (SELECTED_MESH, SELECTION_REPORT):
        if (object_dir / name).is_file():
            (object_dir / name).unlink()
            removed.append(name)
    return removed


def mask_stats(object_dir: Path, margin_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the object mask area per frame and whether a hand comes within ``margin_px``."""
    masks = sorted((object_dir / "masks" / OBJECT_TRACK).glob("*.png"))
    hands = [d for d in (object_dir / "masks").iterdir() if d.is_dir() and d.name != OBJECT_TRACK]
    kernel = np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8)
    count = int(masks[-1].stem) + 1 if masks else 0
    areas, near = np.zeros(count), np.zeros(count, dtype=bool)
    for path in masks:
        t = int(path.stem)
        obj = read_mask(path)
        areas[t] = obj.sum()
        hand = np.zeros_like(obj)
        for track in hands:
            if (track / path.name).exists():
                hand |= read_mask(track / path.name)
        near[t] = bool((cv2.dilate(hand.astype(np.uint8), kernel) > 0)[obj].any())
    return areas, near


def search_frame(
    paths: Paths,
    object_dir: Path,
    frame: int,
    out: Path,
    cfg: ScaleEstimationConfig,
    timeout_s: int,
) -> float:
    """Run the pipeline's size search on one frame; return the best scale factor."""
    name = f"{frame:06d}"
    recon = paths.pipeline_root / "reconstruction"
    cmd = [pipeline_python(), "-m", "v2d.foundation_pose.docker.run_estimate_mesh_scale"]
    cmd += ["--mesh_path", str((object_dir / "mesh_pretransformed.obj").resolve())]
    cmd += ["--rgb_path", str((object_dir / "frames" / f"{name}.png").resolve())]
    cmd += ["--depth_path", str((object_dir / "depth" / f"{name}.png").resolve())]
    cmd += ["--mask_path", str((object_dir / "masks" / OBJECT_TRACK / f"{name}.png").resolve())]
    cmd += ["--intrinsics_path", str((object_dir / "intrinsics_stable.json").resolve())]
    cmd += ["--weights_dir", str((recon / "data/weights/foundation_pose").resolve())]
    cmd += [
        "--scale_path",
        str(out.resolve()),
        "--lo",
        str(cfg.search_lo),
        "--hi",
        str(cfg.search_hi),
    ]
    cmd += ["--n_samples", str(cfg.search_samples), "--n_levels", str(cfg.search_levels)]
    run_logged(cmd, object_dir / "scale_estimate.log", timeout_s, cwd=recon)
    return float(json.loads(out.read_text(encoding="utf-8"))["scale"])


def depth_length(object_dir: Path, areas: np.ndarray, min_area_ratio: float) -> float:
    """Return the median long-axis span of the object's masked stereo depth, large masks only."""
    K = intrinsics(object_dir)
    seen = areas > 0
    large = np.flatnonzero(seen & (areas >= min_area_ratio * np.median(areas[seen])))
    kernel = np.ones((5, 5), np.uint8)
    spans = []
    for t in large[::GATE_FRAME_STEP]:
        name = f"{t:06d}.png"
        mask = cv2.erode(
            read_mask(object_dir / "masks" / OBJECT_TRACK / name).astype(np.uint8), kernel
        )
        depth = read_depth_png(object_dir / "depth" / name)
        v, u = np.nonzero((mask > 0) & np.isfinite(depth))
        if len(v) < GATE_MIN_PIXELS:
            continue
        keep = slice(None, None, max(1, len(v) // GATE_MAX_POINTS))
        z = depth[v[keep], u[keep]]
        x = (u[keep] - K[0, 2]) * z / K[0, 0]
        y = (v[keep] - K[1, 2]) * z / K[1, 1]
        spans.append(long_axis_span(np.c_[x, y, z]))
    if not spans:
        raise ValueError(f"{object_dir}: no frame with enough stereo depth on the object")
    return float(np.median(spans))


def frame0_sink(object_dir: Path) -> float:
    """Return how far the object's frame-0 bottom lies below the table in stereo depth (m)."""
    with np.load(object_dir / BUNDLE / "result.npz") as npz:
        camera_to_world = np.asarray(npz["camera_to_world_transform"], dtype=np.float64)[0]
        object_to_world = np.asarray(npz["object_to_world_transform"], dtype=np.float64)[0]
    name = f"{0:06d}.png"
    depth = read_depth_png(object_dir / "depth" / name)
    busy = np.zeros(depth.shape, np.uint8)
    for mask in sorted(object_dir.parent.glob(f"*/masks/*/{name}")):
        busy |= read_mask(mask).astype(np.uint8)
    margin = np.ones((2 * TABLE_MASK_MARGIN_PX + 1,) * 2, np.uint8)
    lo, hi = TABLE_DEPTH_M
    v, u = np.nonzero((cv2.dilate(busy, margin) == 0) & (depth > lo) & (depth < hi))
    K = intrinsics(object_dir)
    z = depth[v, u]
    camera = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1)
    table = table_height(camera @ camera_to_world[2, :3] + camera_to_world[2, 3])
    mesh = trimesh.load(object_dir / BUNDLE / "mesh.obj", force="mesh")
    bottom = float((mesh.vertices @ object_to_world[2, :3] + object_to_world[2, 3]).min())
    return table - bottom


def estimate_object(
    paths: Paths, object_dir: Path, cfg: ScaleEstimationConfig, timeout_s: int
) -> dict:
    """Gate, then estimate one object's size and rewrite its sized mesh when it changes."""
    areas, near = mask_stats(object_dir, cfg.hand_margin_px)
    mesh = trimesh.load(object_dir / "mesh_scaled.obj", force="mesh")
    mesh_length = float(np.sort(mesh.bounding_box_oriented.primitive.extents)[-1])
    ratio = mesh_length / depth_length(object_dir, areas, cfg.min_area_ratio)
    sink = frame0_sink(object_dir)
    gated = ratio <= cfg.oversize_ratio and sink <= cfg.sink_trigger_m
    report: dict = {"mesh_to_depth_length": ratio, "frame0_sink_m": sink, "gated": gated}
    if report["gated"]:
        (object_dir / ESTIMATE).write_text(json.dumps(report, indent=1), encoding="utf-8")
        return report
    frames = clear_frames(areas, near, cfg.min_area_ratio, cfg.frames)
    work = object_dir / "scale_frames"
    work.mkdir(exist_ok=True)
    per_frame = {}
    for t in frames:
        out = work / f"{t:06d}.json"
        if not out.exists():
            search_frame(paths, object_dir, t, out, cfg, timeout_s)
        per_frame[t] = float(json.loads(out.read_text(encoding="utf-8"))["scale"])
    old = float(json.loads((object_dir / "scale.json").read_text(encoding="utf-8"))["scale"])
    new = consensus_scale(list(per_frame.values()))
    report |= {"frames": frames, "per_frame": per_frame, "pipeline": old, "consensus": new}
    report["applied"] = needs_rescale(old, new, cfg.min_change)
    if report["applied"]:
        rescale_obj(object_dir / "mesh_pretransformed.obj", object_dir / "mesh_scaled.obj", new)
        (object_dir / "scale.json").write_text(json.dumps({"scale": new}), encoding="utf-8")
        report["removed"] = invalidate_sized_outputs(object_dir)
    (object_dir / ESTIMATE).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> int:
    """Estimate sizes for every object of the chosen episodes."""
    args = object_episode_parser(__doc__).parse_args()
    configure_logging()
    paths, cfg = load_paths(), load_pipeline_config()
    for ep, obj, object_dir in selected_objects(args, load_episodes(), paths):
        report = estimate_object(paths, object_dir, cfg.scale_estimation, cfg.step_timeout_s)
        logger.info(f"episode {ep.episode_index} {obj.name}: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
