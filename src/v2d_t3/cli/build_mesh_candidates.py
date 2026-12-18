"""Build MV-SAM3D mesh candidates for every tracked object of the chosen episodes.

Needs ``v2d-run-reconstruction`` first. Per object: the usable tracked frames (valid pose, mask
at least ``mesh_min_area_ratio`` of the median) give ``mesh_view_sets`` interleaved sets of
``mesh_views`` frames; each set is written as an MV-SAM3D input folder with our metric depth as
the pointmaps and the track's object-to-camera poses as the extrinsics, then MV-SAM3D runs once
per seed in ``mesh_seeds`` inside the pipeline's SAM 3D image. Candidates already built are kept.

Usage: v2d-build-mesh-candidates --split public --episodes 18 [--objects mini_dust_pan]
Writes: <object>/mesh_candidates/{views.json, set<k>/, set<k>_s<seed>.glb}
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from v2d_t3.cli.options import configure_logging, object_episode_parser, selected_objects
from v2d_t3.config import (
    MeshSelectionConfig,
    Paths,
    load_episodes,
    load_paths,
    load_pipeline_config,
)
from v2d_t3.conventions import read_depth_png
from v2d_t3.meshes.mesh_select import pointmap, usable_frames, view_sets
from v2d_t3.process import CommandError, run_logged

logger = logging.getLogger(__name__)
OBJECT_TRACK = "1"
BUNDLE = "result_slam_gravity_aligned"
CANDIDATES = "mesh_candidates"
# The pipeline's SAM 3D image (modules/v2d_sam3d/docker/_config.py), which MV-SAM3D runs in.
SAM3D_IMAGE = "v2d_sam3d:latest"
# MV-SAM3D's multi-view entry point, relative to mv_sam3d_root.
MV_ENTRY = "run_inference_weighted.py"
SAM3D_WEIGHTS = "reconstruction/data/weights/sam3d"


def intrinsics(object_dir: Path) -> np.ndarray:
    """Return the object's stable pinhole intrinsics as a 3 x 3 matrix."""
    data = json.loads((object_dir / "intrinsics_stable.json").read_text(encoding="utf-8"))
    return np.array([[data["fx"], 0, data["cx"]], [0, data["fy"], data["cy"]], [0, 0, 1.0]])


def read_mask(path: Path) -> np.ndarray:
    """Read a binary mask PNG."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image > 0


def write_image(path: Path, image: np.ndarray) -> None:
    """Write an image, failing loudly when OpenCV cannot."""
    if not cv2.imwrite(str(path), image):
        raise OSError(f"cannot write {path}")


def choose_views(object_dir: Path, cfg: MeshSelectionConfig) -> list[list[int]]:
    """Return the interleaved view sets over the object's usable tracked frames."""
    with np.load(object_dir / BUNDLE / "result.npz") as npz:
        valid = np.asarray(npz["object_is_valid"]).astype(bool)
    areas = np.zeros(len(valid))
    for t in np.flatnonzero(valid):
        path = object_dir / "masks" / OBJECT_TRACK / f"{t:06d}.png"
        if path.exists():
            areas[t] = read_mask(path).sum()
    usable = usable_frames(valid, areas, cfg.min_area_ratio)
    return view_sets(usable, cfg.views, cfg.view_sets)


def write_view_set(
    object_dir: Path, frames: list[int], out: Path, cfg: MeshSelectionConfig
) -> None:
    """Write one MV-SAM3D input folder: frames, RGBA object crops and pointmaps with poses."""
    name, K = object_dir.name, intrinsics(object_dir)
    with np.load(object_dir / BUNDLE / "result.npz") as npz:
        object_to_camera = np.asarray(npz["object_to_camera_transform"], dtype=np.float64)
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / name).mkdir()
    pointmaps = []
    for t in frames:
        stem = f"{t:06d}"
        image = cv2.imread(str(object_dir / "frames" / f"{stem}.png"))
        if image is None:
            raise FileNotFoundError(object_dir / "frames" / f"{stem}.png")
        mask = read_mask(object_dir / "masks" / OBJECT_TRACK / f"{stem}.png")
        write_image(out / "images" / f"{t}.png", image)
        write_image(out / name / f"{t}.png", np.dstack([image, mask.astype(np.uint8) * 255]))
        depth = read_depth_png(object_dir / "depth" / f"{stem}.png")
        pointmaps.append(pointmap(depth, mask, K, cfg.depth_margin_px))
    np.savez(
        out / "da3_output.npz",
        pointmaps_sam3d=np.stack(pointmaps),
        intrinsics=np.stack([K] * len(frames)),
        extrinsics=object_to_camera[frames],
        image_files=np.array([f"{t}.png" for t in frames]),
    )


def run_mv_sam3d(
    paths: Paths, view_dir: Path, name: str, seed: int, target: Path, timeout_s: int
) -> None:
    """Run MV-SAM3D on one input folder in the SAM 3D image and move its mesh to ``target``."""
    weights = (paths.pipeline_root / SAM3D_WEIGHTS).resolve()
    work = target.with_suffix(".run")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    cmd = ["docker", "run", "--rm", "--runtime=nvidia", "--gpus", "all"]
    cmd += ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "HF_HUB_OFFLINE=1"]
    # MV-SAM3D imports from "notebook" relative to its working directory, which is /work here.
    cmd += ["-e", "TORCH_HOME=/w/torch_home", "-e", "HF_HOME=/w/hf_home"]
    cmd += ["-e", "PYTHONPATH=/mv:/mv/notebook"]
    cmd += ["-v", f"{weights}:/w:ro", "-v", f"{paths.mv_sam3d_root.resolve()}:/mv:ro"]
    cmd += ["-v", f"{weights / 'hf-download/checkpoints'}:/work/checkpoints/hf:ro"]
    cmd += ["-v", f"{view_dir.resolve()}:/in", "-v", f"{work.resolve()}:/work/visualization"]
    cmd += ["-w", "/work", "--entrypoint", "python", SAM3D_IMAGE, f"/mv/{MV_ENTRY}"]
    cmd += ["--input_path", "/in", "--mask_prompt", name, "--da3_output", "/in/da3_output.npz"]
    cmd += ["--seed", str(seed)]
    run_logged(cmd, target.parent / "mv_sam3d.log", timeout_s)
    meshes = list(work.glob("*/*/*/result.glb"))
    if len(meshes) != 1:
        raise CommandError(f"expected one result.glb under {work}, found {len(meshes)}")
    shutil.move(meshes[0], target)
    shutil.rmtree(work)


def build_object(
    paths: Paths, object_dir: Path, cfg: MeshSelectionConfig, timeout_s: int
) -> list[str]:
    """Build every missing candidate of one object; return the ones that failed."""
    out = object_dir / CANDIDATES
    out.mkdir(exist_ok=True)
    sets = choose_views(object_dir, cfg)
    (out / "views.json").write_text(json.dumps(sets), encoding="utf-8")
    failed = []
    for k, frames in enumerate(sets):
        targets = {seed: out / f"set{k}_s{seed}.glb" for seed in cfg.seeds}
        missing = [seed for seed, target in targets.items() if not target.exists()]
        if not missing:
            continue
        write_view_set(object_dir, frames, out / f"set{k}", cfg)
        for seed in missing:
            try:
                run_mv_sam3d(
                    paths,
                    out / f"set{k}",
                    object_dir.name,
                    seed,
                    targets[seed],
                    timeout_s,
                )
            except CommandError as error:
                logger.error(f"{object_dir} set {k} seed {seed}: {error}")
                failed.append(targets[seed].name)
    return failed


def check_mv_sam3d(root: Path) -> None:
    """Refuse to start without MV-SAM3D: Docker would mount an empty folder in its place."""
    if not (root / MV_ENTRY).is_file():
        raise FileNotFoundError(f"{root / MV_ENTRY} missing; fetch MV-SAM3D at MV_SAM3D_PIN")


def main() -> int:
    """Build candidates for every object of the chosen episodes; exit 1 if any run failed."""
    args = object_episode_parser(__doc__).parse_args()
    configure_logging()
    paths, cfg = load_paths(), load_pipeline_config()
    check_mv_sam3d(paths.mv_sam3d_root)
    failures = []
    for ep, obj, object_dir in selected_objects(args, load_episodes(), paths):
        if not (object_dir / BUNDLE / "result.npz").exists():
            raise FileNotFoundError(f"{object_dir}: no tracked bundle; run the reconstruction")
        failed = build_object(paths, object_dir, cfg.mesh_selection, cfg.step_timeout_s)
        failures += [f"{ep.episode_index}/{obj.name}/{name}" for name in failed]
        logger.info(f"episode {ep.episode_index} {obj.name}: candidates built")
    if failures:
        logger.error(f"failed candidates: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
