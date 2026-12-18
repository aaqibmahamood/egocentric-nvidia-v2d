"""Apply the object-track priors to each reconstructed bundle and write ``result_final/``.

Reads ``<object>/result_slam_gravity_aligned/`` (world +Z up), repairs
``object_to_world_transform`` with both wrists, rewrites ``object_to_camera_transform`` to
match, repairs and low-passes both hand tracks (wrist and fingers), copies the rest of the
bundle and writes ``priors_report.json`` beside it. Whether the tracker still followed the
object is read per frame from the tracked mesh's silhouette against the SAM 2 object mask
(``masks/1``), hand pixels (``masks/2``, ``masks/3``) left out. A mesh chosen
by ``v2d-select-meshes`` (``<object>/mesh_selected.obj``, in the tracked body frame) replaces
the bundle's ``mesh.obj``. Then, per episode, a mesh whose frame-0 bottom floats above the
stereo table (and not on another object) is stretched down to it (``v2d_t3.meshes.support``).
Last, every final track turns no faster than the fastest motion-capture object of the public
split (``final_rotation_rate_deg_per_frame``).

Usage: v2d-postprocess-bundles --split public --episodes 41
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from v2d_t3.cli.options import add_episode_options, configure_logging, selected_episodes
from v2d_t3.config import load_episodes, load_paths, load_priors
from v2d_t3.conventions import invert
from v2d_t3.geometry import symmetry_axis
from v2d_t3.meshes.mesh_select import SELECTED_MESH, render_depth, silhouette_iou
from v2d_t3.meshes.support import (
    first_table_sample,
    read_obj_vertices,
    rests_on_other,
    stretch_down,
    table_height,
    write_obj_vertices,
)
from v2d_t3.reconstruction.track_priors import (
    PriorParams,
    TrackEvidence,
    apply_priors,
    cap_rotation_rate,
    interpolate_rows,
    lowpass_hand,
    repair_wrist,
)

logger = logging.getLogger(__name__)
SOURCE = "result_slam_gravity_aligned"
TARGET = "result_final"
SIDES = ("left", "right")
MASKS = "masks"
OBJECT_MASK = "1"
HAND_MASKS = ("2", "3")
# The tracked mesh is simplified to this many faces before its silhouette is rendered per frame.
SILHOUETTE_FACES = 4000
SYMMETRY_SAMPLES = 1500
SYMMETRY_SEED = 0
CALIBRATION = "geocalib/calibration.json"
REPORT = "priors_report.json"
WORLD_UP = np.array([0.0, 0.0, 1.0])


def _write_wrist(
    arrays: dict[str, Any], side: str, world_T_wrist: np.ndarray, camera_T_world: np.ndarray
) -> None:
    """Store a repaired wrist track in every form the bundle carries it, keeping the dtypes."""
    camera_T_wrist = camera_T_world @ world_T_wrist
    for key, value in (
        ("wrist_to_world_transform", world_T_wrist),
        ("wrist_to_camera_transform", camera_T_wrist),
        ("wrist_trans_in_camera", camera_T_wrist[:, :3, 3]),
        ("wrist_orient_in_camera", Rotation.from_matrix(camera_T_wrist[:, :3, :3]).as_rotvec()),
    ):
        name = f"hand_{side}_{key}"
        arrays[name] = value.astype(arrays[name].dtype)
    arrays[f"hand_{side}_is_valid"] = np.ones_like(arrays[f"hand_{side}_is_valid"])


def _repair_hands(
    arrays: dict[str, Any], camera_T_world: np.ndarray, params: PriorParams
) -> list[int]:
    """Repair and low-pass both hand tracks in place; return the frames repaired.

    A hand never seen in the clip is left as reconstructed and stays marked invalid.
    """
    jumps = []
    for side in SIDES:
        valid = arrays[f"hand_{side}_is_valid"].astype(bool)
        if not valid.any():
            continue
        wrist, repaired = repair_wrist(
            arrays[f"hand_{side}_wrist_to_world_transform"],
            valid,
            params.wrist_max_jump_m,
            params.flip_rate_deg_per_frame,
        )
        jumps += repaired
        good = valid.copy()
        good[repaired] = False
        name = f"hand_{side}_finger_pose"
        wrist, fingers = lowpass_hand(wrist, interpolate_rows(arrays[name], good), params)
        arrays[name] = fingers.astype(arrays[name].dtype)
        _write_wrist(arrays, side, wrist, camera_T_world)
    return jumps


def _read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Read a binary mask; a missing frame is an empty mask."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return np.zeros(shape, bool) if image is None else image > 0


def tracked_frames(object_dir: Path, arrays: dict[str, np.ndarray], min_iou: float) -> np.ndarray:
    """Return per frame whether the tracked silhouette overlaps the object mask by min_iou."""
    masks = object_dir / MASKS
    if not (masks / OBJECT_MASK).is_dir():
        raise FileNotFoundError(f"{masks / OBJECT_MASK} missing; run the reconstruction first")
    mesh = trimesh.load(object_dir / SOURCE / "mesh.obj", force="mesh")
    if len(mesh.faces) > SILHOUETTE_FACES:
        mesh = mesh.simplify_quadric_decimation(face_count=SILHOUETTE_FACES)
    fx, fy, cx, cy = arrays["camera_intrinsics"]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    tracked = np.zeros(len(arrays["object_to_camera_transform"]), bool)
    for t, pose in enumerate(arrays["object_to_camera_transform"].astype(np.float64)):
        name = f"{t:06d}.png"
        first = cv2.imread(str(masks / OBJECT_MASK / name), cv2.IMREAD_GRAYSCALE)
        if first is None:
            continue
        mask = first > 0
        hands = [_read_mask(masks / hand / name, mask.shape) for hand in HAND_MASKS]
        zbuf = render_depth(vertices @ pose[:3, :3].T + pose[:3, 3], faces, K, mask.shape)
        tracked[t] = silhouette_iou(zbuf, mask, ~np.logical_or.reduce(hands)) >= min_iou
    return tracked


def body_symmetry_axis(mesh_path: Path) -> np.ndarray:
    """Return the symmetry axis of a mesh in its body frame."""
    mesh = trimesh.load(mesh_path, force="mesh")
    surface, _ = trimesh.sample.sample_surface(mesh, SYMMETRY_SAMPLES, seed=SYMMETRY_SEED)
    axis, residual = symmetry_axis(np.asarray(surface))
    logger.info(f"{mesh_path}: symmetry axis {np.round(axis, 3)}, residual {residual:.3f}")
    return axis


def postprocess(
    object_dir: Path, params: PriorParams, rest_hold: bool, static: bool, symmetric: bool
) -> dict[str, Any]:
    """Write ``result_final/`` for one object and return the priors report."""
    src, dst = object_dir / SOURCE, object_dir / TARGET
    if not (src / "result.npz").exists():
        raise FileNotFoundError(f"{src}/result.npz missing; run the reconstruction first")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    if (object_dir / SELECTED_MESH).exists():
        shutil.copy2(object_dir / SELECTED_MESH, dst / "mesh.obj")
    with np.load(src / "result.npz") as npz:
        arrays = {k: npz[k] for k in npz.files}
    camera_T_world = invert(arrays["camera_to_world_transform"].astype(np.float64))
    unseen = [side for side in SIDES if not arrays[f"hand_{side}_is_valid"].any()]
    jumps = _repair_hands(arrays, camera_T_world, params)
    poses, report = apply_priors(
        arrays["object_to_world_transform"].astype(np.float64),
        arrays["object_is_valid"],
        [arrays[f"hand_{side}_wrist_to_world_transform"] for side in SIDES],
        [arrays[f"hand_{side}_is_valid"].astype(bool) for side in SIDES],
        params,
        rest_hold=rest_hold,
        static=static,
        evidence=TrackEvidence(
            tracked_frames(object_dir, arrays, params.track_min_iou),
            body_symmetry_axis(dst / "mesh.obj") if symmetric else None,
        ),
    )
    report.wrist_jumps_repaired = jumps
    report.hands_unseen = unseen
    world_dtype = arrays["object_to_world_transform"].dtype
    camera_dtype = arrays["object_to_camera_transform"].dtype
    arrays["object_to_world_transform"] = poses.astype(world_dtype)
    arrays["object_to_camera_transform"] = (camera_T_world @ poses).astype(camera_dtype)
    arrays["object_is_valid"] = np.ones_like(arrays["object_is_valid"])
    np.savez(dst / "result.npz", **arrays)
    summary = asdict(report)
    (object_dir / REPORT).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def _frame0(folder: Path, sample: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """Return an object's result_final mesh vertices, frame-0 world pose and table height."""
    with np.load(folder / TARGET / "result.npz") as npz:
        camera_to_world = np.asarray(npz["camera_to_world_transform"], np.float64)
        pose = np.asarray(npz["object_to_world_transform"], np.float64)[0]
    table = table_height(sample, camera_to_world[sample["frame_index"]])
    return read_obj_vertices(folder / TARGET / "mesh.obj"), pose, table


def complete_bases(object_dirs: list[Path], params: PriorParams) -> list[float]:
    """Stretch each floating, unstacked ``result_final`` mesh down to the frame-0 table.

    Returns the drop applied per object in metres (0 where the mesh is left as it is) and adds
    it to each object's priors report.
    """
    calibration = json.loads((object_dirs[0] / CALIBRATION).read_text(encoding="utf-8"))
    sample = first_table_sample(calibration)
    frame0 = [_frame0(folder, sample) for folder in object_dirs]
    worlds = [vertices @ pose[:3, :3].T + pose[:3, 3] for vertices, pose, _ in frame0]
    boxes = [np.stack([w.min(axis=0), w.max(axis=0)]) for w in worlds]
    rule = params.base_completion
    drops = []
    for i, (folder, (vertices, pose, table)) in enumerate(zip(object_dirs, frame0, strict=True)):
        up = pose[:3, :3].T @ WORLD_UP
        drop = float(boxes[i][0, 2] - table)
        stacked = rests_on_other(boxes[i], boxes[:i] + boxes[i + 1 :], rule.stack_tolerance_m)
        fits = drop <= rule.max_stretch * np.ptp(vertices @ up)
        if drop <= rule.min_float_m or stacked or not fits:
            drop = 0.0
        else:
            write_obj_vertices(folder / TARGET / "mesh.obj", stretch_down(vertices, up, drop))
        report = json.loads((folder / REPORT).read_text(encoding="utf-8"))
        report["base_extended_m"] = drop
        (folder / REPORT).write_text(json.dumps(report, indent=1), encoding="utf-8")
        drops.append(drop)
    return drops


def _read_track(path: Path) -> np.ndarray:
    with np.load(path) as npz:
        return np.asarray(npz["object_to_world_transform"], np.float64)


def _write_track(path: Path, world: np.ndarray) -> None:
    """Replace an object's track in world and camera form, keeping the stored dtypes."""
    with np.load(path) as npz:
        arrays = dict(npz)
    camera_T_world = invert(arrays["camera_to_world_transform"].astype(np.float64))
    camera_dtype = arrays["object_to_camera_transform"].dtype
    arrays["object_to_camera_transform"] = (camera_T_world @ world).astype(camera_dtype)
    arrays["object_to_world_transform"] = world.astype(arrays["object_to_world_transform"].dtype)
    np.savez(path, **arrays)


def _report(folder: Path, key: str, value: Any) -> None:
    report = json.loads((folder / REPORT).read_text(encoding="utf-8"))
    report[key] = value
    (folder / REPORT).write_text(json.dumps(report, indent=1), encoding="utf-8")


def cap_final_rotation(folder: Path, params: PriorParams) -> int:
    """Cap the rotation rate of one ``result_final`` track; return the frames changed."""
    world, changed = cap_rotation_rate(
        _read_track(folder / TARGET / "result.npz"), params.final_rotation_rate_deg_per_frame
    )
    if changed:
        _write_track(folder / TARGET / "result.npz", world)
    _report(folder, "final_rotation_capped", changed)
    return changed


def main() -> int:
    """Post-process every object of the chosen episodes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_episode_options(parser)
    args = parser.parse_args()
    configure_logging()
    paths, params = load_paths(), load_priors()
    for ep in selected_episodes(args, load_episodes()):
        root = paths.recon_episode(ep.split, ep.episode_index)
        for obj in ep.objects:
            static = obj.name in params.static_objects
            symmetric = obj.name in params.symmetric_objects
            report = postprocess(root / obj.name, params, ep.rest_hold, static, symmetric)
            flips = report.pop("flips_repaired")
            logger.info(f"episode {ep.episode_index} {obj.name}: {report}, flips {len(flips)}")
        drops = complete_bases([root / obj.name for obj in ep.objects], params)
        logger.info(f"episode {ep.episode_index}: base extended by {drops} m")
        capped = [cap_final_rotation(root / obj.name, params) for obj in ep.objects]
        logger.info(f"episode {ep.episode_index}: final rotation capped on {capped} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
