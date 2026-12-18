"""Choose each object's mesh from the candidates built from its own episode's video.

Needs ``v2d-build-mesh-candidates``. The pool for an object is the candidates built for it in
the same episode; no other episode's video is used. Each
candidate is budgeted as the packer does, placed on the tracked mesh with the host's CD-O
registration and judged against this episode's masks and depth at the tracked poses (see
``v2d_t3.meshes.mesh_select``). A winner is written in the tracked body frame, so the track's poses
apply to it unchanged; when the tracked mesh is kept, no file is written. On the public split
the report adds each mesh's CD-O against the scan, for grading only.

Usage: v2d-select-meshes --split public --episodes 2 18 [--objects white_pot]
Writes: <object>/{mesh_selected.obj, mesh_selection.json}
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from v2d_t3.cli.build_mesh_candidates import (
    BUNDLE,
    CANDIDATES,
    OBJECT_TRACK,
    intrinsics,
    read_mask,
)
from v2d_t3.cli.options import configure_logging, object_episode_parser, selected_objects
from v2d_t3.config import (
    Episode,
    MeshSelectionConfig,
    Paths,
    PipelineConfig,
    load_episodes,
    load_paths,
    load_pipeline_config,
)
from v2d_t3.conventions import read_depth_png
from v2d_t3.meshes.mesh_select import (
    SELECTED_MESH,
    SELECTION_REPORT,
    JudgeFrame,
    best_placement,
    judge,
    pick,
)
from v2d_t3.scoring import kit
from v2d_t3.scoring.proxy_score import chamfer_seed, load_scan

logger = logging.getLogger(__name__)
TRACKED = "tracked"


def judge_frames(object_dir: Path, step: int) -> list[JudgeFrame]:
    """Load every ``step``-th tracked frame's pose, mask, off-hand pixels and depth."""
    with np.load(object_dir / BUNDLE / "result.npz") as npz:
        object_to_camera = np.asarray(npz["object_to_camera_transform"], dtype=np.float64)
        valid = np.asarray(npz["object_is_valid"]).astype(bool)
    hand_tracks = [
        d for d in (object_dir / "masks").iterdir() if d.is_dir() and d.name != OBJECT_TRACK
    ]
    frames = []
    for t in range(0, len(valid), step):
        name = f"{t:06d}.png"
        path = object_dir / "masks" / OBJECT_TRACK / name
        if not valid[t] or not path.exists():
            continue
        mask = read_mask(path)
        hands = np.zeros_like(mask)
        for track in hand_tracks:
            if (track / name).exists():
                hands |= read_mask(track / name)
        depth = read_depth_png(object_dir / "depth" / name)
        frames.append(JudgeFrame(object_to_camera[t], mask, ~hands, depth))
    if not frames:
        raise ValueError(f"{object_dir}: no tracked frame to judge")
    return frames


def candidate_pool(paths: Paths, ep: Episode, name: str) -> list[Path]:
    """Return the candidates of the object built from this episode's video."""
    return sorted(
        (paths.recon_episode(ep.split, ep.episode_index) / name / CANDIDATES).glob("*.glb")
    )


def label(path: Path) -> str:
    """Return a candidate's episode folder and file name."""
    return f"{path.parents[2].name}/{path.name}"


@dataclass(frozen=True)
class Judged:
    """Budgeted meshes (tracked first), their vertices placed per seed, and scores.

    ``scores`` is (mesh, placement seed, [IoU, depth residual cm]); the tracked mesh needs no
    placement, so its one placement and score are repeated over the seeds.
    """

    meshes: list[kit.Mesh]
    placed: list[list[np.ndarray]]
    scores: np.ndarray


def judge_pool(object_dir: Path, pool: list[Path], cfg: MeshSelectionConfig, seed: int) -> Judged:
    """Budget the tracked mesh and every candidate, place each per seed and judge it."""
    budget = cfg.judge_face_budget
    track = kit.budget_mesh(object_dir / BUNDLE / "mesh.obj", budget, budget)
    frames, K = judge_frames(object_dir, cfg.judge_frame_step), intrinsics(object_dir)
    meshes = [track] + [kit.budget_mesh(path, budget, budget) for path in pool]
    seeds = range(seed, seed + cfg.judge_placements)
    placed = [[track[0]] * len(seeds)] + [
        [kit.place_on(track, m, s) for s in seeds] for m in meshes[1:]
    ]
    scores = np.array(
        [[judge(v, m[1], frames, K) for v in vs] for vs, m in zip(placed, meshes, strict=True)]
    )
    return Judged(meshes, placed, scores)


def grade_on_scan(
    paths: Paths, ep: Episode, slot: int, rows: list[dict[str, Any]], meshes: list[kit.Mesh]
) -> None:
    """Add each mesh's CD-O against the public scan to its report row, for grading only."""
    scan = load_scan(paths.dataset_root / "public/mesh", ep.objects[slot].name)
    seed = chamfer_seed(ep.episode_index, slot)
    for row, mesh in zip(rows, meshes, strict=True):
        row["cd_o_cm"] = kit.object_chamfer_cm(scan, mesh, seed)


def select_object(
    paths: Paths, ep: Episode, slot: int, pool: list[Path], cfg: PipelineConfig
) -> dict[str, Any]:
    """Judge the pool in one episode, write the winner if any and return the report."""
    object_dir = paths.recon_episode(ep.split, ep.episode_index) / ep.objects[slot].name
    rule = cfg.mesh_selection
    judged = judge_pool(object_dir, pool, rule, cfg.seed)
    ious, residuals = judged.scores[:, :, 0].mean(axis=1), judged.scores[:, :, 1].mean(axis=1)
    spreads = np.ptp(judged.scores[:, :, 0], axis=1)
    chosen = pick(ious, residuals, rule.judge_depth_gate_cm, rule.judge_min_iou_gain)
    labels = [TRACKED] + [label(path) for path in pool]
    rows = [
        {"mesh": mesh, "iou": float(iou), "iou_spread": float(sp), "depth_residual_cm": float(res)}
        for mesh, iou, sp, res in zip(labels, ious, spreads, residuals, strict=True)
    ]
    if ep.split == "public":
        grade_on_scan(paths, ep, slot, rows, judged.meshes)
    selected = object_dir / SELECTED_MESH
    selected.unlink(missing_ok=True)
    report: dict[str, Any] = {"chosen": labels[chosen], "meshes": rows}
    if chosen > 0:
        # Chosen on the mean over seeds; written with its best-fitting placement.
        seed = best_placement(judged.placed[chosen], judged.scores[chosen, :, 0])
        vertices, faces = judged.placed[chosen][seed], judged.meshes[chosen][1]
        trimesh.Trimesh(vertices, faces, process=False).export(selected)
        report["placement"] = seed
    (object_dir / SELECTION_REPORT).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> int:
    """Select meshes for every object of the chosen episodes."""
    args = object_episode_parser(__doc__).parse_args()
    configure_logging()
    paths, cfg = load_paths(), load_pipeline_config()
    for ep, obj, _ in selected_objects(args, load_episodes(), paths):
        pool = candidate_pool(paths, ep, obj.name)
        if not pool:
            raise FileNotFoundError(f"{obj.name}: no candidates; run v2d-build-mesh-candidates")
        report = select_object(paths, ep, ep.objects.index(obj), pool, cfg)
        chosen = next(r for r in report["meshes"] if r["mesh"] == report["chosen"])
        gain = chosen["iou"] - report["meshes"][0]["iou"]
        grade = ""
        if "cd_o_cm" in chosen:
            grade = f", CD-O {report['meshes'][0]['cd_o_cm']:.3f} -> {chosen['cd_o_cm']:.3f} cm"
        logger.info(
            f"episode {ep.episode_index} {obj.name}: {report['chosen']} of {len(pool)}, "
            f"IoU gain {gain:+.3f}{grade}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
