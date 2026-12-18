"""Score public-episode outputs against mocap with the proxy scorer.

``bundle`` scores a reconstruction (``<object>/<bundle>/result.npz`` and its ``mesh.obj``);
``rollout`` scores a trained policy's evaluator trajectory with the meshes the simulator
loaded (``outputs/submission/public``). Appends a line to ``outputs/proxy/score_public.jsonl``.

Usage: v2d-score-public bundle --bundle result_final --episodes 41
       v2d-score-public rollout --episodes 41
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from v2d_t3.cli.options import configure_logging
from v2d_t3.config import Paths, load_episodes, load_paths
from v2d_t3.conventions import episode_id, matrix_to_pose7_xyzw
from v2d_t3.scoring import kit
from v2d_t3.scoring.proxy_score import Reference, load_reference, mean_scores, score_episode

logger = logging.getLogger(__name__)
# Faces and vertices the kit packer simplifies every submitted mesh to.
PACK_BUDGET = 4096


def _mesh(path: Path) -> kit.Mesh:
    """Load a mesh simplified to the packer's budget, the version the host scores."""
    return kit.budget_mesh(path, PACK_BUDGET, PACK_BUDGET)


def bundle_achieved(
    object_dirs: list[Path], bundle: str, frames: int
) -> tuple[np.ndarray, list[kit.Mesh]]:
    """Return (T, 1, B, 7) xyzw poses and meshes of reconstructed bundles."""
    poses = []
    for folder in object_dirs:
        with np.load(folder / bundle / "result.npz") as npz:
            world_T_object = np.asarray(npz["object_to_world_transform"], dtype=np.float64)
        if len(world_T_object) != frames:
            raise ValueError(f"{folder}: {len(world_T_object)} frames, mocap has {frames}")
        poses.append(matrix_to_pose7_xyzw(world_T_object))
    meshes = [_mesh(folder / bundle / "mesh.obj") for folder in object_dirs]
    return np.stack(poses, axis=1)[:, None], meshes


def rollout_achieved(
    trajectory_path: Path, mesh_dir: Path, names: list[str], frames: int
) -> tuple[np.ndarray, list[kit.Mesh]]:
    """Return (T, 1, B, 7) poses of the first rollout world and the simulator's meshes.

    The trajectory is read with the kit's own reader; a frame the rollout lacks is an error,
    as it is for the packer.
    """
    trajectory = kit.read_trajectory(trajectory_path)
    first = trajectory.world_index == trajectory.world_index.min()
    slots = sorted(np.unique(trajectory.object_slot[first]))
    if len(slots) != len(names):
        raise ValueError(f"{trajectory_path}: {len(slots)} bodies, expected {len(names)}")
    out = np.zeros((frames, 1, len(names), 7))
    for index, slot in enumerate(slots):
        rows = first & (trajectory.object_slot == slot)
        frame = trajectory.frame_index[rows]
        missing = np.setdiff1d(np.arange(frames), frame)
        if missing.size:
            raise ValueError(
                f"{trajectory_path}: body {slot} lacks frames {missing[:10].tolist()}"
            )
        keep = frame < frames
        out[frame[keep], 0, index] = trajectory.pose_xyzw[rows][keep]
    meshes = [_mesh(mesh_dir / f"{n}.obj") for n in names]
    return out, meshes


def achieved_for(
    args: argparse.Namespace, paths: Paths, ref: Reference
) -> tuple[np.ndarray, list[kit.Mesh]]:
    """Return the poses and meshes to score for one public episode."""
    frames = ref.poses_xyzw.shape[0]
    if args.source == "bundle":
        root = paths.recon_episode("public", ref.episode)
        return bundle_achieved([root / n for n in ref.names], args.bundle, frames)
    submission = paths.outputs_root / "submission/public"
    trajectory = submission / "results" / f"{episode_id(ref.episode)}.parquet"
    return rollout_achieved(
        trajectory, submission / "meshes" / episode_id(ref.episode), ref.names, frames
    )


def main() -> int:
    """Score the chosen public episodes and append the result to the score log."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", choices=("bundle", "rollout"))
    parser.add_argument("--bundle", default="result_final")
    parser.add_argument("--episodes", type=int, nargs="*", default=None)
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    configure_logging()
    paths = load_paths()
    per_episode = {}
    for ep in load_episodes().select("public", args.episodes):
        ref = load_reference(paths.dataset_root / "public", ep.episode_index)
        achieved, meshes = achieved_for(args, paths, ref)
        per_episode[ep.episode_index] = score_episode(ref, achieved, meshes)
        logger.info(f"episode {ep.episode_index}: {per_episode[ep.episode_index]}")
    summary = mean_scores(list(per_episode.values()))
    record = {"time": time.strftime("%F %T"), "source": args.source, "bundle": args.bundle}
    record |= {"note": args.note, "summary": summary, "per_episode": per_episode}
    log = paths.outputs_root / "proxy/score_public.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps({k: round(v, 4) for k, v in summary.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
