"""Proxy-score reference baselines on the public split, with the public scans as meshes.

Baselines: ``perfect`` (the mocap trajectory), ``still`` (every object held at its frame-0
pose), ``scale_1.05`` and ``scale_1.10`` (displacements from frame 0 scaled up), ``rot_180``
(objects turned 180 degrees about their z axis for the whole episode). These calibrate the
proxy: perfect must score 1 and still sits at the bottom of a useful range.

Usage: v2d-score-baselines --out outputs/proxy/baselines.json [--episodes 41 42]
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from v2d_t3.cli.options import add_report_options, configure_logging, write_report
from v2d_t3.config import load_episodes, load_paths
from v2d_t3.scoring.proxy_score import load_reference, mean_scores, score_episode

logger = logging.getLogger(__name__)


def still(poses: np.ndarray) -> np.ndarray:
    """Hold every object at its frame-0 pose."""
    return np.repeat(poses[:1], len(poses), axis=0)


def scaled(poses: np.ndarray, factor: float) -> np.ndarray:
    """Scale every displacement from frame 0 by ``factor``."""
    out = poses.copy()
    out[..., :3] = poses[:1, ..., :3] + factor * (poses[..., :3] - poses[:1, ..., :3])
    return out


def rotated_about_z(poses: np.ndarray, degrees: float) -> np.ndarray:
    """Turn every object about its own z axis by ``degrees``."""
    out = poses.copy()
    turned = Rotation.from_quat(poses[..., 3:].reshape(-1, 4)) * Rotation.from_euler(
        "z", degrees, degrees=True
    )
    out[..., 3:] = turned.as_quat().reshape(poses[..., 3:].shape)
    return out


BASELINES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "perfect": np.copy,
    "still": still,
    "scale_1.05": lambda poses: scaled(poses, 1.05),
    "scale_1.10": lambda poses: scaled(poses, 1.10),
    "rot_180": lambda poses: rotated_about_z(poses, 180.0),
}


def main() -> int:
    """Score every baseline on the chosen public episodes and write the means."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_report_options(parser)
    args = parser.parse_args()
    configure_logging()
    public = load_paths().dataset_root / "public"
    episodes = [e.episode_index for e in load_episodes().select("public", args.episodes)]
    results: dict[str, dict[int, dict[str, float]]] = {name: {} for name in BASELINES}
    for episode in episodes:
        ref = load_reference(public, episode)
        for name, make in BASELINES.items():
            results[name][episode] = score_episode(ref, make(ref.poses_xyzw), ref.meshes)
            logger.info(f"episode {episode} {name}: {results[name][episode]}")
    summary = {name: mean_scores(list(per.values())) for name, per in results.items()}
    payload = {"episodes": episodes, "summary": summary, "per_episode": results}
    write_report(args.out, payload, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
