"""Evaluate each episode's selected checkpoint with the pinned evaluator for submission.

Reads ``outputs/train/<split>/checkpoints.json``, scores each checkpoint in the FlashCHORD
container (one world, explicit reset) and copies the trajectory and metrics to
``outputs/submission/<split>/results/episode_XXXXXX.{parquet,json}``, the names the kit's
packer reads.

Usage: v2d-evaluate-selected --split eval
Environment: FC_CONTAINER (default flash_chord-latest-gpu0).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

from v2d_t3.cli.options import configure_logging
from v2d_t3.config import SPLITS, Episode, load_episodes, load_paths
from v2d_t3.conventions import episode_id
from v2d_t3.scoring import kit
from v2d_t3.training.flashchord_client import (
    CONTAINER_WORKSPACE,
    FC_SUBDIR,
    container_name,
    evaluate_checkpoint,
)
from v2d_t3.training.train_config import load_train_config

logger = logging.getLogger(__name__)
RESULTS_DIR = "submission_results"


def missing_episodes(mapping: dict[str, str], episodes: list[Episode]) -> list[int]:
    """Return the split's episodes that have no selected checkpoint."""
    return sorted(e.episode_index for e in episodes if str(e.episode_index) not in mapping)


def check_body_names(trajectory_path: Path, episode: Episode) -> None:
    """Raise unless the rollout names its bodies as the roster does, which the packer requires."""
    names = kit.read_trajectory(trajectory_path).object_name
    expected = [o.name for o in episode.objects]
    found = [] if names is None else list(dict.fromkeys(names.tolist()))
    if found != expected:
        raise ValueError(f"{trajectory_path}: body names {found}, roster {expected}; re-ground")


def main() -> int:
    """Evaluate every selected checkpoint of the split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=SPLITS, default="eval")
    args = parser.parse_args()
    configure_logging()
    paths, cfg = load_paths(), load_train_config()
    fc_host = (paths.pipeline_root / FC_SUBDIR).resolve()
    selected = paths.outputs_root / "train" / args.split / "checkpoints.json"
    mapping = json.loads(selected.read_text(encoding="utf-8"))
    missing = missing_episodes(mapping, load_episodes().select(args.split))
    if missing:
        logger.warning(f"{args.split}: no selected checkpoint for episodes {missing}")
    out = (paths.outputs_root / "submission" / args.split / "results").resolve()
    out.mkdir(parents=True, exist_ok=True)
    (fc_host / RESULTS_DIR).mkdir(exist_ok=True)
    episodes = {e.episode_index: e for e in load_episodes().select(args.split)}
    for episode in sorted(mapping, key=int):
        name = episode_id(int(episode))
        checkpoint_c = f"{CONTAINER_WORKSPACE}/{Path(mapping[episode]).relative_to(fc_host)}"
        stem_c = f"{CONTAINER_WORKSPACE}/{RESULTS_DIR}/{name}"
        log = fc_host / RESULTS_DIR / f"{name}.log"
        evaluate_checkpoint(container_name(), checkpoint_c, stem_c, log, cfg.evaluate_timeout_s)
        check_body_names(fc_host / RESULTS_DIR / f"{name}.parquet", episodes[int(episode)])
        for suffix in (".parquet", ".json"):
            shutil.copy2(fc_host / RESULTS_DIR / f"{name}{suffix}", out / f"{name}{suffix}")
        logger.info(f"{name}: evaluated {mapping[episode]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
