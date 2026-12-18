"""Train, evaluate and select one FlashSAC policy per episode in the FlashCHORD container.

Per episode with a merged reference: train with config/train.yaml, score every checkpoint with
the pinned evaluator, keep the lowest mean MPPE over repeated evaluations of the best few, and
retrain once at ``retry.budget_factor`` times the budget when that is above ``retry.mppe_cm``.
Writes ``outputs/train/<split>/checkpoints.json`` (episode to host checkpoint path). The
container must be started with V2D_ASSETS_DIR set to the FlashCHORD assets root under
outputs/ground.

Usage: v2d-train-episodes --split public --episodes 41
Environment: FC_CONTAINER (default flash_chord-latest-gpu0).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from v2d_t3.cli.options import add_episode_options, configure_logging, selected_episodes
from v2d_t3.config import load_episodes, load_paths
from v2d_t3.conventions import episode_id
from v2d_t3.training.flashchord_client import (
    CONTAINER_ASSETS,
    CONTAINER_WORKSPACE,
    FC_SUBDIR,
    container_name,
    train_and_score,
)
from v2d_t3.training.train_config import (
    TrainConfig,
    load_train_config,
    recipe_thresholds,
    scaled_thresholds,
)

logger = logging.getLogger(__name__)


def reference_parquet(sequence: str) -> str:
    """Return the container path of an episode's merged reference."""
    partition = f"sequence_id={sequence}/robot_name=sharpa_wave/{sequence}-0.parquet"
    return f"{CONTAINER_ASSETS}/human_motion_data/ego_recon/processed/{partition}"


def train_episode(
    cfg: TrainConfig, recipe: list[int], split: str, sequence: str, host_runs: Path
) -> dict[str, Any]:
    """Train at the budget, retry once at a larger budget if needed; return the best row."""
    container = container_name()
    results: list[dict[str, Any]] = []
    for attempt, factor in enumerate((1, cfg.retry.budget_factor)):
        thresholds = scaled_thresholds(
            recipe, cfg.total_environment_steps * factor, cfg.world_count
        )
        run = f"{split}/{sequence}/attempt{attempt}"
        _, ranked = train_and_score(
            container,
            cfg,
            thresholds,
            reference_parquet(sequence),
            f"{CONTAINER_WORKSPACE}/runs/{run}",
            host_runs / run,
        )
        results.append(min(ranked, key=lambda r: r["mppe_mean_cm"]))
        best = min(results, key=lambda r: r["mppe_mean_cm"])
        logger.info(f"{sequence} attempt {attempt}: best {best}")
        if best["mppe_mean_cm"] <= cfg.retry.mppe_cm:
            break
    return min(results, key=lambda r: r["mppe_mean_cm"])


def main() -> int:
    """Train every chosen episode and record the selected checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_episode_options(parser)
    args = parser.parse_args()
    configure_logging()
    paths, cfg = load_paths(), load_train_config()
    recipe = recipe_thresholds(paths.pipeline_root)
    host_runs = (paths.pipeline_root / FC_SUBDIR).resolve() / "runs"
    mapping_path = (paths.outputs_root / "train" / args.split / "checkpoints.json").resolve()
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    mapping = {}
    if mapping_path.exists():
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    for ep in selected_episodes(args, load_episodes()):
        best = train_episode(cfg, recipe, args.split, episode_id(ep.episode_index), host_runs)
        mapping[str(ep.episode_index)] = best["checkpoint"]
        mapping_path.write_text(json.dumps(mapping, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
