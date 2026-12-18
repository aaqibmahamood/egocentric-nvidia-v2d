"""Write the split's checkpoint mapping from its training runs' selection tables.

Reads ``config/runs_<split>.txt`` (one ``<episode> <run name>`` per line) and maps each episode
to the lowest mean-MPPE checkpoint of ``runs/study/<run name>`` under FlashCHORD. Writes
``outputs/train/<split>/checkpoints.json``, which v2d-check-upload and v2d-evaluate-selected read.

Usage: v2d-write-checkpoints --split eval
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

from v2d_t3.cli.check_upload import selected_name
from v2d_t3.cli.options import configure_logging
from v2d_t3.config import CONFIG_DIR, SPLITS, ConfigError, load_episodes, load_paths
from v2d_t3.training.flashchord_client import FC_SUBDIR

logger = logging.getLogger(__name__)
RUN_NAME = re.compile(r"[A-Za-z0-9_]+")


def load_runs(path: Path, episodes: set[int]) -> dict[int, str]:
    """Return episode to run name; raise naming the file on any bad, unknown or repeated line."""
    runs: dict[int, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or not parts[0].isdigit() or not RUN_NAME.fullmatch(parts[1]):
            raise ConfigError(f"{path}:{number}: expected '<episode> <run name>', got {line!r}")
        episode = int(parts[0])
        if episode not in episodes:
            raise ConfigError(f"{path}:{number}: episode {episode} is not in the split")
        if episode in runs:
            raise ConfigError(f"{path}:{number}: episode {episode} is listed twice")
        runs[episode] = parts[1]
    missing = sorted(episodes - set(runs))
    if missing:
        raise ConfigError(f"{path}: no run for episodes {missing}")
    return runs


def checkpoint_mapping(runs: dict[int, str], study: Path) -> dict[str, str]:
    """Return episode to selected checkpoint path; raise if a run has no selection table."""
    mapping = {}
    for episode, name in sorted(runs.items()):
        chosen = selected_name(study / name)
        if chosen is None:
            raise FileNotFoundError(f"{study / name}: no selection table; train the run first")
        mapping[str(episode)] = str(study / name / chosen)
    return mapping


def main() -> int:
    """Write checkpoints.json for the split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=SPLITS, default="eval")
    args = parser.parse_args()
    configure_logging()
    paths = load_paths()
    episodes = {e.episode_index for e in load_episodes().select(args.split)}
    runs = load_runs(CONFIG_DIR / f"runs_{args.split}.txt", episodes)
    study = (paths.pipeline_root / FC_SUBDIR).resolve() / "runs" / "study"
    mapping = checkpoint_mapping(runs, study)
    out = paths.outputs_root / "train" / args.split / "checkpoints.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(mapping, indent=1) + "\n", encoding="utf-8")
    for episode, checkpoint in mapping.items():
        logger.info(f"{episode}: {checkpoint}")
    logger.info(f"wrote {len(mapping)} entries to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
