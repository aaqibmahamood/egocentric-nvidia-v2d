"""Check that every selected checkpoint is the one the selection rule chose, on current assets.

Reads ``outputs/train/<split>/checkpoints.json``. For each entry: the checkpoint exists, it is the
lowest mean-MPPE row of its run's selection table, the run's saved reference and URDFs equal the
current assets and no mesh of the episode is newer than the run's first checkpoint. Every episode
of the split must have an entry. A run's first selection is the one that counts, so
``selection_first_pass.csv`` wins over ``selection.csv``.

Usage: v2d-check-upload --split eval
"""

from __future__ import annotations

import argparse
import csv
import filecmp
import json
import logging
import sys
from pathlib import Path

from v2d_t3.cli.evaluate_selected import missing_episodes
from v2d_t3.cli.options import configure_logging
from v2d_t3.config import SPLITS, Episode, load_episodes, load_paths
from v2d_t3.conventions import episode_id

logger = logging.getLogger(__name__)
PROCESSED = "ground/assets/human_motion_data/ego_recon/processed"
SELECTION_TABLES = ("selection_first_pass.csv", "selection.csv")


def selected_name(run: Path) -> str | None:
    """Return the file name of the run's lowest mean-MPPE checkpoint, or None without a table."""
    table = next((run / n for n in SELECTION_TABLES if (run / n).exists()), None)
    if table is None:
        return None
    with table.open(encoding="utf-8", newline="") as handle:
        best = min(csv.DictReader(handle), key=lambda row: float(row["mppe_mean_cm"]))
    return Path(best["checkpoint"]).name


def _selection_problems(checkpoint: Path) -> list[str]:
    """Return why the checkpoint is not its run's selection, if it is not."""
    chosen = selected_name(checkpoint.parent)
    if chosen is None:
        return ["no selection table"]
    return [] if chosen == checkpoint.name else [f"not the selection minimum ({chosen})"]


def _asset_problems(checkpoint: Path, index: int, processed: Path) -> list[str]:
    """Return why the run's reference or meshes no longer match the current assets."""
    problems = []
    name = episode_id(index)
    current = processed / f"sequence_id={name}" / "robot_name=sharpa_wave" / f"{name}-0.parquet"
    saved = checkpoint.parent / "reference.parquet"
    if not saved.exists():
        problems.append("no saved reference")
    elif not filecmp.cmp(saved, current, shallow=False):
        problems.append("reference differs from assets")
    policies = list(checkpoint.parent.glob("policy_*.safetensors"))
    if policies:
        start = min(p.stat().st_mtime for p in policies)
        newer = [m for m in processed.glob(f"ep{index:06d}_*.obj") if m.stat().st_mtime > start]
        if newer:
            problems.append(f"{len(newer)} meshes newer than training")
    return problems


def _urdf_problems(checkpoint: Path, index: int, processed: Path) -> list[str]:
    """Return why the run's saved URDFs are missing or differ from the current assets."""
    saved = sorted(checkpoint.parent.glob(f"ep{index:06d}_*_rigid.urdf"))
    if not saved:
        return ["no saved urdf"]
    return [
        f"{urdf.name} differs from assets"
        for urdf in saved
        if not (processed / urdf.name).exists()
        or not filecmp.cmp(urdf, processed / urdf.name, shallow=False)
    ]


def entry_problems(checkpoint: Path, index: int, processed: Path) -> list[str]:
    """Return every reason this episode's checkpoint must not be evaluated for upload."""
    if not checkpoint.exists():
        return ["checkpoint missing"]
    return (
        _selection_problems(checkpoint)
        + _asset_problems(checkpoint, index, processed)
        + _urdf_problems(checkpoint, index, processed)
    )


def mapping_problems(mapping: dict[str, str], episodes: list[Episode]) -> list[str]:
    """Return the split's episodes without an entry and the entries that are not in the split."""
    problems = [f"no entry for episode {i}" for i in missing_episodes(mapping, episodes)]
    known = {str(e.episode_index) for e in episodes}
    return problems + [
        f"entry {e} is not an episode of the split" for e in sorted(set(mapping) - known, key=int)
    ]


def main() -> int:
    """Check every entry of the split's checkpoint mapping; exit 1 on any problem."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=SPLITS, default="eval")
    args = parser.parse_args()
    configure_logging()
    outputs = load_paths().outputs_root
    selected = outputs / "train" / args.split / "checkpoints.json"
    mapping = json.loads(selected.read_text(encoding="utf-8"))
    problems = mapping_problems(mapping, load_episodes().select(args.split))
    for problem in problems:
        logger.error(problem)
    failures = len(problems)
    for episode in sorted(mapping, key=int):
        problems = entry_problems(Path(mapping[episode]), int(episode), outputs / PROCESSED)
        failures += bool(problems)
        logger.info(f"{episode}: {'; '.join(problems) if problems else 'ok'}")
    logger.info(f"{len(mapping)} entries, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
