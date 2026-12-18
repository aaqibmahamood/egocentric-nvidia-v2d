"""Train one FlashSAC policy on a given reference and score every checkpoint.

Measures how tracking error falls with training steps for a variant of config/train.yaml, so
the per-episode budget rests on a measured curve. ``--set key=value`` changes one field
(``contact.reward`` for a nested one).
Writes ``runs/study/<name>/curve.csv`` under FlashCHORD and appends the best row with the
elapsed training and scoring time to ``outputs/study/summary.csv``.

Usage: v2d-run-recipe-study --name fc_40m [--reference <container parquet>]
       [--set contact.reward=contact_wrench_support]
The default reference is NVIDIA's shipped tissue-box sample.
Environment: FC_CONTAINER (default flash_chord-latest-gpu0).
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time

from v2d_t3.cli.options import configure_logging
from v2d_t3.config import load_paths
from v2d_t3.training.flashchord_client import (
    CONTAINER_WORKSPACE,
    FC_SUBDIR,
    METRIC_KEYS,
    TISSUE_BOX_REFERENCE,
    container_name,
    train_and_score,
)
from v2d_t3.training.train_config import (
    load_train_config,
    recipe_thresholds,
    scaled_thresholds,
    with_overrides,
)

logger = logging.getLogger(__name__)
SUMMARY_FIELDS = (
    "name",
    "sets",
    "elapsed_s",
    "checkpoint",
    "steps",
    *METRIC_KEYS,
    "mppe_mean_cm",
    "evaluations",
)


def main() -> int:
    """Run one study variant and record its best checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--reference", default=TISSUE_BOX_REFERENCE, help="parquet path inside the container"
    )
    parser.add_argument("--set", dest="sets", action="append", default=[])
    args = parser.parse_args()
    configure_logging()
    paths = load_paths()
    cfg = with_overrides(load_train_config(), args.sets)
    thresholds = scaled_thresholds(
        recipe_thresholds(paths.pipeline_root), cfg.total_environment_steps, cfg.world_count
    )
    start = time.monotonic()
    rows, ranked = train_and_score(
        container_name(),
        cfg,
        thresholds,
        args.reference,
        f"{CONTAINER_WORKSPACE}/runs/study/{args.name}",
        (paths.pipeline_root / FC_SUBDIR).resolve() / "runs/study" / args.name,
    )
    elapsed_s = round(time.monotonic() - start)
    best = min(ranked, key=lambda r: r["mppe_mean_cm"])
    summary = (paths.outputs_root / "study/summary.csv").resolve()
    summary.parent.mkdir(parents=True, exist_ok=True)
    new = not summary.exists()
    with summary.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(
            {"name": args.name, "sets": " ".join(args.sets), "elapsed_s": elapsed_s, **best}
        )
    for row in rows:
        logger.info(f"{args.name} {row['steps']}: {[row[k] for k in METRIC_KEYS]}")
    logger.info(f"{args.name}: {elapsed_s} s, best {best}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
