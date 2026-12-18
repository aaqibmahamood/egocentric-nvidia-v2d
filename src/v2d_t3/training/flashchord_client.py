"""Train and evaluate inside the running FlashCHORD container.

Paths ending in ``_c`` are container paths and ``_h`` host paths. Each command runs under
``timeout`` inside the container, so an overrun stops the process itself, not only the client.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shlex
from pathlib import Path
from typing import Any

from v2d_t3.process import run_logged
from v2d_t3.training.train_config import TrainConfig, hydra_overrides

CONTAINER_ASSETS = "/v2d/assets"
CONTAINER_WORKSPACE = "/workspace"
DEFAULT_CONTAINER = "flash_chord-latest-gpu0"
# NVIDIA's shipped egocentric reference for the floating Sharpa hand.
TISSUE_BOX_REFERENCE = (
    f"{CONTAINER_ASSETS}/human_motion_data/ego_recon/processed/sequence_id=tissue_box_simple/"
    "robot_name=sharpa_wave/77ed746eca2449aeb395e51151f26d3c-0.parquet"
)
FC_SUBDIR = Path("robotic_grounding/flash_chord")
METRIC_KEYS = (
    "mppe_cm",
    "add_auc",
    "chord_sr",
    "object_position_error_m",
    "object_orientation_error_deg",
)
KILL_AFTER_S = 60
# The host-side bound outlasts the in-container timeout so the container stops first.
CLIENT_MARGIN_S = 2 * KILL_AFTER_S


def docker_exec(
    container: str,
    command: list[str],
    log: Path,
    timeout_s: int,
    env: dict[str, str] | None = None,
) -> None:
    """Run ``command`` in the container workspace with extra ``env``, logging to ``log``."""
    inner = f"timeout --signal=INT --kill-after={KILL_AFTER_S} {timeout_s} {shlex.join(command)}"
    variables = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", **(env or {})}
    cmd = ["docker", "exec"]
    for key, value in variables.items():
        cmd += ["-e", f"{key}={value}"]
    cmd += ["-w", CONTAINER_WORKSPACE]
    run_logged([*cmd, container, "bash", "-lc", inner], log, timeout_s + CLIENT_MARGIN_S)


def container_name() -> str:
    """Return the FlashCHORD container to use (FC_CONTAINER)."""
    return os.environ.get("FC_CONTAINER", DEFAULT_CONTAINER)


def train(container: str, overrides: list[str], run_c: str, log: Path, timeout_s: int) -> None:
    """Run FlashSAC training with Hydra overrides, its offline metrics under ``run_c``."""
    env = {"WANDB_DIR": run_c, "WANDB_SILENT": "true"}
    command = ["python", "scripts/train_flash_sac.py", *overrides]
    docker_exec(container, command, log, timeout_s, env)


def _checkpoint_steps(path: Path) -> int:
    match = re.search(r"policy_(\d+)", path.name)
    if match is None:
        raise ValueError(f"{path}: not a policy checkpoint name")
    return int(match.group(1))


def evaluate_checkpoint(
    container: str, checkpoint_c: str, stem_c: str, log: Path, timeout_s: int
) -> None:
    """Score one checkpoint with the pinned evaluator into ``<stem_c>.json`` and ``.parquet``."""
    command = [
        "python",
        "scripts/evaluate_policy.py",
        f"evaluation.checkpoint={checkpoint_c}",
        "evaluation.world_count=1",
        "evaluation.reset_mode=explicit",
        f"evaluation.metrics_output={stem_c}.json",
        f"evaluation.object_trajectories_output={stem_c}.parquet",
        f"hydra.run.dir={stem_c}_hydra",
        "logging.mode=disabled",
    ]
    docker_exec(container, command, log, timeout_s)


def evaluate_all(
    container: str, run_dir_c: str, run_dir_h: Path, log: Path, timeout_s: int
) -> list[dict[str, Any]]:
    """Score every saved checkpoint with the pinned evaluator; one row per checkpoint."""
    rows = []
    for ckpt in sorted(run_dir_h.rglob("policy_*.safetensors"), key=_checkpoint_steps):
        checkpoint_c = f"{run_dir_c}/{ckpt.relative_to(run_dir_h)}"
        evaluate_checkpoint(
            container, checkpoint_c, f"{run_dir_c}/eval/{ckpt.stem}", log, timeout_s
        )
        report_path = run_dir_h / "eval" / f"{ckpt.stem}.json"
        metrics = json.loads(report_path.read_text(encoding="utf-8"))["metrics"]
        rows.append(
            {
                "checkpoint": str(ckpt),
                "steps": _checkpoint_steps(ckpt),
                **{key: metrics[key] for key in METRIC_KEYS},
            }
        )
    return rows


def repeat_scores(
    container: str, cfg: TrainConfig, rows: list[dict[str, Any]], run_c: str, run_h: Path
) -> list[dict[str, Any]]:
    """Evaluate the best ``top_k`` rows ``repeats`` more times; return them with mean MPPE."""
    log = run_h / "train.log"
    ranked = []
    for row in sorted(rows, key=lambda r: r["mppe_cm"])[: cfg.selection.top_k]:
        ckpt = Path(row["checkpoint"])
        mppe = [row["mppe_cm"]]
        for repeat in range(cfg.selection.repeats):
            stem = f"eval/{ckpt.stem}_repeat{repeat}"
            checkpoint_c = f"{run_c}/{ckpt.relative_to(run_h)}"
            evaluate_checkpoint(
                container, checkpoint_c, f"{run_c}/{stem}", log, cfg.evaluate_timeout_s
            )
            report = json.loads((run_h / f"{stem}.json").read_text(encoding="utf-8"))
            mppe.append(report["metrics"]["mppe_cm"])
        ranked.append({**row, "mppe_mean_cm": sum(mppe) / len(mppe), "evaluations": len(mppe)})
    return ranked


def train_and_score(
    container: str,
    cfg: TrainConfig,
    thresholds: list[int],
    parquet_c: str,
    run_c: str,
    run_h: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Train if needed, score every checkpoint, then re-evaluate the best few; return both.

    Every checkpoint's row goes to curve.csv and the re-evaluated rows to selection.csv.
    """
    run_h.mkdir(parents=True, exist_ok=True)
    log = run_h / "train.log"
    if not any(run_h.rglob(f"policy_{thresholds[-1]}.safetensors")):
        overrides = hydra_overrides(cfg, thresholds, parquet_c, run_c)
        train(container, overrides, run_c, log, cfg.train_timeout_s)
    rows = evaluate_all(container, run_c, run_h, log, cfg.evaluate_timeout_s)
    write_rows(run_h / "curve.csv", rows)
    ranked = repeat_scores(container, cfg, rows, run_c, run_h)
    write_rows(run_h / "selection.csv", ranked, ["mppe_mean_cm", "evaluations"])
    return rows, ranked


def write_rows(path: Path, rows: list[dict[str, Any]], extra: tuple | list = ()) -> None:
    """Write checkpoint rows as CSV, with any ``extra`` columns after the metrics."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["checkpoint", "steps", *METRIC_KEYS, *extra])
        writer.writeheader()
        writer.writerows(rows)
