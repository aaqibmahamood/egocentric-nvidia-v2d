"""Command-line options and logging shared by the commands."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from v2d_t3.config import SPLITS, Episode, EpisodesConfig, ObjectSpec, Paths

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def add_episode_options(parser: argparse.ArgumentParser) -> None:
    """Add --split and --episodes."""
    parser.add_argument("--split", choices=SPLITS, default="eval")
    parser.add_argument(
        "--episodes", type=int, nargs="*", default=None, help="default: every episode of the split"
    )


def object_episode_parser(doc: str) -> argparse.ArgumentParser:
    """Return a parser with --split, --episodes and --objects, described by doc's first line."""
    parser = argparse.ArgumentParser(description=doc.splitlines()[0])
    add_episode_options(parser)
    parser.add_argument("--objects", nargs="*", default=None, help="limit to these objects")
    return parser


def selected_objects(
    args: argparse.Namespace, episodes: EpisodesConfig, paths: Paths
) -> Iterator[tuple[Episode, ObjectSpec, Path]]:
    """Yield (episode, object, object folder) for --split, --episodes and --objects."""
    for ep in selected_episodes(args, episodes):
        root = paths.recon_episode(ep.split, ep.episode_index)
        for obj in ep.objects:
            if not args.objects or obj.name in args.objects:
                yield ep, obj, root / obj.name


def add_report_options(parser: argparse.ArgumentParser) -> None:
    """Add --out (JSON report path) and --episodes (public episodes) for measurement tools."""
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="*", default=None)


def write_report(path: Path, payload: dict[str, Any], summary: dict[str, Any]) -> None:
    """Write a measurement report as JSON and print its summary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def selected_episodes(args: argparse.Namespace, episodes: EpisodesConfig) -> list[Episode]:
    """Return the episodes chosen by --split and --episodes."""
    return episodes.select(args.split, args.episodes)


def configure_logging() -> None:
    """Log progress at INFO to stderr."""
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)


def required_env(name: str, meaning: str) -> str:
    """Return an environment variable, failing with what it must hold when unset."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"set {name}: {meaning}")
    return value


def pipeline_python() -> str:
    """Return the interpreter that has the pipeline's packages (PIPELINE_PYTHON)."""
    return os.environ.get("PIPELINE_PYTHON", "python3")
