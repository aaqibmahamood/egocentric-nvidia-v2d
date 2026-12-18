"""Collect the submitted meshes: the exact object meshes the simulator loaded.

For every episode of the split, copy each body's mesh named in the merged reference to
``<out>/episode_XXXXXX/<object_name>.obj``. Using the simulator's own file keeps the submitted
mesh and the rollout poses in one body frame, which the scorer relies on.

Usage: v2d-collect-meshes --split eval --out outputs/submission/eval/meshes
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq
import trimesh

from v2d_t3.cli.options import configure_logging
from v2d_t3.config import SPLITS, load_episodes, load_paths
from v2d_t3.conventions import episode_id
from v2d_t3.grounding.merge import PROCESSED
from v2d_t3.training.flashchord_client import CONTAINER_ASSETS

logger = logging.getLogger(__name__)


def host_path(container_path: str, assets: Path) -> Path:
    """Map a path under the container's assets root to the host's assets folder."""
    prefix = f"{CONTAINER_ASSETS}/"
    if not container_path.startswith(prefix):
        raise ValueError(f"mesh path {container_path} is not under {prefix}")
    return assets / container_path[len(prefix) :]


def main() -> int:
    """Copy every body mesh of the split's merged references."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=SPLITS, default="eval")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure_logging()
    paths = load_paths()
    assets = paths.ground_assets().resolve()
    for ep in load_episodes().select(args.split):
        sequence = episode_id(ep.episode_index)
        partition = assets / PROCESSED / f"sequence_id={sequence}" / "robot_name=sharpa_wave"
        parquet = next(partition.glob("*.parquet"), None)
        if parquet is None:
            raise FileNotFoundError(f"{partition}: no merged reference; run v2d-ground-episodes")
        row = pq.read_table(parquet).to_pylist()[0]
        target = args.out / sequence
        target.mkdir(parents=True, exist_ok=True)
        for obj, mesh_path in zip(ep.objects, row["object_mesh_paths"], strict=True):
            source = host_path(mesh_path, assets)
            mesh = trimesh.load(source, force="mesh")
            if len(mesh.faces) == 0:
                raise ValueError(f"{sequence} {obj.name}: empty mesh {source}")
            shutil.copy2(source, target / f"{obj.name}.obj")
            logger.info(f"{sequence} {obj.name}: {len(mesh.vertices)} vertices")
    return 0


if __name__ == "__main__":
    sys.exit(main())
