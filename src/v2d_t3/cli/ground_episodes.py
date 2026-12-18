"""Load, retarget and merge each episode into one FlashCHORD reference.

Per object, under its own sequence id ``ep<N>_<object>``: copy ``result_final/`` as the bundle,
run the task-library loader on the host (MANO forward kinematics, world kept as reconstructed),
then retarget to the floating Sharpa hand (options from config/pipeline.yaml) and generate rigid
URDFs in the Robotic Grounding container. ``v2d_t3.grounding.merge`` then writes the multi-body
reference and the table support under the FlashCHORD assets root.

Usage: v2d-ground-episodes --split public --episodes 41
Environment: PIPELINE_PYTHON; MANO_DIR (holds models/MANO_{LEFT,RIGHT}.pkl);
RG_IMAGE_VERSION (default latest); GPU (default 0).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from v2d_t3.cli.options import (
    add_episode_options,
    configure_logging,
    pipeline_python,
    required_env,
    selected_episodes,
)
from v2d_t3.config import Paths, PipelineConfig, load_episodes, load_paths, load_pipeline_config
from v2d_t3.conventions import episode_id
from v2d_t3.grounding.merge import ObjectInput, Placement, merge_episode
from v2d_t3.grounding.object_physics import (
    centre_of_mass,
    solid_mass,
    write_centre_of_mass,
    write_mass,
)
from v2d_t3.process import run_logged

logger = logging.getLogger(__name__)
CONTAINER_RUN = "/workspace/e2e"
CONTAINER_WORKDIR = "/workspace/video_to_data/robotic_grounding"
# The loader records object mesh paths under its own container mount; the retarget container
# sees the same files under the run folder.
LOADER_MOTION_DATA = "/data/human_motion_data"
MESH_PATHS = "object_mesh_paths"


@dataclass(frozen=True)
class Grounding:
    """Locations and settings shared by every object's grounding run."""

    paths: Paths
    mano_dir: Path
    image_version: str
    gpu: str
    timeout_s: int
    retarget_flags: tuple[str, ...]
    solid_density_kg_m3: dict[str, float]

    @property
    def run_data(self) -> Path:
        """Return the host folder mounted as the container's run data."""
        return (self.paths.outputs_root / "ground").resolve()

    def in_container(self, command: list[str], log: Path) -> None:
        """Run a command in the Robotic Grounding container's workspace."""
        rg_root = self.paths.pipeline_root.resolve() / "robotic_grounding"
        prefix = [str(rg_root / "workflow/run.sh"), "e2e-run", self.image_version, self.gpu]
        prefix += ["--run-data", str(self.run_data), "--mano-dir", str(self.mano_dir)]
        prefix += ["--workdir", CONTAINER_WORKDIR, "--recreate-on-mount-change", "--"]
        run_logged(prefix + command, log, self.timeout_s, cwd=rg_root)


def retarget_flags(cfg: PipelineConfig) -> tuple[str, ...]:
    """Return the retarget script's options switched on in config/pipeline.yaml."""
    chosen = {
        "--smooth_reference": cfg.retarget_smooth_reference,
        "--surface_project": cfg.retarget_surface_project,
    }
    return tuple(flag for flag, on in chosen.items() if on)


def load_on_host(grounding: Grounding, run_dir: Path, sequence: str) -> None:
    """Run the task-library loader on the bundle, keeping the reconstructed world."""
    cmd = [pipeline_python(), "-m", "v2d.task_library_loader.docker.run_loader"]
    cmd += [
        "--dataset",
        "ego_recon",
        "--output_dir",
        str(run_dir / "intermediate/ego_recon/loaded"),
    ]
    cmd += ["--mano_model_dir", str(grounding.mano_dir)]
    cmd += ["--human_motion_data_dir", str(run_dir / "human_motion_data")]
    cmd += ["--dataset_root", str(run_dir / "bundle"), "--result_subpath", "."]
    cmd += ["--no_ground_align", "--sequence_name", sequence, "--object_name", sequence]
    cmd += ["--sequence_id", sequence, "--save"]
    recon = grounding.paths.pipeline_root.resolve() / "reconstruction"
    run_logged(cmd, run_dir / "ground.log", grounding.timeout_s, cwd=recon)


def map_mesh_paths(loaded: Path, run_c: str) -> int:
    """Rewrite the loader's mesh paths to the retarget container's view; return the count."""
    count = 0
    for parquet in loaded.glob("sequence_id=*/robot_name=*/*.parquet"):
        table = pq.read_table(parquet)
        rows = table.column(MESH_PATHS).to_pylist()
        mapped = [
            [p.replace(LOADER_MOTION_DATA, f"{run_c}/human_motion_data", 1) for p in paths]
            for paths in rows
        ]
        count += sum(a != b for a, b in zip(rows, mapped, strict=True))
        index = table.schema.get_field_index(MESH_PATHS)
        column = pa.array(mapped, type=table.schema.field(MESH_PATHS).type)
        pq.write_table(table.set_column(index, MESH_PATHS, column), parquet)
    return count


def retarget_in_container(grounding: Grounding, run_dir: Path, run_c: str, sequence: str) -> None:
    """Retarget to the floating Sharpa hand and generate the object's rigid URDF."""
    env = ["env", f"HUMAN_MOTION_DATA_DIR={run_c}/human_motion_data"]
    env += [f"ROBOTIC_GROUNDING_INTERMEDIATE_DIR={run_c}/intermediate"]
    retarget = ["python", "scripts/retarget/ego_recon_to_sharpa.py"]
    retarget += ["--input_dir", f"{run_c}/intermediate/ego_recon/loaded"]
    retarget += ["--output_dir", f"{run_c}/human_motion_data/ego_recon/processed"]
    retarget += ["--sequence_id", sequence, "--save", *grounding.retarget_flags]
    log = run_dir / "ground.log"
    grounding.in_container(env + retarget, log)
    grounding.in_container(
        env + ["python", "scripts/generate_rigid_urdfs.py", "--dataset", "ego_recon"], log
    )


def ground_object(grounding: Grounding, split: str, index: int, name: str) -> ObjectInput:
    """Ground one object of an episode and return its merge input."""
    sequence = f"ep{index:06d}_{name}"
    run_dir = grounding.run_data / split / episode_id(index) / name
    bundle = run_dir / "bundle"
    # Every file here is derived from result_final; the loader refuses a mesh asset left by an
    # earlier grounding of a different mesh, so each grounding starts from an empty folder.
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    shutil.copytree(
        grounding.paths.recon_episode(split, index).resolve() / name / "result_final", bundle
    )
    processed = run_dir / "human_motion_data/ego_recon/processed"
    for folder in (run_dir / "intermediate/ego_recon/loaded", processed):
        folder.mkdir(parents=True, exist_ok=True)
    load_on_host(grounding, run_dir, sequence)
    run_c = f"{CONTAINER_RUN}/{split}/{episode_id(index)}/{name}"
    map_mesh_paths(run_dir / "intermediate/ego_recon/loaded", run_c)
    retarget_in_container(grounding, run_dir, run_c, sequence)
    density = grounding.solid_density_kg_m3.get(name)
    if density is not None:
        mass_kg = solid_mass(processed / f"{sequence}_visual.stl", density)
        write_mass(processed / f"{sequence}_rigid.urdf", mass_kg)
        logger.info(f"{sequence}: solid mass {mass_kg:.4f} kg at {density} kg/m3")
    centre = centre_of_mass(processed / f"{sequence}_visual.stl", solid=density is not None)
    write_centre_of_mass(processed / f"{sequence}_rigid.urdf", centre)
    logger.info(f"{sequence}: centre of mass at {np.round(centre, 4).tolist()} m")
    partition = processed / f"sequence_id={sequence}" / "robot_name=sharpa_wave"
    parquet = next(partition.glob("*.parquet"), None)
    if parquet is None:
        raise FileNotFoundError(f"{partition}: retargeting wrote no parquet")
    return ObjectInput(name, parquet, bundle / "result.npz", processed, sequence)


def main() -> int:
    """Ground every chosen episode and write its merged reference."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_episode_options(parser)
    args = parser.parse_args()
    configure_logging()
    paths = load_paths()
    pipeline = load_pipeline_config()
    grounding = Grounding(
        paths=paths,
        mano_dir=Path(required_env("MANO_DIR", "folder holding models/MANO_*.pkl")).resolve(),
        image_version=os.environ.get("RG_IMAGE_VERSION", "latest"),
        gpu=os.environ.get("GPU", "0"),
        timeout_s=pipeline.step_timeout_s,
        retarget_flags=retarget_flags(pipeline),
        solid_density_kg_m3=pipeline.solid_density_kg_m3,
    )
    for ep in selected_episodes(args, load_episodes()):
        inputs = [ground_object(grounding, ep.split, ep.episode_index, o.name) for o in ep.objects]
        sequence_id = episode_id(ep.episode_index)
        summary = merge_episode(
            inputs,
            sequence_id,
            paths.ground_assets().resolve(),
            placement=Placement(
                pipeline.hand_lift, pipeline.hand_align, pipeline.table_top_m, pipeline.hand_attach
            ),
        )
        out = grounding.run_data / ep.split / sequence_id / "merge.json"
        out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        logger.info(f"episode {ep.episode_index}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
