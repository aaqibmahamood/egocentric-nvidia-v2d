"""Prepare the pipeline's inputs for episodes; each step is idempotent.

Steps: ``inputs`` (undistorted video, frames, factory intrinsics, stereo depth; CPU), ``moge``
(the pipeline's MoGe container; GPU), ``fuse`` (metric depth for the pipeline; CPU),
``gravity`` (table-plane gravity; CPU), ``link`` (shared inputs into each object's folder).

Usage: v2d-prepare-episodes --split public --episodes 41 [--steps inputs,moge,fuse,gravity,link]
Environment: PIPELINE_PYTHON, the interpreter with the pipeline's packages.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from v2d_t3.cli.options import (
    add_episode_options,
    configure_logging,
    pipeline_python,
    selected_episodes,
)
from v2d_t3.config import load_episodes, load_paths, load_pipeline_config, load_rig_config
from v2d_t3.reconstruction.prepare import (
    fuse_depth,
    link_object,
    prepare_inputs,
    run_pipeline_moge,
    write_table_gravity,
)

logger = logging.getLogger(__name__)
STEPS = ("inputs", "moge", "fuse", "gravity", "link")


def main() -> int:
    """Run the chosen preparation steps for each chosen episode."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_episode_options(parser)
    parser.add_argument("--steps", default=",".join(STEPS))
    parser.add_argument("--dev", action="store_true", help="mount pipeline sources for MoGe")
    args = parser.parse_args()
    steps = set(args.steps.split(","))
    if steps - set(STEPS):
        parser.error(f"unknown steps {sorted(steps - set(STEPS))}")
    configure_logging()
    paths, rig_cfg, pipeline = load_paths(), load_rig_config(), load_pipeline_config()
    for ep in selected_episodes(args, load_episodes()):
        root = paths.recon_episode(ep.split, ep.episode_index)
        shared = root / "_shared"
        start = time.monotonic()
        if "inputs" in steps:
            summary = prepare_inputs(
                paths.dataset_root, ep.split, ep.episode_index, shared, rig_cfg
            )
            logger.info(f"episode {ep.episode_index} inputs: {summary}")
        if "moge" in steps:
            run_pipeline_moge(
                shared, paths.pipeline_root, pipeline_python(), pipeline.step_timeout_s, args.dev
            )
        if "fuse" in steps:
            logger.info(f"episode {ep.episode_index} fuse: {fuse_depth(shared, rig_cfg)}")
        if "gravity" in steps:
            gravity = write_table_gravity(shared, rig_cfg.table_gravity)
            logger.info(f"episode {ep.episode_index} gravity: {gravity}")
        if "link" in steps:
            for obj in ep.objects:
                link_object(shared, root / obj.name)
        logger.info(f"episode {ep.episode_index} done in {time.monotonic() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
