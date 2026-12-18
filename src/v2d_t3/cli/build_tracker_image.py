"""Build the pipeline's FoundationPose image with the depth-triggered tracking recovery.

The image as built from the pinned pipeline is kept as ``v2d_foundation_pose:pinned``; its
tracker source must equal the pinned checkout's, or the build stops. The patched tracker
(``v2d_t3.reconstruction.tracker_recovery``, settings from ``tracker_recovery`` in
config/pipeline.yaml) is layered on top and tagged ``latest``, the tag every pipeline step runs.
``--restore`` puts the unpatched image back on ``latest``.

Usage: v2d-build-tracker-image [--restore]
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

from v2d_t3.cli.options import configure_logging
from v2d_t3.config import load_paths, load_pipeline_config
from v2d_t3.process import CommandError
from v2d_t3.reconstruction.tracker_recovery import patch_tracker

logger = logging.getLogger(__name__)
IMAGE = "v2d_foundation_pose"
TRACKER_IN_IMAGE = "/workspace/v2d_foundation_pose/lib/foundation_pose_tracker.py"
TRACKER_IN_PIPELINE = "reconstruction/modules/v2d_foundation_pose/lib/foundation_pose_tracker.py"
DOCKER_TIMEOUT_S = 600


def docker(args: list[str], timeout_s: float = DOCKER_TIMEOUT_S) -> str:
    """Run one docker command and return its stdout; raise CommandError on failure."""
    try:
        done = subprocess.run(
            ["docker", *args], capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except subprocess.TimeoutExpired as error:
        raise CommandError(f"docker {args[0]} timed out after {timeout_s} s") from error
    if done.returncode != 0:
        raise CommandError(f"docker {' '.join(args[:3])} failed: {done.stderr.strip()[-400:]}")
    return done.stdout


def image_tracker(tag: str) -> str:
    """Return the tracker source inside ``IMAGE:tag``."""
    return docker(["run", "--rm", "--entrypoint", "cat", f"{IMAGE}:{tag}", TRACKER_IN_IMAGE])


def ensure_pinned(pinned_source: str) -> None:
    """Tag the unpatched image as ``pinned`` once, after checking it carries the pinned tracker."""
    tags = docker(["images", IMAGE, "--format", "{{.Tag}}"]).split()
    if "pinned" not in tags:
        if image_tracker("latest") != pinned_source:
            raise CommandError(f"{IMAGE}:latest is not the pinned build; rebuild it first")
        docker(["tag", f"{IMAGE}:latest", f"{IMAGE}:pinned"])
    if image_tracker("pinned") != pinned_source:
        raise CommandError(f"{IMAGE}:pinned differs from the pinned checkout's tracker")


def main() -> int:
    """Build (or restore) the tracker image."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--restore", action="store_true", help="put the unpatched image back")
    args = parser.parse_args()
    configure_logging()
    paths, cfg = load_paths(), load_pipeline_config()
    pinned_source = (paths.pipeline_root / TRACKER_IN_PIPELINE).read_text(encoding="utf-8")
    ensure_pinned(pinned_source)
    if args.restore:
        docker(["tag", f"{IMAGE}:pinned", f"{IMAGE}:latest"])
        logger.info(f"{IMAGE}:latest restored to the pinned build")
        return 0
    patched = patch_tracker(pinned_source, cfg.tracker_recovery)
    with tempfile.TemporaryDirectory() as context:
        Path(context, "foundation_pose_tracker.py").write_text(patched, encoding="utf-8")
        dockerfile = f"FROM {IMAGE}:pinned\nCOPY foundation_pose_tracker.py {TRACKER_IN_IMAGE}\n"
        Path(context, "Dockerfile").write_text(dockerfile, encoding="utf-8")
        docker(["build", "-q", "-t", f"{IMAGE}:latest", context])
    if image_tracker("latest") != patched:
        raise CommandError(f"{IMAGE}:latest does not carry the patched tracker")
    logger.info(f"{IMAGE}:latest carries the depth-triggered recovery {cfg.tracker_recovery}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
