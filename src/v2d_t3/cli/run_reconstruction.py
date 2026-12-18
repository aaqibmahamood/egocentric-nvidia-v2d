"""Run the pipeline's egocentric reconstruction for every object of the chosen episodes.

Needs ``v2d-prepare-episodes`` first. Objects after the first link the first object's
``slam_poses/`` so an episode is reconstructed in one world. A configured box, or a left or
right pick among same-prompt detections, is written as ``dino_detections.json``, which the
pipeline uses in place of its own detection.

Usage: v2d-run-reconstruction --split public --episodes 41
Environment: PIPELINE_PYTHON; DEV=1 mounts pipeline sources into the containers.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from v2d_t3.cli.options import (
    configure_logging,
    object_episode_parser,
    pipeline_python,
    selected_episodes,
)
from v2d_t3.config import (
    ObjectSpec,
    PipelineConfig,
    load_episodes,
    load_paths,
    load_pipeline_config,
)
from v2d_t3.process import CommandError, run_logged
from v2d_t3.reconstruction.prepare import hardlink_tree, link_object

logger = logging.getLogger(__name__)
DETECTIONS = "dino_detections.json"
SHARED_WITH_FIRST = ("slam_poses", "slam_trajectory.txt")
# A detection covering this much of another one's area contains it.
CONTAINED_FRACTION = 0.9


@dataclass(frozen=True)
class Runner:
    """What every reconstruction call needs besides the object."""

    pipeline_root: Path
    python: str
    config: PipelineConfig
    dev: bool


def _box_iou(a: dict[str, float], b: dict[str, float]) -> float:
    width = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
    height = max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
    inter = width * height
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def _box_area(box: dict[str, float]) -> float:
    return (box["x1"] - box["x0"]) * (box["y1"] - box["y0"])


def _box_centre_x(detection: dict) -> float:
    return (detection["box"]["x0"] + detection["box"]["x1"]) / 2


def detect_all(runner: Runner, object_dir: Path, obj: ObjectSpec) -> list[dict]:
    """Run the detector for the prompt on the reference frame once; return every detection."""
    recon = runner.pipeline_root / "reconstruction"
    found = object_dir / "dino_all.json"
    if not found.exists():
        frame = object_dir / "frames" / f"{obj.reference_frame:06d}.png"
        cmd = [runner.python, "-m", "v2d.grounding_dino.docker.run_image_to_object_bboxes"]
        cmd += ["--image_path", str(frame.resolve()), "--output_path", str(found.resolve())]
        cmd += ["--prompt", obj.prompt]
        cmd += ["--model_dir", str((recon / "data/weights/grounding_dino").resolve())]
        run_logged(cmd, object_dir / "detection.log", runner.config.step_timeout_s, cwd=recon)
    return json.loads(found.read_text(encoding="utf-8"))


def _contains(outer: dict[str, float], inner: dict[str, float]) -> bool:
    """Return whether ``outer`` covers at least CONTAINED_FRACTION of ``inner``'s area."""
    width = max(0.0, min(outer["x1"], inner["x1"]) - max(outer["x0"], inner["x0"]))
    height = max(0.0, min(outer["y1"], inner["y1"]) - max(outer["y0"], inner["y0"]))
    return width * height >= CONTAINED_FRACTION * _box_area(inner)


def pick_instance(detections: list[dict], side: str, max_iou: float) -> dict:
    """Return the leftmost or rightmost of the two most confident distinct instances.

    A box that encloses two or more other detections is the group they form (a table under two
    boards), not an instance, and is dropped before picking.
    """
    groups = [
        det
        for det in detections
        if sum(_contains(det["box"], o["box"]) for o in detections if o is not det) >= 2
    ]
    distinct: list[dict] = []
    for det in sorted(detections, key=lambda d: -d["confidence"]):
        if det in groups:
            continue
        if all(_box_iou(det["box"], d["box"]) < max_iou for d in distinct):
            distinct.append(det)
    if len(distinct) < 2:
        raise RuntimeError(f"need two distinct instances, got {len(distinct)}")
    pair = distinct[:2]
    return min(pair, key=_box_centre_x) if side == "left" else max(pair, key=_box_centre_x)


def pick_detection(runner: Runner, object_dir: Path, obj: ObjectSpec) -> None:
    """Detect every box for the prompt and write the leftmost or rightmost instance."""
    try:
        chosen = pick_instance(
            detect_all(runner, object_dir, obj), obj.pick, runner.config.distinct_box_max_iou
        )
    except RuntimeError as error:
        raise RuntimeError(f"{object_dir}: '{obj.prompt}': {error}") from error
    (object_dir / DETECTIONS).write_text(json.dumps([chosen], indent=2), encoding="utf-8")


def write_box(object_dir: Path, obj: ObjectSpec) -> None:
    """Write the configured box as the object's only detection."""
    x0, y0, x1, y1 = obj.box_xyxy
    detection = {"box": {"x0": x0, "y0": y0, "x1": x1, "y1": y1}, "label": obj.prompt}
    detection["confidence"] = 1.0
    (object_dir / DETECTIONS).write_text(json.dumps([detection], indent=2), encoding="utf-8")


def share_first_world(object_dir: Path, first_dir: Path) -> None:
    """Hard-link the first object's SLAM outputs so both objects share one world."""
    for name in SHARED_WITH_FIRST:
        if (first_dir / name).exists():
            hardlink_tree(first_dir / name, object_dir / name)


def reconstruct_object(runner: Runner, video: Path, object_dir: Path, obj: ObjectSpec) -> None:
    """Run the pipeline's egocentric reconstruction for one object."""
    cfg = runner.config
    cmd = [runner.python, "modules/v2d_pipelines/run_ego_reconstruction.py"]
    cmd += ["--video", str(video.resolve()), "--object_prompt", obj.prompt]
    cmd += [
        "--output_dir",
        str(object_dir.resolve()),
        "--reference_frame",
        str(obj.reference_frame),
    ]
    cmd += ["--undistort", "--hand_tracking", cfg.hand_tracking, "--run_droid_slam"]
    cmd += ["--run_gravity_alignment", "--export_threejs_result", "--seed", str(cfg.seed)]
    cmd += ["--interp_max_gap_frames", str(cfg.interp_max_gap_frames)]
    if runner.dev:
        cmd.append("--dev")
    recon = runner.pipeline_root / "reconstruction"
    log = object_dir / "reconstruction.log"
    run_logged(cmd, log, cfg.reconstruction_timeout_s, cwd=recon)


class MissingWorldError(RuntimeError):
    """A later object's episode has no SLAM world from its first object to share."""


def shared_world(root: Path, objects: tuple[ObjectSpec, ...], position: int) -> Path | None:
    """Return the first object's folder whose SLAM world the object at ``position`` shares.

    The first object makes the world. A later one must join it: reconstructed in a world of its
    own, its poses would not line up with the first object's, so it is refused instead.
    """
    if position == 0:
        return None
    first_dir = root / objects[0].name
    if not (first_dir / SHARED_WITH_FIRST[0]).exists():
        raise MissingWorldError(f"{first_dir}: no {SHARED_WITH_FIRST[0]} to share")
    return first_dir


def prepare_object(runner: Runner, root: Path, obj: ObjectSpec, first_dir: Path | None) -> Path:
    """Link inputs, share the first object's world and write any forced detection."""
    object_dir = root / obj.name
    link_object(root / "_shared", object_dir)
    if first_dir is not None:
        share_first_world(object_dir, first_dir)
    if not (object_dir / DETECTIONS).exists():
        if obj.pick is not None:
            pick_detection(runner, object_dir, obj)
        elif obj.box_xyxy is not None:
            write_box(object_dir, obj)
    return object_dir


def main() -> int:
    """Reconstruct every object of the chosen episodes; exit 1 if any object failed."""
    args = object_episode_parser(__doc__).parse_args()
    configure_logging()
    paths = load_paths()
    runner = Runner(
        paths.pipeline_root,
        pipeline_python(),
        load_pipeline_config(),
        os.environ.get("DEV") == "1",
    )
    failures = []
    for ep in selected_episodes(args, load_episodes()):
        root = paths.recon_episode(ep.split, ep.episode_index)
        video = root / "_shared/anycalib/undistorted.mp4"
        if not video.exists():
            raise FileNotFoundError(f"{video} missing; run v2d-prepare-episodes first")
        for position, obj in enumerate(ep.objects):
            if args.objects and obj.name not in args.objects:
                continue
            try:
                first_dir = shared_world(root, ep.objects, position)
            except MissingWorldError as error:
                logger.error(f"episode {ep.episode_index} {obj.name}: {error}")
                failures.append(f"{ep.episode_index}/{obj.name}")
                continue
            object_dir = prepare_object(runner, root, obj, first_dir)
            start = time.monotonic()
            try:
                reconstruct_object(runner, video, object_dir, obj)
            except CommandError as error:
                logger.error(f"episode {ep.episode_index} {obj.name}: {error}")
                failures.append(f"{ep.episode_index}/{obj.name}")
                continue
            took = time.monotonic() - start
            logger.info(f"episode {ep.episode_index} {obj.name}: done in {took:.0f} s")
    if failures:
        logger.error(f"failed objects: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
