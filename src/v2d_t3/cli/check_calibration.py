"""Check whether the factory calibration describes the released frames as given or rotated.

Rectifies the stereo pair under both hypotheses on several public frames and measures the row
offset of feature matches, which is near zero for the right one. Also writes the undistorted
colour frame under both hypotheses for a visual straight-line check.

Usage: v2d-check-calibration --out outputs/validation/calibration
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from v2d_t3.config import load_paths, load_rig_config
from v2d_t3.depth.calib import (
    Camera,
    load_rig,
    row_alignment_px,
    stereo_rectify,
    summarise_alignment,
    undistort_maps,
)
from v2d_t3.reconstruction.prepare import CALIBRATION_FILE, read_frame, video_path

EPISODES = (0, 11, 18, 23, 41)
FRAMES = (0, 60, 120)
FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])


def check(
    root: Path, cameras: tuple[Camera, Camera, Camera], left_to_right: np.ndarray, out: Path
) -> dict:
    """Measure row alignment under one hypothesis and write its undistorted colour frame."""
    left, right, colour = cameras
    rect = stereo_rectify(left, right, left_to_right)
    rows = [
        row_alignment_px(
            rect,
            read_frame(video_path(root, "public", left.name, episode), frame),
            read_frame(video_path(root, "public", right.name, episode), frame),
        )
        for episode in EPISODES
        for frame in FRAMES
    ]
    map1, map2, new_k = undistort_maps(colour)
    image = read_frame(video_path(root, "public", colour.name, EPISODES[0]), 0)
    cv2.imwrite(str(out), cv2.remap(image, map1, map2, cv2.INTER_LINEAR))
    return {
        **summarise_alignment(rows),
        "undistorted_K": new_k.tolist(),
        "per_frame": [asdict(r) for r in rows],
    }


def main() -> int:
    """Compare both hypotheses and write calibration_check.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = load_paths().dataset_root
    rig = load_rig(root / CALIBRATION_FILE)
    given = (
        rig.cameras[rig.stereo_left],
        rig.cameras[rig.stereo_right],
        rig.cameras[load_rig_config().colour_camera],
    )
    rotated = tuple(camera.rotated_180() for camera in given)
    report = {
        "as_given": check(root, given, rig.left_to_right, args.out / "undistorted_as_given.jpg"),
        "rotated": check(
            root, rotated, FLIP @ rig.left_to_right @ FLIP, args.out / "undistorted_rotated.jpg"
        ),
    }
    text = json.dumps(report, indent=1)
    (args.out / "calibration_check.json").write_text(text, encoding="utf-8")
    print(json.dumps({k: v["median_abs_dy_px"] for k, v in report.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
