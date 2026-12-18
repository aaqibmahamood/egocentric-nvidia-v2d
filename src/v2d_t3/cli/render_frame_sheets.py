"""Render one contact sheet per episode: every Nth colour frame labelled with its index.

Usage: v2d-render-frame-sheets --out outputs/sheets [--every 20]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from v2d_t3.cli.options import configure_logging
from v2d_t3.config import load_episodes, load_paths, load_rig_config
from v2d_t3.reconstruction.prepare import video_path

logger = logging.getLogger(__name__)
TILE_WIDTH_PX = 384
COLUMNS = 6
JPEG_QUALITY = 80
LABEL_ORIGIN = (8, 30)
LABEL_COLOUR_BGR = (0, 255, 255)


def sheet(video: Path, every: int) -> np.ndarray:
    """Tile every ``every``-th frame of a video into one labelled image."""
    capture = cv2.VideoCapture(str(video))
    tiles, index = [], 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if index % every == 0:
                height = int(TILE_WIDTH_PX * image.shape[0] / image.shape[1])
                tile = cv2.resize(image, (TILE_WIDTH_PX, height))
                cv2.putText(
                    tile,
                    str(index),
                    LABEL_ORIGIN,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    LABEL_COLOUR_BGR,
                    2,
                )
                tiles.append(tile)
            index += 1
    finally:
        capture.release()
    if not tiles:
        raise RuntimeError(f"no frames read from {video}")
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % COLUMNS)
    rows = [np.hstack(tiles[i : i + COLUMNS]) for i in range(0, len(tiles), COLUMNS)]
    return np.vstack(rows)


def main() -> int:
    """Render sheets for every public and scored episode."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=20)
    args = parser.parse_args()
    configure_logging()
    args.out.mkdir(parents=True, exist_ok=True)
    root, camera = load_paths().dataset_root, load_rig_config().colour_camera
    episodes = load_episodes()
    for ep in episodes.select("public") + episodes.select("eval"):
        image = sheet(video_path(root, ep.split, camera, ep.episode_index), args.every)
        out = args.out / f"{ep.split}_{ep.episode_index:06d}.jpg"
        cv2.imwrite(str(out), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        logger.info(f"{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
