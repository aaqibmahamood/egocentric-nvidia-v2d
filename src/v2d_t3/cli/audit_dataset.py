"""Audit the Track 3 dataset: frame counts, rates, rosters, visibility and pose ranges.

Usage: v2d-audit-dataset --out outputs/validation/dataset_audit.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq

from v2d_t3.config import load_paths
from v2d_t3.conventions import episode_id, load_roster
from v2d_t3.reconstruction.prepare import video_path

CAMERAS = ("ego_cam_a", "ego_cam_b", "ego_cam_c")
ROSTER = "data/track_3_evaluation_objects.json"


def video_frames(path: Path) -> int:
    """Return a video's frame count."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise FileNotFoundError(path)
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()


def object_stats(df: Any, name: str) -> dict[str, Any]:
    """Return visibility, height range and travel of one object over an episode."""
    entries = [next(o for o in frame if o["name"] == name) for frame in df["observation.objects"]]
    poses = np.asarray([e["pose"] for e in entries])
    visible = np.asarray([bool(e["visible"]) for e in entries])
    seen = poses[visible]
    if len(seen) == 0:
        return {f"{name}:visible": 0.0, f"{name}:z_m": "none", f"{name}:travel_m": 0.0}
    travel = float(np.linalg.norm(seen[:, :3] - seen[0, :3], axis=1).max())
    return {
        f"{name}:visible": round(float(visible.mean()), 3),
        f"{name}:z_m": f"{seen[:, 2].min():.3f}..{seen[:, 2].max():.3f}",
        f"{name}:travel_m": round(travel, 3),
    }


def audit_public(root: Path, index: int) -> dict[str, Any]:
    """Return the audit row of one public episode."""
    table = pq.read_table(root / "public/data/chunk-000" / f"{episode_id(index)}.parquet")
    declared = json.loads(table.schema.metadata[b"objects"])
    df = table.to_pandas()
    row: dict[str, Any] = {"episode": index, "split": "public", "rows": len(df)}
    row["objects"] = " ".join(declared)
    row |= {cam: video_frames(video_path(root, "public", cam, index)) for cam in CAMERAS}
    row["fps_hz"] = round(1.0 / float(np.diff(df["timestamp"]).mean()), 3)
    for name in declared:
        row |= object_stats(df, name)
    row["order_mismatch_frames"] = sum(
        [o["name"] for o in frame] != declared for frame in df["observation.objects"]
    )
    return row


def audit_eval(root: Path, index: int, names: list[str]) -> dict[str, Any]:
    """Return the audit row of one scored episode (videos and roster only)."""
    row: dict[str, Any] = {"episode": index, "split": "eval", "objects": " ".join(names)}
    row |= {cam: video_frames(video_path(root, "eval", cam, index)) for cam in CAMERAS}
    return row


def main() -> int:
    """Audit every episode and write the table as CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = load_paths()
    root = paths.dataset_root
    info = json.loads((root / "public/meta/info.json").read_text(encoding="utf-8"))
    roster = load_roster(paths.kit_root / ROSTER)
    rows = [audit_public(root, i) for i in info["episode_indices"]]
    rows += [audit_eval(root, i, names) for i, names in sorted(roster.items())]
    keys = sorted({k for r in rows for k in r}, key=lambda k: (":" in k, k))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} episodes audited: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
