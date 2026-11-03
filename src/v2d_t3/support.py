"""Objects stand on the table or on another object at frame 0; complete a mesh floating above it.

A mesh generated from views above an object can lack its bottom: a pitcher without its base, a
cup a few centimetres short. The tracker fits the visible top, so the mesh's bottom floats above
the table at frame 0 by the missing height. Stretching the mesh along world up, anchored at its
top, until its bottom meets the table completes the base without moving the track or the body
frame. The table is the frame-0 plane fitted in stereo depth (``geocalib/calibration.json``). An
object whose bottom meets another object's top is stacked and left as it is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

OBJ_VERTEX = "v "


def table_height(sample: dict, camera_to_world: np.ndarray) -> float:
    """Return the world height of a table plane sample (GeoCalib format) seen from one camera.

    The sample's gravity vector points up in the camera frame and the table lies
    ``table_distance_m`` along its opposite.
    """
    normal = np.asarray(sample["gravity"]["vector_camera"], dtype=np.float64)
    point = -normal / np.linalg.norm(normal) * float(sample["table_distance_m"])
    return float(camera_to_world[2, :3] @ point + camera_to_world[2, 3])


def first_table_sample(calibration: dict) -> dict:
    """Return the table plane sample of the earliest frame."""
    samples = calibration.get("samples")
    if not samples:
        raise ValueError("calibration holds no table plane sample")
    return min(samples, key=lambda s: s["frame_index"])


def rests_on_other(box: np.ndarray, others: list[np.ndarray], tolerance_m: float) -> bool:
    """Return True when a (2, 3) world box stands on another: footprints overlap, bottom on top."""
    for other in others:
        overlap = np.minimum(box[1, :2], other[1, :2]) > np.maximum(box[0, :2], other[0, :2])
        if overlap.all() and abs(box[0, 2] - other[1, 2]) <= tolerance_m:
            return True
    return False


def stretch_down(vertices: np.ndarray, up: np.ndarray, drop_m: float) -> np.ndarray:
    """Return vertices stretched along the unit ``up`` so the bottom moves down by ``drop_m``.

    The top stays fixed and every vertex moves in proportion to its depth below the top.
    """
    height = vertices @ up
    top, span = height.max(), np.ptp(height)
    if span <= 0:
        raise ValueError("mesh has no extent along up")
    moved = top - (top - height) * (span + drop_m) / span
    return vertices + np.outer(moved - height, up)


def read_obj_vertices(path: Path) -> np.ndarray:
    """Return the (N, 3) vertex positions of an OBJ file in file order."""
    rows = [
        [float(p) for p in line.split()[1:4]]
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.startswith(OBJ_VERTEX)
    ]
    return np.asarray(rows, dtype=np.float64)


def write_obj_vertices(path: Path, vertices: np.ndarray) -> None:
    """Replace the vertex positions of an OBJ file in place; every other line is kept."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = iter(vertices)
    out = []
    for line in lines:
        if line.startswith(OBJ_VERTEX):
            parts = line.split()
            xyz = [f"{value:.6f}" for value in next(rows)]
            line = " ".join(["v", *xyz, *parts[4:]])
        out.append(line)
    if next(rows, None) is not None:
        raise ValueError(f"{path}: more vertices given than the file holds")
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")
