"""Local proxy of the Track 3 scorer on the public split.

Runs the host's procedure through ``v2d_t3.scoring.kit``. The hidden reference geometry is
approximated from the public scans: the anchor is the scan's surface centroid, the ADD point
set a seeded surface sample and symmetry axes come from ``SYMMETRY``. Scores compare our own
changes with each other; they do not predict the leaderboard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import trimesh

from v2d_t3.conventions import wxyz_to_xyzw
from v2d_t3.scoring import kit

METRICS = ("add_auc", "spider_sr", "maniptrans_sr", "rpe_cm", "mppe_cm", "cd_o_cm")
POSE_METRICS = METRICS[:-1]
ADD_POINTS = 1000
SEED = 0
EPISODE_SEED_STRIDE = 1_000_003
SLOT_SEED_STRIDE = 101
NO_SYMMETRY = ((0.0, 0.0, 0.0), 0)
# Axis in the scan frame and order (360 free spin, 2 half-turn), from the scans' principal axes.
SYMMETRY = {
    "beige_cup": ((0.0, 0.0, 1.0), 360),
    "blue_cup": ((0.0, 0.0, 1.0), 360),
    "white_pot_lid": ((1.0, 0.0, 0.0), 2),
}


def chamfer_seed(episode: int, slot: int) -> int:
    """Return the host's sampling seed for one episode and roster slot."""
    return EPISODE_SEED_STRIDE * episode + SLOT_SEED_STRIDE * slot


def load_scan(mesh_dir: Path, name: str) -> kit.Mesh:
    """Return vertices and faces of a public scan, preferring the visual mesh."""
    folder = Path(mesh_dir) / name
    candidates = [folder / f"{name}.glb", folder / f"{name}_visual.glb"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"no scan for {name} in {folder}")
    mesh = trimesh.load(path, force="mesh")
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)


@dataclass
class Reference:
    """Mocap poses (T, 1, B, 7, xyzw) and scans of one public episode in roster slot order."""

    episode: int
    names: list[str]
    poses_xyzw: np.ndarray
    meshes: list[kit.Mesh]


def load_reference(public_root: Path, episode: int) -> Reference:
    """Load one public episode's mocap poses and scans."""
    path = Path(public_root) / "data/chunk-000" / f"episode_{episode:06d}.parquet"
    table = pq.read_table(path)
    names = json.loads(table.schema.metadata[b"objects"])
    frames = table.column("observation.objects").to_pylist()
    poses = np.zeros((len(frames), 1, len(names), 7))
    for t, frame in enumerate(frames):
        by_name = {o["name"]: o for o in frame}
        for slot, name in enumerate(names):
            pose = np.asarray(by_name[name]["pose"], dtype=np.float64)
            poses[t, 0, slot, :3] = pose[:3]
            poses[t, 0, slot, 3:] = wxyz_to_xyzw(pose[3:])
    meshes = [load_scan(Path(public_root) / "mesh", n) for n in names]
    return Reference(episode, names, poses, meshes)


@dataclass
class _Registered:
    """Per-object inputs to the pose metrics, collected slot by slot."""

    vertices: list[np.ndarray] = field(default_factory=list)
    axes: list[np.ndarray] = field(default_factory=list)
    orders: list[int] = field(default_factory=list)
    chamfer_cm: list[float] = field(default_factory=list)


def _register_slot(
    reference: Reference,
    slot: int,
    candidate: kit.Mesh,
    achieved: np.ndarray,
    ref: np.ndarray,
    out: _Registered,
) -> None:
    """Register one candidate mesh and move its poses and the reference into the anchor frame."""
    scan_v, scan_f = reference.meshes[slot]
    scan = (scan_v, kit.mesh_faces(scan_f, len(scan_v)))
    cand_v = np.asarray(candidate[0], dtype=np.float64)
    cand = (cand_v, kit.mesh_faces(np.asarray(candidate[1]), len(cand_v)))
    anchor = kit.surface_anchor(scan)
    seed = chamfer_seed(reference.episode, slot)
    candidate_anchor, rotation = kit.register_object_body(cand, scan, anchor, seed)
    achieved[:, :, slot] = kit.convert_object_body(
        achieved[:, :, slot], candidate_anchor, rotation
    )
    ref_rotation = kit.rotation_matrix(ref[:, :, slot, 3:])
    ref[:, :, slot, :3] += np.einsum("...ij,j->...i", ref_rotation, anchor)
    out.vertices.append(kit.sample_surface(scan, ADD_POINTS, SEED) - anchor)
    axis, order = SYMMETRY.get(reference.names[slot], NO_SYMMETRY)
    out.axes.append(np.asarray(axis, dtype=np.float64))
    out.orders.append(order)
    out.chamfer_cm.append(kit.object_chamfer_cm(scan, cand, seed))


def score_episode(
    reference: Reference, achieved_xyzw: np.ndarray, candidate_meshes: list[kit.Mesh]
) -> dict[str, float]:
    """Return the six Track 3 metrics for one episode.

    ``achieved_xyzw`` is (T, W, B, 7) in each candidate mesh's body frame, in metres.
    """
    achieved = kit.normalise_quaternions(np.array(achieved_xyzw, dtype=np.float64))
    expected = reference.poses_xyzw.shape
    if achieved.shape[0] != expected[0] or achieved.shape[2:] != expected[2:]:
        raise ValueError(f"achieved shape {achieved.shape} does not match reference {expected}")
    ref = reference.poses_xyzw.copy()
    registered = _Registered()
    for slot, candidate in enumerate(candidate_meshes):
        _register_slot(reference, slot, candidate, achieved, ref, registered)
    achieved = kit.align_registered_scene(achieved, ref, registered.axes)
    result = {
        m: kit.registered_pose_metric(
            m, achieved, ref, registered.vertices, registered.axes, registered.orders
        )
        for m in POSE_METRICS
    }
    result["cd_o_cm"] = float(np.mean(registered.chamfer_cm))
    return result


def mean_scores(per_episode: list[dict[str, float]]) -> dict[str, float]:
    """Average each metric over episodes."""
    return {m: float(np.mean([s[m] for s in per_episode])) for m in METRICS}
