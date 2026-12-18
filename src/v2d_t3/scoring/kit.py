"""The only caller of the submission kit's scoring code (``v2dlb``).

The kit ships the host's Track 3 procedure (mesh registration, symmetry-aware alignment and
the pose metrics) only as module-private functions, so the proxy scorer calls them here and
nowhere else. ``make setup`` puts the kit on the virtual environment's path; the kit is
imported on first use so that machines without it can still run everything else.
"""

from __future__ import annotations

import importlib
import site
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

Mesh = tuple[np.ndarray, np.ndarray]


class KitNotInstalledError(ImportError):
    """The submission kit is not importable from this environment."""


PTH_FILE = "v2d_submission_kit.pth"


def install_path(kit_root: Path) -> Path:
    """Put the unpacked kit on this interpreter's path with a .pth file; return the file."""
    if not (Path(kit_root) / "v2dlb").is_dir():
        raise KitNotInstalledError(f"{kit_root} has no v2dlb package; run make fetch")
    pth = Path(site.getsitepackages()[0]) / PTH_FILE
    pth.write_text(f"{Path(kit_root).resolve()}\n", encoding="utf-8")
    return pth


def _module(name: str) -> ModuleType:
    try:
        return importlib.import_module(f"v2dlb.{name}")
    except ModuleNotFoundError as error:
        raise KitNotInstalledError(
            "the submission kit is not on the path; run make setup after make fetch"
        ) from error


def normalise_quaternions(poses: np.ndarray) -> np.ndarray:
    """Unit-normalise the quaternion half of (..., 7) poses as the host does."""
    return _module("object_pose")._normalise_quaternions(poses, "submission", ValueError)


def mesh_faces(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """Validate and normalise a face array as the host does."""
    return _module("mesh_common")._mesh_faces(faces, vertex_count)


def surface_anchor(mesh: Mesh) -> np.ndarray:
    """Return the area-weighted surface centroid the host uses as the object anchor."""
    anchor, _ = _module("object_mesh")._surface_moments(*mesh)
    return anchor


def sample_surface(mesh: Mesh, count: int, seed: int) -> np.ndarray:
    """Return a seeded surface sample of ``count`` points."""
    return _module("mesh_common")._sample_mesh_surface(*mesh, count, seed)


def object_chamfer_cm(reference: Mesh, candidate: Mesh, seed: int) -> float:
    """Return CD-O: symmetric surface Chamfer after Sim(3) registration, in centimetres."""
    return float(_module("object_mesh")._object_chamfer_cm(reference, candidate, seed))


def rotation_matrix(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternions to rotation matrices as the host does."""
    return _module("object_pose")._rotation_matrix(quat_xyzw)


def register_object_body(
    candidate: Mesh, reference: Mesh, anchor: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Register a candidate mesh to the reference; return its anchor and rotation."""
    return _module("track3_pose")._register_object_body(candidate, reference, anchor, seed)


def convert_object_body(
    poses: np.ndarray, candidate_anchor: np.ndarray, rotation: np.ndarray
) -> np.ndarray:
    """Express poses of the candidate body frame in the registered reference body frame."""
    return _module("track3_pose")._convert_object_body(poses, candidate_anchor, rotation)


def align_registered_scene(
    achieved: np.ndarray, reference: np.ndarray, axes: list[np.ndarray]
) -> np.ndarray:
    """Apply the host's rigid frame-0 scene alignment."""
    return _module("track3_pose")._align_registered_scene(achieved, reference, axes)


def registered_pose_metric(
    metric: str,
    achieved: np.ndarray,
    reference: np.ndarray,
    vertices: list[np.ndarray],
    axes: list[np.ndarray],
    orders: list[int],
) -> float:
    """Return one Track 3 pose metric with the host's symmetry handling."""
    return float(
        _module("track3_pose")._registered_pose_metric(
            metric, achieved, reference, vertices, axes, orders
        )
    )


def read_trajectory(path: Path) -> Any:
    """Read an evaluator trajectory parquet with the kit's reader, as the packer does."""
    return _module("submission_parquet").read_trajectory(Path(path))


def budget_mesh(path: Path, faces: int, vertices: int) -> Mesh:
    """Load a mesh and simplify it to the face and vertex limits as the packer does."""
    return _module("mesh_budget").budget_mesh(str(path), faces, vertices)


def place_on(reference: Mesh, candidate: Mesh, seed: int) -> np.ndarray:
    """Return the candidate's vertices after the host's CD-O scale match and rigid alignment.

    The candidate takes the reference's surface radius about its own centroid, then the
    rotation and translation that the host's multi-start ICP finds onto the reference.
    """
    module = _module("object_mesh")
    _, reference_radius = module._surface_moments(*reference)
    centre, radius = module._surface_moments(*candidate)
    vertices = (candidate[0] - centre) * (reference_radius / radius) + centre
    samples = module._ALIGNMENT_SAMPLES
    rotation, translation = module._align_rigid(
        sample_surface(reference, samples, seed),
        sample_surface((vertices, candidate[1]), samples, seed),
    )
    return vertices @ rotation.T + translation
