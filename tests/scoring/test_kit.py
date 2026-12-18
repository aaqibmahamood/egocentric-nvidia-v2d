"""The kit adapter's mesh placement matches the host's CD-O registration."""

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from v2d_t3.scoring import kit


def asymmetric_mesh() -> kit.Mesh:
    """Return a box with a ball on one corner, which has no rotational symmetry."""
    box = trimesh.creation.box(extents=(0.10, 0.06, 0.04))
    ball = trimesh.creation.icosphere(subdivisions=2, radius=0.015)
    ball.apply_translation((0.05, 0.03, 0.02))
    mesh = trimesh.util.concatenate([box, ball])
    return np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)


def test_place_on_undoes_a_similarity():
    """A rotated, scaled and shifted copy lands back on the reference's vertices."""
    try:
        kit.surface_anchor(asymmetric_mesh())
    except kit.KitNotInstalledError:
        pytest.skip("kit not installed")
    reference = asymmetric_mesh()
    rotation = Rotation.from_euler("xyz", [30, -50, 70], degrees=True).as_matrix()
    moved = 1.7 * reference[0] @ rotation.T + [0.3, -0.2, 0.9]
    placed = kit.place_on(reference, (moved, reference[1]), seed=0)
    assert np.abs(placed - reference[0]).max() < 1e-3
