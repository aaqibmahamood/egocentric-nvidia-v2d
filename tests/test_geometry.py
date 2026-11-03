"""RANSAC plane, Umeyama similarity, the ICP scale sweep and the symmetry axis."""

import numpy as np
from scipy.spatial.transform import Rotation

from v2d_t3.cli.validate_stereo_scale import SWEEP
from v2d_t3.geometry import (
    icp_scale_sweep,
    ransac_plane,
    symmetry_axis,
    trimmed_residual,
    umeyama,
)


def test_umeyama_recovers_similarity():
    """Umeyama recovers a known scale, rotation and translation."""
    rng = np.random.default_rng(1)
    src = rng.normal(size=(200, 3))
    rot = Rotation.from_euler("xyz", [20, -35, 60], degrees=True).as_matrix()
    dst = 1.3 * src @ rot.T + [0.1, -0.4, 2.0]
    fit = umeyama(src, dst)
    assert np.isclose(fit.scale, 1.3)
    assert np.allclose(fit.rotation, rot)
    assert np.allclose(fit.translation, [0.1, -0.4, 2.0])


def test_ransac_plane_finds_table_and_orients_towards_origin():
    """RANSAC finds the table under clutter, normal towards the camera."""
    rng = np.random.default_rng(2)
    xy = rng.uniform(-0.5, 0.5, size=(2000, 2))
    table = np.c_[xy, np.full(len(xy), 1.0)] + rng.normal(scale=0.001, size=(2000, 3))
    clutter = rng.uniform([-0.2, -0.2, 0.7], [0.2, 0.2, 0.95], size=(300, 3))
    plane = ransac_plane(np.vstack([table, clutter]))
    assert abs(abs(plane.normal[2]) - 1.0) < 1e-3
    assert plane.signed_distance(np.zeros((1, 3)))[0] > 0
    assert np.isclose(abs(plane.offset), 1.0, atol=2e-3)


def _ellipsoid_surface(rng, count):
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return directions * [0.05, 0.08, 0.12]


def test_icp_recovers_scale_of_partial_surface_view():
    """The scale sweep recovers a 10 percent scale error from a half view."""
    rng = np.random.default_rng(3)
    model = _ellipsoid_surface(rng, 20000)
    rot = Rotation.from_euler("zyx", [40, 10, -15], degrees=True).as_matrix()
    observed = 1.1 * _ellipsoid_surface(rng, 2000) @ rot.T + [0.0, 0.1, 0.8]
    visible = (observed - observed.mean(0))[:, 2] < 0  # the half facing a camera at the origin
    result, _ = icp_scale_sweep(model, observed[visible], SWEEP)
    assert abs(result.scale - 1.1) < 0.02
    assert result.residual_m < 0.002


def test_trimmed_residual_of_a_small_cloud_is_finite():
    """A cloud too small for the trim fraction keeps the fit's minimum points, not none."""
    dist = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    assert np.isclose(trimmed_residual(dist, 0.1), 0.03)


def test_trimmed_residual_keeps_the_closest_fraction():
    """A large cloud keeps the closest trim fraction, as the sorted mean did."""
    dist = np.arange(1, 101, dtype=float)
    assert np.isclose(trimmed_residual(dist, 0.5), np.sort(dist)[:50].mean())


def test_symmetry_axis_of_a_tilted_open_cylinder():
    """The axis of a tilted open cylinder is found within two degrees, with a small residual."""
    rng = np.random.default_rng(0)
    angle, height = rng.uniform(0, 2 * np.pi, 1500), rng.uniform(-0.05, 0.05, 1500)
    cup = np.stack([0.04 * np.cos(angle), 0.04 * np.sin(angle), height], axis=1)
    tilt = Rotation.from_euler("xy", [35, -20], degrees=True)
    axis, residual = symmetry_axis(tilt.apply(cup) + [0.3, -0.1, 0.2])
    truth = tilt.apply([0.0, 0.0, 1.0])
    assert np.degrees(np.arccos(abs(axis @ truth))) < 2.0
    assert residual < 0.1
