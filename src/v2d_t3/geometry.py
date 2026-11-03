"""Geometry tools: RANSAC plane, Umeyama similarity, a scale sweep of rigid ICP, symmetry axis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

MIN_NORMAL_NORM = 1e-9
MIN_TRIMMED_POINTS = 10
SCALE_KEY_DECIMALS = 4
RANGE_EPS = 1e-9
# The object's centre lies behind the visible surface, half its RMS radius along the ray.
CENTRE_DEPTH_FRACTION = 0.5
# Symmetry axis search: a quarter and a half turn about the axis must map the surface onto itself.
SYMMETRY_TURNS_RAD = (np.pi / 2, np.pi)
SYMMETRY_DIRECTIONS = 1500
SYMMETRY_REFINE_DIRECTIONS = 300
SYMMETRY_REFINE_CAP_RAD = np.radians(6.0)
GOLDEN_ANGLE_RAD = np.pi * (3.0 - np.sqrt(5.0))


@dataclass(frozen=True)
class Plane:
    """Plane ``normal . x + offset = 0`` with the camera origin on the positive side."""

    normal: np.ndarray
    offset: float
    inlier_fraction: float

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Return the signed distance of each point to the plane."""
        return points @ self.normal + self.offset


def ransac_plane(
    points: np.ndarray, threshold_m: float = 0.005, iterations: int = 500, seed: int = 0
) -> Plane:
    """Find the largest plane by RANSAC and refine it by least squares on its inliers."""
    if len(points) < 3:
        raise ValueError(f"need at least three points for a plane, got {len(points)}")
    rng = np.random.default_rng(seed)
    best_count, best = -1, None
    for _ in range(iterations):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < MIN_NORMAL_NORM:
            continue
        normal /= norm
        count = int((np.abs(points @ normal - normal @ sample[0]) < threshold_m).sum())
        if count > best_count:
            best_count, best = count, (normal, sample[0])
    if best is None:
        raise ValueError("every RANSAC sample was degenerate; the points are collinear")
    normal, origin = best
    inliers = points[np.abs((points - origin) @ normal) < threshold_m]
    centroid = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - centroid, full_matrices=False)
    normal = vt[2]
    offset = -float(normal @ centroid)
    if offset < 0:
        normal, offset = -normal, -offset
    return Plane(normal, offset, len(inliers) / len(points))


@dataclass(frozen=True)
class Similarity:
    """Map ``x -> scale * rotation @ x + translation``."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> Similarity:
    """Return the similarity minimising |s R src + t - dst|^2 over corresponding points."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    u, d, vt = np.linalg.svd(xd.T @ xs / len(src))
    sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ sign @ vt
    scale = float(np.trace(np.diag(d) @ sign) / xs.var(0).sum()) if with_scale else 1.0
    return Similarity(scale, rotation, mu_d - scale * rotation @ mu_s)


@dataclass(frozen=True)
class IcpResult:
    """A fitted similarity and its trimmed mean point-to-model distance."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    residual_m: float


@dataclass(frozen=True)
class ScaleSweepParams:
    """Scales tried, multi-start count and trimmed rigid ICP settings for the sweep."""

    coarse_step: float
    fine_step: float
    scale_range: tuple[float, float]
    starts: int
    iterations: int
    trim: float
    seed: int


@dataclass(frozen=True)
class _RigidFit:
    rotation: np.ndarray
    translation: np.ndarray
    residual_m: float


def _trimmed(dist: np.ndarray, trim: float) -> np.ndarray:
    return np.argsort(dist)[: max(MIN_TRIMMED_POINTS, int(trim * len(dist)))]


def trimmed_residual(dist: np.ndarray, trim: float) -> float:
    """Return the mean of the closest distances kept by the same trim as the fit."""
    return float(dist[_trimmed(dist, trim)].mean())


def _rigid_icp(
    model: np.ndarray, cloud: np.ndarray, start: _RigidFit, iterations: int, trim: float
) -> _RigidFit:
    """Refine a rigid model-to-cloud fit, matching each cloud point to its nearest model point."""
    tree = cKDTree(model)
    rotation, translation = start.rotation, start.translation
    for _ in range(iterations):
        dist, idx = tree.query((cloud - translation) @ rotation)
        keep = _trimmed(dist, trim)
        fit = umeyama(model[idx[keep]], cloud[keep], with_scale=False)
        rotation, translation = fit.rotation, fit.translation
    dist, _ = tree.query((cloud - translation) @ rotation)
    residual = trimmed_residual(dist, trim)
    return _RigidFit(rotation, translation, residual)


def _behind_surface_centre(model: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    """Estimate the object centre seen from a camera at the origin."""
    radius = float(np.sqrt(((model - model.mean(0)) ** 2).sum(1).mean()))
    ray = cloud.mean(0) / np.linalg.norm(cloud.mean(0))
    return cloud.mean(0) + ray * CENTRE_DEPTH_FRACTION * radius


def _sweep(
    model: np.ndarray, cloud: np.ndarray, params: ScaleSweepParams
) -> dict[float, _RigidFit]:
    """Fit every coarse scale from many starts, then fine scales around the best from its pose."""
    centre_m = model.mean(0)
    centre_c = _behind_surface_centre(model, cloud)
    rotations = Rotation.random(params.starts, rng=np.random.default_rng(params.seed))
    fits: dict[float, _RigidFit] = {}

    def fit(scale: float, starts: list[_RigidFit]) -> None:
        scaled = (model - centre_m) * scale + centre_m
        results = [_rigid_icp(scaled, cloud, s, params.iterations, params.trim) for s in starts]
        fits[round(scale, SCALE_KEY_DECIMALS)] = min(results, key=lambda r: r.residual_m)

    lo, hi = params.scale_range
    multi_start = [_RigidFit(r, centre_c - r @ centre_m, np.inf) for r in rotations.as_matrix()]
    for scale in np.arange(lo, hi + RANGE_EPS, params.coarse_step):
        fit(float(scale), multi_start)
    coarse_best = min(fits, key=lambda s: fits[s].residual_m)
    step = params.coarse_step
    for scale in np.arange(coarse_best - step, coarse_best + step + RANGE_EPS, params.fine_step):
        key = round(float(scale), SCALE_KEY_DECIMALS)
        if lo - RANGE_EPS <= scale <= hi + RANGE_EPS and key not in fits:
            fit(float(scale), [fits[coarse_best]])
    return fits


def icp_scale_sweep(
    model: np.ndarray, cloud: np.ndarray, params: ScaleSweepParams
) -> tuple[IcpResult, np.ndarray]:
    """Choose the model scale whose rigid ICP fit to a partial cloud has the lowest residual.

    Free-scale ICP on a partial view is biased because a shrunken model fits inside the
    visible surface. The cloud must be in a camera frame and the model sample dense. Returns
    the best fit and the (scale, residual) curve.
    """
    fits = _sweep(model, cloud, params)
    scale = min(fits, key=lambda s: fits[s].residual_m)
    best = fits[scale]
    # Fitted map x -> R (s (x - m) + m) + t equals s R x + R m (1 - s) + t.
    translation = best.translation + best.rotation @ model.mean(0) * (1 - scale)
    curve = np.array(sorted((s, f.residual_m) for s, f in fits.items()))
    return IcpResult(scale, best.rotation, translation, best.residual_m), curve


def _directions(count: int, cap_rad: float) -> np.ndarray:
    """Return ``count`` unit vectors spread evenly over a cap of half-angle ``cap_rad`` on +Z."""
    i = np.arange(count) + 0.5
    polar = np.arccos(1.0 - (1.0 - np.cos(cap_rad)) * i / count)
    azimuth = GOLDEN_ANGLE_RAD * i
    return np.stack(
        [np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)], axis=1
    )


def symmetry_axis(surface: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the rotational symmetry axis of a surface sample and its residual over the radius.

    The axis passes through the sample's centroid; the residual is the mean distance between the
    sample and itself turned about the axis, over the sample's mean radius (0 for a solid of
    revolution). A coarse search over the hemisphere is refined in a small cap around the best.
    """
    points = surface - surface.mean(axis=0)
    tree = cKDTree(points)

    def cost(axis: np.ndarray) -> float:
        turns = [Rotation.from_rotvec(axis * angle).apply(points) for angle in SYMMETRY_TURNS_RAD]
        return float(np.mean([tree.query(turned)[0].mean() for turned in turns]))

    coarse = _directions(SYMMETRY_DIRECTIONS, np.pi / 2)
    best = coarse[int(np.argmin([cost(d) for d in coarse]))]
    to_best, _ = Rotation.align_vectors([best], [[0.0, 0.0, 1.0]])
    fine = to_best.apply(_directions(SYMMETRY_REFINE_DIRECTIONS, SYMMETRY_REFINE_CAP_RAD))
    costs = [cost(d) for d in fine]
    best = fine[int(np.argmin(costs))]
    return best, min(costs) / float(np.linalg.norm(points, axis=1).mean())
