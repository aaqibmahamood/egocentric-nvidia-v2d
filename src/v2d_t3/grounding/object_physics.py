"""Mass and centre of mass of an object from its own simulation mesh.

The grounding's URDF generator gives every object 0.3 kg at the mesh origin. For an object made
of one solid material the mesh fixes the mass: density times enclosed volume. Hollow or mixed
objects have no reliable volume in their mesh and keep the generator's mass. Every object's
centre of mass moves from the mesh origin to the mesh's own centroid, so a resting object does
not tip over its misplaced mass. The generator's inertia stays, because the simulator's 0.01 s
step diverges on a thin object's true inertia.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import trimesh

MASS_ELEMENT = re.compile(r'<mass value="[^"]*"/>')
INERTIAL_ORIGIN = re.compile(r'(<inertial>\s*<origin xyz=")[^"]*(")')


def solid_mass(mesh_path: Path, density_kg_m3: float) -> float:
    """Return the mass in kg of a uniform solid bounded by a watertight mesh in metres."""
    mesh = trimesh.load(mesh_path, force="mesh")
    # An inverted shell inside a reconstructed solid is a hollow the real object does not have.
    volume = sum(float(part.volume) for part in _closed_outward_parts(mesh, mesh_path))
    if volume <= 0:
        raise ValueError(f"{mesh_path}: enclosed volume is not positive")
    return volume * density_kg_m3


def write_mass(urdf_path: Path, mass_kg: float) -> None:
    """Replace the single ``<mass>`` element of a one-link URDF."""
    text = urdf_path.read_text(encoding="utf-8")
    updated, count = MASS_ELEMENT.subn(f'<mass value="{mass_kg:.6f}"/>', text)
    if count != 1:
        raise ValueError(f"{urdf_path}: expected one <mass> element, found {count}")
    urdf_path.write_text(updated, encoding="utf-8")


def _closed_outward_parts(mesh: trimesh.Trimesh, mesh_path: Path) -> list[trimesh.Trimesh]:
    """Return the watertight parts that enclose a positive volume; refuse an open mesh."""
    if len(trimesh.grouping.group_rows(mesh.edges_sorted, require_count=1)) > 0:
        raise ValueError(f"{mesh_path}: mesh is open, so it encloses no volume")
    parts = mesh.split(only_watertight=False)
    if not all(part.is_watertight for part in parts):
        raise ValueError(f"{mesh_path}: mesh is not watertight, so it encloses no volume")
    return [part for part in parts if part.volume > 0]


def centre_of_mass(mesh_path: Path, solid: bool) -> list[float]:
    """Return the centre of mass in the mesh frame: the volume centroid of a solid object.

    A hollow object is a thin shell, so its mass sits on the surface and the centre is the
    surface-area centroid.
    """
    mesh = trimesh.load(mesh_path, force="mesh")
    if not solid:
        weight = mesh.area_faces
        if weight.sum() <= 0:
            raise ValueError(f"{mesh_path}: mesh has no surface area")
        centre = (mesh.triangles_center * weight[:, None]).sum(axis=0) / weight.sum()
    else:
        parts = _closed_outward_parts(mesh, mesh_path)
        volumes = np.array([part.volume for part in parts])
        centres = np.array([part.center_mass for part in parts])
        centre = (centres * volumes[:, None]).sum(axis=0) / volumes.sum()
    if not np.all(np.isfinite(centre)):
        raise ValueError(f"{mesh_path}: centre of mass is not finite")
    return centre.tolist()


def write_centre_of_mass(urdf_path: Path, centre: list[float]) -> None:
    """Set the origin of the single ``<inertial>`` element of a one-link URDF."""
    text = urdf_path.read_text(encoding="utf-8")
    xyz = " ".join(f"{c:.6f}" for c in centre)
    updated, count = INERTIAL_ORIGIN.subn(rf"\g<1>{xyz}\g<2>", text)
    if count != 1:
        raise ValueError(f"{urdf_path}: expected one <inertial> origin, found {count}")
    urdf_path.write_text(updated, encoding="utf-8")
