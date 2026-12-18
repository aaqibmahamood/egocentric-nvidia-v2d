"""Solid-object mass from a watertight mesh and its write into a one-link URDF."""

from pathlib import Path

import numpy as np
import pytest
import trimesh

from v2d_t3.grounding.object_physics import (
    centre_of_mass,
    solid_mass,
    write_centre_of_mass,
    write_mass,
)

GENERATED = """<?xml version="1.0" ?>
<robot name="ep000099_wooden_spoon">
   <link name="object">
      <inertial>
         <origin xyz="0 0 0" rpy="0 0 0"/>
         <mass value="0.3"/>
         <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
      </inertial>
      <collision><geometry><mesh filename="./x.stl"/></geometry></collision>
   </link>
</robot>
"""


def test_box_mass_is_density_times_volume(tmp_path: Path) -> None:
    """A 20 x 4 x 1 cm wooden box weighs 56 g."""
    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=(0.2, 0.04, 0.01)).export(path)
    assert solid_mass(path, 700.0) == pytest.approx(0.056)


def test_inverted_inner_shell_does_not_hollow_the_solid(tmp_path: Path) -> None:
    """A reconstruction artefact inside a solid leaves the outer volume's mass."""
    outer = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    inner = trimesh.creation.box(extents=(0.05, 0.05, 0.05))
    inner.invert()
    path = tmp_path / "shell.stl"
    trimesh.util.concatenate([outer, inner]).export(path)
    assert solid_mass(path, 700.0) == pytest.approx(0.7)


def test_open_mesh_is_refused(tmp_path: Path) -> None:
    """A mesh that encloses no volume gives no mass, so it fails instead of guessing."""
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    open_box = trimesh.Trimesh(box.vertices, box.faces[:-2])
    path = tmp_path / "open.stl"
    open_box.export(path)
    with pytest.raises(ValueError, match="open"):
        solid_mass(path, 700.0)


def test_write_replaces_only_the_mass(tmp_path: Path) -> None:
    """Only the mass changes; the generator's inertia and origin stay byte for byte."""
    urdf = tmp_path / "x_rigid.urdf"
    urdf.write_text(GENERATED, encoding="utf-8")
    write_mass(urdf, 0.0689)
    assert urdf.read_text(encoding="utf-8") == GENERATED.replace(
        '<mass value="0.3"/>', '<mass value="0.068900"/>'
    )


def test_write_refuses_a_urdf_without_one_mass(tmp_path: Path) -> None:
    """Zero or several mass elements mean an unexpected file; nothing is written."""
    urdf = tmp_path / "x_rigid.urdf"
    urdf.write_text(GENERATED.replace("<mass", "<weight"), encoding="utf-8")
    before = urdf.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="one <mass>"):
        write_mass(urdf, 0.1)
    assert urdf.read_text(encoding="utf-8") == before


def test_solid_centre_of_mass_is_the_volume_centroid(tmp_path: Path) -> None:
    """A box offset from the mesh origin has its centre of mass at its middle."""
    path = tmp_path / "box.stl"
    box = trimesh.creation.box(extents=(0.2, 0.04, 0.01))
    box.apply_translation((0.05, -0.02, 0.1))
    box.export(path)
    assert np.allclose(centre_of_mass(path, solid=True), (0.05, -0.02, 0.1), atol=1e-6)


def test_hollow_centre_of_mass_is_the_surface_centroid_not_the_volume(tmp_path: Path) -> None:
    """An open cup shell weighs on its walls: the centre lies at the wall centroid."""
    path = tmp_path / "cup.stl"
    cup = trimesh.creation.cylinder(radius=0.04, height=0.1, sections=64)
    keep = cup.triangles_center[:, 2] < 0.049
    trimesh.Trimesh(cup.vertices, cup.faces[keep]).export(path)
    centre = centre_of_mass(path, solid=False)
    assert centre[2] < 0.0 and abs(centre[0]) < 1e-3 and abs(centre[1]) < 1e-3


def test_solid_centre_of_mass_refuses_an_open_mesh(tmp_path: Path) -> None:
    """A solid with a hole has no volume centroid."""
    path = tmp_path / "open.stl"
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    trimesh.Trimesh(box.vertices, box.faces[2:]).export(path)
    with pytest.raises(ValueError, match="open"):
        centre_of_mass(path, solid=True)


def test_write_centre_of_mass_changes_only_the_inertial_origin(tmp_path: Path) -> None:
    """The mass, inertia and the geometry origins stay as generated."""
    urdf = tmp_path / "o.urdf"
    urdf.write_text(GENERATED, encoding="utf-8")
    write_centre_of_mass(urdf, [0.01, -0.02, 0.03])
    text = urdf.read_text(encoding="utf-8")
    assert '<origin xyz="0.010000 -0.020000 0.030000" rpy="0 0 0"/>' in text
    assert text.replace("0.010000 -0.020000 0.030000", "0 0 0") == GENERATED


def test_write_centre_of_mass_refuses_a_urdf_without_one_inertial_origin(tmp_path: Path) -> None:
    """A URDF with no inertial block is not silently left with the old centre."""
    urdf = tmp_path / "o.urdf"
    urdf.write_text("<robot/>", encoding="utf-8")
    with pytest.raises(ValueError, match="inertial"):
        write_centre_of_mass(urdf, [0, 0, 0])


def test_a_mesh_without_surface_has_no_centre_of_mass(tmp_path: Path) -> None:
    """A degenerate mesh must not write 'nan' into a URDF."""
    path = tmp_path / "flat.stl"
    trimesh.Trimesh(vertices=[[0, 0, 0], [0, 0, 0], [0, 0, 0]], faces=[[0, 1, 2]]).export(path)
    with pytest.raises(ValueError, match="no surface area|not finite|empty|no "):
        centre_of_mass(path, solid=False)
