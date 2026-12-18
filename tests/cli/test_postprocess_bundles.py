"""Post-processing of a tracked bundle into result_final."""

import json

import cv2
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from v2d_t3.cli.postprocess_bundles import (
    MASKS,
    OBJECT_MASK,
    SOURCE,
    TARGET,
    cap_final_rotation,
    complete_bases,
    postprocess,
)
from v2d_t3.config import load_priors
from v2d_t3.conventions import invert
from v2d_t3.meshes.mesh_select import SELECTED_MESH, render_depth
from v2d_t3.meshes.support import read_obj_vertices

FRAMES = 30
INTRINSICS = np.array([50.0, 50.0, 32.0, 32.0])
IMAGE = (64, 64)


def write_bundle(object_dir, unseen: str | None = None, lost: range = range(0)) -> None:
    """Write a still box 0.5 m before the camera, far from both wrists, and its masks.

    ``unseen`` hand is never valid; the object mask is empty on the ``lost`` frames.
    """
    src = object_dir / SOURCE
    src.mkdir(parents=True)
    poses = np.tile(np.eye(4), (FRAMES, 1, 1))
    camera = np.tile(np.eye(4), (FRAMES, 1, 1))
    camera[:, 2, 3] = -0.5
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    fx, fy, cx, cy = INTRINSICS
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    silhouette = np.isfinite(render_depth(box.vertices + [0, 0, 0.5], box.faces, K, IMAGE))
    (object_dir / MASKS / OBJECT_MASK).mkdir(parents=True)
    for t in range(FRAMES):
        mask = np.zeros(IMAGE, np.uint8) if t in lost else silhouette.astype(np.uint8) * 255
        cv2.imwrite(str(object_dir / MASKS / OBJECT_MASK / f"{t:06d}.png"), mask)
    wrists = np.tile(np.eye(4), (FRAMES, 1, 1))
    wrists[:, :3, 3] = [2.0, 0.0, 0.0]
    np.savez(
        src / "result.npz",
        object_to_world_transform=poses,
        object_to_camera_transform=np.linalg.inv(camera) @ poses,
        camera_to_world_transform=camera,
        camera_intrinsics=INTRINSICS,
        object_is_valid=np.ones(FRAMES, bool),
        **{
            f"hand_{side}_{key}": value
            for side in ("left", "right")
            for key, value in (
                ("wrist_to_world_transform", wrists),
                ("wrist_to_camera_transform", wrists),
                ("wrist_trans_in_camera", wrists[:, :3, 3]),
                ("wrist_orient_in_camera", np.zeros((FRAMES, 3))),
                ("finger_pose", np.zeros((FRAMES, 15, 3))),
                ("is_valid", np.full(FRAMES, side != unseen)),
            )
        },
    )
    box.export(src / "mesh.obj")


def test_selected_mesh_replaces_the_bundle_mesh(tmp_path) -> None:
    """With mesh_selected.obj present, result_final/mesh.obj is that mesh."""
    write_bundle(tmp_path)
    selected = trimesh.creation.icosphere(subdivisions=1, radius=0.05)
    selected.export(tmp_path / SELECTED_MESH)
    postprocess(tmp_path, load_priors(), rest_hold=False, static=False, symmetric=False)
    final = trimesh.load(tmp_path / TARGET / "mesh.obj", force="mesh")
    assert len(final.vertices) == len(selected.vertices)


def test_bundle_mesh_kept_without_a_selection(tmp_path) -> None:
    """Without mesh_selected.obj, result_final/mesh.obj is the tracked bundle's mesh."""
    write_bundle(tmp_path)
    postprocess(tmp_path, load_priors(), rest_hold=False, static=False, symmetric=False)
    final = trimesh.load(tmp_path / TARGET / "mesh.obj", force="mesh")
    assert len(final.vertices) == 8


def test_hand_never_seen_is_left_as_reconstructed(tmp_path) -> None:
    """A clip with one hand only keeps the other hand untouched and invalid instead of failing."""
    write_bundle(tmp_path, unseen="left")
    report = postprocess(tmp_path, load_priors(), rest_hold=True, static=False, symmetric=False)
    with (
        np.load(tmp_path / SOURCE / "result.npz") as before,
        np.load(tmp_path / TARGET / "result.npz") as after,
    ):
        for key in ("wrist_to_world_transform", "wrist_trans_in_camera", "finger_pose"):
            assert np.array_equal(after[f"hand_left_{key}"], before[f"hand_left_{key}"])
        left, right = np.asarray(after["hand_left_is_valid"]), np.asarray(
            after["hand_right_is_valid"]
        )
        assert not left.any() and right.all()
    assert report["hands_unseen"] == ["left"]


def test_frames_where_the_mask_is_lost_are_interpolated(tmp_path) -> None:
    """Frames whose silhouette no longer matches the object mask count as lost; others do not."""
    write_bundle(tmp_path, lost=range(10, 15))
    report = postprocess(tmp_path, load_priors(), rest_hold=False, static=False, symmetric=False)
    assert report["rotation_interpolated"] == 5


def test_missing_object_masks_fail_loudly(tmp_path) -> None:
    """Without the object masks the tracker's reliability cannot be read, so it stops."""
    write_bundle(tmp_path)
    for path in sorted((tmp_path / MASKS / OBJECT_MASK).iterdir()):
        path.unlink()
    (tmp_path / MASKS / OBJECT_MASK).rmdir()
    with pytest.raises(FileNotFoundError, match="masks"):
        postprocess(tmp_path, load_priors(), rest_hold=False, static=False, symmetric=False)


def write_final(object_dir, bottom_m: float, height_m: float = 0.1) -> None:
    """Write a result_final box of the given height whose bottom is at ``bottom_m``, table at 0."""
    final = object_dir / TARGET
    final.mkdir(parents=True)
    pose = np.tile(np.eye(4), (FRAMES, 1, 1))
    pose[:, 2, 3] = bottom_m + height_m / 2
    camera = np.tile(np.eye(4), (FRAMES, 1, 1))
    camera[:, 2, 3] = 0.5
    np.savez(
        final / "result.npz",
        object_to_world_transform=pose,
        object_to_camera_transform=invert(camera) @ pose,
        camera_to_world_transform=camera,
    )
    trimesh.creation.box(extents=(0.1, 0.1, height_m)).export(final / "mesh.obj")
    sample = {"frame_index": 0, "gravity": {"vector_camera": [0, 0, 1]}, "table_distance_m": 0.5}
    (object_dir / "geocalib").mkdir()
    (object_dir / "geocalib/calibration.json").write_text(json.dumps({"samples": [sample]}))
    (object_dir / "priors_report.json").write_text("{}")


def bottom(object_dir) -> float:
    """Return the world height of the lowest result_final vertex at frame 0."""
    with np.load(object_dir / TARGET / "result.npz") as npz:
        z = np.asarray(npz["object_to_world_transform"])[0, 2, 3]
    return float(read_obj_vertices(object_dir / TARGET / "mesh.obj")[:, 2].min() + z)


def test_floating_mesh_is_stretched_down_to_the_table(tmp_path) -> None:
    """A mesh floating 2 cm above the table is stretched down to it and the drop reported."""
    write_final(tmp_path, bottom_m=0.02)
    assert complete_bases([tmp_path], load_priors()) == pytest.approx([0.02])
    assert bottom(tmp_path) == pytest.approx(0.0, abs=1e-6)
    assert json.loads((tmp_path / "priors_report.json").read_text())[
        "base_extended_m"
    ] == pytest.approx(0.02)


def test_object_standing_on_another_is_left_as_it_is(tmp_path) -> None:
    """A lid on a pot is stacked, not floating."""
    pot, lid = tmp_path / "pot", tmp_path / "lid"
    write_final(pot, bottom_m=0.0)
    write_final(lid, bottom_m=0.1, height_m=0.02)
    assert complete_bases([pot, lid], load_priors()) == [0.0, 0.0]
    assert bottom(lid) == pytest.approx(0.1)


def test_float_beyond_the_stretch_limit_is_left_as_it_is(tmp_path) -> None:
    """A float of half the object's height is not a missing base."""
    write_final(tmp_path, bottom_m=0.05)
    assert complete_bases([tmp_path], load_priors()) == [0.0]
    assert bottom(tmp_path) == pytest.approx(0.05)


def test_final_rotation_cap_rewrites_world_and_camera_tracks(tmp_path) -> None:
    """A one-frame 90 deg swing of a final track is slerped away in both stored forms."""
    write_final(tmp_path, bottom_m=0.0)
    path = tmp_path / TARGET / "result.npz"
    with np.load(path) as npz:
        arrays = dict(npz)
    arrays["object_to_world_transform"][5, :3, :3] = Rotation.from_rotvec(
        [0, 0, np.pi / 2]
    ).as_matrix()
    np.savez(path, **arrays)
    assert cap_final_rotation(tmp_path, load_priors()) == 1
    with np.load(path) as npz:
        world = np.asarray(npz["object_to_world_transform"])
        camera = npz["camera_to_world_transform"] @ npz["object_to_camera_transform"]
    assert np.allclose(world[5, :3, :3], np.eye(3))
    assert np.allclose(camera, world)
    assert json.loads((tmp_path / "priors_report.json").read_text())["final_rotation_capped"] == 1
