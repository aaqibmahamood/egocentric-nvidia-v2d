"""Multi-body reference merge."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from scipy.spatial.transform import Rotation

from v2d_t3.config import HandAlign, HandLift
from v2d_t3.grounding.merge import (
    WORLD_FRAME,
    ObjectInput,
    Placement,
    lift_hands,
    lift_profile,
    merge_episode,
    raise_scene,
)

REPO = Path(__file__).resolve().parents[2]
TISSUE = (
    REPO
    / "external/video_to_data/robotic_grounding/source/robotic_grounding"
    / "robotic_grounding/assets/human_motion_data/ego_recon/processed"
)


def _bundle(tmp_path: Path, name: str, row: dict, shift: np.ndarray) -> Path:
    """A bundle whose frame-0 object pose differs from the reference by ``-shift``."""
    pos = np.asarray(row["object_body_position"])[0, 0]
    wxyz = np.asarray(row["object_body_wxyz"])[0, 0]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([wxyz[1], wxyz[2], wxyz[3], wxyz[0]]).as_matrix()
    m[:3, 3] = pos - shift
    path = tmp_path / f"{name}.npz"
    np.savez(path, object_to_world_transform=np.stack([m] * 2))
    return path


def test_merge_two_copies_of_tissue_box(tmp_path):
    """Two bodies merge into one reference in the primary's world."""
    parquet = next(
        TISSUE.glob("sequence_id=tissue_box_simple/robot_name=sharpa_wave/*.parquet"), None
    )
    if parquet is None or parquet.stat().st_size < 1000:
        pytest.skip("tissue-box reference not pulled from Git LFS")
    row = pq.read_table(parquet).to_pylist()[0]
    a = ObjectInput(
        "box_a", parquet, _bundle(tmp_path, "a", row, np.zeros(3)), TISSUE, "tissue_box_simple"
    )
    b = ObjectInput(
        "box_b",
        parquet,
        _bundle(tmp_path, "b", row, np.array([0.1, 0, 0])),
        TISSUE,
        "tissue_box_simple",
    )
    summary = merge_episode([a, b], "episode_000099", tmp_path / "assets")
    merged = pq.read_table(summary["parquet"]).to_pylist()[0]
    pos = np.asarray(merged["object_body_position"])
    assert pos.shape[1] == 2
    # b's loader offset is 0.1 m larger in x, so it lands 0.1 m to -x in the primary world
    assert np.allclose(pos[:, 1] - pos[:, 0], [-0.1, 0, 0], atol=1e-5)
    assert merged["fps"] == 20.0
    assert merged["object_body_names"] == ["box_a", "box_b"]
    assert len(merged["object_urdf_paths"]) == 2 and all(
        "/assets/" in p for p in merged["object_urdf_paths"]
    )
    assert set(np.unique(merged["mano_right_object_contact_part_ids"])) <= {0, 1, 2}
    support = (
        tmp_path
        / "assets/human_motion_data/ego_recon/reconstructed_stage"
        / "episode_000099_sharpa_wave_support.usda"
    ).read_text()
    assert 'def Cylinder "table"' in support
    assert summary["table_z_m"] == 0.0


def test_table_sits_under_the_lowest_body_when_the_primary_starts_in_hand(tmp_path):
    """The table goes under the lowest body when the primary starts in the hand."""
    parquet = next(
        TISSUE.glob("sequence_id=tissue_box_simple/robot_name=sharpa_wave/*.parquet"), None
    )
    if parquet is None or parquet.stat().st_size < 1000:
        pytest.skip("tissue-box reference not pulled from Git LFS")
    row = pq.read_table(parquet).to_pylist()[0]
    # The primary's bundle bottom is 0.12 m above the other's: it starts in the hand.
    held = ObjectInput(
        "held",
        parquet,
        _bundle(tmp_path, "h", row, np.array([0, 0, -0.12])),
        TISSUE,
        "tissue_box_simple",
    )
    rest = ObjectInput(
        "rest", parquet, _bundle(tmp_path, "r", row, np.zeros(3)), TISSUE, "tissue_box_simple"
    )
    summary = merge_episode([held, rest], "episode_000098", tmp_path / "assets")
    assert np.isclose(summary["table_z_m"], -0.12)


def test_lift_keeps_out_of_contact_hands_above_the_table_and_contacts_untouched():
    """A hand 5 cm under the table is lifted to the clearance, smoothly; contacts stay put."""
    lift = HandLift(clearance_m=0.02, smooth_frames=5)
    lowest = np.full(30, 0.10)
    lowest[10:15] = -0.05
    contact = np.zeros(30, bool)
    contact[25] = True
    dz = lift_profile(lowest, contact, 0.0, lift)
    assert np.all(lowest[10:15] + dz[10:15] >= 0.02 - 1e-9)
    assert dz[25] == 0.0 and dz[0] == 0.0
    assert np.abs(np.diff(dz)).max() <= 0.07 / 5 + 1e-9


def test_lift_ramps_to_zero_at_contact_without_a_jump():
    """A hand 6 cm under the table next to a grasp is lifted, ramping down into the contact."""
    lift = HandLift(clearance_m=0.02, smooth_frames=5)
    lowest = np.full(30, -0.06)
    contact = np.zeros(30, bool)
    contact[15:] = True
    dz = lift_profile(lowest, contact, 0.0, lift)
    assert np.all(dz[15:] == 0.0) and np.allclose(dz[:9], 0.08)
    assert np.abs(np.diff(dz)).max() <= 0.08 / 5 + 1e-9


def test_lift_moves_robot_frames_with_the_wrist_and_keeps_the_world_frame():
    """Every robot task frame but the world frame rises by the wrist's lift."""
    parquet = next(
        TISSUE.glob("sequence_id=tissue_box_simple/robot_name=sharpa_wave/*.parquet"), None
    )
    if parquet is None or parquet.stat().st_size < 1000:
        pytest.skip("tissue-box reference not pulled from Git LFS")
    row = pq.read_table(parquet).to_pylist()[0]
    before = {k: np.asarray(row[k]) for k in row if k.startswith("robot_")}
    lift_hands(row, 1.3, HandLift(clearance_m=0.02, smooth_frames=5))
    for side in ("right", "left"):
        dz = np.asarray(row[f"robot_{side}_wrist_position"])[:, 2]
        dz = dz - before[f"robot_{side}_wrist_position"][:, 2]
        shift = np.asarray(row[f"robot_{side}_frames"]) - before[f"robot_{side}_frames"]
        world = np.array([n == WORLD_FRAME for n in row[f"{side}_robot_frame_names"]])
        assert dz.max() > 0.0 and world.sum() == 1
        assert np.allclose(shift[:, world], 0.0)
        assert np.allclose(shift[:, ~world, 2], dz[:, None]) and np.allclose(shift[..., :2], 0.0)
        assert np.allclose(shift[..., 3:], 0.0)


def test_raise_moves_every_world_position_up_and_nothing_else():
    """Positions of objects, hands and contacts rise by dz; orientations and joint values stay."""
    parquet = next(
        TISSUE.glob("sequence_id=tissue_box_simple/robot_name=sharpa_wave/*.parquet"), None
    )
    if parquet is None or parquet.stat().st_size < 1000:
        pytest.skip("tissue-box reference not pulled from Git LFS")
    row = pq.read_table(parquet).to_pylist()[0]
    before = dict(row)
    raise_scene(row, 0.25)
    moved = set()
    for key, value in before.items():
        try:
            old, new = np.asarray(value, dtype=np.float64), np.asarray(row[key], dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if old.shape and not np.array_equal(old, new):
            moved.add(key)
            shift = new - old
            if key.endswith("_contact_positions"):
                active = np.asarray(row[f"mano_{key.split('_')[1]}_object_contact_part_ids"]) > 0
                assert np.all(new[~active] == old[~active]) and np.all(old[~active] == 0.0)
                shift = shift[active]
            if key.startswith("robot_") and key.endswith("_frames"):
                side = key.split("_")[1]
                world = np.array([n == WORLD_FRAME for n in row[f"{side}_robot_frame_names"]])
                assert np.allclose(shift[:, world], 0.0)
                shift = shift[:, ~world]
            assert np.allclose(shift[..., 2], 0.25) and np.allclose(shift[..., :2], 0.0)
            assert np.allclose(shift[..., 3:], 0.0)
    hands = {f"mano_{s}_{k}" for s in ("left", "right") for k in ("trans", "joints")}
    contacts = {
        f"mano_{s}_{k}_contact_positions" for s in ("left", "right") for k in ("link", "object")
    }
    assert {"object_body_position", "object_root_position", *hands, *contacts} <= moved
    assert not {
        k
        for k in moved
        if "wxyz" in k or "normals" in k or k.endswith("_joints") and k.startswith("robot")
    }


def test_merge_puts_the_table_top_at_the_configured_height(tmp_path):
    """With table_top_m the support and the scene sit at that height."""
    parquet = next(
        TISSUE.glob("sequence_id=tissue_box_simple/robot_name=sharpa_wave/*.parquet"), None
    )
    if parquet is None or parquet.stat().st_size < 1000:
        pytest.skip("tissue-box reference not pulled from Git LFS")
    row = pq.read_table(parquet).to_pylist()[0]
    obj = ObjectInput(
        "box_a", parquet, _bundle(tmp_path, "a", row, np.zeros(3)), TISSUE, "tissue_box_simple"
    )
    summary = merge_episode(
        [obj], "episode_000097", tmp_path / "assets", placement=Placement(table_top_m=1.0)
    )
    assert np.isclose(summary["table_z_m"], 1.0)
    merged = pq.read_table(summary["parquet"]).to_pylist()[0]
    z0 = np.asarray(merged["object_body_position"])[0, 0, 2]
    assert z0 > 1.0 - 1e-6


def test_merge_with_hand_align_reports_each_hand_and_leaves_the_objects_alone(tmp_path):
    """The alignment only moves hands: bodies are identical with it on and off."""
    parquet = next(
        TISSUE.glob("sequence_id=tissue_box_simple/robot_name=sharpa_wave/*.parquet"), None
    )
    if parquet is None or parquet.stat().st_size < 1000:
        pytest.skip("tissue-box reference not pulled from Git LFS")
    row = pq.read_table(parquet).to_pylist()[0]
    box = ObjectInput(
        "box", parquet, _bundle(tmp_path, "a", row, np.zeros(3)), TISSUE, "tissue_box_simple"
    )
    align = HandAlign(0.02, 0.02, 0.08, 9, 2, 600, 19, 0.01)
    plain = merge_episode([box], "episode_000098", tmp_path / "off")
    moved = merge_episode(
        [box], "episode_000099", tmp_path / "on", placement=Placement(hand_align=align)
    )
    assert set(moved["hand_align"]) == {"left", "right"}
    assert set(moved["hand_align"].values()) <= {"none", "close", "unresolved", "aligned"}
    off = pq.read_table(plain["parquet"]).to_pylist()[0]
    on = pq.read_table(moved["parquet"]).to_pylist()[0]
    assert np.array_equal(off["object_body_position"], on["object_body_position"])
    assert np.array_equal(off["object_body_wxyz"], on["object_body_wxyz"])
