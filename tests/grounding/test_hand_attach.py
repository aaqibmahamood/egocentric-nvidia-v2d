"""Hand attach: a carrying hand that drifts off its moving object is held on it."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from v2d_t3.config import ConfigError, HandAttach, load_pipeline_config
from v2d_t3.grounding.hand_align import nearest_tips
from v2d_t3.grounding.hand_attach import Pose, attach_hands, moving_pose

FRAMES = 60
ATTACH = HandAttach(
    good_gap_m=0.02,
    move_m=0.02,
    move_deg=8.0,
    smooth_frames=5,
    nearest_tips=2,
    surface_samples=500,
    grasp_frames=10,
)
NAMES = ["universe", "root_joint", "thumb_tip_site", "index_tip_site", "middle_tip_site"]
TIP_OFFSETS = np.array([[0.025, 0.0, 0.0], [0.0, 0.025, 0.0], [0.0, 0.0, 0.025]])


def _sphere(radius: float = 0.02, count: int = 500) -> np.ndarray:
    """Return points on a sphere around the body origin."""
    rng = np.random.default_rng(0)
    v = rng.normal(size=(count, 3))
    return radius * v / np.linalg.norm(v, axis=1, keepdims=True)


def _object_path() -> np.ndarray:
    """Return the body position: still to frame 9, 1 cm per frame along x to 49, still after."""
    x = np.clip(np.arange(FRAMES) - 9, 0, 40) * 0.01
    return np.stack([x, np.zeros(FRAMES), np.full(FRAMES, 0.1)], axis=1)


def _hand(anchor: np.ndarray, drift: np.ndarray) -> dict[str, np.ndarray]:
    """Return one hand's columns: tips around ``anchor`` plus ``drift`` (frames, 3)."""
    base = anchor + drift
    frames = np.zeros((FRAMES, len(NAMES), 7))
    frames[:, :, 3] = 1.0
    frames[:, 1, :3] = base + [0.0, -0.08, 0.0]
    frames[:, 2:, :3] = base[:, None, :] + TIP_OFFSETS[None]
    return {
        "frames": frames,
        "wrist": base + [0.0, -0.08, 0.0],
        "wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (FRAMES, 1)),
    }


def _row(right_drift_from: int | None = 30, right_gap_at_onset: float = 0.0) -> dict:
    """Return a one-body reference: the right hand carries the body, the left stays away."""
    pos = _object_path()
    drift = np.zeros((FRAMES, 3))
    if right_drift_from is not None:
        drift[right_drift_from:, 2] = np.minimum(
            0.05, 0.0025 * (np.arange(FRAMES - right_drift_from) + 1)
        )
    drift[:, 2] += right_gap_at_onset
    hands = {
        "right": _hand(pos, drift),
        "left": _hand(pos + [0.0, 1.0, 0.0], np.zeros((FRAMES, 3))),
    }
    row = {
        "object_body_position": pos[:, None, :].tolist(),
        "object_body_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (FRAMES, 1, 1)).tolist(),
    }
    for side, h in hands.items():
        ids = np.zeros((FRAMES, 16), dtype=np.int64)
        contact = np.zeros((FRAMES, 16, 3))
        if side == "right":
            ids[10:30, 0] = 1
            contact[10:30, 0] = pos[10:30] + [0.02, 0.0, 0.0]
        row |= {
            f"{side}_robot_frame_names": NAMES,
            f"robot_{side}_frames": h["frames"].tolist(),
            f"robot_{side}_wrist_position": h["wrist"].tolist(),
            f"robot_{side}_wrist_wxyz": h["wxyz"].tolist(),
            f"robot_{side}_finger_joints": np.zeros((FRAMES, 4)).tolist(),
            f"robot_{side}_frame_task_errors": np.zeros((FRAMES, 3)).tolist(),
            f"mano_{side}_trans": h["wrist"].tolist(),
            f"mano_{side}_global_orient": np.zeros((FRAMES, 3)).tolist(),
            f"mano_{side}_finger_pose": np.zeros((FRAMES, 6)).tolist(),
            f"mano_{side}_joints": np.repeat(h["wrist"][:, None, :], 2, axis=1).tolist(),
            f"mano_{side}_joints_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (FRAMES, 2, 1)).tolist(),
            f"mano_{side}_tips_distance": np.zeros((FRAMES, 5)).tolist(),
            f"mano_{side}_fitting_err": np.zeros(FRAMES).tolist(),
            f"mano_{side}_object_contact_part_ids": ids.tolist(),
            f"mano_{side}_object_contact_positions": contact.tolist(),
            f"mano_{side}_object_contact_normals": contact.tolist(),
            f"mano_{side}_link_contact_positions": contact.tolist(),
            f"mano_{side}_link_contact_normals": contact.tolist(),
        }
    return row


def _tip_gaps(row: dict, side: str) -> np.ndarray:
    """Return each frame's mean distance of the two nearest tips to the sphere surface."""
    frames = np.asarray(row[f"robot_{side}_frames"])[:, 2:, :3]
    surface = _sphere()[None] + np.asarray(row["object_body_position"])[:, 0][:, None, :]
    return nearest_tips(frames, surface, 2)[0]


def test_drifting_carrier_is_held_on_its_moving_object() -> None:
    """The right hand drifts 5 cm off the moving body from frame 30; attached, it stays on it."""
    row = _row()
    assert _tip_gaps(row, "right")[50:55].min() > 0.03
    report, held = attach_hands(row, [_sphere()], ATTACH)
    gaps = _tip_gaps(row, "right")
    assert gaps[30:53].max() <= ATTACH.good_gap_m
    assert report["0"][0]["carrier"] == "right"
    assert held["right"][42:53].all() and not held["left"].any()


def test_frames_before_the_drift_other_hand_and_object_are_untouched() -> None:
    """Only the carrier's drifting frames and its ramp change."""
    before = _row()
    after = _row()
    attach_hands(after, [_sphere()], ATTACH)
    for key in ("robot_right_frames", "robot_right_wrist_position", "mano_right_trans"):
        assert np.array_equal(np.asarray(before[key])[:30], np.asarray(after[key])[:30])
    for key in ("robot_left_frames", "object_body_position", "object_body_wxyz"):
        assert np.array_equal(np.asarray(before[key]), np.asarray(after[key]))


def test_contacts_are_filled_through_the_carry_and_move_with_the_object() -> None:
    """Frames 30-49 gain the carrier's contact on the body, displaced as the body is."""
    row = _row()
    attach_hands(row, [_sphere()], ATTACH)
    ids = np.asarray(row["mano_right_object_contact_part_ids"])
    assert (ids[30:50, 0] == 1).all()
    pos = np.asarray(row["object_body_position"])[:, 0]
    contact = np.asarray(row["mano_right_object_contact_positions"])[:, 0]
    assert np.allclose(contact[30:50] - pos[30:50], [0.02, 0.0, 0.0])


def test_hand_ramps_back_to_its_own_motion_after_the_segment() -> None:
    """Past the segment the blend falls off over smooth_frames and the hand is its own again."""
    before = _row()
    after = _row()
    attach_hands(after, [_sphere()], ATTACH)
    wrist_b = np.asarray(before["robot_right_wrist_position"])
    wrist_a = np.asarray(after["robot_right_wrist_position"])
    changed = np.flatnonzero(np.abs(wrist_a - wrist_b).max(axis=1) > 1e-9)
    assert changed.max() < FRAMES - 1
    assert np.allclose(wrist_a[-1], wrist_b[-1])


def test_a_hand_that_never_grips_the_object_is_left_alone() -> None:
    """A hand 6 cm off the body at motion onset is not a carrier, so nothing changes."""
    before = _row(right_drift_from=None, right_gap_at_onset=0.06)
    after = _row(right_drift_from=None, right_gap_at_onset=0.06)
    report, held = attach_hands(after, [_sphere()], ATTACH)
    assert report["0"][0]["carrier"] is None and not held["right"].any()
    assert np.array_equal(
        np.asarray(before["robot_right_frames"]), np.asarray(after["robot_right_frames"])
    )


@pytest.mark.parametrize(
    ("key", "value"), [("good_gap_m", 0.0), ("smooth_frames", 0), ("surface_samples", 50)]
)
def test_invalid_hand_attach_settings_are_refused(tmp_path: Path, key: str, value: float) -> None:
    """A non-positive gap, a zero count or too few surface samples fails at load."""
    data = yaml.safe_load(Path("config/pipeline.yaml").read_text(encoding="utf-8"))
    data["hand_attach"][key] = value
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="hand_attach"):
        load_pipeline_config(path)


def test_turning_in_place_counts_as_moving() -> None:
    """A body that turns 2 deg per frame without travelling is moving; a still one is not."""
    angles = np.radians(np.concatenate([np.zeros(10), np.arange(20) * 2.0, np.full(10, 38.0)]))
    c, s = np.cos(angles), np.sin(angles)
    rotation = np.zeros((len(angles), 3, 3))
    rotation[:, 0, 0], rotation[:, 0, 1], rotation[:, 1, 0], rotation[:, 1, 1] = c, -s, s, c
    rotation[:, 2, 2] = 1.0
    moving = moving_pose(Pose(rotation, np.zeros((len(angles), 3))), 5, 0.02, 8.0)
    assert moving[15:25].all() and not moving[:4].any() and not moving[-3:].any()
