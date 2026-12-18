"""Vertical hand-object alignment."""

import numpy as np
import pytest
import trimesh

from v2d_t3.config import ConfigError, HandAlign, HandLift, _hand_align
from v2d_t3.grounding.hand_align import hand_shift
from v2d_t3.grounding.merge import align_hands, lift_hands

ALIGN = HandAlign(
    trigger_gap_m=0.02,
    move_m=0.02,
    max_shift_m=0.08,
    smooth_frames=9,
    nearest_tips=2,
    surface_samples=600,
    grasp_frames=19,
    table_margin_m=0.01,
)
FRAMES = 80
BOX = 0.1
OPEN = np.full(FRAMES, 10.0)


def _box_points() -> np.ndarray:
    points, _ = trimesh.sample.sample_surface_even(trimesh.creation.box((BOX,) * 3), 600, seed=0)
    return np.asarray(points)


def _row(tip_offset: np.ndarray, rise: float = 0.2) -> dict:
    """A box rising ``rise`` over frames 30 to 50 with a right hand whose tips follow it."""
    lift = np.clip((np.arange(FRAMES) - 30) / 20, 0, 1) * rise
    centre = np.stack([np.zeros(FRAMES), np.zeros(FRAMES), 0.05 + lift], axis=1)
    names = ["universe"] + [f"f{i}_tip_site" for i in range(5)]
    spread = np.linspace(-0.03, 0.03, 5)
    frames = np.zeros((FRAMES, len(names), 7))
    frames[:, 0, 3] = 1.0
    for i in range(5):
        frames[:, i + 1, :3] = centre + tip_offset + np.array([spread[i], 0, 0])
        frames[:, i + 1, 3] = 1.0
    row = {
        "object_body_position": centre[:, None, :].tolist(),
        "object_body_wxyz": np.tile([1.0, 0, 0, 0], (FRAMES, 1, 1)).tolist(),
    }
    for side in ("left", "right"):
        far = frames.copy()
        far[:, 1:, 2] += 5.0
        row[f"robot_{side}_frames"] = (frames if side == "right" else far).tolist()
        row[f"{side}_robot_frame_names"] = names
        row[f"mano_{side}_trans"] = np.zeros((FRAMES, 3)).tolist()
        row[f"mano_{side}_joints"] = np.zeros((FRAMES, 21, 3)).tolist()
        row[f"robot_{side}_wrist_position"] = np.zeros((FRAMES, 3)).tolist()
        row[f"mano_{side}_link_contact_positions"] = np.zeros((FRAMES, 16, 3)).tolist()
        row[f"mano_{side}_object_contact_part_ids"] = np.zeros((FRAMES, 16), int).tolist()
    return row


def _shift(offset: np.ndarray, reach: np.ndarray = OPEN, **kwargs) -> tuple[np.ndarray, str]:
    """Return the right hand's shift for a box with the hand ``offset`` from its centre."""
    return hand_shift(_row(offset, **kwargs), "right", [_box_points()], ALIGN, reach)


def test_hand_floating_above_the_object_is_moved_down_to_the_surface():
    """A hand 6 cm above the top face is lowered by 6 cm while the object moves."""
    shift, outcome = _shift(np.array([0, 0, BOX / 2 + 0.06]))
    assert outcome == "aligned"
    assert shift[40] == pytest.approx(-0.06, abs=0.005)


def test_shift_ramps_to_zero_outside_the_motion_without_a_jump():
    """The shift is zero at both ends and changes by at most shift / smooth_frames a frame."""
    shift, _ = _shift(np.array([0, 0, BOX / 2 + 0.06]))
    assert shift[0] == 0.0 and shift[-1] == 0.0
    assert np.abs(np.diff(shift)).max() <= 0.065 / ALIGN.smooth_frames + 1e-9


def test_hand_already_on_the_object_is_not_moved():
    """A hand within the trigger gap keeps its reference."""
    shift, outcome = _shift(np.array([0, 0, BOX / 2 + 0.005]))
    assert outcome == "close" and not shift.any()


def test_gap_a_vertical_move_cannot_close_is_left_alone():
    """A hand 25 cm to the side of the object is not shifted up or down."""
    shift, outcome = _shift(np.array([0.3, 0, 0]))
    assert outcome == "unresolved" and not shift.any()


def test_static_object_leaves_the_hand_alone():
    """No object motion, no grip to align."""
    shift, outcome = _shift(np.array([0, 0, 0.1]), rise=0.0)
    assert outcome == "none" and not shift.any()


def test_shift_is_capped_at_the_configured_maximum():
    """A hand 30 cm above is moved by at most max_shift_m and then reported unresolved."""
    shift, outcome = _shift(np.array([0, 0, BOX / 2 + 0.3]))
    assert outcome == "unresolved" and not shift.any()


def test_shift_stops_at_the_floor_when_that_still_closes_the_gap():
    """A hand 4 cm above with 3 cm of reach is lowered by 3 cm, never further."""
    shift, outcome = _shift(np.array([0, 0, BOX / 2 + 0.04]), reach=np.full(FRAMES, 0.03))
    assert outcome == "aligned" and shift.min() >= -0.03 - 1e-9


def test_hand_that_cannot_reach_the_object_above_the_floor_is_left_alone():
    """A hand 6 cm above with 3 cm of reach stays where the reconstruction put it."""
    shift, outcome = _shift(np.array([0, 0, BOX / 2 + 0.06]), reach=np.full(FRAMES, 0.03))
    assert outcome == "unresolved" and not shift.any()


def test_align_moves_the_robot_frames_and_holds_the_aligned_frames():
    """The aligned hand's frames drop 6 cm mid-motion; the untouched hand stays put."""
    row = _row(np.array([0, 0, BOX / 2 + 0.06]))
    before = np.asarray(row["robot_right_frames"])
    outcome, held = align_hands(row, [_box_points()], ALIGN, table_top_z=-1.0)
    after = np.asarray(row["robot_right_frames"])
    assert outcome["right"] == "aligned" and outcome["left"] in ("none", "close", "unresolved")
    assert after[40, 1, 2] - before[40, 1, 2] == pytest.approx(-0.06, abs=0.005)
    assert held["right"][40] and not held["right"][0] and not held["left"].any()


def test_align_never_puts_a_hand_under_the_table():
    """A hand already at the table's floor is not lowered, so the table does not block it."""
    row = _row(np.array([0, 0, BOX / 2 + 0.06]))
    before = np.asarray(row["robot_right_frames"]).copy()
    lowest = before[:, 1:, 2].min()
    outcome, held = align_hands(
        row, [_box_points()], ALIGN, table_top_z=lowest + ALIGN.table_margin_m
    )
    assert outcome["right"] == "unresolved" and not held["right"].any()
    assert np.array_equal(np.asarray(row["robot_right_frames"]), before)


def test_held_frames_are_not_lifted_away_from_the_object():
    """A hand under the table clearance is lifted out of contact but not where it is held."""
    row = _row(np.array([0, 0, BOX / 2 + 0.06]))
    lift = HandLift(clearance_m=0.045, smooth_frames=5)
    held = {"left": np.zeros(FRAMES, bool), "right": np.ones(FRAMES, bool)}
    assert lift_hands(row, 10.0, lift, held)["right"] == 0.0


def test_config_rejects_a_non_positive_trigger_gap(tmp_path):
    """A zero trigger gap would move every hand: refuse it at load."""
    with pytest.raises(ConfigError, match="hand_align"):
        _hand_align(tmp_path / "p.yaml", {**ALIGN.__dict__, "trigger_gap_m": 0.0})


def test_config_rejects_a_negative_table_margin(tmp_path):
    """A negative margin would put the floor above the table top."""
    with pytest.raises(ConfigError, match="table_margin_m"):
        _hand_align(tmp_path / "p.yaml", {**ALIGN.__dict__, "table_margin_m": -0.01})


def test_hand_without_fingertip_frames_fails_loudly():
    """A renamed frame set must not turn into NaN shifts."""
    row = _row(np.array([0, 0, BOX / 2 + 0.06]))
    row["right_robot_frame_names"] = ["universe"] + [f"f{i}" for i in range(5)]
    with pytest.raises(ValueError, match="no task frame"):
        hand_shift(row, "right", [_box_points()], ALIGN, OPEN)


def test_config_rejects_an_even_smoothing_window(tmp_path):
    """The shift is smoothed over a centred window, so its length must be odd."""
    with pytest.raises(ConfigError, match="odd"):
        _hand_align(tmp_path / "p.yaml", {**ALIGN.__dict__, "smooth_frames": 8})
