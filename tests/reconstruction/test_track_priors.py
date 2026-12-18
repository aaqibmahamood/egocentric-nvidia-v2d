"""Physical priors on object tracks."""

import numpy as np
from scipy.spatial.transform import Rotation

from v2d_t3.config import load_priors
from v2d_t3.reconstruction.track_priors import (
    apply_priors,
    cap_rotation_rate,
    interpolate_rotation,
    interpolate_rows,
    lowpass_hand,
    remove_axial_spin,
    repair_wrist,
)

PRIORS = load_priors()


def _pose(xyz, rotvec=(0, 0, 0)):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    m[:3, 3] = xyz
    return m


def _apply(poses, *, valid=None, wrist_xyz=(1.0, 1.0, 1.0), rest_hold=True, static=False):
    n = len(poses)
    wrist = np.tile(_pose(wrist_xyz), (n, 1, 1))
    ones = np.ones(n, bool)
    valid = ones if valid is None else valid
    return apply_priors(poses, valid, [wrist], [ones], PRIORS, rest_hold=rest_hold, static=static)


def _drift_then_move(n=60, move_at=30):
    """Drift of 0.5 mm per frame while resting, then a 1 cm per frame carry."""
    xs = [0.0005 * t if t < move_at else 0.0005 * move_at + 0.01 * (t - move_at) for t in range(n)]
    return np.stack([_pose((x, 0, 0)) for x in xs])


def test_rest_hold_holds_the_early_pose_until_the_object_moves():
    """Drift before the carry is replaced by the early pose; the carry is kept."""
    poses = _drift_then_move()
    out, report = _apply(poses)
    early = np.median(poses[: PRIORS.hold_early_frames, :3, 3], axis=0)
    assert 30 <= report.rest_until <= 34
    assert np.allclose(out[: report.rest_until, :3, 3], early)
    assert np.allclose(out[40:, :3, 3], poses[40:, :3, 3])


def test_release_does_not_wait_for_the_wrist():
    """A handle grasp with the wrist 15 cm from the object centre still releases the hold."""
    poses = _drift_then_move()
    wrist_far = poses[0, :3, 3] + [0.15, 0, 0]
    _, report = _apply(poses, wrist_xyz=wrist_far)
    assert report.rest_until < len(poses)


def test_short_jitter_does_not_release():
    """A spike shorter than release_run_frames keeps the hold."""
    n = 40
    poses = np.stack([_pose((0, 0, 0)) for _ in range(n)])
    poses[20 : 20 + PRIORS.release_run_frames - 1, :3, 3] = [0.1, 0, 0]
    out, report = _apply(poses)
    assert report.rest_until == n
    assert np.allclose(out[:, :3, 3], 0.0)


def test_rest_hold_off_keeps_motion_before_contact():
    """With rest-hold off, the drift is kept."""
    poses = _drift_then_move()
    out, report = _apply(poses, rest_hold=False)
    assert report.rest_until == 0
    assert np.allclose(out[:, :3, 3], poses[:, :3, 3])


def test_flip_is_repaired():
    """A short 180-degree flip is replaced by interpolation."""
    n = 30
    poses = np.stack([_pose((0, 0, 0), (0, 0, 0.01 * t)) for t in range(n)])
    poses[12:15, :3, :3] = Rotation.from_rotvec([0, 0, np.pi]).as_matrix() @ poses[12:15, :3, :3]
    out, report = _apply(poses, rest_hold=False)
    assert report.flips_repaired == [12, 13, 14]
    expected = Rotation.from_rotvec([0, 0, 0.13]).as_matrix()
    assert np.allclose(out[13, :3, :3], expected, atol=1e-6)


def test_invalid_frames_interpolated():
    """Invalid frames are interpolated between valid neighbours."""
    n = 10
    poses = np.stack([_pose((0.01 * t, 0, 0)) for t in range(n)])
    valid = np.ones(n, bool)
    valid[4:7] = False
    poses[4:7] = np.eye(4) * 0  # garbage
    poses[4:7, 3, 3] = 1
    out, report = _apply(poses, valid=valid, rest_hold=False)
    assert report.invalid_filled == 3
    assert np.allclose(out[5, :3, 3], [0.05, 0, 0])


def test_static_object_held_at_pose_clear_of_hands():
    """A static object keeps one pose all track, taken from frames with no wrist nearby."""
    n = 40
    rng = np.random.default_rng(1)
    poses = np.stack([_pose((0.3 + rng.normal(0, 0.001), 0, 0)) for _ in range(n)])
    poses[10:20, :3, 3] += [0.02, 0, 0]  # tracker pulled by a hand over the object
    wrist = np.tile(_pose((1.0, 1.0, 1.0)), (n, 1, 1))
    wrist[10:20, :3, 3] = [0.32, 0, 0]
    ones = np.ones(n, bool)
    out, report = apply_priors(poses, ones, [wrist], [ones], PRIORS, rest_hold=True, static=True)
    assert report.static and report.rest_until == n
    assert np.allclose(out, out[0])
    clear = np.r_[0:10, 20:40]
    assert np.allclose(out[0, :3, 3], np.median(poses[clear, :3, 3], axis=0))


def test_wrist_jump_is_interpolated_and_fast_motion_kept():
    """A 25 cm single-frame spike is replaced; a steady 5 cm per frame move is untouched."""
    n = 30
    poses = np.stack([_pose((0.05 * t, 0, 0)) for t in range(n)])
    poses[15, :3, 3] += [0.0, 0.25, 0.0]
    out, repaired = repair_wrist(poses, np.ones(n, bool), 0.10, 35.0)
    assert repaired == [15]
    assert np.allclose(out[15, :3, 3], [0.75, 0.0, 0.0])
    assert np.allclose(out[[14, 16], :3, 3], poses[[14, 16], :3, 3])


def test_wrist_flip_is_interpolated():
    """A wrist turned over for one frame is replaced by its neighbours' rotation."""
    n = 30
    poses = np.stack([_pose((0.01 * t, 0, 0), (0, 0, 0.02 * t)) for t in range(n)])
    poses[12, :3, :3] = Rotation.from_rotvec([np.pi, 0, 0]).as_matrix() @ poses[12, :3, :3]
    out, repaired = repair_wrist(poses, np.ones(n, bool), 0.10, 35.0)
    assert repaired == [12]
    assert np.allclose(Rotation.from_matrix(out[12, :3, :3]).as_rotvec(), [0, 0, 0.24])


def test_finger_rows_interpolated_over_bad_frames():
    """Rows marked bad take the line between their good neighbours."""
    values = np.arange(10.0)[:, None, None] * np.ones((1, 15, 3))
    values[4] = 99.0
    good = np.ones(10, bool)
    good[4] = False
    assert np.allclose(interpolate_rows(values, good), np.arange(10.0)[:, None, None])


def test_lowpass_removes_frame_jitter_and_keeps_hand_motion():
    """Alternating 1 cm, 10 degree jitter goes; a 1 Hz reach and a turn past 180 degrees stay."""
    n = 200
    t = np.arange(n) / PRIORS.video_fps_hz
    jitter = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    reach = 0.05 * np.sin(2 * np.pi * t)
    turn = 0.5 * t
    poses = np.stack(
        [
            _pose((reach[k] + 0.01 * jitter[k], 0, 0), (0, 0, turn[k] + 0.17 * jitter[k]))
            for k in range(n)
        ]
    )
    fingers = (0.2 * np.sin(2 * np.pi * t) + 0.1 * jitter)[:, None, None] * np.ones((1, 15, 3))
    wrist, smooth = lowpass_hand(poses, fingers, PRIORS)
    inner = slice(20, n - 20)
    assert np.abs(wrist[inner, 0, 3] - reach[inner]).max() < 0.002
    truth = Rotation.from_rotvec(np.c_[np.zeros((n, 2)), turn][inner])
    error = (Rotation.from_matrix(wrist[inner, :3, :3]) * truth.inv()).magnitude()
    assert turn[-1] > np.pi and error.max() < np.radians(1.0)
    assert np.abs(smooth[inner, 0, 0] - 0.2 * np.sin(2 * np.pi * t[inner])).max() < 0.01


def test_rotation_interpolated_over_lost_frames_and_positions_kept():
    """Lost frames take the slerp of their neighbours' rotations; every position is kept."""
    poses = np.stack([_pose((0.01 * t, 0, 0), (0, 0, np.radians(2 * t))) for t in range(20)])
    poses[8:12, :3, :3] = Rotation.from_rotvec([1.0, 0, 0]).as_matrix()
    good = np.ones(20, bool)
    good[8:12] = False
    out = interpolate_rotation(poses, good)
    assert np.allclose(out[:, :3, 3], poses[:, :3, 3])
    assert np.allclose(Rotation.from_matrix(out[10, :3, :3]).as_rotvec(), [0, 0, np.radians(20)])


def test_axial_spin_removed_and_axis_direction_kept():
    """A spin about the body axis is dropped while the axis keeps its world direction."""
    axis = np.array([0.0, 0.0, 1.0])
    tilt = [Rotation.from_rotvec([np.radians(t), 0, 0]) for t in range(10)]
    spin = [Rotation.from_rotvec(axis * np.radians(15 * t)) for t in range(10)]
    poses = np.stack([_pose((0, 0, 0)) for _ in range(10)])
    poses[:, :3, :3] = np.stack([(a * b).as_matrix() for a, b in zip(tilt, spin, strict=True)])
    out = remove_axial_spin(poses, axis)
    assert np.allclose(out[:, :3, :3] @ axis, poses[:, :3, :3] @ axis)
    steps = Rotation.from_matrix(out[1:, :3, :3]) * Rotation.from_matrix(out[:-1, :3, :3]).inv()
    assert np.degrees(steps.magnitude()).max() < 1.5


def test_axial_spin_removal_stays_smooth_through_an_inversion():
    """Near upside down the axis barely moves while its azimuth swings; the output keeps still."""
    axis = np.array([0.0, 0.0, 1.0])
    polar = np.radians(np.r_[np.linspace(0.0, 175.0, 40), np.full(20, 175.0)])
    azimuth = np.radians(np.r_[np.zeros(40), np.linspace(0.0, 180.0, 20)])
    directions = np.c_[
        np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)
    ]
    rotations = [Rotation.align_vectors([d], [axis])[0] for d in directions]
    poses = np.stack([_pose((0, 0, 0)) for _ in directions])
    poses[:, :3, :3] = np.stack([r.as_matrix() for r in rotations])
    out = remove_axial_spin(poses, axis)
    assert np.allclose(out[:, :3, :3] @ axis, directions)
    steps = Rotation.from_matrix(out[1:, :3, :3]) * Rotation.from_matrix(out[:-1, :3, :3]).inv()
    assert np.degrees(steps.magnitude()).max() < 6.0


def test_rotation_cap_slerps_a_fast_swing_and_keeps_slow_turns():
    """A one-frame 40 deg swing is removed; a 20 deg/frame turn and every position are kept."""
    slow = [_pose((0.01 * t, 0, 0), (0, 0, np.radians(20 * t))) for t in range(10)]
    poses = np.stack(slow + [_pose((0.1, 0, 0), (0, 0, np.radians(180)))] * 10)
    poses[14, :3, :3] = Rotation.from_rotvec([np.radians(40), 0, np.pi]).as_matrix()
    out, changed = cap_rotation_rate(poses, 24.0)
    assert changed == 1
    assert np.allclose(out[:10], poses[:10]) and np.allclose(out[:, :3, 3], poses[:, :3, 3])
    assert np.allclose(out[14, :3, :3], poses[13, :3, :3])
    assert cap_rotation_rate(out, 24.0)[1] == 0
