"""Physical priors on a reconstructed object track in a gravity-aligned world (+Z up).

Applied in order: fill invalid frames by interpolation; repair flips (rotation faster than a
hand can turn an object); interpolate the rotation over frames where the tracker had lost the
object (its mesh silhouette no longer matches the object mask); remove the spin of a
rotationally symmetric object about its own axis, which no image can observe; rest-hold: until
the tracked object first leaves its early pose, hold it at that pose, which removes tracker
drift while it rests. A static object is instead held at one pose, taken from the frames with
no wrist nearby, for the whole track. A report records each step. The release is read from the
track itself, not from the hands: hand-to-object distance does not tell when a handle or rim
grasp starts to move the object.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation, Slerp

# Below this cross-product norm the axis has not turned, so the swing is the identity.
MIN_TURN_NORM = 1e-12


@dataclass(frozen=True)
class BaseCompletion:
    """When a mesh floating above the frame-0 table is stretched down to it."""

    min_float_m: float
    max_stretch: float
    stack_tolerance_m: float


@dataclass(frozen=True)
class HandLowpass:
    """Zero-phase Butterworth low-pass of the wrist track and finger poses."""

    hz: float
    order: int


@dataclass(frozen=True)
class PriorParams:
    """Thresholds of the track priors (config/priors.yaml)."""

    flip_rate_deg_per_frame: float
    final_rotation_rate_deg_per_frame: float
    wrist_max_jump_m: float
    hand_lowpass: HandLowpass
    video_fps_hz: float
    hold_early_frames: int
    release_move_m: float
    release_move_deg: float
    release_run_frames: int
    static_hand_clearance_m: float
    static_min_frames: int
    static_objects: tuple[str, ...]
    track_min_iou: float
    symmetric_objects: tuple[str, ...]
    base_completion: BaseCompletion


@dataclass(frozen=True)
class TrackEvidence:
    """What the images say about a track: frames the tracker still followed, symmetry axis."""

    tracked: np.ndarray
    axis: np.ndarray | None = None


@dataclass
class PriorReport:
    """What each prior changed on one track."""

    invalid_filled: int = 0
    flips_repaired: list[int] = field(default_factory=list)
    rest_until: int = 0
    static: bool = False
    wrist_jumps_repaired: list[int] = field(default_factory=list)
    hands_unseen: list[str] = field(default_factory=list)
    rotation_interpolated: int = 0
    axial_spin_removed: bool = False


def _interpolate(poses: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Replace frames where ``good`` is False by slerp and lerp between good neighbours."""
    idx = np.flatnonzero(good)
    if len(idx) == 0:
        raise ValueError("no valid pose in the track")
    out = poses.copy()
    t = np.arange(len(poses))
    for k in range(3):
        out[:, k, 3] = np.interp(t, idx, poses[idx, k, 3])
    if len(idx) == 1:
        out[:, :3, :3] = poses[idx[0], :3, :3]
        return out
    rots = Rotation.from_matrix(poses[idx, :3, :3])
    out[:, :3, :3] = Slerp(idx, rots)(np.clip(t, idx[0], idx[-1])).as_matrix()
    return out


def interpolate_rotation(poses: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Return the track with rotations slerped between ``good`` frames; positions are kept."""
    idx = np.flatnonzero(good)
    if len(idx) < 2:
        return poses.copy()
    out = poses.copy()
    t = np.clip(np.arange(len(poses)), idx[0], idx[-1])
    out[:, :3, :3] = Slerp(idx, Rotation.from_matrix(poses[idx, :3, :3]))(t).as_matrix()
    return out


def cap_rotation_rate(poses: np.ndarray, max_rate_deg: float) -> tuple[np.ndarray, int]:
    """Slerp the rotation over frames that turned faster than ``max_rate_deg`` per frame.

    A frame is fast when its turn since the last kept frame exceeds the rate times the frames
    between them; positions are kept. Returns the track and the number of frames changed.
    """
    fast = _flip_frames(poses, max_rate_deg)
    return interpolate_rotation(poses, ~fast), int(fast.sum())


def remove_axial_spin(poses: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Return the track with no spin about the body ``axis``: each frame keeps the axis direction.

    Frame 0 is kept; every next rotation is the previous one followed by the shortest turn that
    carries the axis to its new world direction. Frame to frame these turns are small, so the
    result stays smooth even when the object is turned upside down, where a single turn from
    frame 0 would be undefined.
    """
    out = poses.copy()
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    ends = rotations.apply(axis)
    current = rotations[0]
    for t in range(1, len(poses)):
        start = current.apply(axis)
        cross = np.cross(start, ends[t])
        norm = float(np.linalg.norm(cross))
        if norm > MIN_TURN_NORM:
            angle = np.arctan2(norm, float(start @ ends[t]))
            current = Rotation.from_rotvec(cross / norm * angle) * current
        out[t, :3, :3] = current.as_matrix()
    return out


def _mean_pose(poses: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_matrix(poses[:, :3, :3]).mean().as_matrix()
    out[:3, 3] = np.median(poses[:, :3, 3], axis=0)
    return out


def wrist_distance(
    world_T_object: np.ndarray, wrists: list[np.ndarray], wrist_valid: list[np.ndarray]
) -> np.ndarray:
    """Return the per-frame distance from the object origin to the nearest valid wrist."""
    dist = np.full(len(world_T_object), np.inf)
    for wrist, ok in zip(wrists, wrist_valid, strict=True):
        d = np.linalg.norm(wrist[:, :3, 3] - world_T_object[:, :3, 3], axis=1)
        dist = np.minimum(dist, np.where(ok, d, np.inf))
    return dist


def _flip_frames(poses: np.ndarray, max_rate_deg: float) -> np.ndarray:
    """Mark frames that turned faster than ``max_rate_deg`` per frame since the last good one."""
    bad = np.zeros(len(poses), dtype=bool)
    last_good = 0
    for t in range(1, len(poses)):
        jump = Rotation.from_matrix(poses[t, :3, :3] @ poses[last_good, :3, :3].T).magnitude()
        if np.degrees(jump) > max_rate_deg * (t - last_good):
            bad[t] = True
        else:
            last_good = t
    return bad


def _jump_frames(poses: np.ndarray, max_jump_m: float) -> np.ndarray:
    """Mark frames that moved farther than ``max_jump_m`` per frame since the last good one."""
    bad = np.zeros(len(poses), dtype=bool)
    last_good = 0
    for t in range(1, len(poses)):
        jump = np.linalg.norm(poses[t, :3, 3] - poses[last_good, :3, 3])
        if jump > max_jump_m * (t - last_good):
            bad[t] = True
        else:
            last_good = t
    return bad


def repair_wrist(
    world_T_wrist: np.ndarray, valid: np.ndarray, max_jump_m: float, max_rate_deg: float
) -> tuple[np.ndarray, list[int]]:
    """Return the wrist track with invalid frames, impossible jumps and flips interpolated.

    A hand reconstructed from a frame where it is hidden or confused jumps tens of centimetres
    or turns over in one frame; such frames are treated like invalid ones.
    """
    poses = _interpolate(np.asarray(world_T_wrist, dtype=np.float64), np.asarray(valid, bool))
    bad = _jump_frames(poses, max_jump_m) | _flip_frames(poses, max_rate_deg)
    if bad.any():
        poses = _interpolate(poses, ~bad)
    return poses, np.flatnonzero(bad).tolist()


def interpolate_rows(values: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Replace the rows where ``good`` is False by linear interpolation between good rows."""
    flat = np.asarray(values, dtype=np.float64).reshape(len(values), -1)
    idx = np.flatnonzero(good)
    t = np.arange(len(flat))
    out = np.stack([np.interp(t, idx, flat[idx, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape(np.shape(values))


def lowpass_hand(
    world_T_wrist: np.ndarray, fingers: np.ndarray, params: PriorParams
) -> tuple[np.ndarray, np.ndarray]:
    """Return the wrist track and finger poses low-passed with a zero-phase Butterworth filter.

    Hand reconstruction jitters from frame to frame far faster than a hand moves; human movement
    kinematics are low-passed near 6 Hz. Rotations are filtered as sign-continuous quaternions.
    """
    lowpass = params.hand_lowpass
    b, a = butter(lowpass.order, lowpass.hz / (params.video_fps_hz / 2))
    out = np.asarray(world_T_wrist, dtype=np.float64).copy()
    out[:, :3, 3] = filtfilt(b, a, out[:, :3, 3], axis=0)
    quat = Rotation.from_matrix(out[:, :3, :3]).as_quat()
    flip = np.cumprod(np.r_[1.0, np.where(np.sum(quat[1:] * quat[:-1], axis=1) < 0, -1.0, 1.0)])
    smooth = filtfilt(b, a, quat * flip[:, None], axis=0)
    out[:, :3, :3] = Rotation.from_quat(smooth).as_matrix()
    flat = np.asarray(fingers, dtype=np.float64).reshape(len(fingers), -1)
    return out, filtfilt(b, a, flat, axis=0).reshape(np.shape(fingers))


def release_frame(poses: np.ndarray, params: PriorParams) -> tuple[int, np.ndarray]:
    """Return the first frame of sustained motion away from the early pose, and that pose.

    The early pose is the mean of the first ``hold_early_frames`` frames; motion is a departure
    beyond ``release_move_m`` or ``release_move_deg`` held for ``release_run_frames`` frames.
    """
    early = _mean_pose(poses[: params.hold_early_frames])
    shift = np.linalg.norm(poses[:, :3, 3] - early[:3, 3], axis=1)
    turn = Rotation.from_matrix(np.einsum("ji,tjk->tik", early[:3, :3], poses[:, :3, :3]))
    moved = (shift > params.release_move_m) | (
        np.degrees(turn.magnitude()) > params.release_move_deg
    )
    run = params.release_run_frames
    sustained = np.convolve(moved.astype(int), np.ones(run, int), "valid") == run
    return (int(np.argmax(sustained)) if sustained.any() else len(poses)), early


def _static_pose(poses: np.ndarray, dist: np.ndarray, params: PriorParams) -> np.ndarray:
    """Return the mean pose over frames clear of the wrists, or over all frames if too few."""
    clear = dist > params.static_hand_clearance_m
    return _mean_pose(poses[clear] if clear.sum() >= params.static_min_frames else poses)


def apply_priors(
    world_T_object: np.ndarray,
    valid: np.ndarray,
    wrists: list[np.ndarray],
    wrist_valid: list[np.ndarray],
    params: PriorParams,
    *,
    rest_hold: bool,
    static: bool,
    evidence: TrackEvidence | None = None,
) -> tuple[np.ndarray, PriorReport]:
    """Return the repaired track and a report; ``rest_hold`` False keeps pre-contact motion.

    ``static`` holds the object at one pose for the whole track instead of the rest-hold.
    ``evidence`` (None: trust every frame, no symmetry) drives the rotation repairs.
    """
    report = PriorReport()
    valid = np.asarray(valid, dtype=bool)
    poses = _interpolate(world_T_object, valid)
    report.invalid_filled = int((~valid).sum())

    bad = _flip_frames(poses, params.flip_rate_deg_per_frame)
    report.flips_repaired = np.flatnonzero(bad).tolist()
    if bad.any():
        poses = _interpolate(poses, ~bad)

    if evidence is not None:
        report.rotation_interpolated = int((~evidence.tracked).sum())
        poses = interpolate_rotation(poses, evidence.tracked)
        if evidence.axis is not None:
            poses = remove_axial_spin(poses, evidence.axis)
            report.axial_spin_removed = True

    if static:
        poses[:] = _static_pose(poses, wrist_distance(poses, wrists, wrist_valid), params)
        report.static = True
        report.rest_until = len(poses)
    elif rest_hold:
        report.rest_until, early = release_frame(poses, params)
        poses[: report.rest_until] = early
    return poses, report
