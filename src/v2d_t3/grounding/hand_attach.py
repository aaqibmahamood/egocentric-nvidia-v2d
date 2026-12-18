"""Keep a carrying hand on its object while the object moves.

The hand and the object are reconstructed separately, so during a carry the reconstructed hand
can drift several centimetres off the object it holds, and those frames often lose their contact
labels. A policy then tracks a hand that is not touching the object, and the force-closure reward,
paid only where the reference labels contact, gives nothing for holding it.

A body moves while it travels over ``move_m`` or turns over ``move_deg`` within ``smooth_frames``.
For each body, a motion segment's carrier is the hand whose nearest fingertips are closest to it
as the segment starts; a segment no hand grips within ``good_gap_m`` is left alone. From the
carrier's first frame within ``good_gap_m`` to the end of the segment, every frame farther than
``good_gap_m`` takes the hand of the last frame within it, moved rigidly with the object; the
hand ramps back to its own motion over ``smooth_frames`` after each held run. Over the same span,
the carrier's contact slots on that body are filled from its nearest labelled frame, moved with
the object. Object motion is never changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from v2d_t3.config import HandAttach
from v2d_t3.conventions import wxyz_to_xyzw, xyzw_to_wxyz
from v2d_t3.grounding.hand_align import moving_frames, nearest_tips, tip_frames

SIDES = ("left", "right")
WORLD_FRAME = "universe"
CONTACT_POINTS = ("object_contact_positions", "link_contact_positions")
CONTACT_NORMALS = ("object_contact_normals", "link_contact_normals")
COPIED = (
    "robot_{side}_finger_joints",
    "robot_{side}_frame_task_errors",
    "mano_{side}_finger_pose",
    "mano_{side}_tips_distance",
    "mano_{side}_fitting_err",
)


@dataclass(frozen=True)
class Pose:
    """One body's pose per frame: rotation matrices (frames, 3, 3) and positions (frames, 3)."""

    rotation: np.ndarray
    position: np.ndarray

    def carry(self, t: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (R, p) of the rigid move taking frame ``k``'s object pose to frame ``t``'s."""
        r = self.rotation[t] @ self.rotation[k].T
        return r, self.position[t] - r @ self.position[k]


def moving_pose(pose: Pose, window: int, travel_m: float, turn_deg: float) -> np.ndarray:
    """Return the frames where the body travels over ``travel_m`` or turns over ``turn_deg``.

    Both are measured against the frames ``window`` before and after.
    """
    frames = np.arange(len(pose.position))
    ahead = np.minimum(frames + window, frames[-1])
    behind = np.maximum(frames - window, 0)
    turn = {
        name: np.degrees(
            np.arccos(
                np.clip(
                    (
                        np.trace(
                            pose.rotation[other] @ pose.rotation.transpose(0, 2, 1),
                            axis1=1,
                            axis2=2,
                        )
                        - 1
                    )
                    / 2,
                    -1.0,
                    1.0,
                )
            )
        )
        for name, other in (("ahead", ahead), ("behind", behind))
    }
    return (
        moving_frames(pose.position, window, travel_m)
        | (turn["ahead"] > turn_deg)
        | (turn["behind"] > turn_deg)
    )


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return the [first, last] frame of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _source_frames(good: np.ndarray, first: int, last: int) -> np.ndarray:
    """Return, per frame of [first, last], the last good frame at or before it (-1 before any)."""
    source = np.full(len(good), -1)
    current = -1
    for t in range(first, last + 1):
        if good[t]:
            current = t
        source[t] = current
    return source


def _weights(held: np.ndarray, smooth_frames: int) -> np.ndarray:
    """Return 1 on held frames, ramping linearly to 0 over ``smooth_frames`` after each run."""
    weight = held.astype(np.float64)
    for _, last in _segments(held):
        for step in range(1, smooth_frames + 1):
            t = last + step
            if t >= len(held) or held[t]:
                break
            weight[t] = max(weight[t], 1.0 - step / (smooth_frames + 1))
    return weight


def _quat_blend(a_wxyz: np.ndarray, b_wxyz: np.ndarray, w: float) -> np.ndarray:
    """Return the normalised blend (1 - w) a + w b of unit quaternions (w-first), sign aligned."""
    b = np.where((a_wxyz * b_wxyz).sum(axis=-1, keepdims=True) < 0, -b_wxyz, b_wxyz)
    q = (1.0 - w) * a_wxyz + w * b
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _rotate_wxyz(r: np.ndarray, q_wxyz: np.ndarray) -> np.ndarray:
    """Return the quaternions (w-first) rotated on the left by the matrix ``r``."""
    turned = Rotation.from_matrix(r) * Rotation.from_quat(wxyz_to_xyzw(q_wxyz))
    return xyzw_to_wxyz(turned.as_quat())


class _Hand:
    """One hand's columns as arrays, edited per frame and written back once."""

    def __init__(self, row: dict[str, Any], side: str) -> None:
        self.side = side
        self.data = {
            key: np.asarray(row[key], dtype=np.float64)
            for key in (
                f"robot_{side}_wrist_position",
                f"robot_{side}_wrist_wxyz",
                f"robot_{side}_frames",
                f"mano_{side}_trans",
                f"mano_{side}_global_orient",
                f"mano_{side}_joints",
                f"mano_{side}_joints_wxyz",
                *(c.format(side=side) for c in COPIED),
            )
        }
        self.moving = np.array([n != WORLD_FRAME for n in row[f"{side}_robot_frame_names"]])
        self.source = {k: v.copy() for k, v in self.data.items()}

    def place(self, t: int, k: int, move: tuple[np.ndarray, np.ndarray], w: float) -> None:
        """Blend frame ``t`` toward frame ``k``'s hand moved by ``move``, with weight ``w``."""
        self._place_robot(t, k, move, w)
        self._place_mano(t, k, move, w)
        for template in COPIED:
            key = template.format(side=self.side)
            self.data[key][t] = (1 - w) * self.source[key][t] + w * self.source[key][k]

    def _place_robot(self, t: int, k: int, move: tuple[np.ndarray, np.ndarray], w: float) -> None:
        r, p = move
        s, d, side, m = self.source, self.data, self.side, self.moving
        pos = f"robot_{side}_wrist_position"
        d[pos][t] = (1 - w) * s[pos][t] + w * (r @ s[pos][k] + p)
        wq = f"robot_{side}_wrist_wxyz"
        d[wq][t] = _quat_blend(s[wq][t], _rotate_wxyz(r, s[wq][k][None])[0], w)
        frames = f"robot_{side}_frames"
        target = s[frames][k][m]
        d[frames][t, m, :3] = (1 - w) * s[frames][t, m, :3] + w * (target[:, :3] @ r.T + p)
        d[frames][t, m, 3:] = _quat_blend(s[frames][t, m, 3:], _rotate_wxyz(r, target[:, 3:]), w)

    def _place_mano(self, t: int, k: int, move: tuple[np.ndarray, np.ndarray], w: float) -> None:
        r, p = move
        s, d, side = self.source, self.data, self.side
        for key in (f"mano_{side}_trans", f"mano_{side}_joints"):
            d[key][t] = (1 - w) * s[key][t] + w * (s[key][k] @ r.T + p)
        jq = f"mano_{side}_joints_wxyz"
        d[jq][t] = _quat_blend(s[jq][t], _rotate_wxyz(r, s[jq][k]), w)
        orient = f"mano_{side}_global_orient"
        moved = xyzw_to_wxyz(
            (Rotation.from_matrix(r) * Rotation.from_rotvec(s[orient][k])).as_quat()
        )
        own = xyzw_to_wxyz(Rotation.from_rotvec(s[orient][t]).as_quat())
        d[orient][t] = Rotation.from_quat(wxyz_to_xyzw(_quat_blend(own, moved, w))).as_rotvec()

    def write(self, row: dict[str, Any]) -> None:
        """Write the edited columns back into the row."""
        for key, values in self.data.items():
            row[key] = values.tolist()


class _Contacts:
    """One hand's contact columns as arrays, with an unedited copy to read sources from."""

    def __init__(self, row: dict[str, Any], side: str) -> None:
        self.side = side
        self.ids = np.asarray(row[f"mano_{side}_object_contact_part_ids"]).copy()
        self.values = {
            k: np.asarray(row[f"mano_{side}_{k}"], dtype=np.float64)
            for k in CONTACT_POINTS + CONTACT_NORMALS
        }
        self.source_ids = self.ids.copy()
        self.source = {k: v.copy() for k, v in self.values.items()}

    def copy_slots(self, t: int, k: int, slots: np.ndarray, body: int, pose: Pose) -> None:
        """Set frame ``t``'s ``slots`` to frame ``k``'s contacts on ``body``, moved with it."""
        r, p = pose.carry(t, k)
        self.ids[t][slots] = body + 1
        for key in CONTACT_POINTS:
            self.values[key][t][slots] = self.source[key][k][slots] @ r.T + p
        for key in CONTACT_NORMALS:
            self.values[key][t][slots] = self.source[key][k][slots] @ r.T

    def write(self, row: dict[str, Any]) -> None:
        """Write the edited columns back into the row."""
        row[f"mano_{self.side}_object_contact_part_ids"] = self.ids.astype(np.int64).tolist()
        for key, values in self.values.items():
            row[f"mano_{self.side}_{key}"] = values.tolist()


def _fill_contacts(
    contacts: _Contacts, body: int, span: list[int], pose: Pose, held: np.ndarray
) -> int:
    """Copy the nearest labelled frame's contacts on ``body`` into ``span``; return frames filled.

    Held frames are rebuilt from the source frame; other frames only gain slots that are empty.
    """
    labelled = [t for t in span if (contacts.source_ids[t] == body + 1).any() and not held[t]]
    if not labelled:
        return 0
    filled = 0
    for t in span:
        k = min(labelled, key=lambda f, t=t: abs(f - t))
        slots = contacts.source_ids[k] == body + 1
        if held[t]:
            contacts.ids[t][contacts.ids[t] == body + 1] = 0
        else:
            slots &= contacts.ids[t] == 0
        if t != k and slots.any():
            contacts.copy_slots(t, k, slots, body, pose)
            filled += 1
    return filled


@dataclass(frozen=True)
class _Segment:
    """One body's motion segment and its carrier's per-frame gaps to the body."""

    body: int
    first: int
    last: int
    gaps: np.ndarray


@dataclass(frozen=True)
class _Plan:
    """Where a segment's carrier is held: per-frame source frame, held mask and blend weight."""

    source: np.ndarray
    held: np.ndarray
    weight: np.ndarray


def _plan(segment: _Segment, attach: HandAttach) -> _Plan:
    """Return the held frames of one segment and the ramp back after each held run."""
    first, last = segment.first, segment.last
    good = segment.gaps <= attach.good_gap_m
    source = _source_frames(good, first, last)
    held = np.zeros(len(good), dtype=bool)
    held[first : last + 1] = (source[first : last + 1] >= 0) & ~good[first : last + 1]
    return _Plan(source, held, _weights(held, attach.smooth_frames))


def _apply(segment: _Segment, plan: _Plan, hand: _Hand, contacts: _Contacts, pose: Pose) -> int:
    """Move the carrier and fill its contacts as planned; return the frames given contacts."""
    for t in np.flatnonzero(plan.weight > 0):
        k = int(plan.source[min(int(t), segment.last)])
        hand.place(int(t), k, pose.carry(int(t), k), float(plan.weight[t]))
    span = [t for t in range(segment.first, segment.last + 1) if plan.source[t] >= 0]
    return _fill_contacts(contacts, segment.body, span, pose, plan.held)


class _Scene:
    """The reference's hands, contacts and fingertips, edited in place and written back once."""

    def __init__(self, row: dict[str, Any]) -> None:
        self.position = np.asarray(row["object_body_position"], dtype=np.float64)
        self.turns = np.asarray(row["object_body_wxyz"], dtype=np.float64)
        self.hands = {side: _Hand(row, side) for side in SIDES}
        self.contacts = {side: _Contacts(row, side) for side in SIDES}
        self.tips = {side: tip_frames(row, side) for side in SIDES}
        self.held = {side: np.zeros(len(self.position), dtype=bool) for side in SIDES}

    def body(
        self, body: int, points: np.ndarray, count: int
    ) -> tuple[Pose, dict[str, np.ndarray]]:
        """Return one body's pose and each hand's per-frame nearest-tip gap to its surface."""
        rot = Rotation.from_quat(wxyz_to_xyzw(self.turns[:, body]))
        surface = np.stack([r.apply(points) for r in rot]) + self.position[:, body, None]
        gaps = {
            side: nearest_tips(frames[:, idx, :3], surface, count)[0]
            for side, (frames, idx) in self.tips.items()
        }
        return Pose(rot.as_matrix(), self.position[:, body]), gaps

    def hold(self, segment: _Segment, side: str, pose: Pose, attach: HandAttach) -> dict[str, Any]:
        """Hold ``side`` through one segment unless it is already held then; return the entry."""
        plan = _plan(segment, attach)
        entry: dict[str, Any] = {
            "frames": [segment.first, segment.last],
            "carrier": side,
            "held_frames": int(plan.held.sum()),
        }
        if (plan.weight > 0)[self.held[side]].any():
            return entry | {"skipped": "hand already held on another body"}
        entry["contact_frames_filled"] = _apply(
            segment, plan, self.hands[side], self.contacts[side], pose
        )
        self.held[side] |= plan.weight > 0
        return entry

    def write(self, row: dict[str, Any]) -> None:
        """Write every edited column back into the row."""
        for side in SIDES:
            self.hands[side].write(row)
            self.contacts[side].write(row)


def attach_hands(
    row: dict[str, Any], meshes: list[np.ndarray], attach: HandAttach
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Hold each carrying hand on its object in place; return a report and each hand's held frames.

    ``meshes`` are surface points per body in the body frame, as ``hand_align.surface_points``.
    """
    scene = _Scene(row)
    report: dict[str, Any] = {}
    for body, points in enumerate(meshes):
        pose, gaps = scene.body(body, points, attach.nearest_tips)
        report[str(body)] = []
        moving = moving_pose(pose, attach.smooth_frames, attach.move_m, attach.move_deg)
        for first, last in _segments(moving):
            onset = slice(first, min(last + 1, first + attach.grasp_frames))
            onset_gap = {side: float(np.median(gaps[side][onset])) for side in SIDES}
            side = min(onset_gap, key=onset_gap.__getitem__)
            if onset_gap[side] > attach.good_gap_m:
                report[str(body)].append({"frames": [first, last], "carrier": None})
                continue
            segment = _Segment(body, first, last, gaps[side])
            report[str(body)].append(scene.hold(segment, side, pose, attach))
    scene.write(row)
    return report, scene.held
