"""Merge single-object processed references of one episode into one multi-body reference.

Each object is reconstructed, loaded and retargeted on its own, but all objects share one
camera trajectory and gravity, so their worlds differ only by the loader's per-object
translation (xy centring and object bottom to z = 0). The merge moves every other object into
the primary object's world with the frame-0 loader offsets, keeps the primary's hands and
robot motion, takes each contact from the primary or else the first other object in contact
(part id = 1-based body index), writes one row with B bodies at the evaluator's reference
rate, and writes one table disk under every body's travel. FlashCHORD accepts independent
rigid bodies with one URDF each and an all-zero articulation placeholder.

Hands reconstructed below the table top cannot be followed in simulation (the table blocks the
hand, the wrist leaves its reference and the episode terminates). Out of contact, a hand whose
lowest robot task frame is under the table plus a clearance is lifted by the difference; the
lift is smoothed over time and ramps to zero around contact frames, which are left as they are.
Last, the whole scene is raised so the table top sits at a configured height clear of the
simulator's ground plane, which would otherwise overlap the table and shake the objects.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from v2d_t3.config import HandAlign, HandAttach, HandLift
from v2d_t3.conventions import wxyz_to_xyzw
from v2d_t3.grounding.hand_align import hand_shift, surface_points
from v2d_t3.grounding.hand_attach import attach_hands
from v2d_t3.training.flashchord_client import CONTAINER_ASSETS

SIDES = ("left", "right")
SHIFTED = ("link_contact_positions", "object_contact_positions")
UNSHIFTED = ("link_contact_normals", "object_contact_normals")
REFERENCE_FPS = 20.0
MAX_ROTATION_GAP_DEG = 0.5
SUPPORT_THICKNESS_M = 0.01
# Hand columns that hold world positions and move with a lifted hand; the robot task frames
# move too, except the fixed world frame.
HAND_POSITIONS = ("trans", "joints")
WORLD_FRAME = "universe"
OBJECT_POSITIONS = ("object_body_position", "object_root_position")
PROCESSED = "human_motion_data/ego_recon/processed"
STAGE = "human_motion_data/ego_recon/reconstructed_stage"


@dataclass(frozen=True)
class ObjectInput:
    """One object's processed reference, the bundle it was loaded from and its assets."""

    name: str
    parquet: Path
    bundle_npz: Path
    asset_dir: Path
    sequence: str


@dataclass(frozen=True)
class Placement:
    """How the hands and the scene are placed against the table; None skips a step."""

    hand_lift: HandLift | None = None
    hand_align: HandAlign | None = None
    table_top_m: float | None = None
    hand_attach: HandAttach | None = None


NO_PLACEMENT = Placement()


@dataclass(frozen=True)
class SupportDisk:
    """A thin collision cylinder whose top face is at ``top_z``."""

    name: str
    centre_xy: np.ndarray
    top_z: float
    radius: float


def lift_profile(
    lowest_z: np.ndarray, contact: np.ndarray, top_z: float, lift: HandLift
) -> np.ndarray:
    """Return the per-frame lift that keeps a hand ``clearance_m`` above the table out of contact.

    The need is spread with a rolling maximum, then averaged over ``smooth_frames``: it never
    undercuts the need away from contact and adds no frame-to-frame jump. Contact frames get
    none; the lift ramps down linearly over ``smooth_frames`` before and after each of them,
    so a grasp or release never jumps.
    """
    need = np.where(contact, 0.0, np.clip(top_z + lift.clearance_m - lowest_z, 0.0, None))
    half = lift.smooth_frames // 2
    padded = np.pad(need, half, mode="edge")
    spread = np.array([padded[t : t + 2 * half + 1].max() for t in range(len(need))])
    padded = np.pad(spread, half, mode="edge")
    smooth = np.convolve(padded, np.ones(2 * half + 1) / (2 * half + 1), mode="valid")
    if not contact.any():
        return smooth
    frames = np.arange(len(need))
    gap = np.abs(frames[:, None] - np.flatnonzero(contact)[None, :]).min(axis=1)
    return smooth * np.clip(gap / lift.smooth_frames, 0.0, 1.0)


def _shift_z(row: dict[str, Any], keys: list[str], dz: np.ndarray) -> None:
    """Add the per-frame ``dz`` to the z of each world-position column, in place."""
    for key in keys:
        values = np.asarray(row[key], dtype=np.float64)
        values[..., 2] += dz.reshape((-1,) + (1,) * (values.ndim - 2))
        row[key] = values.tolist()


def _shift_contacts_z(row: dict[str, Any], side: str, key: str, dz: np.ndarray) -> None:
    """Add the per-frame ``dz`` to one hand's active contact slots; empty slots stay zero."""
    values = np.asarray(row[f"mano_{side}_{key}"], dtype=np.float64)
    active = np.asarray(row[f"mano_{side}_object_contact_part_ids"]) > 0
    values[..., 2] += dz[:, None] * active
    row[f"mano_{side}_{key}"] = values.tolist()


def _shift_hand_z(row: dict[str, Any], side: str, dz: np.ndarray) -> None:
    """Move one hand by the per-frame ``dz``: MANO positions, contacts, robot wrist and frames."""
    _shift_z(
        row, [f"mano_{side}_{k}" for k in HAND_POSITIONS] + [f"robot_{side}_wrist_position"], dz
    )
    _shift_contacts_z(row, side, "link_contact_positions", dz)
    frames = np.asarray(row[f"robot_{side}_frames"], dtype=np.float64)
    moving = np.array([name != WORLD_FRAME for name in row[f"{side}_robot_frame_names"]])
    frames[:, moving, 2] += dz[:, None]
    row[f"robot_{side}_frames"] = frames.tolist()


def align_hands(
    row: dict[str, Any], meshes: list[np.ndarray], align: HandAlign, table_top_z: float
) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    """Move each hand down to its object in place; return the outcomes and the held frames.

    A hand is never moved below ``table_margin_m`` under the table top, so a hand the table
    would block is left to the lift step.
    """
    outcome, held = {}, {}
    for side in SIDES:
        frames = np.asarray(row[f"robot_{side}_frames"], dtype=np.float64)
        moving = np.array([name != WORLD_FRAME for name in row[f"{side}_robot_frame_names"]])
        lowest = frames[:, moving, 2].min(axis=1)
        reach = np.clip(lowest - (table_top_z - align.table_margin_m), 0.0, None)
        shift, outcome[side] = hand_shift(row, side, meshes, align, reach)
        held[side] = shift != 0
        if outcome[side] == "aligned":
            _shift_hand_z(row, side, shift)
    return outcome, held


def _align(
    row: dict[str, Any], objects: list[ObjectInput], align: HandAlign | None, table_top_z: float
) -> tuple[dict[str, str], dict[str, np.ndarray] | None]:
    """Align the hands to the objects' meshes when configured; return the outcomes and holds."""
    if align is None:
        return {}, None
    meshes = [
        surface_points(str(o.asset_dir / f"{o.sequence}.obj"), align.surface_samples)
        for o in objects
    ]
    return align_hands(row, meshes, align, table_top_z)


def lift_hands(
    row: dict[str, Any],
    top_z: float,
    lift: HandLift,
    held: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Lift each hand above the table where it is out of contact, in place; return the max lift.

    Frames in ``held`` count as contact: an aligned grasp is not lifted away from its object.
    """
    report = {}
    for side in SIDES:
        frames = np.asarray(row[f"robot_{side}_frames"], dtype=np.float64)
        moving = np.array([name != WORLD_FRAME for name in row[f"{side}_robot_frame_names"]])
        contact = (np.asarray(row[f"mano_{side}_object_contact_part_ids"]) > 0).any(axis=1)
        if held is not None:
            contact = contact | held[side]
        dz = lift_profile(frames[:, moving, 2].min(axis=1), contact, top_z, lift)
        _shift_hand_z(row, side, dz)
        report[side] = float(dz.max())
    return report


def raise_scene(row: dict[str, Any], dz: float) -> None:
    """Move the whole scene up by ``dz``: objects, both hands and every contact point, in place."""
    frames = np.full(len(row["object_body_position"]), dz)
    _shift_z(row, list(OBJECT_POSITIONS), frames)
    for side in SIDES:
        _shift_contacts_z(row, side, "object_contact_positions", frames)
        _shift_hand_z(row, side, frames)


def _place(
    row: dict[str, Any],
    objects: list[ObjectInput],
    table: SupportDisk,
    settings: Placement,
) -> tuple[SupportDisk, dict[str, Any]]:
    """Align and lift the hands, then raise the scene to the table top; return table, report."""
    aligned, held = _align(row, objects, settings.hand_align, table.top_z)
    attached = {}
    if settings.hand_attach is not None:
        meshes = [
            surface_points(
                str(o.asset_dir / f"{o.sequence}.obj"), settings.hand_attach.surface_samples
            )
            for o in objects
        ]
        attached, kept = attach_hands(row, meshes, settings.hand_attach)
        held = kept if held is None else {s: held[s] | kept[s] for s in SIDES}
    lifted = {}
    if settings.hand_lift is not None:
        lifted = lift_hands(row, table.top_z, settings.hand_lift, held)
    report = {"hand_align": aligned, "hand_attach": attached, "hand_lift_max_m": lifted}
    if settings.table_top_m is None:
        return table, report
    raise_scene(row, settings.table_top_m - table.top_z)
    return replace(table, top_z=settings.table_top_m), report


def _check_frame_counts(rows: list[dict[str, Any]]) -> None:
    """Raise when the objects' references differ in length."""
    lengths = {len(r["object_body_position"]) for r in rows}
    if len(lengths) != 1:
        raise ValueError(f"objects have different frame counts {sorted(lengths)}")


def _row(path: Path) -> dict[str, Any]:
    rows = pq.read_table(path).to_pylist()
    if len(rows) != 1:
        raise ValueError(f"{path}: expected one sequence row, found {len(rows)}")
    return rows[0]


def loader_offset(row: dict[str, Any], bundle_npz: Path) -> tuple[np.ndarray, float]:
    """Return the loader's frame-0 translation and its rotation gap to the bundle in degrees."""
    with np.load(bundle_npz) as npz:
        world_T_object = np.asarray(npz["object_to_world_transform"], dtype=np.float64)[0]
    pos = np.asarray(row["object_body_position"], dtype=np.float64)[0, 0]
    wxyz = np.asarray(row["object_body_wxyz"], dtype=np.float64)[0, 0]
    rotation = Rotation.from_quat(wxyz_to_xyzw(wxyz)).as_matrix()
    gap = Rotation.from_matrix(rotation @ world_T_object[:3, :3].T).magnitude()
    return pos - world_T_object[:3, 3], float(np.degrees(gap))


def support_usda(disks: list[SupportDisk]) -> str:
    """Return USDA text with one collision cylinder per disk."""
    prims = []
    for disk in disks:
        centre_z = disk.top_z - SUPPORT_THICKNESS_M / 2
        x, y = disk.centre_xy
        prims.append(
            f'    def Cylinder "{disk.name}" (\n'
            '        prepend apiSchemas = ["PhysicsCollisionAPI"]\n'
            "    )\n"
            "    {\n"
            '        uniform token axis = "Z"\n'
            f"        double height = {SUPPORT_THICKNESS_M}\n"
            f"        double radius = {disk.radius:.6f}\n"
            f"        double3 xformOp:translate = ({x:.6f}, {y:.6f}, {centre_z:.6f})\n"
            '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
            "    }"
        )
    header = '#usda 1.0\n(\n    defaultPrim = "support_surfaces"\n    metersPerUnit = 1\n'
    header += '    upAxis = "Z"\n)\n\ndef Xform "support_surfaces"\n{\n'
    return header + "\n".join(prims) + "\n}\n"


def _primary_shifts(objects: list[ObjectInput], rows: list[dict[str, Any]]) -> list[np.ndarray]:
    """Return per body the translation that moves it into the primary object's world."""
    offsets = []
    for obj, row in zip(objects, rows, strict=True):
        offset, gap = loader_offset(row, obj.bundle_npz)
        if gap > MAX_ROTATION_GAP_DEG:
            raise ValueError(
                f"{obj.name}: loader rotated the world by {gap:.2f} deg; "
                "load with --no_ground_align"
            )
        offsets.append(offset)
    return [offsets[0] - offset for offset in offsets]


def _merge_contacts(
    primary: dict[str, Any], rows: list[dict[str, Any]], shifts: list[np.ndarray]
) -> None:
    """Fill the primary's empty contacts from other bodies, in place."""
    for side in SIDES:
        part = np.asarray(primary[f"mano_{side}_object_contact_part_ids"], dtype=np.int32)
        values = {
            k: np.asarray(primary[f"mano_{side}_{k}"], dtype=np.float64)
            for k in SHIFTED + UNSHIFTED
        }
        for body, row in enumerate(rows[1:], start=2):
            other = np.asarray(row[f"mano_{side}_object_contact_part_ids"], dtype=np.int32)
            take = (part == 0) & (other > 0)
            part[take] = body
            for k in SHIFTED + UNSHIFTED:
                source = np.asarray(row[f"mano_{side}_{k}"], dtype=np.float64)
                if k in SHIFTED:
                    source = source + shifts[body - 1]
                values[k][take] = source[take]
        primary[f"mano_{side}_object_contact_part_ids"] = part.tolist()
        for k, v in values.items():
            primary[f"mano_{side}_{k}"] = v.tolist()


def _copy_assets(
    objects: list[ObjectInput], processed: Path, container_assets_root: str
) -> dict[str, list[str]]:
    """Copy each object's mesh, URDF and textures; return the per-body name and path columns."""
    columns: dict[str, list[str]] = {"names": [], "meshes": [], "urdfs": []}
    for obj in objects:
        for path in obj.asset_dir.glob(f"{obj.sequence}*"):
            if path.is_file():
                shutil.copy2(path, processed / path.name)
        # The roster name: the kit packer checks each rollout body name against it.
        columns["names"].append(obj.name)
        columns["meshes"].append(f"{container_assets_root}/{PROCESSED}/{obj.sequence}.obj")
        columns["urdfs"].append(f"{container_assets_root}/{PROCESSED}/{obj.sequence}_rigid.urdf")
    return columns


def _table_disk(
    positions: list[np.ndarray], shifts: list[np.ndarray], radii: list[float], margin_m: float
) -> SupportDisk:
    """Return one table disk at the lowest body's frame-0 bottom covering all travel.

    The loader puts each object's frame-0 bottom at z = 0, so in the primary world body i's
    bottom is at shift_i z; an object already in the hand sits above the table.
    """
    all_xy = np.concatenate([p[:, :2] for p in positions])
    centre = all_xy.mean(axis=0)
    reach = float(np.linalg.norm(all_xy - centre, axis=1).max())
    top_z = min(0.0, *(float(s[2]) for s in shifts))
    return SupportDisk("table", centre, top_z, reach + max(radii) + margin_m)


def _write_reference(row: dict[str, Any], out: Path, schema_source: Path) -> Path:
    """Replace the partition's parquet with the merged row, keeping the source schema."""
    for stale in out.parent.glob("*.parquet"):
        stale.unlink()
    schema = pq.read_table(schema_source).schema
    pq.write_table(pa.Table.from_pylist([row], schema=schema), out)
    return out


def merge_episode(
    objects: list[ObjectInput],
    sequence_id: str,
    assets_root: Path,
    container_assets_root: str = CONTAINER_ASSETS,
    margin_m: float = 0.05,
    placement: Placement = NO_PLACEMENT,
) -> dict[str, Any]:
    """Write the merged reference, object assets and support under ``assets_root``.

    ``assets_root`` is the folder FlashCHORD mounts as its assets root. Returns a run summary.
    """
    if not objects:
        raise ValueError("no objects to merge")
    rows = [_row(o.parquet) for o in objects]
    _check_frame_counts(rows)
    shifts = _primary_shifts(objects, rows)
    positions = [
        np.asarray(r["object_body_position"], dtype=np.float64)[:, 0] + shift
        for r, shift in zip(rows, shifts, strict=True)
    ]
    radii = [float(r["object_mesh_radius"][0]) for r in rows]
    primary = dict(rows[0])
    _merge_contacts(primary, rows, shifts)

    partition = assets_root / PROCESSED / f"sequence_id={sequence_id}" / "robot_name=sharpa_wave"
    stage = assets_root / STAGE
    for folder in (partition, stage):
        folder.mkdir(parents=True, exist_ok=True)
    columns = _copy_assets(objects, assets_root / PROCESSED, container_assets_root)
    primary.update(
        {
            "fps": REFERENCE_FPS,
            "object_name": sequence_id,
            "safe_object_name": sequence_id,
            "object_body_names": columns["names"],
            "safe_object_body_names": columns["names"],
            "object_mesh_paths": columns["meshes"],
            "object_urdf_paths": columns["urdfs"],
            "object_mesh_radius": radii,
            "object_articulation": [0.0] * len(positions[0]),
            "object_body_position": np.stack(positions, axis=1).tolist(),
            "object_body_wxyz": np.stack(
                [np.asarray(r["object_body_wxyz"], dtype=np.float64)[:, 0] for r in rows], axis=1
            ).tolist(),
        }
    )
    table, report = _place(
        primary, objects, _table_disk(positions, shifts, radii, margin_m), placement
    )
    out = _write_reference(primary, partition / f"{sequence_id}-0.parquet", objects[0].parquet)
    (stage / f"{sequence_id}_sharpa_wave_support.usda").write_text(
        support_usda([table]), encoding="utf-8"
    )
    return {
        "sequence_id": sequence_id,
        "bodies": columns["names"],
        "frames": len(positions[0]),
        "shifts": [s.tolist() for s in shifts],
        "table_z_m": table.top_z,
        **report,
        "parquet": str(out),
    }
