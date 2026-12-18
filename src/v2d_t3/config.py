"""Typed, strict loaders for the files in config/.

Unknown keys, missing required keys and out-of-range values raise ConfigError naming the file
and the key. Schemas: docs/configuration.md.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from v2d_t3.conventions import episode_id
from v2d_t3.depth.stereo import SgbmParams
from v2d_t3.reconstruction.prepare import TableGravityParams
from v2d_t3.reconstruction.track_priors import BaseCompletion, HandLowpass, PriorParams
from v2d_t3.reconstruction.tracker_recovery import RecoveryParams

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
SPLITS = ("eval", "public")
PICK_SIDES = ("left", "right")
FOCAL_SCALE_RANGE = (0.5, 1.2)
MAX_DEPTH_WINDOW_M = 10.0
# Cork to steel: a density outside this is a typo, not a material.
SOLID_DENSITY_RANGE = (100.0, 8000.0)


class ConfigError(ValueError):
    """A config file is malformed, incomplete or out of range."""


def _load(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    return data


def _check_keys(
    path: Path,
    where: str,
    data: dict[str, Any],
    required: Collection[str],
    optional: Collection[str] = (),
) -> None:
    unknown = set(data) - set(required) - set(optional)
    missing = set(required) - set(data)
    if unknown:
        raise ConfigError(f"{path}: {where} has unknown key(s) {sorted(unknown)}")
    if missing:
        raise ConfigError(f"{path}: {where} is missing key(s) {sorted(missing)}")


def _field_names(cls: type) -> list[str]:
    return [f.name for f in fields(cls)]


@dataclass(frozen=True)
class Paths:
    """Roots of the dataset, the pinned pipeline and MV-SAM3D, the kit and the stage outputs."""

    dataset_root: Path
    pipeline_root: Path
    mv_sam3d_root: Path
    kit_root: Path
    outputs_root: Path

    def recon_episode(self, split: str, index: int) -> Path:
        """Return the reconstruction folder of one episode."""
        return self.outputs_root / "recon" / split / episode_id(index)

    def ground_assets(self) -> Path:
        """Return the folder FlashCHORD mounts as its assets root."""
        return self.outputs_root / "ground" / "assets"


def load_paths(path: Path = CONFIG_DIR / "paths.yaml") -> Paths:
    """Load paths.yaml, apply paths.local.yaml when present, resolve against the repo root."""
    data = _load(path)
    local = Path(path).with_name("paths.local.yaml")
    if local.exists():
        override = _load(local)
        _check_keys(local, "paths override", override, (), _field_names(Paths))
        data.update(override)
    _check_keys(path, "paths", data, _field_names(Paths))
    resolved = {k: Path(v) if Path(v).is_absolute() else REPO_ROOT / v for k, v in data.items()}
    return Paths(**resolved)


@dataclass(frozen=True)
class RigConfig:
    """Camera roles, undistortion, stereo matching and depth fusion settings."""

    colour_camera: str
    undistort_focal_scale: float
    depth_window_m: tuple[float, float]
    scale_smoothing_frames: int
    min_scale_anchors: int
    sgbm: SgbmParams
    table_gravity: TableGravityParams


def _sgbm(path: Path, raw: dict[str, Any], window: tuple[float, float]) -> SgbmParams:
    keys = [k for k in _field_names(SgbmParams) if k not in ("min_depth_m", "max_depth_m")]
    _check_keys(path, "sgbm", raw, keys)
    if raw["num_disparities"] % 16 or raw["block_size"] % 2 == 0:
        raise ConfigError(
            f"{path}: sgbm.num_disparities must be a multiple of 16 and sgbm.block_size odd"
        )
    return SgbmParams(**raw, min_depth_m=window[0], max_depth_m=window[1])


def _table_gravity(path: Path, raw: dict[str, Any]) -> TableGravityParams:
    _check_keys(path, "table_gravity", raw, _field_names(TableGravityParams))
    params = TableGravityParams(**raw)
    if not 0 < params.min_inlier_fraction < 1 or params.every_n_frames < 1:
        raise ConfigError(
            f"{path}: table_gravity.min_inlier_fraction must be in (0, 1) and every_n_frames >= 1"
        )
    return params


def load_rig_config(path: Path = CONFIG_DIR / "rig.yaml") -> RigConfig:
    """Load rig.yaml."""
    data = _load(path)
    _check_keys(path, "rig", data, _field_names(RigConfig))
    lo_scale, hi_scale = FOCAL_SCALE_RANGE
    if not lo_scale <= float(data["undistort_focal_scale"]) <= hi_scale:
        raise ConfigError(f"{path}: undistort_focal_scale must be in {list(FOCAL_SCALE_RANGE)}")
    lo, hi = (float(v) for v in data["depth_window_m"])
    if not 0 < lo < hi <= MAX_DEPTH_WINDOW_M:
        raise ConfigError(f"{path}: depth_window_m must satisfy 0 < lo < hi <= 10")
    smoothing = int(data["scale_smoothing_frames"])
    if smoothing < 1 or smoothing % 2 == 0:
        raise ConfigError(f"{path}: scale_smoothing_frames must be a positive odd integer")
    if int(data["min_scale_anchors"]) < 1:
        raise ConfigError(f"{path}: min_scale_anchors must be positive")
    return RigConfig(
        colour_camera=data["colour_camera"],
        undistort_focal_scale=float(data["undistort_focal_scale"]),
        depth_window_m=(lo, hi),
        scale_smoothing_frames=smoothing,
        min_scale_anchors=int(data["min_scale_anchors"]),
        sgbm=_sgbm(path, data["sgbm"], (lo, hi)),
        table_gravity=_table_gravity(path, data["table_gravity"]),
    )


def load_priors(path: Path = CONFIG_DIR / "priors.yaml") -> PriorParams:
    """Load priors.yaml."""
    data = _load(path)
    _check_keys(path, "priors", data, _field_names(PriorParams))
    names = {}
    for key in ("static_objects", "symmetric_objects"):
        value = data[key]
        if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
            raise ConfigError(f"{path}: {key} must be a list of object names")
        names[key] = tuple(value)
    base = data["base_completion"]
    if not isinstance(base, dict) or set(base) != set(_field_names(BaseCompletion)):
        raise ConfigError(
            f"{path}: base_completion must hold {sorted(_field_names(BaseCompletion))}"
        )
    lowpass = data["hand_lowpass"]
    if not isinstance(lowpass, dict) or set(lowpass) != set(_field_names(HandLowpass)):
        raise ConfigError(f"{path}: hand_lowpass must hold {sorted(_field_names(HandLowpass))}")
    params = PriorParams(
        **{
            **data,
            **names,
            "base_completion": BaseCompletion(**base),
            "hand_lowpass": HandLowpass(**lowpass),
        }
    )
    if not 0 < params.track_min_iou < 1:
        raise ConfigError(f"{path}: track_min_iou must be in (0, 1)")
    if not 0 < base["max_stretch"] <= 1:
        raise ConfigError(f"{path}: base_completion.max_stretch must be in (0, 1]")
    if min(base["min_float_m"], base["stack_tolerance_m"]) <= 0:
        raise ConfigError(f"{path}: base_completion min_float_m and stack_tolerance_m must be > 0")
    counts = (params.hold_early_frames, params.release_run_frames, params.static_min_frames)
    counts += (params.hand_lowpass.order,)
    rates = (params.flip_rate_deg_per_frame, params.final_rotation_rate_deg_per_frame)
    rates += (params.release_move_m, params.release_move_deg)
    rates += (params.wrist_max_jump_m, params.hand_lowpass.hz, params.video_fps_hz)
    if min(*counts, *rates) <= 0:
        raise ConfigError(f"{path}: priors frame counts, rates and release thresholds must be > 0")
    if params.hand_lowpass.hz >= params.video_fps_hz / 2:
        raise ConfigError(f"{path}: hand_lowpass.hz must be below half of video_fps_hz")
    return params


@dataclass(frozen=True)
class MeshSelectionConfig:
    """MV-SAM3D candidate views and seeds, and the silhouette judge's rule."""

    views: int
    view_sets: int
    seeds: tuple[int, ...]
    min_area_ratio: float
    depth_margin_px: int
    judge_frame_step: int
    judge_face_budget: int
    judge_placements: int
    judge_depth_gate_cm: float
    judge_min_iou_gain: float


def _mesh_selection(path: Path, raw: dict[str, Any]) -> MeshSelectionConfig:
    _check_keys(path, "mesh_selection", raw, _field_names(MeshSelectionConfig))
    seeds = raw["seeds"]
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) for s in seeds):
        raise ConfigError(f"{path}: mesh_selection.seeds must be a non-empty list of integers")
    cfg = MeshSelectionConfig(**{**raw, "seeds": tuple(seeds)})
    if not 0 < cfg.min_area_ratio <= 1:
        raise ConfigError(f"{path}: mesh_selection.min_area_ratio must be in (0, 1]")
    counts = (cfg.views, cfg.view_sets, cfg.judge_frame_step, cfg.judge_face_budget)
    if min(*counts, cfg.judge_placements) <= 0:
        raise ConfigError(f"{path}: mesh_selection counts must be positive")
    if min(cfg.depth_margin_px, cfg.judge_depth_gate_cm, cfg.judge_min_iou_gain) < 0:
        raise ConfigError(f"{path}: mesh_selection margins and gates must not be negative")
    return cfg


@dataclass(frozen=True)
class ScaleEstimationConfig:
    """Clear-frame choice and the pipeline's size search settings for v2d-estimate-scale."""

    frames: int
    min_area_ratio: float
    hand_margin_px: int
    oversize_ratio: float
    sink_trigger_m: float
    min_change: float
    search_lo: float
    search_hi: float
    search_samples: int
    search_levels: int


def _scale_estimation(path: Path, raw: dict[str, Any]) -> ScaleEstimationConfig:
    _check_keys(path, "scale_estimation", raw, _field_names(ScaleEstimationConfig))
    cfg = ScaleEstimationConfig(**raw)
    if not 0 < cfg.min_area_ratio <= 1 or not 0 < cfg.search_lo < cfg.search_hi:
        raise ConfigError(f"{path}: scale_estimation ratio must be in (0, 1] and lo < hi")
    if min(cfg.frames, cfg.search_samples, cfg.search_levels) <= 0 or cfg.hand_margin_px < 0:
        raise ConfigError(f"{path}: scale_estimation counts must be positive, margin not negative")
    if cfg.min_change < 0:
        raise ConfigError(f"{path}: scale_estimation.min_change must not be negative")
    if cfg.sink_trigger_m <= 0:
        raise ConfigError(f"{path}: scale_estimation.sink_trigger_m must be > 0")
    if cfg.oversize_ratio < 1:
        raise ConfigError(f"{path}: scale_estimation.oversize_ratio must be at least 1")
    return cfg


@dataclass(frozen=True)
class HandLift:
    """Clearance kept between a hand's lowest robot task frame and the table, and the window."""

    clearance_m: float
    smooth_frames: int


def _hand_lift(path: Path, raw: dict[str, Any]) -> HandLift:
    _check_keys(path, "hand_lift", raw, _field_names(HandLift))
    lift = HandLift(**raw)
    if lift.clearance_m < 0 or lift.smooth_frames < 1 or lift.smooth_frames % 2 == 0:
        raise ConfigError(f"{path}: hand_lift.clearance_m >= 0 and an odd smooth_frames >= 1")
    return lift


@dataclass(frozen=True)
class HandAlign:
    """When a hand is moved down to its object and how far, and the ramp window."""

    trigger_gap_m: float
    move_m: float
    max_shift_m: float
    smooth_frames: int
    nearest_tips: int
    surface_samples: int
    grasp_frames: int
    table_margin_m: float


def _hand_align(path: Path, raw: dict[str, Any]) -> HandAlign:
    _check_keys(path, "hand_align", raw, _field_names(HandAlign))
    align = HandAlign(**raw)
    if align.table_margin_m < 0:
        raise ConfigError(f"{path}: hand_align.table_margin_m must be >= 0")
    if min(align.trigger_gap_m, align.move_m, align.max_shift_m) <= 0:
        raise ConfigError(f"{path}: hand_align trigger_gap_m, move_m and max_shift_m must be > 0")
    if (
        min(align.smooth_frames, align.nearest_tips, align.grasp_frames) < 1
        or align.surface_samples < 100
    ):
        raise ConfigError(f"{path}: hand_align counts must be >= 1 and surface_samples >= 100")
    if align.smooth_frames % 2 == 0:
        raise ConfigError(f"{path}: hand_align.smooth_frames must be odd")
    return align


@dataclass(frozen=True)
class HandAttach:
    """When a carrying hand is held on its object and the ramp back to its own motion."""

    good_gap_m: float
    move_m: float
    move_deg: float
    smooth_frames: int
    nearest_tips: int
    surface_samples: int
    grasp_frames: int


def _hand_attach(path: Path, raw: dict[str, Any]) -> HandAttach:
    _check_keys(path, "hand_attach", raw, _field_names(HandAttach))
    attach = HandAttach(**raw)
    if min(attach.good_gap_m, attach.move_m, attach.move_deg) <= 0:
        raise ConfigError(f"{path}: hand_attach good_gap_m, move_m and move_deg must be > 0")
    if (
        min(attach.smooth_frames, attach.nearest_tips, attach.grasp_frames) < 1
        or attach.surface_samples < 100
    ):
        raise ConfigError(f"{path}: hand_attach counts must be >= 1 and surface_samples >= 100")
    return attach


def _tracker_recovery(path: Path, raw: dict[str, Any]) -> RecoveryParams:
    _check_keys(path, "tracker_recovery", raw, _field_names(RecoveryParams))
    params = RecoveryParams(**raw)
    counts = (params.baseline_frames, params.min_depth_pixels)
    lengths = (params.depth_floor_m, params.baseline_factor, params.tie_tolerance_m)
    if min(*counts, *lengths) <= 0 or params.cooldown_frames < 0:
        raise ConfigError(
            f"{path}: tracker_recovery values must be positive, cooldown not negative"
        )
    return params


@dataclass(frozen=True)
class PipelineConfig:
    """Reconstruction, mesh selection and grounding settings."""

    seed: int
    hand_tracking: str
    interp_max_gap_frames: int
    distinct_box_max_iou: float
    mesh_selection: MeshSelectionConfig
    scale_estimation: ScaleEstimationConfig
    tracker_recovery: RecoveryParams
    hand_lift: HandLift
    hand_align: HandAlign
    hand_attach: HandAttach
    table_top_m: float
    reconstruction_timeout_s: int
    step_timeout_s: int
    retarget_smooth_reference: bool
    retarget_surface_project: bool
    solid_density_kg_m3: dict[str, float]


HAND_TRACKERS = ("hamer", "hawor")


def load_pipeline_config(path: Path = CONFIG_DIR / "pipeline.yaml") -> PipelineConfig:
    """Load pipeline.yaml."""
    data = _load(path)
    _check_keys(path, "pipeline", data, _field_names(PipelineConfig))
    cfg = PipelineConfig(
        **{
            **data,
            "mesh_selection": _mesh_selection(path, data["mesh_selection"]),
            "scale_estimation": _scale_estimation(path, data["scale_estimation"]),
            "tracker_recovery": _tracker_recovery(path, data["tracker_recovery"]),
            "hand_lift": _hand_lift(path, data["hand_lift"]),
            "hand_align": _hand_align(path, data["hand_align"]),
            "hand_attach": _hand_attach(path, data["hand_attach"]),
        }
    )
    if cfg.hand_tracking not in HAND_TRACKERS:
        raise ConfigError(f"{path}: hand_tracking must be one of {list(HAND_TRACKERS)}")
    if not 0 < cfg.distinct_box_max_iou < 1:
        raise ConfigError(f"{path}: distinct_box_max_iou must be in (0, 1)")
    if cfg.table_top_m <= 0:
        raise ConfigError(f"{path}: table_top_m must be > 0 (above the simulator's ground plane)")
    if min(cfg.reconstruction_timeout_s, cfg.step_timeout_s) <= 0:
        raise ConfigError(f"{path}: timeouts must be positive")
    if not all(
        isinstance(flag, bool)
        for flag in (cfg.retarget_smooth_reference, cfg.retarget_surface_project)
    ):
        raise ConfigError(f"{path}: retarget_* options must be true or false")
    for name, density in cfg.solid_density_kg_m3.items():
        if not SOLID_DENSITY_RANGE[0] <= density <= SOLID_DENSITY_RANGE[1]:
            raise ConfigError(
                f"{path}: solid_density_kg_m3.{name} must be in {list(SOLID_DENSITY_RANGE)} kg/m3"
            )
    return cfg


@dataclass(frozen=True)
class ObjectSpec:
    """One object of an episode: detection prompt, reference frame and box overrides."""

    name: str
    prompt: str
    reference_frame: int
    box_xyxy: tuple[int, int, int, int] | None = None
    pick: str | None = None


@dataclass(frozen=True)
class Episode:
    """One public or scored episode and its objects in roster slot order."""

    episode_index: int
    split: str
    objects: tuple[ObjectSpec, ...]
    rest_hold: bool


@dataclass(frozen=True)
class EpisodesConfig:
    """Every episode, keyed by episode index."""

    episodes: dict[int, Episode]

    def select(self, split: str, indices: list[int] | None = None) -> list[Episode]:
        """Return the split's episodes, or the given ones, in index order."""
        in_split = {i: e for i, e in self.episodes.items() if e.split == split}
        if not indices:
            return [in_split[i] for i in sorted(in_split)]
        missing = sorted(set(indices) - set(in_split))
        if missing:
            raise ConfigError(f"episodes not in the {split} split: {missing}")
        return [in_split[i] for i in sorted(set(indices))]


EPISODE_KEYS = ("episode_index", "split", "objects")
EPISODE_OPTIONAL = ("notes", "rest_hold", "reference_frame", "prompt_overrides", "boxes", "pick")


def _objects(
    path: Path, where: str, raw: dict[str, Any], prompts: dict[str, str], reference_frame: int
) -> tuple[ObjectSpec, ...]:
    overrides = raw.get("prompt_overrides", {})
    boxes = raw.get("boxes", {})
    picks = raw.get("pick", {})
    for name, side in picks.items():
        if side not in PICK_SIDES or name not in raw["objects"]:
            raise ConfigError(
                f"{path}: {where}.pick.{name} must be left or right for an object of the episode"
            )
    for key, entries in (("boxes", boxes), ("prompt_overrides", overrides)):
        unknown = sorted(set(entries) - set(raw["objects"]))
        if unknown:
            raise ConfigError(f"{path}: {where}.{key} names objects not in the episode: {unknown}")
    objects = []
    for name in raw["objects"]:
        prompt = overrides.get(name, prompts.get(name))
        if prompt is None:
            raise ConfigError(f"{path}: {where} has no prompt for object {name}")
        box = tuple(int(v) for v in boxes[name]) if name in boxes else None
        if box is not None and len(box) != 4:
            raise ConfigError(f"{path}: {where}.boxes.{name} must be [x0, y0, x1, y1]")
        objects.append(ObjectSpec(name, prompt, reference_frame, box, picks.get(name)))
    return tuple(objects)


def load_episodes(path: Path = CONFIG_DIR / "episodes.yaml") -> EpisodesConfig:
    """Load episodes.yaml."""
    data = _load(path)
    _check_keys(path, "episodes file", data, ("prompts", "defaults", "episodes"))
    defaults: dict[str, Any] = data["defaults"]
    _check_keys(path, "defaults", defaults, ("reference_frame", "rest_hold"))
    out: dict[int, Episode] = {}
    for i, raw in enumerate(data["episodes"]):
        where = f"episodes[{i}]"
        _check_keys(path, where, raw, EPISODE_KEYS, EPISODE_OPTIONAL)
        index = int(raw["episode_index"])
        if index in out:
            raise ConfigError(f"{path}: {where} repeats episode {index}")
        if raw["split"] not in SPLITS:
            raise ConfigError(f"{path}: {where}.split must be eval or public")
        reference_frame = int(raw.get("reference_frame", defaults["reference_frame"]))
        rest_hold = raw.get("rest_hold", defaults["rest_hold"])
        if not isinstance(rest_hold, bool):
            raise ConfigError(f"{path}: {where}.rest_hold must be true or false")
        out[index] = Episode(
            episode_index=index,
            split=raw["split"],
            objects=_objects(path, where, raw, data["prompts"], reference_frame),
            rest_hold=rest_hold,
        )
    return EpisodesConfig(out)
