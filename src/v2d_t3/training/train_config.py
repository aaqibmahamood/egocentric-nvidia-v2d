"""FlashCHORD training overrides from config/train.yaml.

The recipe's curriculum boundaries are scaled in proportion to the budget and snapped to
multiples of the world count, so the virtual object controller fades over the same fraction
of training as in the canonical 250M-step run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from v2d_t3.config import REPO_ROOT, ConfigError

RECIPE_STEPS = 250_003_456
CURRICULUM = Path(
    "robotic_grounding/flash_chord/src/flash_chord/configs/curriculum/"
    "tracking_250m_mixed_reset.yaml"
)
CONTACT_REWARDS = ("force_closure", "contact_wrench_support")
KEYS = {
    "world_count",
    "total_environment_steps",
    "replay_capacity_per_world",
    "replay_minimum_per_world",
    "save_interval_environment_steps",
    "njmax",
    "nconmax",
    "motion_speed",
    "seed",
    "contact",
    "tracking",
    "selection",
    "retry",
    "train_timeout_s",
    "evaluate_timeout_s",
}
CONTACT_KEYS = {"reward", "reward_weight", "missed_weight", "unintended_weight"}
TRACKING_KEYS = {
    "object_keypoints_var",
    "object_position_m",
    "object_orientation_rad",
    "wrist_position_m",
    "termination_weight",
    "contact_friction",
    "wrist_kp",
    "wrist_kd",
    "first_frame_reset_probability",
}
SELECTION_KEYS = {"top_k", "repeats"}
RETRY_KEYS = {"mppe_cm", "budget_factor"}


@dataclass(frozen=True)
class ContactConfig:
    """Contact term of the training objective, its weight and the two contact penalties."""

    reward: str
    reward_weight: float
    missed_weight: float
    unintended_weight: float


@dataclass(frozen=True)
class TrackingConfig:
    """Object reward width, training cut-offs, friction, wrist gains and frame-0 reset share."""

    object_keypoints_var: float
    object_position_m: float
    object_orientation_rad: float
    wrist_position_m: float
    termination_weight: float
    contact_friction: float
    wrist_kp: float
    wrist_kd: float
    first_frame_reset_probability: float


@dataclass(frozen=True)
class SelectionConfig:
    """How many of the best checkpoints are evaluated again, and how many more times each."""

    top_k: int
    repeats: int


@dataclass(frozen=True)
class RetryConfig:
    """Retrain once at ``budget_factor`` times the budget if the best MPPE is above ``mppe_cm``."""

    mppe_cm: float
    budget_factor: int


@dataclass(frozen=True)
class TrainConfig:
    """FlashSAC budget, replay, solver limits, contact reward, checkpoint choice and retry rule."""

    world_count: int
    total_environment_steps: int
    replay_capacity_per_world: int
    replay_minimum_per_world: int
    save_interval_environment_steps: int
    njmax: int
    nconmax: int
    motion_speed: float
    seed: int
    contact: ContactConfig
    tracking: TrackingConfig
    selection: SelectionConfig
    retry: RetryConfig
    train_timeout_s: int
    evaluate_timeout_s: int


def _validated_tracking(tracking: dict, source: str) -> TrackingConfig:
    if not isinstance(tracking, dict) or set(tracking) != TRACKING_KEYS:
        raise ConfigError(f"{source}: tracking must hold exactly {sorted(TRACKING_KEYS)}")
    if tracking["termination_weight"] > 0:
        raise ConfigError(f"{source}: tracking.termination_weight must not be positive")
    if min(v for k, v in tracking.items() if k != "termination_weight") <= 0:
        raise ConfigError(f"{source}: tracking limits, gains, width and friction must be positive")
    if tracking["first_frame_reset_probability"] > 1:
        raise ConfigError(f"{source}: tracking.first_frame_reset_probability must be at most 1")
    return TrackingConfig(**tracking)


def _validated(data: dict, source: str) -> TrainConfig:
    unknown, missing = set(data) - KEYS, KEYS - set(data)
    if unknown or missing:
        raise ConfigError(f"{source}: unknown {sorted(unknown)} missing {sorted(missing)}")
    contact = data["contact"]
    if not isinstance(contact, dict) or set(contact) != CONTACT_KEYS:
        raise ConfigError(f"{source}: contact must hold exactly {sorted(CONTACT_KEYS)}")
    if contact["reward"] not in CONTACT_REWARDS:
        raise ConfigError(f"{source}: contact.reward must be one of {list(CONTACT_REWARDS)}")
    if max(contact["missed_weight"], contact["unintended_weight"]) > 0:
        raise ConfigError(f"{source}: contact penalty weights must be zero or negative")
    if min(data["train_timeout_s"], data["evaluate_timeout_s"]) <= 0:
        raise ConfigError(f"{source}: train_timeout_s and evaluate_timeout_s must be positive")
    if data["total_environment_steps"] % data["world_count"]:
        raise ConfigError(f"{source}: total_environment_steps must be a multiple of world_count")
    tracking = _validated_tracking(data["tracking"], source)
    selection = data["selection"]
    if not isinstance(selection, dict) or set(selection) != SELECTION_KEYS:
        raise ConfigError(f"{source}: selection must hold exactly {sorted(SELECTION_KEYS)}")
    if selection["top_k"] < 1 or selection["repeats"] < 0:
        raise ConfigError(f"{source}: selection.top_k must be >= 1 and selection.repeats >= 0")
    retry = data["retry"]
    if not isinstance(retry, dict) or set(retry) != RETRY_KEYS:
        raise ConfigError(f"{source}: retry must hold exactly {sorted(RETRY_KEYS)}")
    return TrainConfig(
        **{
            **data,
            "contact": ContactConfig(**contact),
            "tracking": tracking,
            "selection": SelectionConfig(**selection),
            "retry": RetryConfig(**retry),
        }
    )


def load_train_config(path: Path = REPO_ROOT / "config/train.yaml") -> TrainConfig:
    """Load train.yaml."""
    return _validated(yaml.safe_load(Path(path).read_text(encoding="utf-8")), str(path))


def with_overrides(cfg: TrainConfig, sets: list[str]) -> TrainConfig:
    """Apply ``key=value`` changes (``contact.reward`` for a nested field), cast and validated."""
    data = asdict(cfg)
    for item in sets:
        key, sep, value = item.partition("=")
        *parents, leaf = key.split(".")
        target = data
        for part in parents:
            target = target.get(part) if isinstance(target, dict) else None
        if (
            not sep
            or not isinstance(target, dict)
            or not isinstance(target.get(leaf), int | float | str)
        ):
            raise ConfigError(f"override {item!r}: expected <field>=<value> with a known field")
        target[leaf] = type(target[leaf])(value)
    return _validated(data, f"overrides {sets}")


def recipe_thresholds(pipeline_root: Path) -> list[int]:
    """Read the canonical recipe's curriculum boundaries from the pinned pipeline."""
    data = yaml.safe_load((Path(pipeline_root) / CURRICULUM).read_text(encoding="utf-8"))
    thresholds = [int(t) for t in data["thresholds"]]
    if thresholds[-1] != RECIPE_STEPS:
        raise ConfigError(f"recipe curriculum ends at {thresholds[-1]}, expected {RECIPE_STEPS}")
    return thresholds


def scaled_thresholds(base: list[int], total: int, world_count: int) -> list[int]:
    """Scale recipe boundaries to ``total`` steps, strictly increasing multiples of worlds."""
    out: list[int] = []
    for t in base:
        value = round(t * total / RECIPE_STEPS / world_count) * world_count
        value = max(value, (out[-1] + world_count) if out else world_count)
        out.append(value)
    out[-1] = total
    return out


def _wrist_override(tracking: TrackingConfig) -> str:
    """Return the embodiment's joint table with new position gains; all else is the recipe's."""
    gains = f"kp:{tracking.wrist_kp},kd:{tracking.wrist_kd},effort_limit:45.0"
    rotation = "wrist_rotvec:{mode:effort,kp:25.0,kd:6.0,effort_limit:45.0}"
    return (
        f"+embodiment.config.joint_overrides={{wrist_x:{{{gains}}},wrist_y:{{{gains}}},"
        f"wrist_z:{{{gains},default_pos:0.5}},right_wrist_y:{{default_pos:0.25}},"
        f"left_wrist_y:{{default_pos:-0.25}},{rotation}}}"
    )


def hydra_overrides(
    cfg: TrainConfig, thresholds: list[int], parquet: str, output_dir: str
) -> list[str]:
    """Return FlashSAC Hydra overrides; the budget is the last curriculum boundary."""
    total = thresholds[-1]
    save_interval = cfg.save_interval_environment_steps
    overrides = [
        "experiment=sharpa_flash_sac",
        f"task.parquet='{parquet}'",
        f"task.motion_speed={cfg.motion_speed}",
        f"reset.seed={cfg.seed}",
        f"scene.world_count={cfg.world_count}",
        f"training.total_environment_steps={total}",
        f"training.replay.capacity={cfg.world_count * cfg.replay_capacity_per_world}",
        f"training.replay.minimum_size={cfg.world_count * cfg.replay_minimum_per_world}",
        f"training.checkpoint.save_interval_environment_steps={save_interval}",
        f"sim.njmax={cfg.njmax}",
        f"sim.nconmax={cfg.nconmax}",
        f"objective.object_keypoints.var={cfg.tracking.object_keypoints_var}",
        f"termination.object_position.threshold={cfg.tracking.object_position_m}",
        f"termination.object_orientation.threshold={cfg.tracking.object_orientation_rad}",
        f"termination.wrist_position.threshold={cfg.tracking.wrist_position_m}",
        f"scene.contact_friction={cfg.tracking.contact_friction}",
        f"reset.reset_to_first_frame_probability={cfg.tracking.first_frame_reset_probability}",
        _wrist_override(cfg.tracking),
        "curriculum.thresholds=[" + ",".join(str(t) for t in thresholds) + "]",
        f"output_dir={output_dir}",
        # Training metrics go to an offline log beside the checkpoints; nothing is uploaded.
        "logging.mode=offline",
        "logging.upload_checkpoints=false",
    ]
    for stage in range(len(thresholds)):
        weights = f"curriculum.stages.{stage}.objective_weights"
        overrides += [
            f"{weights}.missed_contact={cfg.contact.missed_weight}",
            f"{weights}.unintended_contact={cfg.contact.unintended_weight}",
            f"{weights}.termination={cfg.tracking.termination_weight}",
        ]
    if cfg.contact.reward == "force_closure":
        overrides += [
            "objective.contact_wrench_support.weight=0.0",
            "objective.force_closure.enabled=true",
            f"objective.force_closure.weight={cfg.contact.reward_weight}",
        ]
    else:
        overrides += [f"objective.contact_wrench_support.weight={cfg.contact.reward_weight}"]
    return overrides
