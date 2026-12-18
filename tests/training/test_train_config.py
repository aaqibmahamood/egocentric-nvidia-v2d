"""FlashCHORD training overrides and curriculum scaling."""

from pathlib import Path

import pytest

from v2d_t3.config import ConfigError
from v2d_t3.training.train_config import (
    RECIPE_STEPS,
    hydra_overrides,
    load_train_config,
    recipe_thresholds,
    scaled_thresholds,
    with_overrides,
)

REPO = Path(__file__).resolve().parents[2]


def test_scaled_thresholds_keep_fractions_and_end_at_budget():
    """Scaled boundaries keep their budget fractions and end at the budget."""
    base = [19660800, 34406400, 137625600, 200007680, RECIPE_STEPS]
    out = scaled_thresholds(base, 40265728, 2048)
    assert out[-1] == 40265728
    assert all(t % 2048 == 0 for t in out)
    assert out == sorted(out) and len(set(out)) == len(out)
    assert abs(out[0] / 40265728 - base[0] / RECIPE_STEPS) < 1e-3


def test_recipe_scaling_at_40m_and_512_worlds():
    """At 40M steps and 512 worlds the recipe's boundaries scale and snap to these steps."""
    pipeline = REPO / "external/video_to_data"
    if not pipeline.exists():
        pytest.skip("pipeline not fetched")
    assert scaled_thresholds(recipe_thresholds(pipeline), 40265728, 512) == [
        3166720, 5541376, 7916544, 10291200, 12666368, 15041024,
        17416192, 19791360, 22166016, 32213504, 40265728,
    ]  # fmt: skip


def test_repo_recipe_and_overrides():
    """The pinned recipe and the repo config produce the expected overrides."""
    pipeline = REPO / "external/video_to_data"
    if not pipeline.exists():
        pytest.skip("pipeline not fetched")
    cfg = load_train_config()
    thresholds = scaled_thresholds(
        recipe_thresholds(pipeline), cfg.total_environment_steps, cfg.world_count
    )
    assert len(thresholds) == 11
    overrides = hydra_overrides(cfg, thresholds, "/v2d/assets/x.parquet", "/workspace/runs/x")
    joined = " ".join(overrides)
    assert "scene.world_count=512" in joined
    assert "objective.force_closure.enabled=true" in joined
    assert "training.replay.capacity=524288" in joined
    assert "logging.mode=offline" in joined and "logging.upload_checkpoints=false" in joined
    penalties = [o for o in overrides if ".objective_weights." in o]
    assert len(penalties) == 3 * len(thresholds)
    assert "curriculum.stages.10.objective_weights.termination=-100.0" in penalties
    assert f"objective.object_keypoints.var={cfg.tracking.object_keypoints_var}" in joined
    assert (
        f"termination.object_orientation.threshold={cfg.tracking.object_orientation_rad}" in joined
    )
    assert f"scene.contact_friction={cfg.tracking.contact_friction}" in joined
    assert (
        f"reset.reset_to_first_frame_probability={cfg.tracking.first_frame_reset_probability}"
        in joined
    )
    assert (
        f"wrist_x:{{kp:{cfg.tracking.wrist_kp},kd:{cfg.tracking.wrist_kd},effort_limit:45.0}}"
        in joined
    )
    assert "wrist_rotvec:{mode:effort,kp:25.0,kd:6.0,effort_limit:45.0}" in joined
    assert "curriculum.stages.10.objective_weights.unintended_contact=0.0" in penalties
    assert "curriculum.stages.0.objective_weights.missed_contact=0.0" in penalties
    total = 2 * cfg.total_environment_steps
    doubled = scaled_thresholds(recipe_thresholds(pipeline), total, cfg.world_count)
    joined = " ".join(hydra_overrides(cfg, doubled, "p", "o"))
    assert f"training.total_environment_steps={total}" in joined


def test_with_overrides_casts_and_validates():
    """Overrides are cast to field types and the result is validated."""
    cfg = load_train_config()
    changed = with_overrides(
        cfg,
        [
            "contact.reward=contact_wrench_support",
            "motion_speed=0.5",
            "total_environment_steps=80531456",
        ],
    )
    assert changed.contact.reward == "contact_wrench_support"
    assert changed.motion_speed == 0.5 and changed.total_environment_steps == 80531456
    assert with_overrides(cfg, []) == cfg
    for bad in (
        ["contact.reward=wrench"],
        ["contact=1"],
        ["contact.unknown=1"],
        ["contact.unintended_weight=1.0"],
        ["selection.top_k=0"],
        ["unknown=1"],
        ["seed"],
        ["total_environment_steps=40265729"],
        ["tracking.wrist_kp=0"],
        ["tracking.termination_weight=1"],
        ["tracking.object_keypoints_var=0"],
        ["tracking.first_frame_reset_probability=1.5"],
    ):
        with pytest.raises(ConfigError):
            with_overrides(cfg, bad)
