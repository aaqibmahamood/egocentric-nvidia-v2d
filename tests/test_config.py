"""Config loaders accept the repo's files and reject malformed ones."""

import json
from pathlib import Path

import pytest
import yaml

from v2d_t3 import config
from v2d_t3.conventions import load_roster

REPO = Path(__file__).resolve().parents[1]


def test_repo_configs_load():
    """Every config file in the repo loads and validates."""
    assert config.load_rig_config().undistort_focal_scale == 0.85
    episodes = config.load_episodes()
    assert len(episodes.select("eval")) == 20
    assert len(episodes.select("public")) == 20


def test_scored_episodes_match_the_kit_roster():
    """Scored episodes list the kit roster's objects in slot order."""
    roster_path = REPO / "external/v2d_submission_kit/data/track_3_evaluation_objects.json"
    if not roster_path.exists():
        pytest.skip("kit not unpacked")
    roster = load_roster(roster_path)
    episodes = config.load_episodes()
    for ep in episodes.select("eval"):
        assert [o.name for o in ep.objects] == roster[ep.episode_index]


def _write(tmp_path, data, name="rig.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data))
    return path


def test_rig_unknown_key_rejected(tmp_path):
    """An unknown rig key fails at load, naming the key."""
    data = yaml.safe_load((REPO / "config/rig.yaml").read_text())
    data["focal_scale_typo"] = 1.0
    with pytest.raises(config.ConfigError, match="unknown key"):
        config.load_rig_config(_write(tmp_path, data))


def test_rig_missing_key_rejected(tmp_path):
    """A missing rig key fails at load, naming the key."""
    data = yaml.safe_load((REPO / "config/rig.yaml").read_text())
    del data["colour_camera"]
    with pytest.raises(config.ConfigError, match="missing key"):
        config.load_rig_config(_write(tmp_path, data))


def test_rig_out_of_range_rejected(tmp_path):
    """An SGBM disparity range that is not a multiple of 16 fails at load."""
    data = yaml.safe_load((REPO / "config/rig.yaml").read_text())
    data["sgbm"]["num_disparities"] = 100
    with pytest.raises(config.ConfigError, match="multiple of 16"):
        config.load_rig_config(_write(tmp_path, data))


def test_episode_without_prompt_rejected(tmp_path):
    """An object with no detection prompt fails at load."""
    data = {
        "prompts": {},
        "defaults": {"reference_frame": 0, "rest_hold": True},
        "episodes": [{"episode_index": 1, "split": "eval", "objects": ["mystery"]}],
    }
    with pytest.raises(config.ConfigError, match="no prompt"):
        config.load_episodes(_write(tmp_path, data, "episodes.yaml"))


def test_quoted_rest_hold_rejected(tmp_path):
    """A quoted "false" would read as true, so rest_hold must be a boolean."""
    data = {
        "prompts": {"blue_cup": "blue cup"},
        "defaults": {"reference_frame": 0, "rest_hold": True},
        "episodes": [
            {"episode_index": 1, "split": "eval", "objects": ["blue_cup"], "rest_hold": "false"}
        ],
    }
    with pytest.raises(config.ConfigError, match="rest_hold must be true or false"):
        config.load_episodes(_write(tmp_path, data, "episodes.yaml"))


def test_episode_box_parsed(tmp_path):
    """An explicit box is parsed into the object spec."""
    data = {
        "prompts": {"a": "thing"},
        "defaults": {"reference_frame": 0, "rest_hold": True},
        "episodes": [
            {"episode_index": 1, "split": "eval", "objects": ["a"], "boxes": {"a": [1, 2, 3, 4]}}
        ],
    }
    ep = config.load_episodes(_write(tmp_path, data, "episodes.yaml")).episodes[1]
    assert ep.objects[0].box_xyxy == (1, 2, 3, 4)
    assert json.dumps(ep.objects[0].prompt) == '"thing"'


def test_select_returns_split_in_index_order_and_rejects_unknown():
    """Selection keeps one split in index order and rejects indices outside it."""
    episodes = config.load_episodes()
    public = episodes.select("public")
    assert [e.episode_index for e in public] == sorted(e.episode_index for e in public)
    assert {e.split for e in public} == {"public"}
    assert [e.episode_index for e in episodes.select("public", [43, 41])] == [41, 43]
    with pytest.raises(config.ConfigError, match="not in the eval split"):
        episodes.select("eval", [41])


def test_priors_reject_non_positive_release(tmp_path):
    """A non-positive release distance fails at load."""
    data = yaml.safe_load((REPO / "config/priors.yaml").read_text())
    data["release_move_m"] = 0.0
    with pytest.raises(config.ConfigError, match="must be > 0"):
        config.load_priors(_write(tmp_path, data))


def test_static_objects_are_known_objects():
    """Every static object name is an object of the episode config."""
    names = {o.name for ep in config.load_episodes().episodes.values() for o in ep.objects}
    assert set(config.load_priors().static_objects) <= names


def test_solid_density_objects_are_known_objects():
    """Every object given a solid density is an object of the episode config."""
    names = {o.name for ep in config.load_episodes().episodes.values() for o in ep.objects}
    assert set(config.load_pipeline_config().solid_density_kg_m3) <= names


def test_solid_density_out_of_range_rejected(tmp_path) -> None:
    """A density outside cork to steel is a typo; it fails at load naming the object."""
    text = (config.CONFIG_DIR / "pipeline.yaml").read_text(encoding="utf-8")
    assert "wooden_spoon: 700.0" in text
    bad = tmp_path / "pipeline.yaml"
    bad.write_text(text.replace("wooden_spoon: 700.0", "wooden_spoon: 0.7"), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="solid_density_kg_m3.wooden_spoon"):
        config.load_pipeline_config(bad)


def test_symmetric_objects_are_known_objects():
    """Every symmetric object name is an object of the episode config."""
    names = {o.name for ep in config.load_episodes().episodes.values() for o in ep.objects}
    assert set(config.load_priors().symmetric_objects) <= names


def test_priors_reject_track_min_iou_out_of_range(tmp_path):
    """An IoU bound outside (0, 1) fails at load."""
    data = yaml.safe_load((REPO / "config/priors.yaml").read_text())
    data["track_min_iou"] = 1.2
    with pytest.raises(config.ConfigError, match="track_min_iou"):
        config.load_priors(_write(tmp_path, data))


def test_priors_reject_static_objects_not_a_list(tmp_path):
    """A bare name instead of a list fails at load."""
    data = yaml.safe_load((REPO / "config/priors.yaml").read_text())
    data["static_objects"] = "plastic_dish_rack"
    with pytest.raises(config.ConfigError, match="static_objects"):
        config.load_priors(_write(tmp_path, data))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("seeds: [42, 2, 3]", "seeds: []"),
        ("min_area_ratio: 0.5", "min_area_ratio: 1.5"),
    ],
)
def test_bad_mesh_selection_rejected(tmp_path, old: str, new: str) -> None:
    """Empty seeds or an area ratio above one fail at load, naming the mesh_selection key."""
    text = (config.CONFIG_DIR / "pipeline.yaml").read_text(encoding="utf-8")
    assert old in text
    bad = tmp_path / "pipeline.yaml"
    bad.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="mesh_selection"):
        config.load_pipeline_config(bad)


def test_oversize_ratio_below_one_rejected(tmp_path) -> None:
    """A gate below 1 would re-size meshes that already match their depth; it fails at load."""
    text = (config.CONFIG_DIR / "pipeline.yaml").read_text(encoding="utf-8")
    assert "oversize_ratio: 1.18" in text
    bad = tmp_path / "pipeline.yaml"
    bad.write_text(text.replace("oversize_ratio: 1.18", "oversize_ratio: 0.9"), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="oversize_ratio"):
        config.load_pipeline_config(bad)


def _episodes(tmp_path, extra):
    data = {
        "prompts": {"white_pot": "white saucepan"},
        "defaults": {"reference_frame": 0, "rest_hold": True},
        "episodes": [{"episode_index": 41, "split": "public", "objects": ["white_pot"], **extra}],
    }
    return _write(tmp_path, data, "episodes.yaml")


def test_box_for_an_object_not_in_the_episode_rejected(tmp_path):
    """A box under a misspelt object name fails instead of being ignored."""
    with pytest.raises(config.ConfigError, match="boxes names objects not in the episode"):
        config.load_episodes(_episodes(tmp_path, {"boxes": {"white_pott": [0, 0, 10, 10]}}))


def test_prompt_override_for_an_object_not_in_the_episode_rejected(tmp_path):
    """A prompt override under a misspelt object name fails instead of being ignored."""
    with pytest.raises(config.ConfigError, match="prompt_overrides names objects"):
        config.load_episodes(_episodes(tmp_path, {"prompt_overrides": {"pot": "white pot"}}))


def test_box_for_an_episode_object_is_kept(tmp_path):
    """A box under the episode's own object name is used."""
    loaded = config.load_episodes(_episodes(tmp_path, {"boxes": {"white_pot": [1, 2, 3, 4]}}))
    assert loaded.episodes[41].objects[0].box_xyxy == (1, 2, 3, 4)


def test_priors_reject_a_base_stretch_out_of_range(tmp_path):
    """A stretch limit of zero would disable base completion silently; it is refused."""
    data = yaml.safe_load((REPO / "config/priors.yaml").read_text())
    data["base_completion"]["max_stretch"] = 0.0
    with pytest.raises(config.ConfigError):
        config.load_priors(_write(tmp_path, data))
