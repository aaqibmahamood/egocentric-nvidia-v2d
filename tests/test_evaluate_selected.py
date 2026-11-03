"""Selected-checkpoint evaluation for submission."""

import numpy as np
import pytest

from v2d_t3.cli.evaluate_selected import check_body_names, missing_episodes
from v2d_t3.config import Episode, ObjectSpec

EPISODES = [
    Episode(i, "eval", (ObjectSpec("wooden_spoon", "wooden spoon", 0),), True) for i in (3, 35)
]


def test_episode_without_a_selected_checkpoint_is_reported() -> None:
    """An episode missing from checkpoints.json is named."""
    assert missing_episodes({"35": "runs/eval/episode_000035/policy.safetensors"}, EPISODES) == [3]


def test_every_episode_selected_reports_none() -> None:
    """A complete mapping leaves nothing to report."""
    assert missing_episodes({"3": "a", "35": "b"}, EPISODES) == []


def _rollout(path, body_names):
    """Write a two-frame evaluator-schema rollout with the given body names."""
    submission_parquet = pytest.importorskip("v2dlb.submission_parquet")
    rows = [(f, b, n) for f in range(2) for b, n in enumerate(body_names)]
    columns = {
        "environment_id": np.zeros(len(rows), np.int64),
        "step": np.array([r[0] for r in rows]),
        "reference_frame": np.array([r[0] for r in rows]),
        "time_s": np.array([r[0] / 20.0 for r in rows]),
        "object_id": np.array([r[1] for r in rows]),
        "object_body_id": np.array([r[1] for r in rows]),
        "object_body_name": np.array([r[2] for r in rows]),
        "environment_valid": np.ones(len(rows), bool),
    }
    for prefix in ("achieved", "reference"):
        for axis, value in zip("xyz", (0.0, 0.0, 1.0), strict=True):
            columns[f"{prefix}_position_{axis}"] = np.full(len(rows), value)
        for axis, value in zip("xyzw", (0.0, 0.0, 0.0, 1.0), strict=True):
            columns[f"{prefix}_quaternion_{axis}"] = np.full(len(rows), value)
    return submission_parquet.write_example(path, columns, episode_index=3)


def test_roster_body_names_pass(tmp_path) -> None:
    """A rollout whose bodies carry the roster names is accepted."""
    check_body_names(_rollout(tmp_path / "ok.parquet", ["wooden_spoon"]), EPISODES[0])


def test_prefixed_body_names_rejected(tmp_path) -> None:
    """Sequence-prefixed body names, which the packer refuses, fail here first."""
    path = _rollout(tmp_path / "bad.parquet", ["episode_000003_wooden_spoon"])
    with pytest.raises(ValueError, match="re-ground"):
        check_body_names(path, EPISODES[0])
