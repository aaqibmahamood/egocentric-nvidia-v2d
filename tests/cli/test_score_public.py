"""Tests for scoring a policy rollout read with the kit's trajectory reader."""

import numpy as np
import pytest
import trimesh

from v2d_t3.cli.score_public import rollout_achieved
from v2d_t3.scoring import kit

submission_parquet = pytest.importorskip("v2dlb.submission_parquet")


def _write_rollout(path, frames, drop=None):
    """Write an evaluator-schema rollout of one body moving along x, optionally missing a frame."""
    steps = [f for f in range(frames) if f != drop]
    n = len(steps)
    columns = {
        "environment_id": np.zeros(n, np.int64),
        "step": np.asarray(steps, np.int64),
        "reference_frame": np.asarray(steps, np.int64),
        "time_s": np.asarray(steps, float) / 20.0,
        "object_id": np.zeros(n, np.int64),
        "object_body_id": np.zeros(n, np.int64),
        "object_body_name": np.array(["cup"] * n),
        "environment_valid": np.ones(n, bool),
    }
    for axis, values in zip(
        "xyz", (np.asarray(steps, float) * 0.01, np.zeros(n), np.ones(n)), strict=True
    ):
        columns[f"achieved_position_{axis}"] = values
        columns[f"reference_position_{axis}"] = values
    for axis, value in zip("xyzw", (0.0, 0.0, 0.0, 1.0), strict=True):
        columns[f"achieved_quaternion_{axis}"] = np.full(n, value)
        columns[f"reference_quaternion_{axis}"] = np.full(n, value)
    return submission_parquet.write_example(path, columns, episode_index=41)


def test_rollout_poses_come_from_the_evaluator_columns(tmp_path):
    """Scalar position and quaternion columns become per-frame xyzw poses."""
    path = _write_rollout(tmp_path / "results/episode_000041.parquet", 5)
    trimesh.creation.box(extents=(0.1, 0.1, 0.1)).export(tmp_path / "cup.obj")
    poses, meshes = rollout_achieved(path, tmp_path, ["cup"], 5)
    assert poses.shape == (5, 1, 1, 7) and len(meshes) == 1
    assert np.allclose(poses[:, 0, 0, 0], [0.0, 0.01, 0.02, 0.03, 0.04])
    assert np.allclose(poses[:, 0, 0, 2], 1.0) and np.allclose(poses[:, 0, 0, 6], 1.0)


def test_rollout_missing_a_frame_is_an_error(tmp_path):
    """A rollout without every scored frame is refused, as the packer refuses it."""
    path = _write_rollout(tmp_path / "results/episode_000041.parquet", 5, drop=3)
    with pytest.raises(ValueError, match="lacks frames"):
        rollout_achieved(path, tmp_path, ["cup"], 5)
    assert kit.read_trajectory(path).frame_index.size == 4
