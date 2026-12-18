"""Upload gate: checkpoint, selection rule, reference and meshes of one episode."""

import os
from pathlib import Path

from v2d_t3.cli.check_upload import entry_problems, mapping_problems
from v2d_t3.config import load_episodes

HEADER = "checkpoint,mppe_mean_cm\n"


def _episode(tmp_path: Path) -> tuple[Path, Path]:
    """Write a run whose policy_2 is the selection minimum, with reference equal to the assets."""
    run, processed = tmp_path / "run", tmp_path / "processed"
    run.mkdir()
    (run / "policy_1.safetensors").write_text("a", encoding="utf-8")
    (run / "policy_2.safetensors").write_text("b", encoding="utf-8")
    (run / "selection.csv").write_text(
        HEADER + "policy_1.safetensors,9.0\npolicy_2.safetensors,8.0\n", encoding="utf-8"
    )
    (run / "reference.parquet").write_bytes(b"reference")
    partition = processed / "sequence_id=episode_000035" / "robot_name=sharpa_wave"
    partition.mkdir(parents=True)
    (partition / "episode_000035-0.parquet").write_bytes(b"reference")
    (processed / "ep000035_wooden_spoon_rigid.urdf").write_text("urdf", encoding="utf-8")
    (run / "ep000035_wooden_spoon_rigid.urdf").write_text("urdf", encoding="utf-8")
    return run / "policy_2.safetensors", processed


def test_selected_checkpoint_on_current_assets_passes(tmp_path: Path) -> None:
    """The selection minimum on an unchanged reference has no problems."""
    checkpoint, processed = _episode(tmp_path)
    assert not entry_problems(checkpoint, 35, processed)


def test_missing_checkpoint_is_reported(tmp_path: Path) -> None:
    """A checkpoint that does not exist fails at once."""
    assert entry_problems(tmp_path / "gone.safetensors", 35, tmp_path) == ["checkpoint missing"]


def test_checkpoint_other_than_the_minimum_is_reported(tmp_path: Path) -> None:
    """Choosing any row but the selection minimum fails."""
    checkpoint, processed = _episode(tmp_path)
    other = checkpoint.with_name("policy_1.safetensors")
    assert "not the selection minimum" in entry_problems(other, 35, processed)[0]


def test_first_selection_counts_over_a_later_one(tmp_path: Path) -> None:
    """A later selection pass does not replace the first."""
    checkpoint, processed = _episode(tmp_path)
    (checkpoint.parent / "selection_first_pass.csv").write_text(
        HEADER + "policy_1.safetensors,7.0\n", encoding="utf-8"
    )
    assert "policy_1" in entry_problems(checkpoint, 35, processed)[0]


def test_changed_reference_is_reported(tmp_path: Path) -> None:
    """A re-grounded episode makes the policy unevaluable."""
    checkpoint, processed = _episode(tmp_path)
    (checkpoint.parent / "reference.parquet").write_bytes(b"older")
    assert entry_problems(checkpoint, 35, processed) == ["reference differs from assets"]


def test_mesh_newer_than_training_is_reported(tmp_path: Path) -> None:
    """A mesh changed after training started makes the policy unevaluable."""
    checkpoint, processed = _episode(tmp_path)
    mesh = processed / "ep000035_wooden_spoon.obj"
    mesh.write_text("mesh", encoding="utf-8")
    start = checkpoint.stat().st_mtime
    os.utime(checkpoint.with_name("policy_1.safetensors"), (start - 10, start - 10))
    os.utime(checkpoint, (start - 10, start - 10))
    assert entry_problems(checkpoint, 35, processed) == ["1 meshes newer than training"]


def test_urdf_changed_after_training_is_reported(tmp_path: Path) -> None:
    """A mass or centre of mass edited after training makes the policy unevaluable."""
    checkpoint, processed = _episode(tmp_path)
    (processed / "ep000035_wooden_spoon_rigid.urdf").write_text(
        "urdf with new com", encoding="utf-8"
    )
    assert entry_problems(checkpoint, 35, processed) == [
        "ep000035_wooden_spoon_rigid.urdf differs from assets"
    ]


def test_run_without_a_saved_urdf_is_reported(tmp_path: Path) -> None:
    """A run that did not keep its URDFs cannot prove the physics it trained on."""
    checkpoint, processed = _episode(tmp_path)
    (checkpoint.parent / "ep000035_wooden_spoon_rigid.urdf").unlink()
    assert entry_problems(checkpoint, 35, processed) == ["no saved urdf"]


def test_missing_and_unknown_episodes_are_reported() -> None:
    """All 20 scored episodes need an entry and nothing else may be in the map."""
    episodes = load_episodes().select("eval")
    full = {str(e.episode_index): "x" for e in episodes}
    assert not mapping_problems(full, episodes)
    partial = {k: v for k, v in full.items() if k != "35"}
    assert mapping_problems(partial, episodes) == ["no entry for episode 35"]
    assert mapping_problems({**full, "41": "x"}, episodes) == [
        "entry 41 is not an episode of the split"
    ]
