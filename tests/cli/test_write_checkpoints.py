"""Checkpoint mapping: the runs file and each run's selection minimum."""

from pathlib import Path

import pytest

from v2d_t3.cli.write_checkpoints import checkpoint_mapping, load_runs
from v2d_t3.config import CONFIG_DIR, ConfigError, load_episodes


def _runs_file(tmp_path: Path, text: str) -> Path:
    """Write a runs file with the given body."""
    path = tmp_path / "runs.txt"
    path.write_text(text, encoding="utf-8")
    return path


def test_shipped_runs_file_covers_every_scored_episode() -> None:
    """config/runs_eval.txt names one run for each of the 20 scored episodes."""
    episodes = {e.episode_index for e in load_episodes().select("eval")}
    assert set(load_runs(CONFIG_DIR / "runs_eval.txt", episodes)) == episodes


def test_comments_and_blank_lines_are_skipped(tmp_path: Path) -> None:
    """Only '<episode> <run name>' lines count."""
    path = _runs_file(tmp_path, "# header\n\n1 ep1_a\n3 ep3_b\n")
    assert load_runs(path, {1, 3}) == {1: "ep1_a", 3: "ep3_b"}


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("1 ep1_a extra\n3 ep3_b\n", "expected"),
        ("1 ../escape\n3 ep3_b\n", "expected"),
        ("1 ep1_a\n3 ep3_b\n4 ep4_c\n", "not in the split"),
        ("1 ep1_a\n1 ep1_b\n3 ep3_b\n", "listed twice"),
        ("1 ep1_a\n", r"no run for episodes \[3\]"),
    ],
)
def test_malformed_runs_file_is_refused(tmp_path: Path, body: str, message: str) -> None:
    """A bad line, an unknown or repeated episode, or a missing one fails naming the file."""
    with pytest.raises(ConfigError, match=message):
        load_runs(_runs_file(tmp_path, body), {1, 3})


def test_mapping_takes_the_selection_minimum(tmp_path: Path) -> None:
    """Each episode maps to its run's lowest mean-MPPE checkpoint, read from any recorded path."""
    run = tmp_path / "ep1_a"
    run.mkdir()
    (run / "selection.csv").write_text(
        "checkpoint,mppe_mean_cm\n/elsewhere/policy_1.safetensors,9.0\n"
        "/elsewhere/policy_2.safetensors,8.0\n",
        encoding="utf-8",
    )
    assert checkpoint_mapping({1: "ep1_a"}, tmp_path) == {"1": str(run / "policy_2.safetensors")}


def test_run_without_a_selection_table_is_refused(tmp_path: Path) -> None:
    """An untrained run stops the mapping instead of leaving the episode out."""
    (tmp_path / "ep1_a").mkdir()
    with pytest.raises(FileNotFoundError, match="no selection table"):
        checkpoint_mapping({1: "ep1_a"}, tmp_path)
