"""Tests for the FlashCHORD container client."""

import json
from dataclasses import replace
from pathlib import Path

from v2d_t3.training import flashchord_client
from v2d_t3.training.train_config import SelectionConfig, TrainConfig, load_train_config


def replace_selection(cfg: TrainConfig, top_k: int, repeats: int) -> TrainConfig:
    """Return ``cfg`` with another checkpoint selection rule."""
    return replace(cfg, selection=SelectionConfig(top_k, repeats))


def test_train_passes_the_metric_folder_to_the_container(monkeypatch, tmp_path):
    """Training runs with WANDB_DIR set to the run folder and the default XLA setting kept."""
    calls = []
    monkeypatch.setattr(
        flashchord_client, "run_logged", lambda cmd, log, timeout_s: calls.append(cmd)
    )
    flashchord_client.train("fc", ["experiment=x"], "/workspace/runs/a", tmp_path / "t.log", 10)
    cmd = calls[0]
    env = [cmd[i + 1] for i, part in enumerate(cmd) if part == "-e"]
    assert env == [
        "XLA_PYTHON_CLIENT_PREALLOCATE=false",
        "WANDB_DIR=/workspace/runs/a",
        "WANDB_SILENT=true",
    ]
    assert cmd[cmd.index("-w") + 1] == flashchord_client.CONTAINER_WORKSPACE
    assert "scripts/train_flash_sac.py experiment=x" in cmd[-1]


def test_evaluation_keeps_only_the_default_environment(monkeypatch):
    """Evaluation passes no metric folder."""
    calls = []
    monkeypatch.setattr(
        flashchord_client, "run_logged", lambda cmd, log, timeout_s: calls.append(cmd)
    )
    flashchord_client.evaluate_checkpoint("fc", "/w/p.safetensors", "/w/e/p", Path("l"), 10)
    assert calls[0].count("-e") == 1


def test_repeat_scores_ranks_by_the_mean_of_repeated_evaluations(monkeypatch, tmp_path):
    """A checkpoint that scored best once but badly on repeats loses to a steadier one."""
    cfg = load_train_config()
    run_h = tmp_path / "run"
    (run_h / "eval").mkdir(parents=True)
    repeats = {"policy_1": [9.0, 9.0, 9.0], "policy_2": [2.0, 2.0, 2.0]}

    def fake_evaluate(*args):
        stem = Path(args[2]).name
        name, repeat = stem.split("_repeat")
        value = repeats[name][int(repeat)]
        report = {"metrics": {"mppe_cm": value}}
        (run_h / "eval" / f"{stem}.json").write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(flashchord_client, "evaluate_checkpoint", fake_evaluate)
    rows = [
        {"checkpoint": str(run_h / "policy_1.safetensors"), "mppe_cm": 1.0},
        {"checkpoint": str(run_h / "policy_2.safetensors"), "mppe_cm": 3.0},
        {"checkpoint": str(run_h / "policy_3.safetensors"), "mppe_cm": 20.0},
    ]
    ranked = flashchord_client.repeat_scores("fc", replace_selection(cfg, 2, 3), rows, "/w", run_h)
    assert [Path(r["checkpoint"]).stem for r in ranked] == ["policy_1", "policy_2"]
    best = min(ranked, key=lambda r: r["mppe_mean_cm"])
    assert Path(best["checkpoint"]).stem == "policy_2" and best["evaluations"] == 4
    assert best["mppe_mean_cm"] == 2.25
