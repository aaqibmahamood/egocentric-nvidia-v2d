"""External commands: logging, failure and timeout handling."""

import sys
from pathlib import Path

import pytest

from v2d_t3.process import CommandError, parse_pipeline_containers, run_logged

PS = """3468405f1cd8 v2d_foundation_pose:latest
a1b2c3d4e5f6 isaac-sim-dev:5.1.0
0f0e0d0c0b0a flash_chord:latest
99aa88bb77cc v2d_sam2:latest
"""


def test_only_pipeline_image_containers_are_listed() -> None:
    """Containers from other images (another team's simulator, the trainer) are never picked."""
    assert parse_pipeline_containers(PS) == {"3468405f1cd8", "99aa88bb77cc"}


def test_empty_or_malformed_listing_gives_no_containers() -> None:
    """No docker output means nothing to stop."""
    assert parse_pipeline_containers("") == set()
    assert parse_pipeline_containers("onlyanid\n") == set()


def test_success_appends_the_command_and_its_output(tmp_path: Path) -> None:
    """A finished command leaves its command line and output in the log."""
    log = tmp_path / "step.log"
    run_logged([sys.executable, "-c", "print('done')"], log, timeout_s=60)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[1].startswith("# ") and sys.executable in lines[1]
    assert lines[2] == "done"


def test_failure_raises_with_the_exit_code(tmp_path: Path) -> None:
    """A non-zero exit raises instead of passing silently."""
    with pytest.raises(CommandError, match="exit code 3"):
        run_logged([sys.executable, "-c", "raise SystemExit(3)"], tmp_path / "f.log", 60)


def test_timeout_raises_and_names_the_stopped_containers(tmp_path: Path) -> None:
    """A command past its timeout raises; with no pipeline container started, none is stopped."""
    with pytest.raises(CommandError, match=r"timed out after 0.5 s.*stopped containers \[\]"):
        run_logged([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path / "t.log", 0.5)
