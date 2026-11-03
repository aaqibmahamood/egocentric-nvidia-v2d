"""Run an external command with its output appended to a log, bounded by a timeout."""

from __future__ import annotations

import shlex
import shutil
import subprocess
import time
from pathlib import Path

# The pipeline's stage images; a container from one of them that a timed-out command started
# would keep the GPU busy for the next command.
PIPELINE_IMAGE_PREFIX = "v2d_"
DOCKER_TIMEOUT_S = 60


class CommandError(RuntimeError):
    """An external command failed or ran past its timeout."""


def parse_pipeline_containers(ps_output: str) -> set[str]:
    """Return the container ids from pipeline images in ``docker ps`` ID-and-image output."""
    ids = set()
    for line in ps_output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].startswith(PIPELINE_IMAGE_PREFIX):
            ids.add(parts[0])
    return ids


def pipeline_containers() -> set[str]:
    """Return the ids of running containers from pipeline images; empty without docker."""
    if shutil.which("docker") is None:
        return set()
    listed = subprocess.run(
        ["docker", "ps", "--format", "{{.ID}} {{.Image}}"],
        capture_output=True,
        text=True,
        timeout=DOCKER_TIMEOUT_S,
        check=False,
    )
    return parse_pipeline_containers(listed.stdout)


def run_logged(cmd: list[str], log: Path, timeout_s: float, cwd: Path | None = None) -> None:
    """Run ``cmd``, appending its output to ``log``; raise CommandError on failure or timeout.

    On a timeout the pipeline containers that appeared while the command ran are stopped too, so
    a hung stage cannot hold the GPU for the next one; containers from other images and those
    already running before the command are left alone.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    before = pipeline_containers()
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')} {shlex.join(cmd)}\n")
        handle.flush()
        try:
            completed = subprocess.run(
                cmd,
                cwd=cwd,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            started = sorted(pipeline_containers() - before)
            for container in started:
                subprocess.run(
                    ["docker", "stop", container],
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=DOCKER_TIMEOUT_S,
                    check=False,
                )
            raise CommandError(
                f"timed out after {timeout_s} s: {cmd[0]}; stopped containers {started}; see {log}"
            ) from error
    if completed.returncode != 0:
        raise CommandError(f"exit code {completed.returncode}: {shlex.join(cmd[:3])}; see {log}")
