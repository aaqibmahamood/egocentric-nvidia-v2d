"""Every option our code passes to a pinned external script is defined by that script.

A pin bump that renames or drops an option would otherwise surface only when a GPU stage fails
hours later. The map below names, per caller, the pinned scripts under ``external/``, Python or
shell, that define the options it composes; options our own argument parsers define, and the
``docker run`` options a caller passes to Docker itself, are excluded.
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXTERNAL = REPO / "external"
MODULES = "video_to_data/reconstruction/modules"
CALLERS = {
    "src/v2d_t3/reconstruction/prepare.py": [f"{MODULES}/v2d_moge/docker/run_video_to_depth.py"],
    "src/v2d_t3/cli/run_reconstruction.py": [
        f"{MODULES}/v2d_pipelines/run_ego_reconstruction.py",
        f"{MODULES}/v2d_grounding_dino/docker/run_image_to_object_bboxes.py",
    ],
    "src/v2d_t3/cli/build_mesh_candidates.py": ["MV-SAM3D/run_inference_weighted.py"],
    "src/v2d_t3/cli/estimate_scale.py": [
        f"{MODULES}/v2d_foundation_pose/docker/run_estimate_mesh_scale.py",
    ],
    "src/v2d_t3/cli/ground_episodes.py": [
        f"{MODULES}/v2d_task_library_loader/docker/run_loader.py",
        "video_to_data/robotic_grounding/scripts/retarget/ego_recon_to_sharpa.py",
        "video_to_data/robotic_grounding/scripts/generate_rigid_urdfs.py",
        "video_to_data/robotic_grounding/workflow/run.sh",
    ],
}
PASSED = re.compile(r'"(--[a-z_-]+)"')
OWN = re.compile(r'add_argument\(\s*"(--[a-z_-]+)"')
DOCKER_RUN = {"--rm", "--gpus", "--user", "--entrypoint"}


@pytest.mark.parametrize("caller", sorted(CALLERS))
def test_passed_options_exist_in_the_pinned_scripts(caller: str) -> None:
    """Each option a caller passes appears in one of the pinned files that it invokes."""
    scripts = [EXTERNAL / p for p in CALLERS[caller]]
    if not all(p.exists() for p in scripts):
        pytest.skip("external checkout absent; run make fetch")
    text = (REPO / caller).read_text(encoding="utf-8")
    passed = set(PASSED.findall(text)) - set(OWN.findall(text)) - DOCKER_RUN
    pinned = "\n".join(p.read_text(encoding="utf-8") for p in scripts)
    missing = sorted(opt for opt in passed if not re.search(rf"{opt}\b", pinned))
    assert not missing, f"{caller} passes options the pinned pipeline does not define: {missing}"
