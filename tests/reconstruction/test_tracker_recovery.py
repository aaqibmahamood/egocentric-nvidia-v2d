"""The depth-triggered recovery decision and the patch of the pinned tracker."""

from pathlib import Path

import pytest

from v2d_t3.config import load_pipeline_config
from v2d_t3.reconstruction.tracker_recovery import ORIGINAL_BODY, patch_tracker, should_recover

PARAMS = load_pipeline_config().tracker_recovery.__dict__
PINNED = (
    Path(__file__).resolve().parents[2]
    / "external/video_to_data/reconstruction/modules/v2d_foundation_pose/lib"
    / "foundation_pose_tracker.py"
)


def test_low_iou_triggers_outside_the_cooldown_only():
    """A lost mask overlap recovers, except within the cooldown after the last recovery."""
    assert should_recover(0.1, 0.0, [], 10, 0.3, PARAMS)
    assert not should_recover(0.1, 0.0, [], PARAMS["cooldown_frames"] - 1, 0.3, PARAMS)


def test_depth_floor_triggers_before_a_baseline_exists():
    """With fewer than five baseline frames the floor alone decides."""
    floor = PARAMS["depth_floor_m"]
    assert should_recover(0.8, floor + 0.001, [0.01] * 3, 10, 0.3, PARAMS)
    assert not should_recover(0.8, floor - 0.001, [0.01] * 3, 10, 0.3, PARAMS)


def test_a_coarse_mesh_raises_its_own_threshold():
    """An object whose residual is 3 cm when right does not recover at 5 cm, only above 6 cm."""
    baseline = [0.03] * 10
    assert not should_recover(0.8, 0.05, baseline, 10, 0.3, PARAMS)
    assert should_recover(0.8, 0.061, baseline, 10, 0.3, PARAMS)


@pytest.mark.skipif(not PINNED.exists(), reason="pipeline checkout absent; run make fetch")
def test_patch_replaces_the_pinned_method_and_compiles():
    """The pinned method is replaced, the decision function injected, and the module compiles."""
    source = PINNED.read_text(encoding="utf-8")
    patched = patch_tracker(source, load_pipeline_config().tracker_recovery)
    assert ORIGINAL_BODY not in patched
    assert "def should_recover(" in patched and "V2D_RECOVERY = {" in patched
    compile(patched, str(PINNED), "exec")


def test_patch_refuses_a_changed_tracker():
    """A tracker without the pinned method body is not patched silently."""
    with pytest.raises(ValueError, match="track_one_with_recovery"):
        patch_tracker(
            "logger = logging.getLogger(__name__)\n", load_pipeline_config().tracker_recovery
        )
