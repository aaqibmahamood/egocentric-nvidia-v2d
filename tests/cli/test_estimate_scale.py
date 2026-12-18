"""Re-sizing an object invalidates everything made at the old size."""

from pathlib import Path

from v2d_t3.cli.estimate_scale import TRACKING_OUTPUTS, invalidate_sized_outputs
from v2d_t3.meshes.mesh_select import SELECTED_MESH, SELECTION_REPORT


def test_resize_removes_tracking_and_the_stale_selection(tmp_path: Path) -> None:
    """Tracking folders and the old-size selected mesh go; inputs and candidates stay."""
    for name in TRACKING_OUTPUTS:
        (tmp_path / name).mkdir()
    for name in (SELECTED_MESH, SELECTION_REPORT, "mesh_scaled.obj"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    (tmp_path / "mesh_candidates").mkdir()
    (tmp_path / "slam_poses").mkdir()
    removed = invalidate_sized_outputs(tmp_path)
    assert set(removed) == {*TRACKING_OUTPUTS, SELECTED_MESH, SELECTION_REPORT}
    left = {p.name for p in tmp_path.iterdir()}
    assert left == {"mesh_scaled.obj", "mesh_candidates", "slam_poses"}


def test_resize_without_a_selection_removes_only_tracking(tmp_path: Path) -> None:
    """An object never selected loses only its tracking outputs."""
    (tmp_path / "poses").mkdir()
    assert invalidate_sized_outputs(tmp_path) == ["poses"]
