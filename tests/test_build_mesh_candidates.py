"""The candidate builder refuses to start without its MV-SAM3D checkout."""

import pytest

from v2d_t3.cli.build_mesh_candidates import MV_ENTRY, check_mv_sam3d


def test_missing_checkout_fails_before_any_run(tmp_path) -> None:
    """An empty folder in place of MV-SAM3D stops the command with the path named."""
    with pytest.raises(FileNotFoundError, match="MV-SAM3D"):
        check_mv_sam3d(tmp_path)


def test_checkout_with_the_entry_point_passes(tmp_path) -> None:
    """A folder holding the entry point is accepted."""
    (tmp_path / MV_ENTRY).write_text("", encoding="utf-8")
    check_mv_sam3d(tmp_path)
