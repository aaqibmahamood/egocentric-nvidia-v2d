"""Tests for the shared-input linking in prepare."""

from pathlib import Path

import pytest

from v2d_t3.reconstruction.prepare import (
    SHARED_LINKS,
    check_frame_count,
    hardlink_tree,
    link_object,
)


def _write_shared(shared: Path) -> None:
    for name in SHARED_LINKS:
        if name.endswith(".json"):
            (shared / name).write_text("{}", encoding="utf-8")
        else:
            (shared / name).mkdir(parents=True)
            (shared / name / "000000.png").write_bytes(b"png")


def test_hardlink_tree_shares_inodes_and_makes_no_symlinks(tmp_path: Path) -> None:
    """Linked files are regular files on their targets' inodes, inside and below directories."""
    shared = tmp_path / "_shared"
    _write_shared(shared)
    obj = tmp_path / "obj"
    obj.mkdir()
    hardlink_tree(shared / "depth", obj / "depth")
    hardlink_tree(shared / "intrinsics_stable.json", obj / "intrinsics_stable.json")
    for rel in ("depth/000000.png", "intrinsics_stable.json"):
        assert not (obj / rel).is_symlink()
        assert (obj / rel).stat().st_ino == (shared / rel).stat().st_ino


def test_link_object_links_every_input_once(tmp_path: Path) -> None:
    """A second call changes nothing, and every shared input is present without symlinks."""
    shared = tmp_path / "_shared"
    _write_shared(shared)
    obj = tmp_path / "white_pot"
    link_object(shared, obj)
    before = sorted(str(p.relative_to(obj)) for p in obj.rglob("*"))
    link_object(shared, obj)
    after = sorted(str(p.relative_to(obj)) for p in obj.rglob("*"))
    assert before == after
    assert {p.name for p in obj.iterdir()} == set(SHARED_LINKS)
    assert not any(p.is_symlink() for p in obj.rglob("*"))


def test_link_object_requires_every_shared_input(tmp_path: Path) -> None:
    """A missing shared input raises before any link is made."""
    shared = tmp_path / "_shared"
    _write_shared(shared)
    (shared / "intrinsics_stable.json").unlink()
    with pytest.raises(FileNotFoundError):
        link_object(shared, tmp_path / "obj")


def test_frame_count_matching_every_video_passes() -> None:
    """Every camera holding the frames read is the normal case."""
    check_frame_count(313, {Path("a.mp4"): 313, Path("b.mp4"): 313, Path("c.mp4"): 313})


def test_frames_missing_from_the_read_raise() -> None:
    """A read that stopped early names the videos that hold more frames."""
    with pytest.raises(RuntimeError, match="b.mp4"):
        check_frame_count(200, {Path("a.mp4"): 200, Path("b.mp4"): 313})
