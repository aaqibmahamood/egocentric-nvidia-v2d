"""Tests for picking one instance among same-prompt detections."""

from pathlib import Path

import pytest

from v2d_t3.cli.run_reconstruction import MissingWorldError, pick_instance, shared_world
from v2d_t3.config import ObjectSpec


def _det(x0: float, y0: float, x1: float, y1: float, confidence: float) -> dict:
    return {"box": {"x0": x0, "y0": y0, "x1": x1, "y1": y1}, "confidence": confidence}


TABLE = _det(740, 740, 1540, 1470, 0.51)
LEFT_BOARD = _det(796, 847, 1047, 1214, 0.41)
RIGHT_BOARD = _det(1200, 825, 1539, 1188, 0.37)


@pytest.mark.parametrize("side, expected", [("left", LEFT_BOARD), ("right", RIGHT_BOARD)])
def test_group_box_enclosing_two_instances_is_dropped(side: str, expected: dict) -> None:
    """The table box around both boards is ignored, so left and right are the boards."""
    assert pick_instance([TABLE, LEFT_BOARD, RIGHT_BOARD], side, 0.5) is expected


def test_overlapping_duplicates_count_once() -> None:
    """A near-duplicate of an instance does not count as the second instance."""
    duplicate = _det(800, 850, 1050, 1210, 0.39)
    with pytest.raises(RuntimeError):
        pick_instance([LEFT_BOARD, duplicate], "left", 0.5)


def test_two_instances_ordered_by_confidence_not_input_order() -> None:
    """The two most confident distinct instances are compared, whatever their input order."""
    weak = _det(1600, 800, 1700, 900, 0.10)
    assert pick_instance([weak, RIGHT_BOARD, LEFT_BOARD], "right", 0.5) is RIGHT_BOARD


def test_only_a_group_box_raises() -> None:
    """With nothing but the enclosing box, no instance can be picked."""
    with pytest.raises(RuntimeError):
        pick_instance([TABLE], "left", 0.5)


OBJECTS = (ObjectSpec("pot", "pot", 0), ObjectSpec("lid", "lid", 0))


def test_first_object_makes_the_world(tmp_path: Path) -> None:
    """The first object shares no one's world."""
    assert shared_world(tmp_path, OBJECTS, 0) is None


def test_later_object_joins_the_first_objects_world(tmp_path: Path) -> None:
    """A later object, even re-run alone, links the first object's SLAM outputs."""
    (tmp_path / "pot" / "slam_poses").mkdir(parents=True)
    assert shared_world(tmp_path, OBJECTS, 1) == tmp_path / "pot"


def test_later_object_without_a_first_world_is_refused(tmp_path: Path) -> None:
    """With no SLAM from the first object, the next one is not reconstructed in its own world."""
    with pytest.raises(MissingWorldError, match="slam_poses"):
        shared_world(tmp_path, OBJECTS, 1)
