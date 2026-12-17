"""Tests for the helpers, with a fake YOLO result (no model download needed)."""
from types import SimpleNamespace

import pytest

from src.utils import class_ids, count_objects, fps

NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle"}


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return list(self.values)


def fake_result(cls_ids):
    return SimpleNamespace(names=NAMES, boxes=SimpleNamespace(cls=FakeTensor(cls_ids)))


def test_class_ids_maps_names_to_sorted_ids():
    assert class_ids(NAMES, ["car", "person"]) == [0, 2]


def test_class_ids_empty_means_all_classes():
    assert class_ids(NAMES, []) is None


def test_class_ids_rejects_unknown_names():
    # "motorbike" is not a COCO class name in YOLOv8 ("motorcycle" is)
    with pytest.raises(ValueError, match="motorbike"):
        class_ids(NAMES, ["motorbike"])


def test_count_objects_counts_per_label():
    assert count_objects(fake_result([2.0, 0.0, 2.0])) == {"car": 2, "person": 1}


def test_count_objects_handles_no_boxes():
    assert count_objects(SimpleNamespace(names=NAMES, boxes=None)) == {}
    assert count_objects(fake_result([])) == {}


def test_fps():
    assert fps(0.1) == pytest.approx(10.0)
    assert fps(0) == 0.0
