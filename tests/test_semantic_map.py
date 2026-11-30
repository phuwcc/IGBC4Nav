from collections import Counter

from clarify_nav.semantic_map import Pose2D


def test_24_places_two_floors(smap):
    assert len(smap.places) == 24
    assert Counter(p.floor for p in smap.places) == {"1": 12, "2": 12}


def test_ambiguity_groups(smap):
    types = Counter(p.type for p in smap.places)
    assert types["meeting_room"] == 3
    assert types["printer_room"] == 2
    assert types["restroom"] == 2
    assert types["lab"] == 2
    labs = [p for p in smap.places if p.type == "lab"]
    assert labs[0].landmark != labs[1].landmark


def test_labels_and_overlay(smap):
    assert smap.label("floor", "2") == "the second floor"
    assert smap.label("floor", "2", "vi") == "tầng 2"
    m2 = smap.with_poses({"library": Pose2D(1.0, 2.0, 0.5)})
    assert m2.get("library").pose == Pose2D(1.0, 2.0, 0.5)
    assert smap.get("library").pose != Pose2D(1.0, 2.0, 0.5)
