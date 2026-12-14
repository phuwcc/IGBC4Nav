from collections import Counter

from clarify_nav.config import ATTRIBUTES
from clarify_nav.semantic_map import Pose2D


def test_24_places_one_floor(smap):
    assert len(smap.places) == 24
    assert "floor" not in ATTRIBUTES


def test_ambiguity_groups(smap):
    types = Counter(p.type for p in smap.places)
    groups = {"meeting_room": 4, "restroom": 3, "lab": 3, "office": 3, "printer_room": 2}
    assert {t: n for t, n in types.items() if n > 1} == groups
    for t in groups:  # every target can be identified from its attributes
        pairs = [(p.area, p.landmark) for p in smap.places if p.type == t]
        assert len(set(pairs)) == len(pairs)


def test_every_value_has_labels(smap):
    for lang in ("en", "vi"):
        for p in smap.places:
            for a in ATTRIBUTES:
                assert p.attr(a) in smap.value_labels[lang][a]


def test_labels_and_overlay(smap):
    assert smap.label("area", "west") == "the west wing"
    assert smap.label("area", "west", "vi") == "cánh phía tây"
    m2 = smap.with_poses({"library": Pose2D(1.0, 2.0, 0.5)})
    assert m2.get("library").pose == Pose2D(1.0, 2.0, 0.5)
    assert smap.get("library").pose != Pose2D(1.0, 2.0, 0.5)
