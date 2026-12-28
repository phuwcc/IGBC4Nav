import sys

import pytest
import yaml

from clarify_nav.config import resolve
from clarify_nav.semantic_map import load_map

sys.path.insert(0, str(resolve("scripts")))
import build_office as bo


def test_rooms_and_goals_match_the_semantic_map():
    ids = set(load_map("data/places.yaml").ids)
    assert {r for r in bo.ROOMS if not r.startswith("_")} == ids
    assert set(bo.goal_poses()) == ids
    saved = yaml.safe_load(resolve("data/sim_poses.yaml").read_text())["poses"]
    for k, (x, y, _) in bo.goal_poses().items():
        assert saved[k]["x"] == pytest.approx(x - bo.ORIGIN[0], abs=0.01)
        assert saved[k]["y"] == pytest.approx(y - bo.ORIGIN[1], abs=0.01)


def test_rooms_do_not_overlap():
    r = list(bo.ROOMS.values())
    for i, a in enumerate(r):
        for b in r[i + 1 :]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_every_goal_is_reachable(monkeypatch):
    monkeypatch.setattr(bo, "fuel_mesh", lambda name: [])  # no downloads needed
    s = bo.Scene()
    bo.build_shell(s)
    bo.furnish(s)
    assert bo.check_layout(s) == []
