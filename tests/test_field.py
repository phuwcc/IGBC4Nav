import math

import numpy as np
import pytest
import yaml
from PIL import Image

from clarify_nav.config import load_config
from clarify_nav.semantic_map import load_map
from experiments.field_common import (
    TOUR,
    Stop,
    check_real_network,
    compose,
    rel_to,
    room_at,
    tour_stops,
)
from experiments.field_nav import COMMANDS, answer_text
from experiments.field_semantic import GridMap, check


def test_real_network_guard_blocks_loopback_dds(monkeypatch):
    monkeypatch.setenv("FASTRTPS_DEFAULT_PROFILES_FILE", "/path/to/config/fastdds_udp.xml")
    with pytest.raises(SystemExit, match="loopback-only"):
        check_real_network()
    monkeypatch.delenv("FASTRTPS_DEFAULT_PROFILES_FILE", raising=False)
    check_real_network()


def test_sim_route_scripts_refuse_real_flag():
    import subprocess
    import sys

    for mod in ("experiments.field_scan", "experiments.field_teach"):
        r = subprocess.run([sys.executable, "-m", mod, "--real"], capture_output=True, text=True)
        assert r.returncode != 0 and "refusing --real" in r.stderr


def test_tour_tags_every_place_once_inside_its_own_room():
    smap = load_map(load_config().map_path)
    assert sorted(TOUR) == sorted(p.id for p in smap.places)
    stops = tour_stops()
    tagged = [s for s in stops if s.place]
    assert [s.place for s in tagged] == list(TOUR)
    assert all(room_at(s.x, s.y) == s.place for s in tagged)
    assert all(room_at(s.x, s.y) == "" for s in stops if not s.place)  # corridor stops
    assert all(room_at(x, y) == "" for s in stops for x, y in s.via)  # corners are corridor
    assert sum(len(s.via) for s in stops) == 2


def test_compose_and_rel_to_are_inverse():
    base = (1.0, -2.0, 0.7)
    p = compose(base, Stop(3.0, 1.5, -0.4))
    back = rel_to(base, p)
    assert back == pytest.approx((3.0, 1.5, -0.4))
    assert compose((0.0, 0.0, 0.0), Stop(2.0, 3.0, 1.0)) == pytest.approx((2.0, 3.0, 1.0))
    assert rel_to(base, base) == pytest.approx((0.0, 0.0, 0.0))
    assert math.isclose(compose(base, Stop(0, 0, math.pi))[2], 0.7 - math.pi)


def test_commands_target_known_places_and_answers_are_free_text():
    smap = load_map(load_config().map_path)
    for _, target in COMMANDS:
        p = smap.get(target)
        assert answer_text("landmark", p, smap).startswith("the one near ")
        assert answer_text("area", p, smap).startswith("it's in the ")
        assert answer_text("name", p, smap) == p.name
    assert len(COMMANDS) == 5


def _grid(tmp_path):
    img = np.full((60, 80), 254, np.uint8)  # 4 x 3 m at 5 cm, free
    img[:, 40] = 0  # wall at x = 2.0 m ...
    img[25:35, 40] = 254  # ... with a 50 cm door
    img[:, :2] = img[:, -2:] = img[:2] = img[-2:] = 0
    img[5:15, 60:70] = 205  # unknown patch
    Image.fromarray(img).save(tmp_path / "m.pgm")
    meta = {"image": "m.pgm", "resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(meta))
    return GridMap(tmp_path / "m.yaml")


def test_semantic_check_accepts_moves_and_rejects_poses(tmp_path):
    g = _grid(tmp_path)
    reach = g.reachable_from(1.0, 1.5, 0.2)
    assert check(g, reach, 1.0, 1.0)[0] == "ok"
    assert check(g, reach, 3.0, 1.5)[0] == "ok"  # through the door
    status, x, _ = check(g, reach, 1.9, 0.8)  # next to the wall: moved away from it
    assert status == "moved" and x < 1.9
    assert check(g, reach, 3.25, 2.5)[0] in ("moved", "unusable")  # inside the unknown patch
    assert check(g, reach, 10.0, 10.0)[0] == "unusable"  # off the map
