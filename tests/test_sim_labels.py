import sys
import xml.etree.ElementTree as ET

from clarify_nav.config import resolve

sys.path.insert(0, str(resolve("scripts")))
import sim_labels


def test_every_place_gets_a_plate_that_cannot_block_the_robot(tmp_path):
    labels = sim_labels.load_labels("data/sim_poses.yaml")
    assert len(labels) == 24
    root = ET.fromstring(sim_labels.build_sdf(labels, tmp_path).split("\n", 1)[1])
    assert {v.get("name") for v in root.iter("visual")} == {p["id"] for p in labels}
    assert not list(root.iter("collision"))
    assert all(float(s.text.split()[2]) < 0.01 for s in root.iter("size"))


def test_plate_texture_is_written(tmp_path):
    label = sim_labels.load_labels("data/sim_poses.yaml")[0]
    sim_labels.draw_plate(label, tmp_path / "p.png")
    assert (tmp_path / "p.png").stat().st_size > 1000
