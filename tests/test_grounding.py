from dataclasses import replace

from clarify_nav.config import GroundingParams
from clarify_nav.grounding import Grounder, normalize, strip_filler


def test_normalize():
    assert normalize("  Take me to the Director’s OFFICE!! ") == "take me to the director s office"
    assert normalize("Café") == "cafe"
    assert normalize("Đưa tôi đến phòng họp") == "dua toi den phong hop"


def test_strip_filler_keeps_final_a():
    assert strip_filler("take me to meeting room a") == "meeting room a"
    assert strip_filler("a printer please") == "printer"


def test_exact_alias_resolves(grounder):
    r = grounder.ground("go to the robotics lab")
    assert r.status == "ok" and r.candidate_ids[0] == "robotics_lab"


def test_generic_type_is_ambiguous(grounder):
    r = grounder.ground("a toilet please")
    assert set(r.candidate_ids) == {"restroom_1", "restroom_2", "restroom_3"}


def test_typo_tolerance(grounder):
    r = grounder.ground("libary")
    assert r.status == "ok" and r.candidate_ids[0] == "library"


def test_attribute_mention_bonus(grounder):
    r = grounder.ground("the lab next to the elevator")
    assert r.mentions["landmark"] == ("elevator",)
    assert r.candidate_ids[0] == "electronics_lab"


def test_vietnamese_alias(grounder):
    r = grounder.ground("đưa tôi đến phòng họp")
    assert {i[:12] for i in r.candidate_ids} == {"meeting_room"} and len(r.candidate_ids) == 4


def test_no_match(grounder):
    assert grounder.ground("xyzzy qwerty").status == "no_match"


def test_min_match_threshold(smap):
    g = Grounder(smap, replace(GroundingParams(), min_match=10.0))
    assert g.ground("library").status == "no_match"


def test_deterministic_tie_break(grounder):
    a = grounder.ground("printer")
    b = grounder.ground("printer")
    assert a.candidate_ids == b.candidate_ids == ("printer_room_2", "printer_room_1")
