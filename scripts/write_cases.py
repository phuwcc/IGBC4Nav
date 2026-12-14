"""Authoring script for data/dev.json and data/test.json, kept for provenance.

The cases were written from the map and the case rules only, before any grounder, LLM or policy was
run on them. Do NOT re-run after data/test.json is frozen: a frozen split is refused.
"""

import hashlib
import json
from pathlib import Path

MR = ["meeting_room_a", "meeting_room_b", "meeting_room_c", "meeting_room_d"]
MR_WEST = MR[:3]
MR_LIFT = ["meeting_room_b", "meeting_room_d"]
RR = ["restroom_1", "restroom_2", "restroom_3"]
RR_STAIRS = RR[:2]
LAB = ["vision_lab", "robotics_lab", "electronics_lab"]
LAB_EAST = LAB[1:]
LAB_STAIRS = LAB[:2]
OFF = ["director_office", "hr_office", "finance_office"]
PR = ["printer_room_1", "printer_room_2"]
FOOD = ["cafeteria", "staff_lounge"]
CALL = ["phone_booth", "quiet_room"]


def amb(cmd, target, cands, unknown=(), note=""):
    return dict(
        command=cmd,
        type="ambiguous",
        target=target,
        candidates=list(cands),
        unknown_attrs=list(unknown),
        note=note,
    )


def clear(cmd, target, note=""):
    d = amb(cmd, target, [target], note=note)
    return {**d, "type": "clear"}


def nomatch(cmd, note=""):
    d = amb(cmd, None, [], note=note)
    return {**d, "type": "no_match"}


test = [
    # 30 ambiguous
    amb("take me to the meeting room", "meeting_room_b", MR),
    amb("I need the conference room, please", "meeting_room_d", MR),
    amb("where's the meeting rom", "meeting_room_a", MR, note="typo"),
    amb("bring me to the meeting room near the lift", "meeting_room_d", MR_LIFT),
    amb("the meeting room in the west wing", "meeting_room_c", MR_WEST),
    amb(
        "my team is waiting for me to start our weekly sync", "meeting_room_b", MR, note="indirect"
    ),
    amb("conf room", "meeting_room_a", MR, ["area"], "abbreviation"),
    amb("I have a job interview in one of the meeting rooms", "meeting_room_c", MR, ["landmark"]),
    amb("could you take me to a meeting space", "meeting_room_d", MR),
    amb("printer", "printer_room_2", PR, note="one word"),
    amb("I have to print my boarding pass", "printer_room_1", PR, note="indirect"),
    amb("go to the copy room", "printer_room_2", PR),
    amb("where can I find a photocopier", "printer_room_1", PR),
    amb("toilet please", "restroom_2", RR),
    amb("I really need the bathroom", "restroom_1", RR),
    amb("take me to the restrooms", "restroom_3", RR, ["landmark"]),
    amb("I need to wash my hands", "restroom_2", RR, note="indirect"),
    amb("the washroom by the stairs", "restroom_1", RR_STAIRS),
    amb("the lab", "vision_lab", LAB),
    amb("take me to the laboratory on the east side", "robotics_lab", LAB_EAST),
    amb("my experiment is running in the lab, can you guide me", "electronics_lab", LAB, ["area"]),
    amb("the lab next to the staircase", "robotics_lab", LAB_STAIRS),
    amb("the office in the south wing", "finance_office", OFF),
    amb("I'm looking for an office", "hr_office", OFF, ["area"]),
    amb("somewhere quiet to take a phone call", "phone_booth", CALL, note="indirect"),
    amb("where can I grab something to eat", "staff_lounge", FOOD, note="indirect"),
    amb("the room by the kitchen", "cafeteria", FOOD, note="indirect, cross-type"),
    amb(
        "go to the one near reception",
        "mail_room",
        ["meeting_room_a", "mail_room"],
        note="indirect, cross-type",
    ),
    amb(
        "something near the elevator on the north side",
        "it_helpdesk",
        ["it_helpdesk", "phone_booth"],
        note="indirect, cross-type",
    ),
    amb(
        "the room with the big windows in the south wing",
        "library",
        ["director_office", "library"],
        note="indirect, cross-type",
    ),
    # 10 clear
    clear("take me to the library", "library"),
    clear("I need to see the director", "director_office", "partial name"),
    clear("go to meeting room B", "meeting_room_b"),
    clear("the vision lab please", "vision_lab"),
    clear("where is the cafetria", "cafeteria", "typo"),
    clear("I cut my finger and need a bandage", "first_aid_room", "indirect"),
    clear("I'm looking for the lab by the lift", "electronics_lab", "attribute disambiguates"),
    clear("my laptop won't connect to the wifi, who can fix it", "it_helpdesk", "indirect"),
    clear("take me to room 407", "restroom_3", "room number"),
    clear("human resources", "hr_office"),
    # 5 no match
    nomatch("take me to the swimming pool"),
    nomatch("go to the parking garage"),
    nomatch("where is the gym"),
    nomatch("bring me to the rooftop terrace"),
    nomatch("take me to the chemistry department"),
]

dev = [
    # 24 ambiguous
    amb("meeting room please", "meeting_room_a", MR),
    amb("I'm late for a meeting in the conference room", "meeting_room_c", MR),
    amb("take me to the meetin room", "meeting_room_d", MR, note="typo"),
    amb("the meeting room that's near the elevator", "meeting_room_b", MR_LIFT),
    amb("conference room on the west side", "meeting_room_a", MR_WEST),
    amb("we booked a room for a client presentation", "meeting_room_d", MR, note="indirect"),
    amb("the printer room", "printer_room_1", PR),
    amb("I want to make some copies", "printer_room_2", PR, note="indirect"),
    amb("find me a copier", "printer_room_2", PR),
    amb("restroom", "restroom_1", RR),
    amb("can you show me the way to the loo", "restroom_3", RR),
    amb("I need a toilet asap", "restroom_2", RR, ["area"]),
    amb("wc", "restroom_2", RR, note="abbreviation"),
    amb("the bathroom close to the stairs", "restroom_2", RR_STAIRS),
    amb("take me to the lab please", "robotics_lab", LAB),
    amb("laboratory", "vision_lab", LAB, ["landmark"]),
    amb("the lab in the east wing", "electronics_lab", LAB_EAST),
    amb("take me to the office", "director_office", OFF),
    amb("I have an appointment at the office", "finance_office", OFF),
    amb("a place to have lunch", "cafeteria", FOOD, note="indirect"),
    amb("I'd like a coffee", "staff_lounge", FOOD, note="indirect"),
    amb("somewhere private to make a call", "quiet_room", CALL, note="indirect"),
    amb(
        "the place near the entrance",
        "first_aid_room",
        ["reception_desk", "first_aid_room"],
        note="indirect, cross-type",
    ),
    amb(
        "the room by the stairs in the west wing",
        "printer_room_2",
        ["meeting_room_c", "printer_room_2"],
        note="indirect, cross-type",
    ),
    # 8 clear
    clear("take me to the cafeteria", "cafeteria"),
    clear("go to meeting room C", "meeting_room_c"),
    clear("the robotics lab", "robotics_lab"),
    clear("I have to pick up a parcel", "mail_room", "indirect"),
    clear("where is the first aid room", "first_aid_room"),
    clear("the finance office", "finance_office"),
    clear("take me to the front desk", "reception_desk"),
    clear("the printer in the north wing", "printer_room_1", "attribute disambiguates"),
    # 8 no match (more than the 2/9 share: the no-match threshold is tuned on them)
    nomatch("take me to the cinema"),
    nomatch("go to the basement car park"),
    nomatch("where is the dentist"),
    nomatch("the music studio please"),
    nomatch("bring me to the warehouse"),
    nomatch("I want to go to the airport gate"),
    nomatch("take me to the bike shed"),
    nomatch("where is the lecture theatre"),
]

if __name__ == "__main__":
    frozen = Path("data/test.sha256")
    test_file = Path("data/test.json")
    if frozen.exists() and test_file.exists():
        digest = hashlib.sha256(test_file.read_bytes()).hexdigest()
        if frozen.read_text().split()[0] == digest:
            raise SystemExit("data/test.json is frozen (data/test.sha256); refusing to rewrite it")
    for name, cases in (("dev", dev), ("test", test)):
        rows = [{"id": f"{name[0]}{k:02d}", **c} for k, c in enumerate(cases, start=1)]
        body = {"split": name, "authored_by": "project tooling, from the map only", "cases": rows}
        Path(f"data/{name}.json").write_text(json.dumps(body, indent=1) + "\n")
        print(name, len(cases))
