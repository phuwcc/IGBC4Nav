"""One-off authoring script for data/dev.json and data/test.json (cases written blind, from the
map only; kept for provenance). Do NOT re-run to regenerate after test.json has been frozen."""

import json
from pathlib import Path

MR = ["meeting_room_a", "meeting_room_b", "meeting_room_c"]
PR = ["printer_room_1", "printer_room_2"]
RR = ["restroom_1", "restroom_2"]
LAB = ["vision_lab", "robotics_lab"]
OFF2 = ["director_office", "hr_office", "finance_office"]


def amb(cid, cmd, target, cands, unknown=(), note=""):
    return dict(
        id=cid,
        command=cmd,
        type="ambiguous",
        target=target,
        candidates=list(cands),
        unknown_attrs=list(unknown),
        note=note,
    )


def clear(cid, cmd, target, note=""):
    return dict(
        id=cid,
        command=cmd,
        type="clear",
        target=target,
        candidates=[target],
        unknown_attrs=[],
        note=note,
    )


def nomatch(cid, cmd, note=""):
    return dict(
        id=cid,
        command=cmd,
        type="no_match",
        target=None,
        candidates=[],
        unknown_attrs=[],
        note=note,
    )


test = [
    amb("t01", "take me to the meeting room", "meeting_room_b", MR),
    amb("t02", "I need the conference room, please", "meeting_room_c", MR),
    amb("t03", "where's the meeting rom", "meeting_room_a", MR, note="typo"),
    amb("t04", "bring me to the meeting room near the lift", "meeting_room_c", MR[1:]),
    amb("t05", "the meeting room on the ground floor", "meeting_room_a", MR[:2]),
    amb("t06", "I have a meeting, take me there", "meeting_room_b", MR, note="indirect"),
    amb("t07", "conf room", "meeting_room_a", MR, unknown=["area"], note="abbreviation"),
    amb("t08", "printer", "printer_room_2", PR, note="one word"),
    amb("t09", "I need to print something", "printer_room_1", PR, note="indirect"),
    amb("t10", "go to the copy room", "printer_room_2", PR),
    amb("t11", "where can I find a photocopier", "printer_room_1", PR, unknown=["floor"]),
    amb("t12", "toilet please", "restroom_2", RR),
    amb("t13", "I really need the bathroom", "restroom_1", RR),
    amb("t14", "take me to the restrooms", "restroom_2", RR, unknown=["floor"]),
    amb("t15", "nearest washroom", "restroom_1", RR),
    amb("t16", "the lab", "vision_lab", LAB),
    amb(
        "t17",
        "take me to the laboratory upstairs",
        "robotics_lab",
        LAB,
        note="floor mentioned but both labs are on floor 2",
    ),
    amb(
        "t18",
        "my experiment is running in the lab, can you guide me",
        "robotics_lab",
        LAB,
        unknown=["area"],
    ),
    amb("t19", "the lab on the second floor", "vision_lab", LAB),
    amb(
        "t20",
        "the room next to the elevator upstairs",
        "hr_office",
        ["meeting_room_c", "robotics_lab", "hr_office"],
        note="indirect, cross-type",
    ),
    amb(
        "t21",
        "something near the stairs on the first floor",
        "server_room",
        ["printer_room_1", "server_room"],
        note="indirect, cross-type",
    ),
    amb("t22", "the office on the second floor", "finance_office", OFF2),
    amb(
        "t23",
        "somewhere quiet to take a phone call",
        "phone_booth",
        ["phone_booth", "quiet_room"],
        note="indirect",
    ),
    amb(
        "t24",
        "where can I grab lunch",
        "staff_lounge",
        ["cafeteria", "staff_lounge"],
        note="indirect",
    ),
    amb(
        "t25",
        "the room by the kitchen upstairs",
        "printer_room_2",
        ["printer_room_2", "staff_lounge", "phone_booth"],
        unknown=["type"],
        note="indirect, cross-type",
    ),
    amb("t26", "meeting room east wing", "meeting_room_b", MR[1:]),
    amb(
        "t27",
        "the toilets, I think they're in the east wing",
        "restroom_1",
        RR,
        note="area does not separate the restrooms",
    ),
    amb("t28", "printing room pls", "printer_room_2", PR),
    amb("t29", "could you take me to a meeting space", "meeting_room_c", MR),
    amb(
        "t30",
        "go to the one near reception",
        "mail_room",
        ["meeting_room_a", "main_entrance", "mail_room"],
        note="indirect, cross-type",
    ),
    clear("t31", "take me to the library", "library"),
    clear("t32", "I need to see the director", "director_office", note="partial name"),
    clear("t33", "go to meeting room B", "meeting_room_b"),
    clear("t34", "the vision lab please", "vision_lab"),
    clear("t35", "where is the cafetria", "cafeteria", note="typo"),
    clear("t36", "bring me to the server room", "server_room"),
    clear(
        "t37",
        "I'm looking for the lab by the staircase",
        "vision_lab",
        note="attribute disambiguates",
    ),
    clear("t38", "IT support, please", "it_helpdesk"),
    clear("t39", "take me to room 209", "restroom_2", note="room number"),
    clear("t40", "human resources", "hr_office"),
    nomatch("t41", "take me to the swimming pool"),
    nomatch("t42", "take me to the bike shed"),
    nomatch("t43", "where is the gym"),
    nomatch("t44", "bring me to the rooftop terrace"),
    nomatch("t45", "take me to the chemistry department"),
]

dev = [
    amb("d01", "meeting room please", "meeting_room_a", MR),
    amb("d02", "I'm late for a meeting in the conference room", "meeting_room_c", MR),
    amb("d03", "take me to the meetin room", "meeting_room_b", MR, note="typo"),
    amb("d04", "the meeting room that's near the elevator", "meeting_room_b", MR[1:]),
    amb("d05", "conference room on the first floor", "meeting_room_b", MR[:2]),
    amb("d06", "the printer room", "printer_room_1", PR),
    amb("d07", "I want to make some copies", "printer_room_2", PR, note="indirect"),
    amb("d08", "where is the printer", "printer_room_1", PR, unknown=["area"]),
    amb("d09", "restroom", "restroom_1", RR),
    amb("d10", "can you show me the way to the loo", "restroom_2", RR),
    amb("d11", "I need a toilet asap", "restroom_1", RR),
    amb("d12", "wc", "restroom_2", RR, note="abbreviation"),
    amb("d13", "take me to the lab please", "robotics_lab", LAB),
    amb("d14", "laboratory", "vision_lab", LAB, unknown=["landmark"]),
    amb("d15", "the lab upstairs", "robotics_lab", LAB),
    amb(
        "d16",
        "the room by the lift on floor 2",
        "meeting_room_c",
        ["meeting_room_c", "robotics_lab", "hr_office"],
        note="indirect, cross-type",
    ),
    amb(
        "d17",
        "something near the stairs upstairs",
        "finance_office",
        ["restroom_2", "vision_lab", "finance_office"],
        note="indirect, cross-type",
    ),
    amb("d18", "the office upstairs", "director_office", OFF2),
    amb(
        "d19", "a place to have lunch", "cafeteria", ["cafeteria", "staff_lounge"], note="indirect"
    ),
    amb(
        "d20",
        "somewhere private to make a call",
        "quiet_room",
        ["phone_booth", "quiet_room"],
        note="indirect",
    ),
    amb(
        "d21",
        "the room near the kitchen on the second floor",
        "staff_lounge",
        ["printer_room_2", "staff_lounge", "phone_booth"],
        note="indirect, cross-type",
    ),
    amb(
        "d22",
        "the place near the entrance downstairs",
        "first_aid_room",
        ["reception_desk", "first_aid_room"],
        note="indirect, cross-type",
    ),
    amb("d23", "find me a copier", "printer_room_2", PR, unknown=["floor"]),
    amb("d24", "bathroom", "restroom_1", RR),
    clear("d25", "take me to the cafeteria", "cafeteria"),
    clear("d26", "go to meeting room C", "meeting_room_c"),
    clear("d27", "the robotics lab", "robotics_lab"),
    clear("d28", "mail room please", "mail_room"),
    clear("d29", "where is the first aid room", "first_aid_room"),
    clear("d30", "the finance office", "finance_office"),
    clear("d31", "take me to the front desk", "reception_desk"),
    clear("d32", "storage room", "storage_room"),
    nomatch("d33", "take me to the cinema"),
    nomatch("d34", "go to the basement car park"),
    nomatch("d35", "where is the dentist"),
    nomatch("d36", "the music studio please"),
]

if __name__ == "__main__":
    for name, cases in (("dev", dev), ("test", test)):
        Path(f"data/{name}.json").write_text(
            json.dumps(
                {
                    "split": name,
                    "authored_by": "project author's tooling (blind, map-only)",
                    "cases": cases,
                },
                indent=1,
            )
            + "\n"
        )
        print(name, len(cases))
