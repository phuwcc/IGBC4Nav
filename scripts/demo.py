"""Text demo of the dialogue loop (condition E by default, frozen params, fake executor).

E needs the LLM server (scripts/llm_local.sh) for commands that are not in the response cache; if it
is not running, the robot falls back to TF-IDF and says so.

python scripts/demo.py "take me to the meeting room" --answers reception
python scripts/demo.py "go to the meeting room" --interactive
"""

from __future__ import annotations

import argparse

from clarify_nav.config import FROZEN_PARAMS, load_config
from clarify_nav.nav_client import make_executor
from clarify_nav.policy import condition_by_name
from clarify_nav.question import INVALID, UNKNOWN_LABEL, Question
from clarify_nav.semantic_map import load_map
from clarify_nav.session import Session


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command")
    ap.add_argument("--answers", nargs="*", default=[], help="scripted free-text answers")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--condition", default="E")
    args = ap.parse_args()
    cfg = load_config(frozen=FROZEN_PARAMS.exists())
    smap = load_map(cfg.map_path)
    session = Session(cfg, smap, condition_by_name(args.condition))
    print(f"USER : {args.command}")
    scripted = list(args.answers)

    def ask(q: Question) -> str | None:
        opts = ", ".join(smap.label(q.attr, o) for o in q.options)
        print(f"ROBOT: {q.text}   (options: {opts}, {UNKNOWN_LABEL['en']})")
        if not args.interactive:
            text = scripted.pop(0) if scripted else ""
            print(f"USER : {text or UNKNOWN_LABEL['en']}")
            return session.parse(text, q)
        while True:  # interactive: re-ask until the answer matches an option or "I don't know"
            ans = session.parse(input("USER : "), q)
            if ans != INVALID:
                return ans
            print('ROBOT: Sorry, please answer with one of the options (or "I don\'t know").')

    res = session.run(args.command, ask)
    print(f"       [scores from {res.info['source']}; candidates {list(res.candidate_ids)}]")
    for e in res.info.get("errors", [])[:2]:
        print(f"       [LLM: {e[:150]}]")
    if res.status == "goal":
        place = smap.get(res.goal_id)
        nav = make_executor(cfg.executor).execute(place.id, place.pose)
        print(
            f"ROBOT: Going to {place.name}. (p_max={res.p_max_final:.2f}, questions={res.turns},"
            f" executor={cfg.executor.kind}: {nav.status})"
        )
    elif res.status == "no_match":
        print("ROBOT: Sorry, I could not find a matching place on my map.")
    else:
        print(
            f"ROBOT: Sorry, I am still not sure where you want to go (p_max="
            f"{res.p_max_final:.2f}). Please choose a place on the map."
        )


if __name__ == "__main__":
    main()
