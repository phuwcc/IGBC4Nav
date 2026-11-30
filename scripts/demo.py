"""Text demo of the dialogue loop (condition C, frozen params, fake executor).

python scripts/demo.py "take me to the meeting room" --answers reception
python scripts/demo.py "go to the meeting room" --interactive
"""

from __future__ import annotations

import argparse

from clarify_nav.config import FROZEN_PARAMS, load_config
from clarify_nav.grounding import Grounder
from clarify_nav.nav_client import make_executor
from clarify_nav.policy import condition_by_name, run_dialogue
from clarify_nav.question import INVALID, UNKNOWN_LABEL, Question, parse_answer
from clarify_nav.semantic_map import load_map


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command")
    ap.add_argument("--answers", nargs="*", default=[], help="scripted free-text answers")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--condition", default="C")
    args = ap.parse_args()
    cfg = load_config(frozen=FROZEN_PARAMS.exists())
    smap = load_map(cfg.map_path)
    g = Grounder(smap, cfg.grounding).ground(args.command)
    print(f"USER : {args.command}")
    print(f"       [grounding: {g.status}; candidates {list(g.candidate_ids)}]")
    scripted = list(args.answers)

    def ask(q: Question) -> str | None:
        opts = ", ".join(smap.label(q.attr, o) for o in q.options)
        print(f"ROBOT: {q.text}   (options: {opts}, {UNKNOWN_LABEL['en']})")
        if not args.interactive:
            text = scripted.pop(0) if scripted else ""
            print(f"USER : {text or UNKNOWN_LABEL['en']}")
            return parse_answer(text, q, smap)
        while True:  # interactive: re-ask until the answer matches an option or "I don't know"
            ans = parse_answer(input("USER : "), q, smap)
            if ans != INVALID:
                return ans
            print("ROBOT: Sorry, please answer with one of the options (or \"I don't know\").")

    res = run_dialogue(g, condition_by_name(args.condition), cfg.policy, smap, ask, cfg.attributes)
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
