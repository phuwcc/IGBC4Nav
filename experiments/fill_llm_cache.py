"""Record every LLM response the experiments need, so they can run offline from the cache.

    python -m experiments.fill_llm_cache --split dev     # before calibrate.py
    python -m experiments.fill_llm_cache --split test    # after freezing; needed by run_grid.py

dev: grounding for E. test: grounding for E, E-nocheck and E-nolist, and the complete dialogue tree
of F (every offered option plus "I don't know" after every question). Needs the LLM server of
config/llm_*.yaml (scripts/llm_local.sh) unless everything is already recorded.
Prints only counts for the test split, never outputs, so prompts are not tuned on test.
"""

from __future__ import annotations

import argparse
import time

from clarify_nav.cases import load_cases
from clarify_nav.config import load_config
from clarify_nav.llm import LLMClient, OpenAICompatBackend
from clarify_nav.llm_direct import run_direct_dialogue
from clarify_nav.runner import Grounders
from clarify_nav.semantic_map import load_map
from clarify_nav.user_sim import ScriptedUser


def walk_direct(command, smap, client, max_turns, prefix=()) -> int:
    """Visit every answer path of condition F; returns the number of finished dialogues."""
    user = ScriptedUser(list(prefix))
    try:
        run_direct_dialogue(command, smap, client, user, max_turns)
        return 1
    except IndexError:
        q = user.asked[-1]
    answers = [*q.options, None]
    return sum(walk_direct(command, smap, client, max_turns, (*prefix, a)) for a in answers)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--show", action="store_true", help="print the dev grounding outputs")
    args = ap.parse_args()
    cfg = load_config()
    if args.split == "test":
        from clarify_nav.config import FROZEN_PARAMS, resolve
        from experiments.run_grid import verify_frozen

        if not verify_frozen(resolve(FROZEN_PARAMS), "test")["llm_recorded"]:
            raise SystemExit("record dev first (--split dev), then run calibrate.py")
    smap = load_map(cfg.map_path)
    client = LLMClient(cfg.llm)
    OpenAICompatBackend.max_retries = 4  # hosted APIs: wait out rate limits
    g = Grounders(smap, cfg, client)
    sources = ["llm"] if args.split == "dev" else ["llm", "llm-nocheck", "llm-nolist"]
    t0, paths = time.time(), 0
    for k, c in enumerate(load_cases(f"data/{args.split}.json"), start=1):
        for s in sources:
            r = g.ground(s, c.command)
            if args.show and args.split == "dev":
                top = sorted(zip(r.scores, smap.ids, strict=True), reverse=True)[:6]
                tops = ", ".join(f"{i} {v:.1f}" for v, i in top if v > 0)
                print(f"{c.id} {c.command!r} -> {r.info['source']} {r.info['label']}: {tops}")
                print(f"     want {list(c.candidates)} errors {r.info['errors'][:3]}")
        if args.split == "test":
            paths += walk_direct(c.command, smap, client, cfg.policy.max_turns)
        print(f"[{args.split}] {k} cases, {client.n_live} live calls, {time.time() - t0:.0f} s")
    print(f"done: {client.cache_path}" + (f"; F dialogue paths: {paths}" if paths else ""))


if __name__ == "__main__":
    main()
