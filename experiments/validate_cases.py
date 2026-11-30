"""Validate case files against the VALIDITY rules (never against method correctness).

Rules (a violation is an error):
  R1 ids unique within and across splits; no command shared between dev and test (normalised).
  R2 test = 30 ambiguous / 10 clear / 5 no_match; dev >= 30 cases with the same mix (2/3, 2/9, 1/9).
  R3 every referenced place exists; target in candidates (ambiguous/clear); no_match has no target.
  R4 ambiguous: 2-4 annotated candidates and a separating question exists (some attribute splits
     the candidates) and the target is identifiable from its attributes among them.
  R5 clear: the grounder's top score exceeds the second by > CLEAR_MARGIN ("has a score margin").
  R6 no_match: the grounder returns no_match (max score < min_match).
The grounder is only used for R5/R6; whether the top candidate equals the target is NOT checked.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from clarify_nav.cases import Case, load_cases
from clarify_nav.config import ATTRIBUTES, load_config
from clarify_nav.grounding import Grounder, normalize
from clarify_nav.semantic_map import SemanticMap, load_map

CLEAR_MARGIN = 0.05
TEST_MIX = {"ambiguous": 30, "clear": 10, "no_match": 5}


def check_split(cases: list[Case], smap: SemanticMap, g: Grounder, name: str) -> list[str]:
    errs: list[str] = []
    ids = [c.id for c in cases]
    for d, n in Counter(ids).items():
        if n > 1:
            errs.append(f"{name}: duplicate id {d}")
    mix = Counter(c.type for c in cases)
    if name == "test" and dict(mix) != TEST_MIX:
        errs.append(f"test: mix {dict(mix)} != {TEST_MIX}")
    if name == "dev":
        n = len(cases)
        if n < 30 or mix["ambiguous"] * 3 != n * 2 or mix["clear"] * 9 != n * 2:
            errs.append(f"dev: mix {dict(mix)} (n={n}) does not match the test mix")
    known = set(smap.ids)
    for c in cases:
        refs = list(c.candidates) + ([c.target] if c.target else [])
        bad = [r for r in refs if r not in known]
        if bad:
            errs.append(f"{c.id}: unknown places {bad}")
            continue
        if c.type == "no_match":
            if c.target is not None:
                errs.append(f"{c.id}: no_match case has a target")
            r = g.ground(c.command)
            if r.status != "no_match":
                errs.append(
                    f"{c.id}: no_match case matches {r.candidate_ids[:3]} (max {r.max_score:.2f})"
                )
            continue
        if c.target not in c.candidates:
            errs.append(f"{c.id}: target not in candidates")
        if c.type == "ambiguous":
            if not 2 <= len(c.candidates) <= 4:
                errs.append(f"{c.id}: ambiguous needs 2-4 candidates, has {len(c.candidates)}")
            pl = [smap.get(i) for i in c.candidates]
            if not any(len({p.attr(a) for p in pl}) > 1 for a in ATTRIBUTES):
                errs.append(f"{c.id}: no separating question")
            tv = tuple(smap.get(c.target).attr(a) for a in ATTRIBUTES)
            if sum(tuple(p.attr(a) for a in ATTRIBUTES) == tv for p in pl) > 1:
                errs.append(f"{c.id}: target not identifiable from attributes")
        if c.type == "clear":
            s = sorted(g.ground(c.command).scores, reverse=True)
            if s[0] - s[1] <= CLEAR_MARGIN:
                errs.append(f"{c.id}: clear case without score margin ({s[0]:.2f} vs {s[1]:.2f})")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    args = ap.parse_args()
    cfg = load_config()
    smap = load_map(cfg.map_path)
    g = Grounder(smap, cfg.grounding)
    all_errs: list[str] = []
    loaded = {s: load_cases(f"data/{s}.json") for s in args.splits}
    for s, cases in loaded.items():
        e = check_split(cases, smap, g, s)
        print(
            f"[{s}] {len(cases)} cases, {Counter(c.type for c in cases)}: "
            f"{'OK' if not e else f'{len(e)} violation(s)'}"
        )
        all_errs += e
    if {"dev", "test"} <= loaded.keys():
        dn = {normalize(c.command) for c in loaded["dev"]}
        shared = [c.id for c in loaded["test"] if normalize(c.command) in dn]
        if shared:
            all_errs.append(f"commands shared between dev and test: {shared}")
        di = {c.id for c in loaded["dev"]} & {c.id for c in loaded["test"]}
        if di:
            all_errs.append(f"ids shared between dev and test: {sorted(di)}")
    for e in all_errs:
        print("  VIOLATION", e)
    print("VALID" if not all_errs else "INVALID")
    return 1 if all_errs else 0


if __name__ == "__main__":
    sys.exit(main())
