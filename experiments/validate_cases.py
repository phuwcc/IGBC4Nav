"""Validate case files against the VALIDITY rules (never against method correctness).

Rules (a violation is an error):
  R1 ids unique within and across splits; no command shared between dev and test (normalised).
  R2 test = 30 ambiguous / 10 clear / 5 no_match; dev = 24 / 8 / 8.
  R3 every referenced place exists; target in candidates (ambiguous/clear); no_match has no target.
  R4 ambiguous: 2-4 annotated candidates, and the attributes identify the target among them.
  R5 clear: exactly one candidate.
No grounder is used. Filtering "no match" or "clear" cases with TF-IDF scores would keep only cases
TF-IDF already handles, which would bias the comparison of C (TF-IDF) with E (LLM).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from clarify_nav.cases import Case, load_cases
from clarify_nav.config import ATTRIBUTES
from clarify_nav.grounding import normalize
from clarify_nav.semantic_map import SemanticMap, load_map

MIX = {
    "test": {"ambiguous": 30, "clear": 10, "no_match": 5},
    "dev": {"ambiguous": 24, "clear": 8, "no_match": 8},
}


def check_split(cases: list[Case], smap: SemanticMap, name: str) -> list[str]:
    errs = [f"{name}: duplicate id {d}" for d, n in Counter(c.id for c in cases).items() if n > 1]
    mix = dict(Counter(c.type for c in cases))
    if mix != MIX[name]:
        errs.append(f"{name}: mix {mix} != {MIX[name]}")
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
            continue
        if c.target not in c.candidates:
            errs.append(f"{c.id}: target not in candidates")
        if c.type == "ambiguous":
            if not 2 <= len(c.candidates) <= 4:
                errs.append(f"{c.id}: ambiguous needs 2-4 candidates, has {len(c.candidates)}")
            pl = [smap.get(i) for i in c.candidates]
            tv = tuple(smap.get(c.target).attr(a) for a in ATTRIBUTES)
            if sum(tuple(p.attr(a) for a in ATTRIBUTES) == tv for p in pl) > 1:
                errs.append(f"{c.id}: target not identifiable from attributes")
        if c.type == "clear" and len(c.candidates) != 1:
            errs.append(f"{c.id}: clear case with {len(c.candidates)} candidates")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    args = ap.parse_args()
    smap = load_map()
    all_errs: list[str] = []
    loaded = {s: load_cases(f"data/{s}.json") for s in args.splits}
    for s, cases in loaded.items():
        e = check_split(cases, smap, s)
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
