"""CLARA-style and Ask-to-Act-style baselines on the cases and user streams of the main grid.

    python -m experiments.run_baselines tune      # dev: record, choose both thresholds, freeze
    python -m experiments.run_baselines record    # test: record every LLM response
    python -m experiments.run_baselines grid      # test grid, offline -> results/baselines/

These baselines were added AFTER the test results of conditions A-F had been seen. Their prompts and
thresholds use dev only. Responses go to their own cache file.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import itertools
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import yaml

from clarify_nav import baselines as bl
from clarify_nav.cases import load_cases
from clarify_nav.config import apply_frozen, load_config, resolve
from clarify_nav.llm import CacheMiss, LLMClient, LLMError, OpenAICompatBackend, make_backend
from clarify_nav.metrics import outcome
from clarify_nav.policy import COND_E, Condition, run_dialogue
from clarify_nav.runner import Grounders, case_rng
from clarify_nav.semantic_map import load_map
from clarify_nav.user_sim import ScriptedUser, SimulatedUser
from experiments.run_grid import FLOAT_FMT, sha256, verify_frozen

FROZEN = "data/frozen_baselines.yaml"
OUT = "results/baselines"
LAMBDA = 0.02
TAUS = np.round(np.arange(0.0, 0.91, 0.05), 2)
DEV_USER = dict(eps=0.05, p_unknown=0.05, seeds=10, seed=777)  # as in calibrate.py
CONDS = ("A-LLM", "E-1q", "CLARA-style", "AtA-prune", "AtA-rerun")
LLM_CONDS = ("CLARA-style", "AtA-rerun")
SPACING_S = 4.15  # free tier: 15 requests per minute


class SafeClient(LLMClient):
    """LLMClient that several threads can use."""

    _lock = threading.Lock()
    _next = 0.0

    def _wait(self) -> None:
        with self._lock:
            t = max(time.time(), self._next)
            SafeClient._next = t + SPACING_S
        time.sleep(max(0.0, t - time.time()))

    def complete(self, system, messages, schema):
        k = self.key(system, messages, schema)
        if k in self._cache or self.cache_only:
            return super().complete(system, messages, schema)
        self._wait()
        try:
            r = self._backend.complete(system, messages, schema)
        except LLMError as e:  # never let a quota error look like a model failure
            raise SystemExit(f"stopped after {self.n_live} live calls: {e}") from e
        with self._lock:
            self.n_live += 1
            self._cache[k] = r
            rec = {"key": k, "last_message": messages[-1]["content"], "response": asdict(r)}
            with self.cache_path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return r


class Env:
    """Everything a run needs."""

    def __init__(self, live: bool) -> None:
        fz = verify_frozen(resolve("data/frozen_params.yaml"), "test")
        self.cfg = apply_frozen(load_config(), fz)
        self.smap = load_map(self.cfg.map_path)
        self.main = Grounders(self.smap, self.cfg, LLMClient(self.cfg.llm, cache_only=True))
        OpenAICompatBackend.max_retries = 5
        self.client = SafeClient(
            self.cfg.llm,
            make_backend(self.cfg.llm),
            f"data/llm_cache/{self.cfg.llm.model}.baselines.jsonl",
            cache_only=not live,
        )
        self.rerun = Grounders(self.smap, self.cfg, self.client)._by_source["llm"]
        self.rerun.ground = functools.lru_cache(maxsize=None)(self.rerun.ground)
        self.pool = ThreadPoolExecutor(4) if live else None

    def run(self, name, command, user, sigma=None, tau=None):
        g = self.main.ground("llm", command)
        if name == "A-LLM":
            cond = Condition("A-LLM", "none", source="llm")
            return run_dialogue(g, cond, self.cfg.policy, self.smap, user)
        if name == "E-1q":  # E with the question budget of the two papers
            return run_dialogue(g, COND_E, replace(self.cfg.policy, max_turns=1), self.smap, user)
        if name == "CLARA-style":
            return bl.run_clara(command, self.smap, self.client, user, sigma, self.pool)
        r = self.rerun if name == "AtA-rerun" else None
        return bl.run_ask_to_act(command, g, self.smap, user, tau, r)


def source_hash() -> str:
    """The prompts are frozen with the code that builds them."""
    return hashlib.sha256(inspect.getsource(bl).encode()).hexdigest()


def cell(env, cases, names, eps, pu, entropy, key, th) -> list[dict]:
    rows = []
    for name in names:
        for k, c in enumerate(cases):
            t = env.smap.get(c.target) if c.target else None
            user = SimulatedUser(t, eps, pu, case_rng(entropy, key, k), c.unknown_attrs)
            rows.append({"condition": name, **outcome(c, env.run(name, c.command, user, **th))})
    return rows


def tune() -> None:
    env = Env(live=True)
    cases = load_cases("data/dev.json")
    clear = [c for c in cases if c.type == "clear"]
    sig, rows = {}, []
    for c in clear:  # the threshold uses clear commands only
        goals, _ = bl.sample_goals(c.command, [], [], env.smap, env.client, env.pool)
        sig[c.id] = bl.disagreement(goals)
        rows.append({"case_id": c.id, "case_type": c.type, "sigma": sig[c.id]})
        print(c.id, c.type, repr(c.command), round(sig[c.id], 3), dict(bl.Counter(goals)))
    # 80th percentile of the empirical CDF of the clear commands, as in the paper
    sigma = float(np.quantile([sig[c.id] for c in clear], 0.8, method="higher"))
    taus: dict = {}
    table = []
    for name in ("AtA-prune", "AtA-rerun"):
        for tau in TAUS:
            df = pd.DataFrame(
                r
                for s in range(DEV_USER["seeds"])
                for r in cell(
                    env,
                    cases,
                    [name],
                    DEV_USER["eps"],
                    DEV_USER["p_unknown"],
                    DEV_USER["seed"],
                    (s,),
                    {"tau": tau},
                )
            )
            right = np.where(df.case_type == "no_match", 1 - df.acted, df.correct).mean()
            j = float(right - LAMBDA * df.turns.mean())
            table.append(
                {"condition": name, "tau": tau, "acc": right, "qe": df.turns.mean(), "J": j}
            )
        t = pd.DataFrame(table).query("condition == @name").round(10)
        taus[name] = float(t.sort_values(["J", "tau"], ascending=[False, True]).iloc[0].tau)
    out = resolve(OUT)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "dev_sigma.csv", index=False)
    pd.DataFrame(table).to_csv(out / "dev_tau.csv", index=False)
    fz = {"sigma": sigma, "tau": taus, "source_sha256": source_hash()}
    resolve(FROZEN).write_text(yaml.safe_dump(fz, sort_keys=False))
    print(pd.DataFrame(table).to_string(), "\n", fz, "live calls", env.client.n_live)


def load_frozen() -> dict:
    fz = yaml.safe_load(resolve(FROZEN).read_text())
    if fz["source_sha256"] != source_hash():
        raise SystemExit("refusing: baselines.py changed after tuning (run tune again)")
    return fz


def walk(run, prefix=()) -> int:
    user = ScriptedUser(list(prefix))
    try:
        run(user)
        return 1
    except IndexError:
        q = user.asked[-1]
    answers = [None] if q.attr == "name" else [*q.options, None]  # nobody knows official names
    return sum(walk(run, (*prefix, a)) for a in answers)


def record() -> None:
    fz, env, t0 = load_frozen(), Env(live=True), time.time()
    for n in ("AtA-rerun", "CLARA-style"):  # the cheap one first: the API has a daily quota
        th = {"sigma": fz["sigma"], "tau": fz["tau"].get(n)}
        for k, c in enumerate(load_cases("data/test.json"), 1):
            walk(lambda u, c=c, n=n, th=th: env.run(n, c.command, u, **th))
            n_live, dt = env.client.n_live, time.time() - t0
            print(f"[test] {n}: {k} cases, {n_live} live calls, {dt:.0f} s", flush=True)


def recorded(env: Env, cases, fz: dict) -> list[str]:
    """Conditions whose responses are all recorded; the others are left out, never guessed."""
    out = []
    for n in CONDS:
        th = {"sigma": fz["sigma"], "tau": fz["tau"].get(n)}
        try:
            for c in cases:
                walk(lambda u, c=c, n=n, th=th: env.run(n, c.command, u, **th))
            out.append(n)
        except CacheMiss:
            print(f"[grid] {n}: responses missing, NOT evaluated")
    return out


def grid() -> None:
    fz, env = load_frozen(), Env(live=False)
    cases = load_cases("data/test.json")
    exp = yaml.safe_load(resolve("config/experiment.yaml").read_text())
    root = np.random.SeedSequence(exp["base_seed"])
    cells = list(
        itertools.product(exp["eps_true"].items(), exp["p_unknown"], range(exp["n_seeds"]))
    )
    conds = recorded(env, cases, fz)
    rows = []
    for ((lvl, e), pu, s), ch in zip(cells, root.spawn(len(cells)), strict=True):
        for n in conds:
            th = {"sigma": fz["sigma"], "tau": fz["tau"].get(n)}
            for r in cell(env, cases, [n], e, pu, root.entropy, tuple(ch.spawn_key), th):
                rows.append({"eps_level": lvl, "eps_true": e, "p_unknown": pu, "seed": s, **r})
    out = resolve(OUT)
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False, float_format=FLOAT_FMT)
    init, lat = [], []
    for c in cases:  # first decision of CLARA and noise-free LLM time per command
        t = env.smap.get(c.target) if c.target else None
        for n in conds:
            u = SimulatedUser(t, 0.0, 0.0, np.random.default_rng(0), c.unknown_attrs)
            r = env.run(n, c.command, u, sigma=fz["sigma"], tau=fz["tau"].get(n))
            lat.append(
                {
                    "condition": n,
                    "case_id": c.id,
                    "llm_ms_sum": r.info["latency_ms"],
                    "llm_calls": r.info["attempts"],
                }
            )
            if n == "CLARA-style":
                init.append(
                    {
                        "case_id": c.id,
                        "case_type": c.type,
                        "target": c.target or "",
                        "sigma": r.info["sigma"],
                        "top": r.info["top"],
                    }
                )
    if init:
        pd.DataFrame(init).to_csv(out / "clara_initial.csv", index=False, float_format=FLOAT_FMT)
    pd.DataFrame(lat).to_csv(out / "latency.csv", index=False, float_format=FLOAT_FMT)
    man = {
        "frozen": fz,
        "test_sha256": sha256(resolve("data/test.json")),
        "n_rows": len(df),
        "runs_sha256": sha256(out / "runs.csv"),
        "cache_sha256": sha256(env.client.cache_path),
        "n_samples": bl.N_SAMPLES,
        "conditions": conds,
        "model": env.cfg.llm.model,
        "note": "post hoc: added after the test results of A-F had been seen",
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(df.groupby(["eps_level", "condition"])[["correct", "wrong", "turns"]].mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["tune", "record", "grid"])
    {"tune": tune, "record": record, "grid": grid}[ap.parse_args().step]()
