"""Guards: policy, grounding and calibration never read test data, targets or eps_true."""

import builtins
import io
import re
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODEL_MODULES = ["grounding", "policy", "belief", "question", "semantic_map", "config"]
MODEL_MODULES += ["llm", "llm_grounding", "llm_direct"]
FORBIDDEN = re.compile(r"test\.json|test\.sha256|eps_true|p_unknown|\.target\b|experiment\.yaml")


@pytest.mark.parametrize("mod", MODEL_MODULES)
def test_model_sources_do_not_reference_test_or_world_params(mod):
    src = (ROOT / "clarify_nav" / f"{mod}.py").read_text()
    hits = FORBIDDEN.findall(src)
    assert not hits, f"{mod}.py references {hits}"


def test_calibrate_source_has_no_test_or_world_params():
    src = (ROOT / "experiments" / "calibrate.py").read_text()
    # the only allowed mention of "test" is the guard that refuses the test split
    assert "test.json" not in src and "eps_true" not in src and "experiment.yaml" not in src


def test_run_dialogue_has_no_target_argument():
    import inspect

    from clarify_nav.policy import run_dialogue

    params = inspect.signature(run_dialogue).parameters
    assert not {"target", "case", "eps_true", "p_unknown"} & set(params)


def test_calibration_never_opens_test_split(tmp_path, monkeypatch):
    """Run calibrate.py end to end with file access to the test split forbidden."""
    real_open = builtins.open
    real_read_text = Path.read_text
    real_read_bytes = Path.read_bytes

    def guard(p):
        s = str(p)
        if "test.json" in s or "test.sha256" in s or "experiment.yaml" in s:
            raise AssertionError(f"forbidden read: {s}")

    def g_open(file, *a, **k):
        guard(file)
        return real_open(file, *a, **k)

    def g_read_text(self, *a, **k):
        guard(self)
        return real_read_text(self, *a, **k)

    def g_read_bytes(self, *a, **k):
        guard(self)
        return real_read_bytes(self, *a, **k)

    monkeypatch.setattr(builtins, "open", g_open)
    monkeypatch.setattr(io, "open", g_open)
    monkeypatch.setattr(Path, "read_text", g_read_text)
    monkeypatch.setattr(Path, "read_bytes", g_read_bytes)
    import experiments.calibrate as cal

    monkeypatch.setattr(cal, "DEV_SEEDS", 1)
    monkeypatch.setattr(cal, "EPS_GRID", (0.05,))
    monkeypatch.setattr(cal, "TAU_GRID", (0.8,))
    monkeypatch.setattr(cal, "DELTA_GRID", (0.05,))
    monkeypatch.setattr(
        sys,
        "argv",
        ["calibrate", "--out", str(tmp_path / "cal"), "--frozen", str(tmp_path / "f.yaml")],
    )
    cal.main()
    assert (tmp_path / "f.yaml").exists()


def test_calibrate_refuses_test_split(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["calibrate", "--dev", "data/test.json"])
    with pytest.raises(SystemExit):
        runpy.run_module("experiments.calibrate", run_name="__main__")
