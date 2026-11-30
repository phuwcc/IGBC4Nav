import hashlib
import subprocess
import sys
from pathlib import Path

from clarify_nav.cases import load_cases

ROOT = Path(__file__).resolve().parent.parent


def test_validator_passes():
    r = subprocess.run(
        [sys.executable, "experiments/validate_cases.py"], cwd=ROOT, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout


def test_test_split_frozen():
    expected = (ROOT / "data/test.sha256").read_text().split()[0]
    assert hashlib.sha256((ROOT / "data/test.json").read_bytes()).hexdigest() == expected


def test_case_mix():
    test = load_cases("data/test.json")
    assert len(test) == 45
    assert len(load_cases("data/dev.json")) >= 30
