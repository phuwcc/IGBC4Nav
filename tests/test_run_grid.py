import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from experiments.run_grid import verify_frozen

ROOT = Path(__file__).resolve().parent.parent


def test_refuses_without_frozen(tmp_path):
    with pytest.raises(SystemExit):
        verify_frozen(tmp_path / "missing.yaml", "test")


def test_refuses_on_hash_mismatch(tmp_path):
    fz = yaml.safe_load((ROOT / "data/frozen_params.yaml").read_text())
    fz["dev_results_sha256"] = "0" * 64
    p = tmp_path / "f.yaml"
    p.write_text(yaml.safe_dump(fz))
    with pytest.raises(SystemExit):
        verify_frozen(p, "test")


def test_accepts_current_frozen():
    assert "policy" in verify_frozen(ROOT / "data/frozen_params.yaml", "test")


def test_same_seed_byte_identical(tmp_path):
    outs = []
    for w, rid in ((1, "scratch_det1"), (3, "scratch_det2")):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.run_grid",
                "--split",
                "dev",
                "--seeds",
                "1",
                "--workers",
                str(w),
                "--run-id",
                rid,
                "--no-sweep",
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        outs.append((ROOT / "results" / rid / "runs.csv").read_bytes())
    for rid in ("scratch_det1", "scratch_det2"):
        for f in (ROOT / "results" / rid).iterdir():
            f.unlink()
        (ROOT / "results" / rid).rmdir()
    assert outs[0] == outs[1]
