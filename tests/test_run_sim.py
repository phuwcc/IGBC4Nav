import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_run_sim_dry_run(tmp_path):
    subprocess.run(
        [sys.executable, "-m", "experiments.run_sim", "--dry-run", "--out", str(tmp_path)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    df = pd.read_csv(tmp_path / "runs_sim_dryrun.csv")
    assert len(df) == 10
    assert df.label.str.startswith("simulation").all()
    assert set(df.nav_status) <= {"succeeded", "not_sent"}
