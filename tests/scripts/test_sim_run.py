"""`scripts/sim/01_run.py` runs end to end on a tiny run."""

import json
import os
import subprocess
import sys

from sepsis import paths


def test_run_sim_smoke(tmp_path):
    cmd = [sys.executable, "scripts/sim/01_run.py", "--config", "baseline"]
    cmd += [
        "--train",
        "20",
        "--ope",
        "10",
        "--test",
        "10",
        "--out",
        str(tmp_path / "run"),
    ]
    env = {**os.environ, "SEPSIS_SIM_CACHE": str(tmp_path / "cache")}
    subprocess.run(cmd, cwd=paths.REPO_ROOT, check=True, capture_output=True, env=env)
    lines = (tmp_path / "run" / "results.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert [r["policy"] for r in rows][:2] == ["no treatment", "clinician (as logged)"]
    assert len(rows) == 4
    assert all(0.0 <= r["mortality"] <= 1.0 for r in rows)
