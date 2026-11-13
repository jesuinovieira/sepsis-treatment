"""The simulator loop runs end to end on a few patients."""

import json
import subprocess
import sys

from sepsis import paths


def test_run_sim_smoke(tmp_path):
    cmd = [sys.executable, "scripts/run_sim.py", "--config", "baseline"]
    cmd += ["--train", "20", "--test", "10", "--out", str(tmp_path)]
    subprocess.run(cmd, cwd=paths.REPO_ROOT, check=True, capture_output=True)
    rows = json.loads((tmp_path / "results.json").read_text())["rows"]
    assert [r["policy"] for r in rows][:2] == ["no treatment", "clinician (as logged)"]
    assert len(rows) == 4
    assert all(0.0 <= r["mortality"] <= 1.0 for r in rows)
