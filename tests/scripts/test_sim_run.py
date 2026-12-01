"""`scripts/sim/01_run.py` runs end to end on a tiny run; `--clinician-eps` overrides the
clinician's randomness and is saved with the run."""

import json
import os
import subprocess
import sys

import yaml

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


def test_run_sim_clinician_eps_override(tmp_path):
    """`--clinician-eps` changes the data, is saved with the run, and marks its name."""
    cmd = [sys.executable, "scripts/sim/01_run.py", "--config", "baseline"]
    cmd += ["--train", "20", "--ope", "10", "--test", "10", "--clinician-eps", "0.1"]
    cmd += ["--out", str(tmp_path / "run")]
    env = {**os.environ, "SEPSIS_SIM_CACHE": str(tmp_path / "cache")}
    subprocess.run(cmd, cwd=paths.REPO_ROOT, check=True, capture_output=True, env=env)
    saved = yaml.safe_load((tmp_path / "run" / "config.yaml").read_text())
    assert saved["data"]["clinician_eps"] == 0.1
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert "-baseline-eps10-" in manifest["run"]
    (cache,) = (tmp_path / "cache").iterdir()
    meta = json.loads((cache / "meta.json").read_text())
    assert meta["data"]["clinician_eps"] == 0.1
