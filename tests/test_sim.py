"""The simulator loop runs end to end; fluid levels count boluses where they start."""

import json
import subprocess
import sys

import numpy as np

from sepsis import paths
from sepsis.sim import model, sim
from sepsis.sim.binning import ActionCoder
from sepsis.sim.model import BOLUS_VOLUME


def test_run_sim_smoke(tmp_path):
    cmd = [sys.executable, "scripts/run_sim.py", "--config", "baseline"]
    cmd += ["--train", "20", "--test", "10", "--out", str(tmp_path)]
    subprocess.run(cmd, cwd=paths.REPO_ROOT, check=True, capture_output=True)
    rows = json.loads((tmp_path / "results.json").read_text())["rows"]
    assert [r["policy"] for r in rows][:2] == ["no treatment", "clinician (as logged)"]
    assert len(rows) == 4
    assert all(0.0 <= r["mortality"] <= 1.0 for r in rows)


def _log_with_fluid(fluid_rate: np.ndarray) -> sim.Log:
    n, ticks = fluid_rate.shape
    obs = np.zeros((n, ticks + 1), np.float32)
    return sim.Log(obs, obs, fluid_rate, np.zeros_like(fluid_rate), obs, obs)


def test_bolus_starts_match_the_clinician():
    clinician = sim.Clinician(eps=0.2)
    log = sim.simulate(model.sample_patients(30, seed=1), clinician, hours=12, seed=2)
    started, _ = ActionCoder.window_treatment(log, 1)  # litres started per tick
    expected = np.zeros_like(started)
    for i, ticks in enumerate(clinician.bolus_starts):
        expected[i, ticks] = BOLUS_VOLUME
    assert expected.sum() > 0
    assert np.array_equal(started, expected)


def test_a_bolus_has_the_same_level_at_every_bin_size():
    fluid = np.zeros((1, 96), np.float32)
    fluid[0, 45:51] = 1.0  # one bolus from 3:45 to 4:15, across the 1, 2 and 4 h marks
    log = _log_with_fluid(fluid)
    for window in (12, 24, 48):
        levels, _ = ActionCoder.levels(*ActionCoder.window_treatment(log, window))
        assert levels[0].tolist() == [
            int(j == 45 // window) for j in range(96 // window)
        ]


def test_grid_policy_gives_boluses():
    def one_bolus(x):
        return np.full(len(x), BOLUS_VOLUME, np.float32), np.zeros(len(x), np.float32)

    patients = model.sample_patients(2, seed=0)
    log = sim.simulate(patients, sim.GridPolicy(one_bolus, 48), hours=8, seed=0)
    on = log.fluid_rate[0] > 0
    assert on[:6].all() and not on[6:48].any() and on[48:54].all()
