"""The extra policies in the harness: CQL, behaviour cloning (greedy and sampled) and the
clinician on a window grid. Small synthetic runs only."""

import numpy as np
import pytest

from sepsis.evaluation import harness, results
from sepsis.policies import bc
from sepsis.policies.clinician import WindowClinician
from sepsis.sim import binning, model, sim

DATA = {
    "train": 60,
    "ope": 10,
    "test": 20,
    "clinician_eps": 0.2,
    "episode_hours": 6,
    "follow_up_hours": 6,
}


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SEPSIS_SIM_CACHE", str(tmp_path / "cache"))


def test_policies_run_by_name_with_readable_labels(tmp_path):
    pytest.importorskip("torch")
    cfg = {
        "data": DATA,
        "seeds": [0],
        "policies": [
            {"policy": "cql", "hours": 1, "align": "before", "steps": 20},
            {"policy": "bc", "hours": 1},
            {"policy": "bc", "hours": 1, "sample": True},
            {"policy": "clinician_window", "hours": 2},
            {"policy": "clinician_window", "hours": None},
        ],
    }
    df = results.load([harness.run(cfg, "test", tmp_path / "run")])
    assert list(df["policy"]) == [
        "CQL 1 h bins, align=before, steps=20",
        "BC 1 h bins, align=same",
        "BC 1 h bins, align=same, sampled",
        "clinician every 2 h",
        "clinician every reading",
    ]
    assert df["mortality"].between(0, 1).all()
    assert df.loc[df["kind"] == "cql", "td_loss"].notna().all()


def test_window_clinician_at_every_reading_is_the_clinician():
    patients = model.sample_patients(20, seed=0)
    a = sim.simulate(patients, sim.Clinician(eps=0.0), seed=1, hours=6, follow_up=6)
    b = sim.simulate(patients, WindowClinician(None), seed=1, hours=6, follow_up=6)
    np.testing.assert_array_equal(a.vaso_rate, b.vaso_rate)
    np.testing.assert_array_equal(a.final_damage, b.final_damage)


def test_window_clinician_decides_once_per_window_in_bigger_steps():
    patients = model.sample_patients(50, seed=0)
    hours = 2.0
    log = sim.simulate(patients, WindowClinician(hours), seed=1, hours=6, follow_up=0)
    window = int(round(hours / model.TICK))
    changes = np.diff(log.vaso_rate, axis=1) != 0
    for k in range(log.vaso_rate.shape[1] // window):  # at most one change per window
        assert changes[:, k * window : (k + 1) * window].sum(axis=1).max() <= 1
    steps = np.abs(np.diff(log.vaso_rate, axis=1))[changes]
    assert (steps >= hours * sim.VASO_STEP - 1e-6).all()


def test_cloned_probabilities_are_distributions_over_allowed_actions():
    data = harness.load_data(0, DATA)
    window = int(round(1 / model.TICK))
    coder = binning.ActionCoder.fit(data.logs, window)
    table = binning.transitions(data.logs, window, "same", coder)
    P = bc.fit(table, coder)(table["S"])
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    rare = coder.counts.ravel() < bc.MIN_COUNT
    assert (P[:, rare] == 0).all()
