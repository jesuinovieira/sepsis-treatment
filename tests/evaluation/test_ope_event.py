"""Event-clock estimators through the harness on tiny data."""

import numpy as np
import pytest

from sepsis.evaluation import harness, ope, ope_event, results

DATA = {
    "train": 60,
    "ope": 30,
    "test": 20,
    "clinician_eps": 0.2,
    "episode_hours": 12,
    "follow_up_hours": 6,
}


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SEPSIS_SIM_CACHE", str(tmp_path / "cache"))
    ope._cache.clear()


def test_event_estimators_through_the_harness(tmp_path):
    cfg = {
        "data": DATA,
        "seeds": [0],
        "plugins": ["sepsis.evaluation.ope", "sepsis.evaluation.ope_event"],
        "policies": [
            {"policy": "clinician", "name": "clinician"},
            {"policy": "bc", "hours": 2, "align": "before", "sample": True, "name": "window copy"},
            {"policy": "bc_event", "sample": True, "name": "event copy"},
            {"policy": "bc_event", "name": "event greedy"},
            {"policy": "bc_event", "sample": True, "extra": False, "name": "event copy 7"},
            {"policy": "fqi_event", "name": "event fqi"},
            {"policy": "fqi_event", "support": None, "extra": False, "name": "event fqi free"},
        ],
        "estimators": [
            {"estimator": "wis"},
            {"estimator": "fqe"},
            {"estimator": "wis_event"},
            {"estimator": "wis_event", "behaviour": "exact"},
            {"estimator": "wis_event", "soften": 0.99},
            {"estimator": "wis_event", "behaviour": "exact", "soften": 0.99},
            {"estimator": "fqe_event"},
        ],
    }  # fmt: skip
    out = harness.run(cfg, "test", tmp_path / "run")
    df = results.load([out]).set_index("policy")
    window = ["wis", "fqe"]
    event = ["wis_event", "wis_event_exact", "wis_event_soft", "wis_event_exact_soft", "fqe_event"]  # fmt: skip
    # each kind of policy is scored on its own table only
    assert df.loc[["clinician", "window copy"], event].isna().all().all()
    assert (
        df.loc[["event copy", "event greedy", "event copy 7"], window]
        .isna()
        .all()
        .all()
    )
    assert np.isfinite(df.loc["window copy", "fqe"])
    for name in ("event copy", "event copy 7"):
        row = df.loc[name]
        for col in ("wis_event", "wis_event_exact"):
            assert 0 < row[f"{col}_matched"] <= DATA["ope"]
            assert 0.0 <= row[col] <= 1.0 and row[f"{col}_ess"] >= 1.0
            assert row[f"{col}_soft"] == row[col]  # its own probabilities: no softening
        assert -0.5 < row["fqe_event"] < 1.5 and row["fqe_event_sweeps"] > 0
    # softened, a deterministic policy gives every stay some weight
    greedy = df.loc["event greedy"]
    assert (
        greedy["wis_event_soft_matched"]
        == greedy["wis_event_exact_soft_matched"]
        == DATA["ope"]
    )
    assert 0.0 <= greedy["wis_event_exact_soft"] <= 1.0 and np.isfinite(
        greedy["fqe_event"]
    )
    # a learner on the same clock: deterministic, scored like the greedy clone
    for name in ("event fqi", "event fqi free"):
        row = df.loc[name]
        assert 0.0 <= row["mortality"] <= 1.0 and np.isnan(row["fqe"])
        assert row["wis_event_soft_matched"] == DATA["ope"] and np.isfinite(
            row["fqe_event"]
        )
        assert 0.0 <= row["wis_event_agree"] <= 1.0
    saved = {p.name for p in (out / "answers").glob("*-event.npz")}
    names = ("copy-7", "copy", "fqi-free", "fqi", "greedy")
    assert saved == {f"seed0-event-{k}-event.npz" for k in names}


def test_event_table_has_a_stays_decisions_together_and_fqe_recovers_the_logged_value():
    data = harness.load_data(0, DATA)
    b, act_prob = ope_event.bin_logs(data.ope_logs)
    assert act_prob.shape == b.A.shape and ((act_prob > 0) & (act_prob <= 1)).all()
    assert (np.diff(b.patient) >= 0).all() and b.done.sum() == b.n
    # The clinician's own next action plugged in: the value at admission is the logged
    # mortality, on a table whose stays differ in length
    fields = {k: getattr(b, k) for k in ope.Binned.__dataclass_fields__}
    t = ope.Table(**fields, pi=b.A, pi2=np.append(b.A[1:], 0))
    value, sweeps = ope.fqe(t, seed=0)
    assert sweeps >= np.bincount(b.patient).max()
    assert abs(value - b.mortality.mean()) < 0.05


def test_the_ablation_cells_through_the_harness(tmp_path):
    cfg = {
        "data": DATA,
        "seeds": [0],
        "plugins": [
            "sepsis.evaluation.ope",
            "sepsis.evaluation.ope_event",
            "sepsis.policies.change",
        ],
        "policies": [
            {"policy": "fqi_change", "hours": 2, "name": "window change"},
            {"policy": "fqi_event", "action": "level", "extra": False, "name": "event level"},
            {"policy": "fqi_event", "extra": False, "name": "event change"},
        ],
        "estimators": [
            {"estimator": "wis", "soften": 0.99},
            {"estimator": "fqe"},
            {"estimator": "wis_event", "soften": 0.99},
            {"estimator": "wis_event", "behaviour": "exact", "soften": 0.99},
            {"estimator": "fqe_event"},
        ],
    }  # fmt: skip
    out = harness.run(cfg, "test", tmp_path / "run")
    df = results.load([out]).set_index("policy")
    assert ((df["mortality"] >= 0) & (df["mortality"] <= 1)).all()
    # the window learner on changes is a grid policy: scored on the window table
    row = df.loc["window change"]
    assert np.isfinite(row["fqe"]) and row["wis_soft_matched"] == DATA["ope"]
    assert np.isnan(row["fqe_event"])
    # on levels, an event-clock policy is scored on the table in its own coding,
    # where the clinician's exact probabilities do not apply
    level, by_change = df.loc["event level"], df.loc["event change"]
    for row in (level, by_change):
        assert np.isfinite(row["fqe_event"]) and np.isnan(row["fqe"])
        assert row["wis_event_soft_matched"] == DATA["ope"]
    assert np.isnan(level["wis_event_exact_soft"])
    assert 0.0 <= by_change["wis_event_exact_soft"] <= 1.0
