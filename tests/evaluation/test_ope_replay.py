"""Replaying a policy that reads the whole chart on the held-out logs: the fluid still
running at a decision, the table rows the answers land in, the guard for a policy
asked the wrong way, and MPC through the harness on tiny data."""

import dataclasses

import numpy as np
import pytest

from sepsis.evaluation import harness, ope, ope_replay, results
from sepsis.policies.mpc import planner
from sepsis.policies.mpc.replan import Replanner
from sepsis.sim import binning, sim
from sepsis.sim.model import BOLUS_TICKS, BOLUS_VOLUME, TICK

DATA = {
    "train": 40,
    "ope": 12,
    "test": 6,
    "clinician_eps": 0.2,
    "episode_hours": 6,
    "follow_up_hours": 3,
}
WINDOW = int(round(1 / TICK))  # MPC decides every hour
FAST = {"steps": 20, "sweeps": 1}  # short searches: the plans need not be good here


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SEPSIS_SIM_CACHE", str(tmp_path / "cache"))
    ope._cache.clear()


def test_running_bolus_is_what_is_left_of_the_bolus_under_way():
    rate = np.zeros((4, 24), np.float32)
    rate[0, 10:16] = 1.0  # started 2 ticks before the decision: 4 ticks left
    rate[1, 6:12] = 1.0  # ended exactly at the decision: nothing left
    rate[2, 1:13] = 1.0  # two back-to-back, the second started 5 ticks before: 1 left
    left = ope_replay.running_bolus(rate, 12)
    per_tick = BOLUS_VOLUME / BOLUS_TICKS
    np.testing.assert_allclose(left, np.array([4, 0, 1, 0]) * per_tick)
    assert (ope_replay.running_bolus(rate, 0) == 0).all()
    # Only the rates before the decision are read
    rate[:, 12:] = 9.0
    np.testing.assert_allclose(ope_replay.running_bolus(rate, 12), left)


def test_every_menu_dose_encodes_back_to_its_own_action():
    data = harness.load_data(0, DATA)
    menu = planner.Menu.from_logs(data.logs)
    coder = binning.ActionCoder.fit(data.ope_logs, WINDOW)
    back = coder.encode(*binning.ActionCoder.levels(menu.fluid, menu.vaso))
    np.testing.assert_array_equal(back, np.arange(len(menu)))


@harness.register("_copy_last_window")
def _copy_last_window(data, seed):
    """A policy that reads the chart: it repeats the treatment the chart shows in the
    window before the decision (nothing at admission)."""

    def decide(tick, log, queue):
        seen.append((tick, queue.copy()))
        if tick == 0:
            zero = np.zeros(log.n, np.float32)
            return zero, zero
        cut = dataclasses.replace(
            log, fluid_rate=log.fluid_rate[:, :tick], vaso_rate=log.vaso_rate[:, :tick]
        )
        f, v = binning.ActionCoder.window_treatment(cut, WINDOW)
        return f[:, -1], v[:, -1]

    seen = []
    controller = Replanner(decide, WINDOW)
    controller.seen = seen
    return controller


def test_answers_land_in_the_rows_of_their_patient_and_window(monkeypatch):
    monkeypatch.setitem(
        ope.OWN_ANSWERS, "_copy_last_window", ope.OWN_ANSWERS["mpc_fit"]
    )
    data = harness.load_data(0, DATA)
    controller = _copy_last_window(data, 0)
    controller.entry = {"policy": "_copy_last_window"}
    t = ope._table(controller, data, "before")
    n, k = data.ope_logs.n, data.ope_logs.ticks // WINDOW
    A, pi, pi2 = (x.reshape(k, n) for x in (t.A, t.pi, t.pi2))
    # It answers the clinician's action of the window before, patient by patient
    np.testing.assert_array_equal(pi[1:], A[:-1])
    assert (pi[0] == 0).all()
    # ... and its answer in the next state is its answer at the next decision
    np.testing.assert_array_equal(pi2[:-1], pi[1:])
    assert ope.lag_agreement(t)["agree_prev"] == pytest.approx(1.0)
    # The same answers serve the other alignment, without a second replay
    same = ope._table(controller, data, "same")
    np.testing.assert_array_equal(same.pi, t.pi)
    assert not np.array_equal(same.S, t.S)
    assert len([key for key in ope._cache if key[1] == "own"]) == 1


def test_a_chart_policy_asked_state_by_state_is_refused():
    data = harness.load_data(0, DATA)
    controller = _copy_last_window(data, 0)  # no entry: not registered for a replay
    # As a run on the test patients leaves it: one answer per patient, not per row
    controller.reset(data.ope_logs.n, np.random.default_rng(0))
    controller._now = (0, data.ope_logs)
    with pytest.raises(AssertionError, match="register_answers"):
        ope._table(controller, data, "before")


def test_the_replay_never_reads_past_the_decision():
    data = harness.load_data(0, DATA)
    coder = binning.ActionCoder.fit(data.ope_logs, WINDOW)
    entry = {"policy": "mpc_fit", "fit_steps": 5} | FAST

    def replayed(d):
        controller = sim.GridPolicy(lambda f: None, WINDOW)
        controller.entry = entry
        return ope_replay.replay(controller, d, coder)

    whole = replayed(data)
    assert whole.shape == (data.ope_logs.ticks // WINDOW, data.ope_logs.n)
    # Scramble the chart from hour 3 on: the first three decisions cannot change
    log, cut = data.ope_logs, 3 * WINDOW
    rng = np.random.default_rng(0)
    later = {
        "fluid_rate": log.fluid_rate.copy(),
        "vaso_rate": log.vaso_rate.copy(),
        "map_obs": log.map_obs.copy(),
        "lact_obs": log.lact_obs.copy(),
    }
    later["fluid_rate"][:, cut:] = 0.0
    later["vaso_rate"][:, cut:] = rng.uniform(0, 0.4, later["vaso_rate"][:, cut:].shape)
    later["map_obs"][:, cut + 1 :] += 20.0
    later["lact_obs"][:, cut + 1 :] += 2.0
    scrambled = dataclasses.replace(data, ope_logs=dataclasses.replace(log, **later))
    np.testing.assert_array_equal(replayed(scrambled)[:3], whole[:3])


def test_mpc_estimates_through_the_harness(tmp_path):
    cfg = {
        "data": DATA,
        "seeds": [0],
        "plugins": [
            "sepsis.policies.mpc",
            "sepsis.evaluation.ope",
            "sepsis.evaluation.ope_replay",
        ],
        "policies": [
            {"policy": "mpc_oracle", "hours": 1} | FAST,
            {"policy": "mpc_fit", "hours": 1, "fit_steps": 5} | FAST,
        ],
        "estimators": ESTIMATORS,
    }
    _check(harness.run(cfg, "test", tmp_path / "run"), 2)


def test_mpc_on_a_learned_model_through_the_harness(tmp_path):
    pytest.importorskip("torch")
    tfm = {"policy": "mpc_tfm", "state": "chart", "epochs": 2} | FAST
    cfg = {
        "data": DATA,
        "seeds": [0],
        "plugins": [
            "sepsis.policies.mpc",
            "sepsis.policies.mpc.tfm",
            "sepsis.evaluation.ope",
            "sepsis.evaluation.ope_replay",
        ],
        "policies": [tfm, tfm | {"support": True}],
        "estimators": ESTIMATORS,
    }
    _check(harness.run(cfg, "test", tmp_path / "run"), 2)


# The policy's own alignment is previous states for a replayed policy
ESTIMATORS = [
    {"estimator": "wis"},
    {"estimator": "wis", "align": "before"},
    {"estimator": "wis", "soften": 0.99},
    {"estimator": "fqe"},
]


def _check(out, policies):
    df = results.load([out])
    assert len(df) == policies
    assert df["mortality"].between(0, 1).all()  # the truth, as before
    assert df["wis_agree"].between(0, 1).all()
    assert (df["wis_agree"] == df["wis_before_agree"]).all()
    assert (df["wis_soft_matched"] == DATA["ope"]).all()
    assert df["wis_soft"].between(0, 1).all()
    assert np.isfinite(df["fqe"]).all()
    # Answers are saved in the format the rescoring scripts read, once per policy
    data = harness.load_data(0, DATA)
    assert len(list((out / "answers").glob("*.npz"))) == policies
    for name in df["policy"]:
        t = ope.load_answers(out, data, name, "before")
        assert t.pi.shape == t.A.shape == t.pi2.shape
        assert t.pi.max() < t.coder.n_actions
