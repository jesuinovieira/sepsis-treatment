"""The event clock: one row per clinician decision, with the chart features the
clinician itself uses, the action it took and its exact probability."""

import numpy as np
import pytest

from sepsis.sim import events, model, sim

F = {name: k for k, name in enumerate(events.FEATURES)}


class Spy(sim.Clinician):
    """The clinician, noting what it knew at each decision."""

    def reset(self, n, rng):
        super().reset(n, rng)
        self.seen = []

    def act(self, tick, log, charted):
        self.tick = tick
        return super().act(tick, log, charted)

    def _action_dist(self, i, m, can_bolus, fluid_ok):
        self.seen.append((i, self.tick, can_bolus, fluid_ok, self.last_response[i]))
        return super()._action_dist(i, m, can_bolus, fluid_ok)


@pytest.fixture(scope="module")
def chart():
    spy = Spy(eps=0.2)
    log = sim.simulate(model.sample_patients(60, seed=1), spy, hours=24, seed=2)
    return spy, log


def test_chart_features_are_what_the_clinician_used(chart):
    spy, log = chart
    tracker = events.ChartTracker(log.n)
    states = [events.features_at(log, j, tracker) for j in range(log.ticks)]
    assert len(spy.seen) > 1000 and any(not can for _, _, can, _, _ in spy.seen)
    for i, tick, can_bolus, fluid_ok, response in spy.seen:
        s = states[tick][i]
        assert can_bolus == (s[F["bolus_running"]] == 0)
        cap = events.RESPONSE_CAP
        assert s[F["last_response"]] == pytest.approx(np.clip(response, -cap, cap))
        fits = s[F["boluses_3h"]] < spy.bolus_limit[i]
        assert fluid_ok == (can_bolus and s[F["last_response"]] >= 3.0 and fits)


def test_a_row_per_decision_with_its_exact_probability(chart):
    spy, log = chart
    coder = events.EventCoder.fit(log)
    t = events.transitions(log, coder)
    assert t["A"].size == len(spy.seen) == coder.counts.sum()
    assert np.isfinite(t["act_prob"]).all()  # the clinician decided exactly there
    assert np.isnan(log.act_prob).sum() == log.act_prob.size - t["A"].size
    assert (
        t["tick"][~t["done"]] < t["tick"][1:][~t["done"][:-1]]
    ).all()  # in time order
    assert (
        t["done"].sum() == log.n
        and (t["tick"][np.append(True, t["done"][:-1])] == 0).all()
    )
    assert t["S"].shape == t["S2"].shape == (t["A"].size, len(events.FEATURES))
    assert (t["S2"][:-1][~t["done"][:-1]] == t["S"][1:][~t["done"][:-1]]).all()
    # the rewards of a stay add up to minus the damage that sets mortality
    total = np.zeros(log.n)
    np.add.at(total, t["patient"], t["R"])
    assert total == pytest.approx(
        -10.0 * (log.final_damage - log.damage[:, 0]), abs=1e-3
    )


def test_actions_read_back_as_what_the_clinician_did(chart):
    _, log = chart
    coder = events.EventCoder.fit(log)
    t = events.transitions(log, coder)
    bolus, dv = coder.change(t["A"])
    i, j = t["patient"], t["tick"]
    before = np.where(j > 0, log.vaso_rate[i, np.maximum(j - 1, 0)], 0.0)
    assert log.vaso_rate[i, j] == pytest.approx(before + dv * sim.VASO_STEP, abs=1e-6)
    assert bolus.sum() > 0 and (t["S"][bolus, F["bolus_running"]] == 0).all()
    # a bolus is fluid from this tick on, started from none or right after another
    assert (log.fluid_rate[i[bolus], j[bolus]] > 0).all()
    # between decisions nothing changes: every dose change is a row
    steps = np.diff(log.vaso_rate, axis=1, prepend=0.0) != 0
    assert not (steps & ~events.decisions(log)).any()


def test_a_deployed_event_policy_writes_the_actions_it_chose():
    from sepsis.policies import event

    coder = events.EventCoder(np.ones((2, len(events.DV)), int))
    chosen = []

    def choose(features):  # a random action at every reading
        a = np.random.default_rng(len(chosen)).integers(
            coder.n_actions, size=len(features)
        )
        chosen.append(a)
        return a

    policy = event.EventPolicy(choose, coder)
    log = sim.simulate(model.sample_patients(30, seed=4), policy, hours=12, seed=5)
    t = events.transitions(log, coder)
    asked = np.concatenate(chosen)  # tick by tick; the table is patient by patient
    order = np.lexsort((t["patient"], t["tick"]))
    bolus, dv = coder.change(asked)
    got_bolus, got_dv = coder.change(t["A"][order])
    S = t["S"][order]
    # a bolus starts unless one is running; the rate moves unless it is at a limit
    assert (got_bolus == (bolus & (S[:, F["bolus_running"]] == 0))).all()
    steps = np.rint(S[:, F["vaso_rate"]] / sim.VASO_STEP)
    top = round(sim.VASO_MAX / sim.VASO_STEP)
    assert (got_dv == np.clip(np.clip(steps + dv, 0, top) - steps, -1, 3)).all()
    assert got_bolus.any() and (got_dv != 0).any()


def test_level_coding_gives_the_same_rows_with_the_rate_as_a_level(chart):
    _, log = chart
    by_change = events.transitions(log, events.EventCoder.fit(log))
    coder = events.EventLevelCoder.fit(log)
    t = events.transitions(log, coder)
    assert "act_prob" not in t  # several decisions share a level: no exact probability
    assert (t["tick"] == by_change["tick"]).all() and (t["S"] == by_change["S"]).all()
    assert t["A"].max() < coder.n_actions and coder.counts.sum() == t["A"].size
    bolus, level = coder.decode(t["A"])
    assert (bolus == events.EventCoder.fit(log).decode(by_change["A"])[0]).all()
    # the level is that of the rate set at the decision, which runs until the next
    assert (level == coder.levels(t["S2"][:, F["vaso_rate"]])).all()
    assert (np.bincount(level, minlength=4) > 0).all()
    # each level is deployed as a rate inside it
    assert (coder.levels(coder.vaso_steps * sim.VASO_STEP) == np.arange(4)).all()


def test_a_deployed_level_policy_writes_the_levels_it_chose(chart):
    from sepsis.policies import event

    coder = events.EventLevelCoder.fit(chart[1])
    chosen = []

    def choose(features):  # a random action at every reading
        a = np.random.default_rng(len(chosen)).integers(
            coder.n_actions, size=len(features)
        )
        chosen.append(a)
        return a

    policy = event.EventPolicy(choose, coder)
    log = sim.simulate(model.sample_patients(30, seed=4), policy, hours=12, seed=5)
    t = events.transitions(log, coder)
    asked = np.concatenate(chosen)  # tick by tick; the table is patient by patient
    order = np.lexsort((t["patient"], t["tick"]))
    bolus, level = coder.decode(asked)
    got_bolus, got_level = coder.decode(t["A"][order])
    running = t["S"][order][:, F["bolus_running"]] > 0
    assert (got_bolus == (bolus & ~running)).all() and got_bolus.any()
    assert (got_level == level).all() and len(set(level)) == 4
