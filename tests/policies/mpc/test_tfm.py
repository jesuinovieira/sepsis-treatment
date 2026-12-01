"""MPC on TFM: the chart's x carries the last lactate result forward, the replayed states
are the simulator's, and the training pairs line up damage with their interval."""

import numpy as np
import pytest

pytest.importorskip("torch")
from sepsis.policies.mpc import tfm as mpc_tfm  # noqa: E402
from sepsis.sim import model, sim  # noqa: E402


def _log(n=4, hours=6.0):
    patients = model.sample_patients(n, seed=0)
    log = sim.simulate(patients, sim.Clinician(), hours=hours, seed=0, follow_up=1.0)
    return patients, log


def test_chart_observations_carry_lactate():
    _, log = _log()
    at, x = mpc_tfm.observations(log, 0, log.ticks, None)
    np.testing.assert_array_equal(x[:, 0], log.map_obs[0, at])
    for j, tick in enumerate(at):
        seen = np.flatnonzero(~np.isnan(log.lact_obs[0, : tick + 1]))
        assert x[j, 1] == log.lact_obs[0, seen[-1]]


def test_replayed_states_match_the_log():
    patients, log = _log()
    states = mpc_tfm.replay_states(patients, log, log.ticks)
    theta = {k: v for k, v in patients["theta"].items()}
    maps = np.array(
        [model.batched_map(states[:, j], theta) for j in range(log.ticks + 1)]
    ).T
    np.testing.assert_allclose(maps, log.map_true, rtol=1e-5)
    np.testing.assert_allclose(states[:, :, 5], log.damage, rtol=1e-5, atol=1e-7)


def test_pairs_carry_their_damage():
    patients, log = _log()
    tr = mpc_tfm.trajectories(log, patients, log.ticks)
    norm = mpc_tfm.Norm.of(tr)
    pairs = mpc_tfm.training_pairs(tr, norm, np.arange(log.n))
    assert pairs["x0"].shape[1] == len(mpc_tfm.FULL_DIMS)
    assert pairs["cond"].shape[1] == 3 + len(model.PARAM_NAMES)  # rates, given, theta
    # the first real pair of patient 0: its first two readings
    d = np.diff(tr.damage[0][:2])[0] / norm.d_scale
    np.testing.assert_allclose(pairs["dmg"][0].item(), d, rtol=1e-5)
    rows = mpc_tfm.terminal_rows(tr, norm, np.arange(log.n))
    y = (log.final_damage - np.array([t[-1] for t in tr.damage])) / norm.d_scale
    np.testing.assert_allclose(rows["y"].numpy(), y, rtol=1e-5)
