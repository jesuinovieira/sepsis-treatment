"""The simulator runs end to end; fluid is conserved and its harm settles; fluid levels
count boluses where they start; rewards add up to the damage that sets mortality."""

import copy
import json
import os
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import yaml

from sepsis import paths
from sepsis.sim import model, sim
from sepsis.sim.binning import ActionCoder, transitions
from sepsis.sim.model import BOLUS_VOLUME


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


def _log_with_fluid(fluid_rate: np.ndarray) -> sim.Log:
    n, ticks = fluid_rate.shape
    obs = np.zeros((n, ticks + 1), np.float32)
    return sim.Log(obs, obs, fluid_rate, np.zeros_like(fluid_rate), obs, obs, obs[:, 0])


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


def test_fluid_is_conserved_and_urine_needs_excess_and_pressure():
    rng = np.random.default_rng(0)
    theta = {
        k: jnp.asarray(v[0])
        for k, v in model.sample_patients(1, seed=0)["theta"].items()
    }
    for _ in range(20):
        x = jnp.array(
            [
                rng.uniform(-2, 2),
                rng.uniform(0, 3),
                rng.uniform(0, 1),
                rng.uniform(0, 1),
                2.0,
                0.0,
            ]
        )
        u = jnp.array([rng.uniform(0, 1), rng.uniform(0, 1)])
        dx = model.dynamics(x, u, 5.0, theta)
        urine = model.urine_output(x[0], model.mean_arterial_pressure(x, theta))
        assert np.isclose(dx[0] + dx[1], u[0] - urine, atol=1e-5)  # V + E: in minus out

    def urine(volume: float, pressure: float) -> float:
        return float(model.urine_output(jnp.asarray(volume), jnp.asarray(pressure)))

    assert urine(-0.5, 80.0) < 1e-3  # nothing to remove below normal volume
    assert urine(1.0, 50.0) < urine(1.0, 80.0) / 10  # little when the pressure is low


def test_damage_levels_off_during_the_follow_up():
    patients = model.sample_patients(20, seed=1)
    mortality = [
        model.mortality(
            sim.simulate(patients, sim.Clinician(eps=0.2), 24, 2, f).final_damage
        ).mean()
        for f in (120.0, 168.0)
    ]
    assert mortality[1] - mortality[0] < 0.01


def test_rewards_add_up_to_the_damage_that_sets_mortality():
    log = sim.simulate(
        model.sample_patients(10, seed=1), sim.Clinician(eps=0.2), 8, 2, 24.0
    )
    coder = ActionCoder.fit(log, 24)
    data = transitions(log, 24, "before", coder, reward_scale=10.0)
    per_stay = data["R"].reshape(-1, log.n).sum(axis=0)
    assert np.allclose(per_stay, -10.0 * log.final_damage, atol=1e-4)


def test_log_save_and_load(tmp_path):
    log = sim.simulate(model.sample_patients(3, seed=0), sim.NoTreatment(), 2, 0, 1.0)
    log.save(tmp_path / "log.npz", version=np.array("test"))
    back = sim.Log.load(tmp_path / "log.npz")
    for field in (
        "map_obs",
        "lact_obs",
        "fluid_rate",
        "vaso_rate",
        "damage",
        "map_true",
        "final_damage",
    ):
        assert np.array_equal(getattr(log, field), getattr(back, field), equal_nan=True)


def test_every_policy_sees_the_same_reading_errors():
    patients = model.sample_patients(40, seed=3)
    a = sim.simulate(patients, sim.Clinician(eps=0.2), hours=12, seed=9)
    b = sim.simulate(patients, sim.Clinician(eps=0.0), hours=12, seed=9)
    both = ~np.isnan(a.map_obs) & ~np.isnan(b.map_obs)
    assert both.sum() > 100
    errors_a = (a.map_obs - a.map_true)[both]
    errors_b = (b.map_obs - b.map_true)[both]
    np.testing.assert_allclose(errors_a, errors_b, atol=1e-4)


def test_clinician_probabilities_match_its_choices():
    clinician = sim.Clinician(eps=0.2)
    clinician.reset(1, np.random.default_rng(0))
    clinician.target[:], clinician.prompt[:], clinician.bolus_limit[:] = 65.0, 0.7, 2
    clinician.vaso[:], clinician.last_response[:] = 0.1, 5.0
    obs = np.full((1, 2), 50.0, np.float32)  # far below target, fluid still helps
    zeros = np.zeros((1, 1), np.float32)
    log = sim.Log(obs, obs, zeros, zeros, obs * 0, obs * 0, np.zeros(1, np.float32))
    dist = clinician._action_dist(0, 50.0, True, True)
    assert abs(sum(dist.values()) - 1.0) < 1e-9

    counts: dict[tuple[bool, int], int] = {}
    draws = 4000
    for k in range(draws):
        c = copy.deepcopy(clinician)
        c.rng = np.random.default_rng(k)
        _, vaso = c.act(0, log, np.array([True]))
        key = (bool(c.bolus_starts[0]), int(round(vaso[0] / sim.VASO_STEP)))
        assert c.act_prob[0] == np.float32(dist[key])
        counts[key] = counts.get(key, 0) + 1
    for key, p in dist.items():
        assert (
            abs(counts.get(key, 0) / draws - p)
            < 4 * np.sqrt(p * (1 - p) / draws) + 1e-3
        )


def test_logs_record_the_clinician_probabilities():
    log = sim.simulate(
        model.sample_patients(20, seed=4), sim.Clinician(), hours=6, seed=5
    )
    assert log.act_prob is not None
    decided = ~np.isnan(log.act_prob)
    assert decided.sum() > 20
    assert ((log.act_prob[decided] > 0) & (log.act_prob[decided] <= 1)).all()
    assert np.isnan(
        sim.simulate(
            model.sample_patients(5, seed=4), sim.NoTreatment(), hours=2
        ).act_prob
    ).all()
