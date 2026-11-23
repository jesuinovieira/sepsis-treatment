"""Off-policy estimators: the arithmetic on a table built by hand, the behaviour
classifier on a made-up table, and a run through the harness on tiny data."""

import numpy as np
import pytest

from sepsis.evaluation import harness, ope, results
from sepsis.sim import sim

# Enough rows (patients x windows) for FQI to find actions seen at least 50 times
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


def test_wis_weights_stays_where_the_policy_agrees_at_every_decision():
    # Three stays of two decisions each. Stay 0 agrees twice at probability 1/2 each
    # (weight 4), stay 1 disagrees once (weight 0), stay 2 agrees twice at probability
    # 1 (weight 1).
    patient = np.array([0, 1, 2, 0, 1, 2])
    match = np.array([True, True, True, True, False, True])
    prob = np.array([0.5, 0.5, 1.0, 0.5, 0.5, 1.0])
    outcome = np.array([1.0, 0.0, 0.0])
    out = ope.wis(match.astype(float), prob, patient, outcome)
    assert out["estimate"] == pytest.approx(4 / 5)
    assert out["ess"] == pytest.approx(25 / 17)
    assert out["matched"] == 2


def test_wis_without_any_matching_stay_is_nan():
    out = ope.wis(np.zeros(2), np.ones(2), np.array([0, 1]), np.zeros(2))
    assert np.isnan(out["estimate"]) and out["matched"] == 0


def test_softened_wis_gives_every_stay_some_weight():
    # The same three stays as above, the policy softened to 0.9 on its action and
    # 0.1 on the other: stay 1 now has weight (0.9/0.5)(0.1/0.5) = 0.36, stays 0 and
    # 2 have 0.9^2 x 4 and 0.9^2 x 1 = 3.24 and 0.81
    patient = np.array([0, 1, 2, 0, 1, 2])
    pi_prob = np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.9])
    prob = np.array([0.5, 0.5, 1.0, 0.5, 0.5, 1.0])
    outcome = np.array([1.0, 0.0, 0.0])
    out = ope.wis(pi_prob, prob, patient, outcome)
    assert out["matched"] == 3
    assert out["estimate"] == pytest.approx(3.24 / (3.24 + 0.36 + 0.81))


def test_behaviour_classifier_sharp_commits_and_smooth_hedges():
    # An action that follows from the state exactly: a sharp classifier should give
    # it most of the probability; FQI's smooth recipe hedges, which is the point of
    # recording both
    rng = np.random.default_rng(0)
    S = rng.normal(size=(3000, 3))
    A = (S[:, 0] > 0).astype(int) * 2  # actions 0 and 2 only; 1 never happens
    patient = np.arange(3000) % 100
    rows = np.arange(3000)
    sharp = ope.behaviour_prob(S, A, patient, n_actions=3, seed=0, recipe="sharp")
    smooth = ope.behaviour_prob(S, A, patient, n_actions=3, seed=0, recipe="smooth")
    for P in (sharp, smooth):
        assert P.shape == (3000, 3) and (P > 0.0).all() and (P <= 1.0).all()
        assert P.sum(axis=1) == pytest.approx(np.ones(3000), abs=1e-5)
    assert sharp[rows, A].mean() > 0.8 > smooth[rows, A].mean()


def test_behaviour_floor_keeps_every_action_possible_and_rows_normalised():
    # A classifier's zero is an estimation error: the floor gives the unseen action a
    # small probability, and the row still sums to one
    rng = np.random.default_rng(1)
    S = rng.normal(size=(600, 2))
    A = (S[:, 0] > 0).astype(int) * 2  # action 1 never happens
    patient = np.arange(600) % 30
    P = ope.behaviour_prob(S, A, patient, n_actions=3, seed=0)
    assert P[:, 1].min() > 0.5 * ope.MIN_PROB and P[:, 1].max() < 2 * ope.MIN_PROB
    assert P.sum(axis=1) == pytest.approx(np.ones(600), abs=1e-6)
    lower = ope.behaviour_prob(S, A, patient, n_actions=3, seed=0, floor=1e-6)
    assert lower[:, 1].max() < P[:, 1].min()


def test_softening_and_floor_settings_are_named():
    assert ope._soft_flag(0.99) == "soft" and ope._soft_flag(0.9) == "soft90"
    assert ope._column("wis", "policy", soft90=True) == "wis_soft90"
    assert (
        ope._column("wis", "before", **{"floor1e-06": True}) == "wis_before_floor1e-06"
    )
    assert ope._column("fqe", "policy", knn=True) == "fqe_knn"


def test_scoring_the_same_rows_inflates_the_logged_action():
    rng = np.random.default_rng(1)
    S = rng.normal(size=(600, 3))
    A = rng.integers(0, 3, 600)  # pure noise: nothing to learn
    patient = np.arange(600) % 50
    rows = np.arange(600)
    fair = ope.behaviour_prob(S, A, patient, 3, seed=0, cross_fit=True)[rows, A]
    same = ope.behaviour_prob(S, A, patient, 3, seed=0, cross_fit=False)[rows, A]
    assert same.mean() > fair.mean()


def test_estimators_through_the_harness(tmp_path):
    cfg = {
        "data": DATA,
        "seeds": [0],
        "plugins": ["sepsis.evaluation.ope"],
        "policies": [
            {"policy": "clinician", "name": "clinician"},
            {"policy": "fqi", "hours": 2, "align": "same", "support": None},
        ],
        "estimators": [
            {"estimator": "logged"},
            {"estimator": "wis"},
            {"estimator": "wis", "recipe": "smooth"},
            {"estimator": "wis", "cross_fit": False},
            {"estimator": "wis", "align": "before"},
            {"estimator": "wis", "soften": 0.99},
            {"estimator": "fqe"},
            {"estimator": "fqe", "align": "before"},
        ],
    }
    out = harness.run(cfg, "test", tmp_path / "run")
    df = results.load([out]).set_index("policy")
    estimates = ["wis", "wis_smooth", "wis_nocf", "wis_before", "wis_soft", "fqe"]
    assert df["logged"].between(0, 1).all()
    # The policy's answers are saved per alignment, and rebuild the table it was scored on
    fqi = next(p for p in df.index if p != "clinician")
    saved = sorted(p.name for p in (out / "answers").glob("*.npz"))
    assert saved == [f"seed0-{harness._slug(fqi)}-{a}.npz" for a in ("before", "same")]
    t = ope.load_answers(out, harness.load_data(0, DATA), fqi, "same")
    assert t.pi.shape == t.A.shape and t.P is None
    assert float((t.pi == t.A).mean()) == pytest.approx(df.loc[fqi, "wis_agree"])
    # The scripted clinician is not a grid policy: nothing to estimate
    assert df.loc["clinician", estimates].isna().all()
    fqi = df.loc[df["kind"] == "fqi"].iloc[0]
    for col in ("wis", "wis_smooth", "wis_nocf", "wis_before"):
        assert fqi[f"{col}_matched"] >= 0 and 0.0 <= fqi[f"{col}_agree"] <= 1.0
        assert np.isnan(fqi[col]) or 0.0 <= fqi[col] <= 1.0
    # Softened, every held-out stay carries weight and there is always an estimate
    assert fqi["wis_soft_matched"] == DATA["ope"] and 0.0 <= fqi["wis_soft"] <= 1.0
    assert np.isfinite(fqi["fqe"]) and np.isfinite(fqi["fqe_before"])
    assert -0.5 < fqi["fqe"] < 1.5
    assert 0.0 < fqi["fqe_support"] <= 1.0
    # One binned table per alignment, shared by every estimator entry
    tables = [k for k in ope._cache if k[1] == "table"]
    assert len(tables) == 2


class _Lottery:
    """A stochastic grid policy that ignores the chart: a fixed lottery over the
    actions, so its probability of the logged action is known and never zero."""

    def __init__(self, coder, window, rng):
        self.coder, self.window = coder, window
        self.p = rng.dirichlet(np.ones(coder.n_actions))
        self.rng = rng

    def reset(self, n, rng):
        self.inner = sim.GridPolicy(self.choose, self.window)
        self.inner.reset(n, rng)

    def act(self, tick, log, charted):
        return self.inner.act(tick, log, charted)

    def choose(self, features):
        return self.coder.dose(
            self.rng.choice(self.p.size, features.shape[0], p=self.p)
        )

    def action_probs(self, features):
        return np.tile(self.p, (features.shape[0], 1))


def test_a_stochastic_policy_keeps_every_stay_and_averages_q(tmp_path):
    from sepsis.sim import binning, model

    @harness.register("lottery")
    def lottery(data, seed, hours=2.0):
        window = int(round(hours / model.TICK))
        coder = binning.ActionCoder.fit(data.logs, window)
        return _Lottery(coder, window, np.random.default_rng(seed))

    cfg = {
        "data": DATA,
        "seeds": [0],
        "plugins": ["sepsis.evaluation.ope"],
        "policies": [{"policy": "lottery", "hours": 2}],
        "estimators": [
            {"estimator": "wis"},
            {"estimator": "wis", "soften": 0.99},
            {"estimator": "fqe"},
        ],
    }
    df = results.load([harness.run(cfg, "test", tmp_path / "run")]).iloc[0]
    # Known, nonzero probability of every logged action: no stay drops out, and
    # softening is ignored for a policy with its own probabilities
    assert df["wis_matched"] == DATA["ope"] and df["wis_ess"] > 1.0
    assert 0.0 <= df["wis"] <= 1.0 and df["wis_soft"] == df["wis"]
    assert np.isfinite(df["fqe"]) and 0.0 < df["fqe_support"] <= 1.0


def test_fqe_on_the_clinicians_own_actions_recovers_the_logged_mortality():
    # The policy evaluated is the one that produced the stays, so the value at
    # admission must be the logged mortality. One sweep per window is not enough for
    # it to arrive (regression smoothing attenuates it); the stopping rule runs on
    from sepsis.sim import model

    data = harness.load_data(0, DATA)
    window = int(round(2 / model.TICK))
    b = ope.bin_logs(data.ope_logs, window, "before")
    fields = {k: getattr(b, k) for k in ope.Binned.__dataclass_fields__}
    pi2 = np.concatenate([b.A[b.n :], b.A[-b.n :]])  # the next window's row is i + n
    t = ope.Table(**fields, pi=b.A, pi2=pi2)
    horizon = b.A.size // b.n
    value, sweeps = ope.fqe(t, seed=0)
    short, _ = ope.fqe(t, seed=0, iterations=horizon)
    assert horizon < sweeps <= ope.FQE_MAX_SWEEPS * horizon
    assert abs(value - b.mortality.mean()) < 0.05
    assert abs(value - b.mortality.mean()) < abs(short - b.mortality.mean())
