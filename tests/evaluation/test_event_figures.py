"""Event-clock figures and tables on synthetic run folders (no runs needed)."""

import json

import numpy as np
import pytest

from sepsis.evaluation import event_figures, harness

CLINICIAN = "clinician (as logged)"
# true mortality of each policy on seed 0; every seed adds 0.01 * seed to all of them,
# so a paired difference is the same on every seed
EVENT = {
    CLINICIAN: 0.42,
    "BC 4 h bins, align=before, sampled": 0.49,
    "FQI 4 h bins, align=before": 0.40,
    "clinician copy, event clock": 0.43,
    "clinician copy, event clock, window features": 0.43,
    "BC, event clock": 0.59,
    "FQI, event clock": 0.21,
    "FQI, event clock, no support constraint": 0.19,
}
EPS20 = {
    CLINICIAN: 0.42,
    "CQL 4 h bins, align=before": 0.36,
    "FQI 1 h bins": 0.44,
    "FQI 1 h bins, align=before": 0.39,
    "BC 1 h bins, align=before, sampled": 0.51,
}
MPC = {
    CLINICIAN: 0.42,
    "mpc oracle, hours=1": 0.15,
    "mpc fit, hours=1": 0.17,
    "mpc tfm, state=chart, support=True": 0.28,
}
# the earlier runs: the level-coded window cells of the ablation, same recipe as the rest
FULL = {"FQI 1 h bins, align=before": 0.44, "FQI 4 h bins, align=before": 0.40}
ABLATION = {
    CLINICIAN: 0.42,
    "FQI 1 h bins, align=before": 0.30,  # tuned in the run: replaced by FULL's
    "FQI 1 h bins, vasopressor as a change": 0.38,
    "FQI 4 h bins, align=before": 0.30,
    "FQI 4 h bins, vasopressor as a change": 0.41,
    "FQI, event clock, vasopressor as a level, window features": 0.33,
    "FQI, event clock, window features": 0.23,
    "FQI, event clock": 0.21,
}


def write_runs(root, name, truths, seeds, noise=0.0):
    """One run folder per seed under `root`, as the harness writes them. An
    event-clock policy gets the event-clock estimates, any other the window ones."""
    rng = np.random.default_rng(0)
    for seed in seeds:
        folder = root / f"2026-01-01-{name}-{seed}-abc"
        folder.mkdir(parents=True)
        rows = []
        for policy, truth in truths.items():
            m = truth + 0.01 * seed + noise * rng.normal()
            row = {"policy": policy, "seed": seed, "run": folder.name, "mortality": m}
            row |= {"logged": 0.42, "fluid_l": 2.0, "vaso_mean": 0.2, "hypo_hours": 8.0}
            if policy == CLINICIAN:
                pass
            elif "event clock" in policy:
                row |= {"fqe_event": m + 0.02, "wis_event_soft": m - 0.1}
                row |= {"wis_event_soft_ess": 4.0, "wis_event_exact_soft": m - 0.2}
                row |= {"wis_event_exact_soft_ess": 2.0}
            else:
                row |= {"fqe": m - 0.08, "wis_soft": m + 0.05, "wis_soft_ess": 50.0}
            rows.append(row)
        (folder / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        manifest = {"version": "x", "sim_hash": "h", "data_cache": "c", "started": "t"}
        (folder / "manifest.json").write_text(
            json.dumps(manifest | {"run": folder.name})
        )


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """The real config, its run patterns looked up in a temporary runs folder."""
    monkeypatch.setattr(harness, "RUNS_DIR", tmp_path)
    return harness.load_config("event_figures")


def test_each_policy_is_scored_on_its_own_table(tmp_path, cfg):
    write_runs(tmp_path, "last-ope-event", EVENT, range(3))
    write_runs(
        tmp_path, "last-ope-eps20", EPS20, range(5)
    )  # two seeds the event runs lack
    df = event_figures.load_event(cfg)
    assert sorted(df["seed"].unique()) == [0, 1, 2]
    assert "FQI 1 h bins" not in set(df["policy"])  # only the listed extra policy
    by = df.set_index(["policy", "seed"])
    window, event = (
        by.loc[("CQL 4 h bins, align=before", 1)],
        by.loc[("FQI, event clock", 1)],
    )
    assert (window["clock"], event["clock"]) == ("window", "event")
    assert window["fqe_own"] == window["fqe"] and event["fqe_own"] == event["fqe_event"]
    assert window["wis_own_ess"] == 50.0 and event["wis_own_ess"] == 4.0
    assert np.isnan(window["wis_exact"]) and event["wis_exact"] == pytest.approx(0.02)
    assert np.isnan(by.loc[(CLINICIAN, 0), "fqe_own"])


def test_tables_pair_policies_by_seed(tmp_path, cfg):
    write_runs(tmp_path, "last-ope-event", EVENT, range(4))
    df = event_figures.load_event(cfg)
    d = event_figures.paired(df, CLINICIAN, "FQI, event clock", "mortality")
    assert len(d) == 4 and d.to_numpy() == pytest.approx(-0.21)
    names = [CLINICIAN, "FQI, event clock", "BC, event clock"]
    t = event_figures.truth_table(df, cfg, names).set_index("policy")
    assert t.loc["FQI, event clock", ["vs_clinician", "lower", "seeds"]].tolist() == (
        pytest.approx([-0.21, 4, 4])
    )
    assert t.loc["BC, event clock", "lower"] == 0 and np.isnan(
        t.loc[CLINICIAN, "lower"]
    )
    assert t.loc["FQI, event clock", "median"] == pytest.approx(0.225)
    e = event_figures.estimate_table(df, cfg, names, ["fqe_own", "wis_exact"])
    assert set(e["policy"]) == {"FQI, event clock", "BC, event clock"}
    assert e["seeds"].eq(4).all() and e["rmse"].tolist() == pytest.approx(
        [0.02, 0.2] * 2
    )


def test_steps_are_paired_changes(tmp_path, cfg):
    write_runs(tmp_path, "last-event-ablation", ABLATION, range(6))
    write_runs(tmp_path, "ope-full", FULL, range(6))
    steps = event_figures.steps_table(event_figures.load_ablation(cfg), cfg)
    assert len(steps) == len(cfg["ablation"]["steps"])
    s = steps.set_index("step")
    assert s["median"].tolist() == pytest.approx(
        [-0.06, -0.10, -0.11, -0.15, -0.02, 0.01]
    )
    assert s["seeds"].eq(6).all() and s["lower"].tolist() == [6, 6, 6, 6, 6, 0]
    # every policy a step names is one of the ablation config's
    run = {harness.label(p) for p in harness.load_config("event_ablation")["policies"]}
    assert {
        x for step in cfg["ablation"]["steps"] for x in (step["from"], step["to"])
    } <= run


@pytest.mark.parametrize("seeds", [1, 6])
def test_figures_and_tables_are_written(tmp_path, cfg, seeds, capsys):
    out = tmp_path / "figures"
    assert event_figures.make_event(cfg, out) is None  # no runs yet: skipped
    assert event_figures.make_ablation(cfg, out) is None
    assert capsys.readouterr().out.count("skipped") == 2
    write_runs(tmp_path, "last-ope-event", EVENT, range(seeds), noise=0.01)
    write_runs(tmp_path, "last-ope-eps20", EPS20, range(seeds), noise=0.01)
    write_runs(tmp_path, "last-event-ablation", ABLATION, range(seeds), noise=0.01)
    write_runs(tmp_path, "ope-full", FULL, range(seeds), noise=0.01)
    tables = event_figures.make_event(cfg, out) | event_figures.make_ablation(cfg, out)
    assert set(tables) == {
        "12-event-truth", "13-event-estimates", "14-event-ablation",
        "14-event-ablation-steps",
    }  # fmt: skip
    assert all((out / f"{name}.csv").stat().st_size > 0 for name in tables)
    for name in ("12-event-truth", "13-event-estimates", "14-event-ablation"):
        assert (out / f"{name}.png").stat().st_size > 10_000
    assert len(tables["12-event-truth"]) == 9 and len(tables["14-event-ablation"]) == 8


@pytest.mark.parametrize("seeds", [1, 6])
def test_mpc_figures_sit_next_to_the_window_learners(tmp_path, cfg, seeds, capsys):
    out = tmp_path / "figures"
    assert event_figures.make_event(cfg, out, "mpc") is None  # no runs yet: skipped
    assert "mpc skipped" in capsys.readouterr().out
    write_runs(tmp_path, "last-mpc-ope", MPC, range(seeds))
    write_runs(tmp_path, "last-ope-eps20", EPS20, range(seeds))
    df = event_figures.load_event(cfg, "mpc")
    by = df.drop_duplicates("policy").set_index("policy")
    assert by.loc["mpc oracle, hours=1", "clock"] == "mpc"
    assert by.loc["FQI 1 h bins, align=before", "clock"] == "window"
    assert "FQI 1 h bins" not in by.index  # only the listed window learners
    mpc = df[df["clock"] == "mpc"]
    assert (mpc["fqe_own"] == mpc["fqe"]).all()  # scored on the window table
    tables = event_figures.make_event(cfg, out, "mpc")
    assert set(tables) == {"15-mpc-truth", "16-mpc-estimates", "17-mpc-change"}
    for name in tables:
        assert (out / f"{name}.csv").stat().st_size > 0
        assert (out / f"{name}.png").stat().st_size > 10_000
    t = tables["15-mpc-truth"].set_index("policy")
    assert len(t) == 7 and t.loc["mpc oracle, hours=1", "vs_clinician"] == (
        pytest.approx(-0.27)
    )
    assert t.loc["mpc oracle, hours=1", "lower"] == seeds
