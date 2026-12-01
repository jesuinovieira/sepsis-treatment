"""Q2 figure helpers on a synthetic results table (no runs needed)."""

import numpy as np
import pandas as pd
import pytest

from sepsis.evaluation import ope_figures

CLASSES = ["fqi", "cql", "bc"]


def _table() -> pd.DataFrame:
    """Two seeds; per policy: (kind, hours, align, support, sample, truth, estimate)."""
    policies = {
        "FQI 4 h, before": ("fqi", 4, "before", 0.3, np.nan, 0.40, 0.30),
        "FQI 4 h, same": ("fqi", 4, "same", 0.3, np.nan, 0.70, 0.50),
        "FQI 4 h, no support": ("fqi", 4, "before", np.nan, np.nan, 0.45, 0.10),
        "CQL 4 h": ("cql", 4, "before", np.nan, np.nan, 0.35, 0.35),
        "BC 4 h": ("bc", 4, "before", np.nan, np.nan, 0.38, np.nan),
    }
    rows = [
        {"policy": "clinician", "kind": "clinician", "seed": s, "mortality": 0.42}
        for s in (0, 1)
    ]
    for name, (kind, h, align, sup, smp, t, e) in policies.items():
        for s in (0, 1):
            rows.append(
                {
                    "policy": name, "kind": kind, "hours": h, "align": align,
                    "support": sup, "sample": smp, "seed": s,
                    "mortality": t + 0.01 * s, "est": e,
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def test_best_per_class_is_lowest_mean_truth():
    best = ope_figures.best_per_class(_table(), CLASSES)
    assert best == ["FQI 4 h, before", "CQL 4 h", "BC 4 h"]


def test_select_filters_and_null():
    d = ope_figures.select(
        _table(), {"kind": "fqi", "support": None}, {"classes": CLASSES}
    )
    assert set(d["policy"]) == {"FQI 4 h, no support"}
    d = ope_figures.select(
        _table(), {"kind": "fqi", "support": "any"}, {"classes": CLASSES}
    )  # a constraint of any size
    assert set(d["policy"]) == {"FQI 4 h, before", "FQI 4 h, same"}


def test_accuracy_counts_missing_and_errors():
    d = ope_figures.learners(_table(), CLASSES)
    a = ope_figures.accuracy(d, "est")
    assert (a["n"], a["of"]) == (8, 10)
    err = d["est"] - d["mortality"]
    assert a["bias"] == pytest.approx(err.mean())
    assert a["rmse"] == pytest.approx(np.sqrt((err**2).mean()))
    assert np.isnan(a["rank"])  # four policies with a value: too few to rank


def test_picks_take_lowest_estimate_per_seed():
    p = ope_figures.picks(_table(), ["est"], CLASSES)
    est = p[p["estimator"] == "est"]
    assert set(est["policy"]) == {"FQI 4 h, no support"}
    truth = p[p["estimator"] == "mortality"]
    assert set(truth["policy"]) == {"CQL 4 h"}


def test_short_label():
    d = _table().set_index("policy")
    assert (
        ope_figures.short_label(d.loc["FQI 4 h, same"].iloc[0]) == "FQI 4 h overlapping"
    )
    assert ope_figures.short_label(d.loc["FQI 4 h, no support"].iloc[0]) == (
        "FQI 4 h previous no support"
    )


def test_best_prefers_setting_within_one_sd():
    d = _table()
    extra = d[d["policy"] == "FQI 4 h, before"].copy()
    extra["policy"], extra["hours"] = "FQI 2 h, before", 2
    extra["mortality"] -= 0.004  # lower mean, but within one SD (0.007) of it
    d = pd.concat([d, extra], ignore_index=True)
    assert ope_figures.best_per_class(d, ["fqi"])[0] == "FQI 2 h, before"
    prefer = ope_figures.best_per_class(d, ["fqi"], prefer={"hours": 4})
    assert prefer[0] == "FQI 4 h, before"
    extra["mortality"] -= 0.1  # now clearly better: the preference no longer applies
    d2 = pd.concat([_table(), extra], ignore_index=True)
    assert ope_figures.best_per_class(d2, ["fqi"], prefer={"hours": 4})[0] == (
        "FQI 2 h, before"
    )


def test_figure_labels_drop_what_all_share():
    d = ope_figures.learners(_table(), CLASSES)
    d["sample"] = d["sample"].astype(object)
    d.loc[d["policy"] == "BC 4 h", "sample"] = True
    labels, note = ope_figures.figure_labels(d)
    assert note == "all 4 h windows"
    assert labels["CQL 4 h"] == "CQL previous"  # both timings named when they differ
    assert labels["BC 4 h"] == "clinician copy previous"
    assert labels["FQI 4 h, before"] == "FQI previous with support constraint"
    fqi = d[d["kind"] == "fqi"]
    labels, _ = ope_figures.figure_labels(fqi[fqi["policy"] != "FQI 4 h, same"])
    assert set(labels.values()) == {"with support constraint", "no support constraint"}


def test_add_derived_picks_column_by_row():
    d = pd.DataFrame(
        {"align": ["same", "before"], "a_before": [0.3, 9.0], "a": [9.0, 0.5]}
    )
    out = ope_figures.add_derived(
        d, {"a_corr": {"by": "align", "same": "a_before", "before": "a"}}
    )
    assert out["a_corr"].tolist() == [0.3, 0.5]


def test_lag_agreement_echo():
    from types import SimpleNamespace

    from sepsis.evaluation import ope

    # 2 patients x 3 windows, window-major; the policy repeats the clinician's
    # previous action: echo > 0
    A = np.array([0, 1, 2, 3, 4, 5])  # windows (0,1), (2,3), (4,5)
    pi = np.array([9, 9, 0, 1, 2, 3])
    t = SimpleNamespace(A=A, pi=pi, n=2)
    lag = ope.lag_agreement(t)
    assert lag["agree"] == 0.0 and lag["agree_prev"] == 1.0 and lag["echo"] == 1.0


def _run_folder(root, name, eps, seed=0):
    """A minimal run folder: one FQI row, run at clinician randomness `eps`."""
    import json

    import yaml

    folder = root / name
    folder.mkdir()
    manifest = {"run": name, "version": "x", "sim_hash": "h", "started": "2026-01-01"}
    manifest["data_cache"] = f"cache/eps{eps}"
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "config.yaml").write_text(
        yaml.safe_dump({"data": {"clinician_eps": eps}})
    )
    row = {"run": name, "seed": seed, "policy": "FQI", "kind": "fqi", "mortality": 0.4}
    (folder / "results.jsonl").write_text(json.dumps(row) + "\n")
    return folder


def test_load_reads_randomness_from_saved_config_not_name(tmp_path):
    a = _run_folder(tmp_path, "2026-01-01-ope-full-0-aaaaaa", 0.2)
    b = _run_folder(tmp_path, "2026-01-01-ope-eps10-0-bbbbbb", 0.2)  # mislabelled
    c = _run_folder(tmp_path, "2026-01-01-ope-eps40-0-cccccc", 0.4)
    df = ope_figures.load([str(a), str(b), str(c), str(tmp_path / "missing")])
    assert sorted(df["clinician_eps"]) == [0.2, 0.4]  # the mislabelled rerun of seed 0
    assert set(df["run"]) == {b.name, c.name}  # replaces the 20% row, adds no 10% one


def test_randomness_table_follows_reference_best_through_levels():
    levels = []
    for eps, shift in ((0.1, 0.2), (0.2, 0.0)):
        t = _table().assign(clinician_eps=eps, est_ess=2.0)
        t["est"] += shift  # the estimates are worse at the lower level
        levels.append(t)
    df = pd.concat(levels, ignore_index=True)
    # at 10% another FQI is truly best: the reference level's choice must still hold
    df.loc[
        (df["clinician_eps"] == 0.1) & (df["policy"] == "FQI 4 h, same"), "mortality"
    ] = 0.1
    fig_cfg = {"reference": 0.2, "policies": "best", "panels": ["est"]}
    cfg = {"truth": "mortality", "classes": CLASSES, "best": {"criterion": "mortality"}}
    out = ope_figures.randomness_table(df, fig_cfg, cfg)
    assert set(out["policy"]) == {"FQI 4 h, before", "CQL 4 h", "BC 4 h"}
    fqi = out[out["policy"] == "FQI 4 h, before"].set_index("clinician_eps")
    assert fqi.loc[0.2, "error"] == pytest.approx(0.30 - 0.405)
    assert fqi.loc[0.1, "error"] == pytest.approx(0.50 - 0.405)
    assert (fqi["seeds"] == 2).all() and (fqi["ess"] == 2.0).all()
    bc = out[out["policy"] == "BC 4 h"]
    assert (bc["seeds"] == 0).all() and (bc["of"] == 2).all()  # no estimate at all
