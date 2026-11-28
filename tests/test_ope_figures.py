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
