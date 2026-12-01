"""The poster figures' config and decisions table (no runs needed)."""

import pandas as pd
import pytest

from sepsis.evaluation import harness, poster_figures


def ran() -> set[str]:
    """The policy names of the last run's configs."""
    return {
        harness.label(p)
        for name in ("ope", "ope_event", "event_ablation", "mpc_ope")
        for p in harness.load_config(f"configs/sim/last/{name}.yaml")["policies"]
    }


def test_the_cast_is_policies_the_last_run_trained():
    cfg = harness.load_config("poster_figures")
    cast = cfg["cast"]
    listed = {p["policy"] for p in cast["policies"]}
    assert listed <= ran()
    assert {n for one in cast["extra"] for n in one["policies"]} <= listed
    # every policy is drawn in a group of the figures, and scored on a known table
    assert {p["group"] for p in cast["policies"]} == set(cast["groups"])
    tables = {clock for sources in cfg["own"].values() for clock in sources}
    assert {p["clock"] for p in cast["policies"]} <= tables


def test_every_decision_compares_two_policies_that_exist():
    spec = harness.load_config("poster_figures")["decisions"]
    renamed = {new for one in spec["extra"] for new in one.get("rename", {}).values()}
    names = {
        s[k] for sec in spec["sections"] for s in sec["steps"] for k in ("from", "to")
    }
    assert names <= ran() | renamed


def test_decisions_table_pairs_by_seed():
    cfg = {
        "truth": "mortality",
        "decisions": {
            "sections": [
                {"title": "A", "steps": [{"label": "worse", "from": "x", "to": "y"}]},
                {"title": "B", "steps": [{"label": "absent", "from": "x", "to": "z"}]},
            ]
        },
    }
    rows = [
        {"policy": p, "seed": s, "mortality": m + 0.01 * s}
        for p, m in (("x", 0.40), ("y", 0.50))
        for s in range(4)
    ]
    rows.append({"policy": "y", "seed": 9, "mortality": 0.90})  # no pair: left out
    t = poster_figures.decisions_table(pd.DataFrame(rows), cfg)
    assert t["step"].tolist() == ["worse"]  # a step without both policies is skipped
    r = t.iloc[0]
    assert (r["seeds"], r["lower"]) == (4, 0)
    assert r["median"] == pytest.approx(0.10)
    assert (r["from_median"], r["to_median"]) == pytest.approx((0.415, 0.515))
