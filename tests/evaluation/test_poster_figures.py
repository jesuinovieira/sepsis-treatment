"""The poster figures' config and decisions table (no runs needed)."""

import pandas as pd
import pytest

from sepsis.evaluation import harness, ope_figures, poster_figures, rescore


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
    assert spec["baseline"]["policy"] in ran()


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


def test_notes_can_be_left_off_the_figures():
    cfg = {
        "notes": False,
        "a": {"note": {"shows": "x"}, "steps": [{"note": 1, "b": 2}]},
    }
    assert poster_figures._without_notes(cfg) == {
        "notes": False, "a": {"steps": [{"b": 2}]},
    }  # fmt: skip


def _patterns(cfg) -> set[str]:
    """Every run pattern a figure config names, outside its `inputs`."""
    if isinstance(cfg, dict):
        return set().union(*(_patterns(v) for k, v in cfg.items() if k != "inputs"))
    if isinstance(cfg, list):
        return set().union(*(_patterns(v) for v in cfg))
    return {cfg} if isinstance(cfg, str) and cfg.startswith("*-") else set()


@pytest.mark.parametrize("name", ["poster_figures", "ope_figures", "event_figures"])
def test_inputs_list_every_run_set_a_figure_reads(name):
    cfg = harness.load_config(name)
    assert _patterns(cfg) <= set(cfg["inputs"])
    for how in cfg["inputs"].values():  # the config each set is run from exists
        assert harness.load_config(how.split()[1])["policies"]


def test_a_missing_run_set_stops_with_its_command(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RUNS_DIR", tmp_path)
    (tmp_path / "2026-01-01-here-0-abc").mkdir()
    (tmp_path / "2026-01-01-here-0-abc" / "results.jsonl").write_text("")
    ope_figures.require_runs({"*-here-*": "--config a --name here"})
    with pytest.raises(FileNotFoundError, match="--config b --name gone"):
        ope_figures.require_runs(
            {"*-here-*": "--config a --name here", "*-gone-*": "--config b --name gone"}
        )


def test_rescore_leaves_a_run_that_has_one(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RUNS_DIR", tmp_path)
    done, bare = tmp_path / "2026-01-01-x-0-abc", tmp_path / "2026-01-01-x-1-abc"
    for folder in (done, bare):
        folder.mkdir()
        (folder / "results.jsonl").write_text("")
    (done / "rescore.jsonl").write_text("kept")
    assert rescore.rescore(str(done), {"rescore": []}, missing_only=True) == 0.0
    assert (done / "rescore.jsonl").read_text() == "kept"
    with pytest.raises(FileNotFoundError, match="no saved answers"):  # nothing to use
        rescore.rescore("*-x-*", {"rescore": []}, missing_only=True)
