"""Estimates a run did not record, computed afterwards from its saved answers.

    from sepsis.evaluation import rescore
    rescore.rescore("*-last-ope-eps20-*", fig_cfg)                    # every folder
    rescore.rescore("*-last-ope-eps20-*", fig_cfg, missing_only=True)  # as the figures do

A run saves what each policy answered on the held-out logs (`answers/`). From them, for
each `rescore` entry of the figures' config (configs/sim/ope_figures.yaml), the
behaviour classifier is refitted as the run did and the new WIS columns are written to
the run's `rescore.jsonl`, which the figures join to its results. Each policy is also
rescored at its own alignment; that must reproduce the run's `check` column, or
nothing is written for that run. With `echo: <table>` in the config, each policy's
echo on that table is written too (`ope.lag_agreement`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import yaml

from sepsis.evaluation import harness, ope
from sepsis.evaluation.ope_figures import run_folders

TOL = 1e-9


def rescore(
    runs: str | list[str], fig_cfg: dict[str, Any], missing_only: bool = False
) -> float:
    """Write `rescore.jsonl` in each run folder of `runs` (`ope_figures.run_folders`);
    with `missing_only`, only where there is none yet. Returns the largest difference
    between a recomputed `check` column and the run's own."""
    worst = 0.0
    for folder in run_folders(runs):
        if missing_only and (folder / "rescore.jsonl").exists():
            continue
        if not (folder / "answers").is_dir():
            raise FileNotFoundError(
                f"{folder.name} has no rescore.jsonl and no saved answers to make it from"
            )
        rows, diff = rescore_folder(folder, fig_cfg)
        worst = max(worst, diff)
        print(f"{folder.name}: {rows} rows rescored")
    return worst


def rescore_folder(folder: Path, fig_cfg: dict[str, Any]) -> tuple[int, float]:
    """Write one run's `rescore.jsonl`; returns its number of rows and the largest
    difference from the run's own `check` column."""
    specs = fig_cfg["rescore"]
    echo = fig_cfg.get("echo")  # table the echo is measured on, e.g. "before"
    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    text = (folder / "results.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line]
    worst = 0.0
    # one row per seed and policy, with the columns of every entry
    out: dict[tuple, dict] = {}
    for seed in sorted({r["seed"] for r in rows}):
        data = harness.load_data(seed, cfg["data"])
        cache: dict = {}  # behaviour probabilities, shared across policies
        for spec in specs:
            recipe = spec.get("recipe", "sharp")
            soften = spec.get("soften")
            check_soften = spec.get("check_soften", soften)
            for r in rows:
                if r["seed"] != seed or not _matches(r, spec["policies"]):
                    continue
                new = ope.wis_from_answers(
                    folder, data, r["policy"], spec["align"], soften, recipe,
                    cache=cache,
                )  # fmt: skip
                own = ope.wis_from_answers(
                    folder, data, r["policy"], r["align"], check_soften, recipe,
                    cache=cache,
                )  # fmt: skip
                a, b = next(iter(own.values())), r[spec["check"]]
                diff = 0.0 if _missing(a) and _missing(b) else abs(a - b)
                if not diff <= TOL:  # also catches one side missing
                    raise RuntimeError(
                        f"{folder.name} {r['policy']}: recomputed {spec['check']} "
                        f"differs from the run's by {diff:.3g}; not writing"
                    )
                worst = max(worst, diff)
                key = (seed, r["policy"])
                out.setdefault(key, {"seed": seed, "policy": r["policy"]})
                out[key] |= new
        if echo:  # the echo of every policy with saved answers at that table
            for r in rows:
                if r["seed"] != seed or not _has_answers(folder, r, echo):
                    continue
                key = (seed, r["policy"])
                out.setdefault(key, {"seed": seed, "policy": r["policy"]})
                out[key] |= ope.echo_from_answers(folder, data, r["policy"], echo)
    with (folder / "rescore.jsonl").open("w") as f:
        f.writelines(json.dumps(_clean(o)) + "\n" for o in out.values())
    return len(out), worst


def _missing(v: Any) -> bool:
    """No value: null in JSON or NaN (a strict WIS that matched no stay)."""
    return v is None or (isinstance(v, float) and math.isnan(v))


def _has_answers(folder: Path, row: dict, align: str) -> bool:
    """A policy's answers were saved at `align` (the clinician as logged has none)."""
    name = f"seed{row['seed']}-{ope._slug(row['policy'])}-{align}.npz"
    return (folder / "answers" / name).exists()


def _matches(row: dict, spec: dict) -> bool:
    return all(row.get(k) == v for k, v in spec.items())


def _clean(row: dict) -> dict:
    """NaN as null, so the file is valid JSON."""
    return {
        k: (None if isinstance(v, float) and math.isnan(v) else v)
        for k, v in row.items()
    }
