"""Q2: WIS settings a run did not record, computed from its saved answers.

    uv run python scripts/sim/05_ope_rescore.py --runs "*-last-ope-eps20-*"

For each run folder and each `rescore` entry of configs/sim/ope_figures.yaml, refits
the behaviour classifier as the run did and writes the new columns to the run's
`rescore.jsonl`, which 04_ope_figures.py joins to its results. Each policy is also
rescored at its own alignment; that must reproduce the run's `check` column, or the
script stops before writing anything for that run. With `echo: <table>` in the
config, it also writes each policy's echo on that table (`ope.lag_agreement`).
"""

from __future__ import annotations

import argparse
import json
import math

import yaml

from sepsis.evaluation import harness, ope

TOL = 1e-9


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--runs",
        default="*-last-ope-eps20-*",
        help="run folders under outputs/sim/runs/",
    )
    p.add_argument("--config", default="ope_figures")
    args = p.parse_args()

    fig_cfg = harness.load_config(args.config)
    specs = fig_cfg["rescore"]
    echo = fig_cfg.get("echo")  # table the echo is measured on, e.g. "before"
    folders = sorted(
        f.parent for f in harness.RUNS_DIR.glob(f"{args.runs}/results.jsonl")
    )
    worst = 0.0
    for folder in folders:
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        text = (folder / "results.jsonl").read_text(encoding="utf-8")
        rows = [json.loads(line) for line in text.splitlines() if line]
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
                    both_empty = _missing(a) and _missing(b)
                    diff = 0.0 if both_empty else abs(a - b)
                    if not diff <= TOL:  # also catches one side missing
                        raise SystemExit(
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
        print(f"{folder.name}: {len(out)} rows")
    print(f"check passed: largest difference from the runs' own column {worst:.2g}")


def _missing(v) -> bool:
    """No value: null in JSON or NaN (a strict WIS that matched no stay)."""
    return v is None or (isinstance(v, float) and math.isnan(v))


def _has_answers(folder, row: dict, align: str) -> bool:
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


if __name__ == "__main__":
    main()
