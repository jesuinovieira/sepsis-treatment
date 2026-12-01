"""The three poster figures: each policy's true mortality, what each design decision
costs, and whether estimates from the logs see it.

    uv run python scripts/sim/08_poster_figures.py

Reads the run folders under outputs/sim/runs/ and writes figures 1 to 3 with a table
each to outputs/sim/figures/poster/ (or --out). What goes in each:
configs/sim/poster_figures.yaml. The run sets it needs are the config's `inputs`; a
missing one stops the script with the command that makes it. Estimates a run did not
record are computed first, from its saved answers, where its `rescore.jsonl` is
missing (`sepsis.evaluation.rescore`). The analysis figures: 04_analysis_figures.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sepsis import paths
from sepsis.evaluation import harness, ope_figures, poster_figures, rescore


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="poster_figures")
    p.add_argument(
        "--out", type=Path, default=paths.OUTPUTS_ROOT / "sim" / "figures" / "poster"
    )
    args = p.parse_args()

    cfg = harness.load_config(args.config)
    try:
        ope_figures.require_runs(cfg["inputs"])
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from None
    rescore.rescore(
        cfg["rescored"], harness.load_config("ope_figures"), missing_only=True
    )

    tables = poster_figures.make_poster(cfg, args.out)
    for name, table in tables.items():
        print(f"\n{name}")
        print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
