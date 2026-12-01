"""The three poster figures: each policy's true mortality, what each design decision
costs, and whether estimates from the logs see it.

    uv run python scripts/sim/09_poster_figures.py

Reads the last run's folders under outputs/sim/runs/ and writes figures 1 to 3 with a
table each to outputs/sim/figures/poster/ (or --out). What goes in each:
configs/sim/poster_figures.yaml. The detailed figures are 04_ope_figures.py and
08_event_figures.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sepsis import paths
from sepsis.evaluation import harness, poster_figures


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="poster_figures")
    p.add_argument(
        "--out", type=Path, default=paths.OUTPUTS_ROOT / "sim" / "figures" / "poster"
    )
    args = p.parse_args()

    tables = poster_figures.make_poster(harness.load_config(args.config), args.out)
    for name, table in tables.items():
        print(f"\n{name}")
        print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
