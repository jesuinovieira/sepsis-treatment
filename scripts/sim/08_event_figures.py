"""Event-clock figures and tables: does deciding at every reading treat better, do the
estimates follow, and where does the gain come from.

    uv run python scripts/sim/08_event_figures.py

Reads the `ope_event` and `event_ablation` runs under outputs/sim/runs/ and writes
figures 12 to 14 with a table each to outputs/sim/figures/q2/ (or --out). What goes in
each: configs/sim/event_figures.yaml. A part whose runs do not exist yet is skipped.
The MPC policies' estimates are in the poster figures (09_poster_figures.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sepsis import paths
from sepsis.evaluation import event_figures, harness


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="event_figures")
    p.add_argument(
        "--out", type=Path, default=paths.OUTPUTS_ROOT / "sim" / "figures" / "q2"
    )
    args = p.parse_args()

    cfg = harness.load_config(args.config)
    for make in (event_figures.make_event, event_figures.make_ablation):
        tables = make(cfg, args.out)
        for name, table in (tables or {}).items():
            print(f"\n{name}")
            print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
