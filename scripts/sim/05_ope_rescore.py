"""Q2: WIS settings a run did not record, computed from its saved answers.

    uv run python scripts/sim/05_ope_rescore.py --runs "*-last-ope-eps20-*"

Writes each run's `rescore.jsonl` again (`sepsis.evaluation.rescore`), for example
after a change of the `rescore` entries of configs/sim/ope_figures.yaml. The figure
scripts (04_analysis_figures.py, 08_poster_figures.py) run this step themselves for a
run folder that has no `rescore.jsonl` yet.
"""

from __future__ import annotations

import argparse

from sepsis.evaluation import harness, rescore


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--runs",
        default="*-last-ope-eps20-*",
        help="run folders under outputs/sim/runs/",
    )
    p.add_argument("--config", default="ope_figures")
    args = p.parse_args()

    worst = rescore.rescore(args.runs, harness.load_config(args.config))
    print(f"check passed: largest difference from the runs' own column {worst:.2g}")


if __name__ == "__main__":
    main()
