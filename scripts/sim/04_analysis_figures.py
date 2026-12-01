"""The analysis figures: off-policy estimates against the truth, one question per figure.

    uv run python scripts/sim/04_analysis_figures.py

Reads the run folders under outputs/sim/runs/ and writes to
outputs/sim/figures/analysis/ (or --out):

* figures 2 to 9 and 11, on windows, with `accuracy.csv` (per panel: points with a
  value, mean error, RMSE, rank correlation) and `8-selection.csv` (each estimator's
  pick per seed). What goes in each: configs/sim/ope_figures.yaml.
* figures 12 to 14, on the event clock, with a table each. What goes in each:
  configs/sim/event_figures.yaml.

`--runs` takes the window runs of one clinician randomness; figure 11 compares the
levels and names its own run sets in the config (`randomness`). The run sets each
config needs are its `inputs`; a missing one stops the script with the command that
makes it. Estimates a run did not record are computed first, from its saved answers,
where its `rescore.jsonl` is missing (`sepsis.evaluation.rescore`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sepsis import paths
from sepsis.evaluation import event_figures, harness, ope_figures, rescore


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--runs",
        default="*-last-ope-eps20-*",
        help="window runs of one clinician randomness, under outputs/sim/runs/",
    )
    p.add_argument(
        "--out", type=Path, default=paths.OUTPUTS_ROOT / "sim" / "figures" / "analysis"
    )
    args = p.parse_args()

    cfg = harness.load_config("ope_figures")
    event_cfg = harness.load_config("event_figures")
    try:
        ope_figures.require_runs(cfg["inputs"] | event_cfg["inputs"])
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from None
    rescore.rescore(args.runs, cfg, missing_only=True)

    # Figures 2 to 9 and 11: windows
    df = ope_figures.load(args.runs)
    levels = sorted(df["clinician_eps"].unique())
    if len(levels) > 1:  # figures 2-9 describe one level; figure 11 compares them
        raise SystemExit(f"--runs mixes clinician randomness levels {levels}")
    print(f"{df['seed'].nunique()} seeds, {df['policy'].nunique()} policies")
    b = cfg["best"]
    best = ope_figures.best_per_class(
        df, cfg["classes"], b["criterion"], b.get("prefer")
    )
    print("best per class:", best)
    acc = ope_figures.make_all(df, cfg, args.out)
    print(acc.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if "randomness" in cfg:  # figure 11, from its own run sets
        table = ope_figures.make_randomness(cfg, args.out)
        if table is not None:
            print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Figures 12 to 14: the event clock
    for make in (event_figures.make_event, event_figures.make_ablation):
        for name, table in (make(event_cfg, args.out) or {}).items():
            print(f"\n{name}")
            print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
