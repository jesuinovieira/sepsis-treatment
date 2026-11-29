"""Training curves of the Q4 learned model (TFM and its two damage heads), to check
that each fit converged.

    uv run python scripts/sim/06_tfm_curves.py --runs 2026-11-29-mpc_tfm-*

One figure per state (chart, full): a panel per network, train and validation loss
per epoch, one line per seed. The flow's two curves are different quantities: the
flow-matching loss (train) and the one-step prediction error (validation), both on
the normalised state. Figures go to outputs/sim/figures/ (or --out).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from sepsis import paths
from sepsis.evaluation import results

PANELS = (
    ("flow", "TFM flow", "flow matching", "one-step error"),
    ("step", "damage between readings", "train", "validation"),
    ("end", "damage over the follow-up", "train", "validation"),
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", help="a run folder, or a pattern under outputs/sim/runs/")
    p.add_argument("--out", type=Path, default=paths.OUTPUTS_ROOT / "sim" / "figures")
    args = p.parse_args()

    df = results.load(args.runs)
    if "curves" not in df:
        raise SystemExit("no curves in these runs: rerun mpc_tfm with this code")
    df = df[df["curves"].notna()]
    # entries with the same state share one fit (the CEM check): one row per fit
    df = df.drop_duplicates(["state", "seed"])
    args.out.mkdir(parents=True, exist_ok=True)
    for state, rows in df.groupby("state"):
        fig, axes = plt.subplots(1, len(PANELS), figsize=(4 * len(PANELS), 3.2))
        for ax, (key, title, train_label, val_label) in zip(axes, PANELS, strict=True):
            for i, (_, row) in enumerate(rows.iterrows()):
                c = row["curves"][key]
                first = i == 0
                ax.plot(c["train"], color="C0", lw=1, alpha=0.7,
                        label=train_label if first else None)  # fmt: skip
                ax.plot(c["val"], color="C1", lw=1, alpha=0.7,
                        label=val_label if first else None)  # fmt: skip
                print(
                    f"{state:5s} seed {row['seed']:2d} {key:4s}: {len(c['val'])} epochs,"
                    f" best val {min(c['val']):.4g} at epoch {c['val'].index(min(c['val']))}"
                )
            ax.set(title=title, xlabel="epoch", yscale="log")
            ax.legend(frameon=False)
        axes[0].set_ylabel("loss (normalised units)")
        fig.suptitle(f"mpc_tfm, state={state}: {len(rows)} seed(s)")
        fig.tight_layout()
        path = args.out / f"tfm_curves-{state}.png"
        fig.savefig(path, dpi=150)
        print(f"-> {path}")


if __name__ == "__main__":
    main()
