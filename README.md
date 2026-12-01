# Sepsis treatment

- IFT6162 course project (RL and optimal control, P.-L. Bacon), Fall 2026.
- Team: Francisco Emiliano Lopez, Jesuino Vieira, Raphael Casey.
- Poster: December 3, 2026.

## Question

- What is lost when sepsis treatment (fluids, vasopressors) is learned from logs on a fixed time grid?
- Measured in a simulator, where the true outcome of any policy is known.
- Q1: what does the usual 4 h table cost, and do finer bins or a past-only state help?
- Q2: do off-policy estimates match the true value?
- Q3: how far is each policy from MPC on the true model?
- Q4: what is lost when planning with a learned model (TFM) instead of the true one?

## Setup

```bash
uv sync                        # deps, from uv.lock
uv sync --extra ml             # + torch (not on Mila V100 nodes)
git submodule update --init    # third_party/mimic-code
```

## Run

```bash
uv run python scripts/sim/01_run.py --config baseline   # add --slurm on the cluster
uv run python scripts/sim/02_report.py                  # summary and figures
uv run pytest
```

## Layout

- `sepsis/sim/`: patient model, charting, clinician, binning.
- `sepsis/policies/`: FQI, CQL, behaviour cloning, the clinician on a window grid.
- `sepsis/dynamics/`: learned patient models (`tfm.py`).
- `sepsis/evaluation/`: harness, true value, results.
- `sepsis/data/`, `sepsis/mdp/`: MIMIC-IV pipeline (on hold).
- `scripts/sim/`, `scripts/mimic/`: numbered entry points.
- `configs/`: YAML (`sim/`, `data/`, `variants/`).
- `outputs/`, `data/`: gitignored.

## Docs

- `CLAUDE.md`: rules for humans and coding assistants.
- `docs/simulator.md`: the simulator, the harness, practices.
- `docs/mimic.md`: MIMIC-IV data and pipeline.
- `docs/decisions.md`: dated decisions.
- `docs/q2.md`: Q2 in short, the off-policy estimates against the truth.
