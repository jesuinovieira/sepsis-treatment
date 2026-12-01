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
uv run pytest                                            # tests, demo and synthetic data only
uv run python scripts/sim/01_run.py --config baseline    # small run: reference policies and FQI, one seed
uv run python scripts/sim/02_report.py                   # summary and figures of every run
```

## Reproduce the results

1. **Runs.** One run per seed, seeds 0 to 19, for each run set below. The simulated patients and logs are cached on first use.

```bash
for s in $(seq 0 19); do
  uv run python scripts/sim/01_run.py <arguments> --seeds $s    # add --slurm for a CPU job on the cluster
done
```

| Run set | `<arguments>` | Figures |
|---|---|---|
| Tuned learners, estimates | `--config configs/sim/last/ope.yaml --name last-ope-eps20` | poster, analysis |
| Per-decision learners, ablation | `--config configs/sim/last/event_ablation.yaml --name last-event-ablation` | poster, analysis |
| MPC policies, estimates | `--config configs/sim/last/mpc_ope.yaml --name last-mpc-ope` | poster |
| Learners before tuning | `--config ope --name ope-full` | poster, analysis |
| Per-decision learners, estimates | `--config configs/sim/last/ope_event.yaml --name last-ope-event` | analysis |
| Clinician with 0% random actions | `--config configs/sim/last/ope.yaml --clinician-eps 0 --name last-ope-eps0` | analysis |
| Clinician with 40% random actions | `--config configs/sim/last/ope.yaml --clinician-eps 0.4 --name last-ope-eps40` | analysis |

- CQL and the learned model need torch (`uv sync --extra ml`).
- The MPC set needs a GPU job per seed (`uv sync --extra ml --extra gpu`); `--slurm` submits CPU jobs only.
- The source of this list is the `inputs` of `configs/sim/poster_figures.yaml`, `ope_figures.yaml` and `event_figures.yaml`.

2. **Figures.** Each script stops on a missing run set and prints the command that makes it.

```bash
uv run python scripts/sim/08_poster_figures.py     # outputs/sim/figures/poster/
uv run python scripts/sim/04_analysis_figures.py   # outputs/sim/figures/analysis/
```

3. **Grounding on MIMIC-IV** (optional; the open demo runs on a laptop): the commands are in `docs/mimic.md`.

## Layout

- `sepsis/sim/`: patient model, charting, clinician; tables per window (`binning.py`) and per clinician decision (`events.py`).
- `sepsis/policies/`: FQI, CQL, behaviour cloning, the clinician on a window grid, per-decision policies; `mpc/` plans with a model.
- `sepsis/dynamics/`: patient models for MPC: fitted to the chart (`patient.py`), learned from the logs (`tfm.py`).
- `sepsis/evaluation/`: harness, true value, off-policy estimates, results, figures.
- `sepsis/data/`: MIMIC-IV database, cohort and facts, for the grounding.
- `sepsis/mdp/`: MIMIC-IV tables for learning (future work, used by no result).
- `scripts/sim/`, `scripts/mimic/`: numbered entry points.
- `configs/`: YAML (`sim/`, `data/`, `variants/`).
- `outputs/`, `data/`: gitignored.

## Docs

- `CLAUDE.md`: rules for humans and coding assistants.
- `docs/walkthrough.md`: every step from data to figures, one card per method. Start here.
- `docs/project_instructions.md`: the course's project brief, hand-in list and checklists.
- `docs/simulator.md`: the simulator, the harness, practices.
- `docs/mimic.md`: MIMIC-IV data and pipeline.
- `docs/decisions.md`: dated decisions.
- `docs/estimator_analysis.md`: the results; Q2, the off-policy estimates against the truth.
