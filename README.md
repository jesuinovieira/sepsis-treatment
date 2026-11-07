# Receding-Horizon Control of ICU Sepsis Treatment with a Pretrained EHR World Model

IFT6162 (Reinforcement Learning and Optimal Control, P.-L. Bacon, Fall 2026) course project.
Francisco Emiliano Lopez, Jesuino Vieira, Raphael Casey. Poster due December 3, 2026.

**Question.** Is a pretrained EHR model (EHR2Path) a good enough simulator of ICU sepsis patients
to plan vasopressor and fluid dosing against, compared with learning a policy from the logs
alone (the AI Clinician approach)?

Full proposal: [`docs/proposal.md`](docs/proposal.md). Decision log: [`docs/decisions.md`](docs/decisions.md).
Pipeline choices under review: [`docs/data_choices.md`](docs/data_choices.md).

## Current scope: three first steps

| # | Step | Package | Status |
|---|---|---|---|
| 1 | Data pipeline: Sepsis-3 cohort, hourly facts (what was measured, what was given), variant configs that turn them into `(s, a, r, s', done)` tuples | `sepsis_mpc/data/` | runs on the demo |
| 2 | AI Clinician baseline: FQI with CQL penalty, behavior-policy classifier | `sepsis_mpc/baselines/` | hand-off README |
| 3 | EHR2Path: cohort-restricted extraction, port off Unsloth, reproduce paper metrics | `sepsis_mpc/ehr2path/` | hand-off README |

Later: MPC controller, off-policy evaluation, GRU world model (extension 1), glucose task (extension 2).

## Data

MIMIC-IV is credentialed (PhysioNet). **Only the open 100-patient demo lives on laptops and is
the only data any AI coding tool may touch.** Full data lives on the Mila cluster only.
Read [`CLAUDE.md`](CLAUDE.md) "Data access rules" and [`data/README.md`](data/README.md) before
touching anything under `data/`.
New to MIMIC or sepsis? Start with [`docs/data_primer.md`](docs/data_primer.md).
What the pipeline does, step by step, and what a variant can change: [`docs/pipeline.md`](docs/pipeline.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
git submodule update --init                             # third_party/ (once added)
```

Then, in pipeline order:

```bash
python scripts/00_download_demo.py  --data demo   # open demo into data/demo/raw/
python scripts/01_build_db.py       --data demo   # DuckDB + mimic-code concepts
python scripts/02_extract_cohort.py --data demo
python scripts/03_build_hourly.py   --data demo
python scripts/04_build_variant.py  --data demo --variant default
pytest
```

## Layout

```
sepsis_mpc/        the package
  paths.py         demo/full resolution and the AI-session guard
  data/            step 1: cohort -> hourly observations and doses -> variant -> tuples (schema.py is the contract)
  baselines/       step 2: FQI + CQL, behavior policy
  ehr2path/        step 3: extraction, Unsloth-free port, paper-metric check
scripts/           numbered CLI entry points, all take --data demo|full
configs/           YAML; configs/data/{demo,full}.yaml (the facts), configs/variants/<name>.yaml (one learning problem each)
tests/             pytest, demo or synthetic data only
third_party/       git submodules: EHR2Path, SepsisAgent, mimic-code
data/              gitignored; data/demo/ is the only tree an LLM may read
outputs/           gitignored; checkpoints, runs, figures
docs/              proposal, decisions log
notebooks/         exploration only, nothing load-bearing
```
