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
| 1 | Data pipeline: Sepsis-3 cohort, facts (what was measured and when, what was given and for how long), variant configs that turn them into `(s, a, r, s', done)` tuples | `sepsis/data/`, `sepsis/mdp/` | runs on the demo |
| 2 | Policies: AI Clinician baseline (FQI with CQL penalty, behavior-policy classifier), later MPC | `sepsis/policies/` | hand-off README |
| 3 | Dynamics: EHR2Path cohort-restricted extraction, port off Unsloth, reproduce paper metrics | `sepsis/dynamics/` | hand-off README |

Later: MPC controller, off-policy evaluation, GRU world model (extension 1), glucose task (extension 2).

## Data

MIMIC-IV is credentialed (PhysioNet). **Only the open 100-patient demo lives on laptops and is
the only data any AI coding tool may touch.** Full data lives on the Mila cluster only.
Read [`CLAUDE.md`](CLAUDE.md) "Data access rules" and [`data/README.md`](data/README.md) before
touching anything under `data/`.
New to MIMIC or sepsis? Start with [`docs/data_primer.md`](docs/data_primer.md).
What the pipeline does, step by step, and what a variant can change: [`docs/pipeline.md`](docs/pipeline.md).

## Setup

Install [uv](https://docs.astral.sh/uv/) once (`curl -LsSf https://astral.sh/uv/install.sh | sh`), then:

```bash
uv sync                          # Python 3.12 + exact locked deps into .venv/
uv sync --extra ml               # also torch (models; CUDA build on Linux)
git submodule update --init      # third_party/
```

`uv.lock` pins every package version, so all three of us and the cluster get the same
environment. Add a dependency with `uv add <pkg>` (or `uv add --dev <pkg>`), never `pip install`,
and commit the updated `uv.lock`. On Linux, PyPI torch bundles CUDA 13, which needs NVIDIA driver
>= 580 and a Turing-or-newer GPU: on Mila, request any GPU except `v100`.

Then, in pipeline order:

```bash
uv run python scripts/mimic/00_download_demo.py  --data demo   # open demo into data/demo/raw/
uv run python scripts/mimic/01_build_db.py       --data demo   # DuckDB + mimic-code concepts
uv run python scripts/mimic/02_extract_cohort.py --data demo
uv run python scripts/mimic/03_build_facts.py    --data demo
uv run python scripts/mimic/04_build_variant.py  --data demo --variant default
uv run pytest
```

Formatting (`ruff`) and type checks (`ty`) are run by the coding agent before it commits; see
`CLAUDE.md`.

## Runs

Every training or evaluation run gets its own folder with a manifest (commit, `uv.lock`
hash, seed, config, and the variant and data hashes it used), so we always know how a model
was run:

```python
from sepsis import manifest

run = manifest.start_run(
    "demo", "cql", cfg, variant="default", seed=0
)  # outputs/demo/runs/<date>-cql-<id>/
...  # save checkpoints and outputs in run/
```

## Layout

```
sepsis/            the package, grouped by role in the problem
  paths.py         demo/full resolution and the AI-session guard
  config.py        load the mode and variant configs; manifest.py: provenance of every build and run
  data/            cleaning MIMIC-IV: cohort -> facts (readings, intervals), built once per mode
  mdp/             state, action, reward: a variant turns the facts into a tuple file (schema.py is the contract)
  dynamics/        patient models: ehr2path/ (extraction, Unsloth-free port, paper-metric check), later others
  policies/        AI Clinician baseline (FQI + CQL, behavior policy), later MPC
  evaluation/      off-policy estimates, comparisons, figures (not started)
scripts/mimic/     numbered MIMIC-IV pipeline, each takes --data demo|full
scripts/sim/       numbered simulator steps: run policies over seeds, report, site data
configs/           YAML; configs/data/{demo,full}.yaml (the facts), configs/variants/<name>.yaml (one learning problem each)
tests/             pytest, demo or synthetic data only
third_party/       git submodules: EHR2Path, SepsisAgent, mimic-code
data/              gitignored; data/demo/ is the only tree an LLM may read
outputs/           gitignored; checkpoints, runs, figures
docs/              proposal, decisions log
notebooks/         exploration only, nothing load-bearing
```
