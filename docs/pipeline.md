# Data pipeline: stages, files, open decisions

Workstream 1. One screen on what runs, in what order, and what is still to be decided.
Why each choice was made: `docs/data_choices.md`. What the data is: `docs/data_primer.md`.
What was decided and when: `docs/decisions.md`. How to install and run: `README.md`.

The pipeline has two layers. The **shared layer** (stages 00 to 03) is built once per mode:
it holds facts, what was observed and what was given each hour, and the patient split. A
**variant** (stage 04, `configs/variants/<name>.yaml`) turns those facts into one learning
problem: which observations are state features, how long a reading stays valid, which doses
form the actions, the decision step, the bins, the reward. Variants build in seconds, so trying
one is a YAML file and a command, and every method in a comparison reads the same variant.

```mermaid
flowchart LR
    raw[(raw CSVs)] -->|01| db[(mimic.duckdb)]
    db -->|02| cohort[cohort.parquet]
    cohort -->|03| obs[observations.parquet<br/>hourly observations]
    cohort -->|03| doses[doses.parquet<br/>hourly dose signals]
    obs -->|04| tuples[variants/name/tuples.parquet]
    doses -->|04| tuples
    cohort -->|04 split| tuples
    tuples --> ws2[workstream 2: baselines]
    cohort --> ws3[workstream 3: EHR2Path]
```

Every stage takes `--data demo|full`, reads and writes under `processed_dir(mode)`, and
takes its thresholds from `configs/data/<mode>.yaml`. Run on the demo:

```
python scripts/00_download_demo.py --data demo
python scripts/01_build_db.py      --data demo
python scripts/02_extract_cohort.py --data demo
python scripts/03_build_hourly.py  --data demo
python scripts/04_build_variant.py --data demo --variant default
pytest
```

## Stages

| # | Stage | One line | Code |
|---|---|---|---|
| 00 | Download | Fetches the open demo and checks the needed tables are present. Full data is placed by a human on the cluster. | `scripts/00_download_demo.py` |
| 01 | Database | Loads every CSV and runs the 65 mimic-code concepts so derived tables match published work. | `data/build_db.py` |
| 02 | Cohort | Sepsis-3 adults, earliest qualifying ICU stay per patient, onset within 24 h before ICU admission, no comfort-care switch in the window. | `data/cohort.py` |
| 03 | Hourly observations | One row per stay-hour; every clinically meaningful column of the mimic-code derived tables (100 on the demo), one hourly rule per group, readings outside plausible ranges dropped first, NaN when nothing valid was measured; lookback rows before the trajectory for seeding. | `data/observations.py` |
| 03 | Hourly doses | Per hour: norepinephrine-equivalent rate, per-agent vasoactive rates, antibiotic flag, one fluid volume per order category (crystalloid, bolus, colloid, blood). | `data/doses.py` |
| 04 | Variant | Carry forward, flags, feature subset, action composition, step aggregation; then split, bins on training rows, rewards, imputation; written in `schema.py` order. | `data/variant.py`, `data/tuples.py`, `data/rewards.py` |

Shared outputs in `processed_dir(mode)`: `mimic.duckdb`, `cohort.parquet` with
`cohort_summary.json`, `observations.parquet`, `doses.parquet`. Each variant writes its own folder
`processed/variants/<name>/` with `tuples.parquet`, `action_bins.json`, `impute_medians.json`,
`tuples_summary.json` and a copy of its config, `variant.yaml`. Next to them, `states.parquet` and
`actions.parquet` are the variant's hourly inputs to the tuple file: states after carry-forward,
flags and feature selection, actions after composition, both before the step aggregation and the
bins. Open them to see what a variant's choices did. The summary carries the
variant's name and a hash of its config, so a result can always name the dataset it used.
Demo, `default` variant: 47 stays, 2,080 rows, 88 state columns.

## What a variant controls

Everything in `configs/variants/<name>.yaml`; `default` reproduces the pipeline as it was
before variants existed (hourly steps, every observation, 5 x 5 actions, +1 / -1 reward).

| Key | Choice |
|---|---|
| `step_hours` | decision step; hours aggregate to it |
| `state.features` | which observation columns are state (null = all) |
| `state.carry_forward_hours` | per group, how long a reading stays valid |
| `state.measured_flags` | keep `<feature>_measured`, 1 when measured anywhere in the step |
| `state.aggregate` | state of a step: `first`, `mean` or `last` hour |
| `state.impute` | `train_median` or `none` |
| `actions.vaso`, `actions.fluid` | hourly signals summed into each dose, step aggregate (`sum`, `max`, `mean`), bin count |
| `reward.outcome`, `reward.scale` | sign source and terminal magnitude |

Not variant, by design: the cohort, the hourly extraction rules, and the split. Changing those
changes the population or the facts, and goes through `docs/decisions.md`.

## Hand-offs

- **To workstream 2 (Jesuino):** `processed/variants/<name>/tuples.parquet`, columns per
  `sepsis_mpc/data/schema.py`. Next state is the next row of the same stay unless `done` is
  set. `action_bins.json` and `impute_medians.json` sit next to it. Record the variant name
  and hash from `tuples_summary.json` with every result.
- **To workstream 3 (Francisco):** the `stay_id` column of `cohort.parquet` restricts
  EHR2Path's extraction. In return the pipeline needs EHR2Path's released split: the
  `precomputed_data` folder (`train/val/test_paths.json`) named by `split.released_lists`.

## Open decisions

Each is a config change and a rerun unless marked **schema**, which needs all three owners.

| Stage | Item | Question | Where |
|---|---|---|---|
| 02 | A-section | 24 h onset tolerance and comfort-care exclusion against the AI Clinician recipe | `data_choices.md` A |
| 03 | B4 | keep the near-constant vital indicators? | B4 |
| 04 | C5 | add cumulative fluid intake as a state feature? | C5 |
| 03 | C2 | blood products in or out of the fluid action? (now a variant choice: add `fluid_blood` to `actions.fluid.source`) | C2 |
| 04 | D9 | in-hospital or 90-day mortality? | D9 |
| 04 | D4 | primary evaluation metric (step settled: 4 h) | D4 |
| 04 | D5 | state at step start or step mean when aggregating (now `state.aggregate`) | D5 |

Items marked *(verify)* in `data_choices.md` are claims about the AI Clinician paper that
nobody has checked against the supplement yet.

## Not yet done

- Behaviour changes decided 2026-11-05 (`docs/decisions.md`): a 4 h, +/-100 variant as the
  baseline's default; generic action components with `N_ACTIONS` derived from the bins
  (**schema**); state scaling fitted on train; the step-to-hourly action expansion rule for the
  simulator.
- Cluster run list for the full data (humans only; see `data/README.md`).
- Download EHR2Path's `precomputed_data.zip` and point `split.released_lists` at it (format settled 2026-11-03, `docs/decisions.md`).
- Resolution of the items above; most are a YAML edit and `python scripts/04_build_variant.py`.
