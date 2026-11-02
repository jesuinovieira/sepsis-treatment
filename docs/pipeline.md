# Data pipeline: stages, files, open decisions

Workstream 1. One screen on what runs, in what order, and what is still to be decided.
Why each choice was made: `docs/data_choices.md`. What the data is: `docs/data_primer.md`.
What was decided and when: `docs/decisions.md`. How to install and run: `README.md`.

```mermaid
flowchart LR
    raw[(raw CSVs)] -->|01| db[(mimic.duckdb)]
    db -->|02| cohort[cohort.parquet]
    cohort -->|03a| states[states.parquet]
    states -->|03b| actions[actions.parquet]
    cohort --> tuples
    states -->|03c, 03d| tuples[tuples.parquet]
    actions --> tuples
    tuples --> ws2[workstream 2: baselines]
    cohort --> ws3[workstream 3: EHR2Path]
```

Every stage takes `--data demo|full`, reads and writes under `processed_dir(mode)`, and
takes its thresholds from `configs/data/<mode>.yaml`. Run on the demo:

```
python scripts/00_download_demo.py --data demo
python scripts/01_build_db.py      --data demo
python scripts/02_extract_cohort.py --data demo
python scripts/03_build_tuples.py  --data demo
pytest
```

## Stages

| # | Stage | Code | Reads | Writes | One line |
|---|---|---|---|---|---|
| 00 | Download | `scripts/00_download_demo.py` | PhysioNet | `raw/hosp`, `raw/icu` | Fetches the open demo and checks the needed tables are present. Full data is placed by a human on the cluster. |
| 01 | Database | `data/build_db.py` | raw CSVs, `third_party/mimic-code` | `mimic.duckdb` | Loads every CSV and runs the 65 mimic-code concepts so derived tables match published work. |
| 02 | Cohort | `data/cohort.py` | `sepsis3`, `icustay_detail`, `code_status` | `cohort.parquet`, `cohort_summary.json` | Sepsis-3 adults, earliest qualifying ICU stay per patient, onset within 24 h before ICU admission, no comfort-care switch in the window. |
| 03a | States | `data/states.py` | derived vitals, labs, SOFA, ventilation, weight | `states.parquet` | One row per stay-hour, 46 features carried forward for a bounded time, a measured flag per feature. |
| 03b | Actions | `data/actions.py` | `norepinephrine_equivalent_dose`, `inputevents` | `actions.parquet` | Max vasopressor rate and resuscitation fluid volume per hour. |
| 03c | Rewards | `data/rewards.py` | cohort outcome | columns in the tuple file | 0 per step, +1 / -1 with `done` on the last row. |
| 03d | Tuples | `data/tuples.py` | cohort, states, actions | `tuples.parquet`, `action_bins.json`, `impute_medians.json`, `tuples_summary.json` | Split by subject, aggregate to the decision step, bin on training rows, fill NaN with training medians, write in `schema.py` order. |

Stages 03a to 03d run from one script. Demo sizes: 47 stays, 2,080 rows, 88 state columns.

## Hand-offs

- **To workstream 2 (Jesuino):** `tuples.parquet`, columns per `sepsis_mpc/data/schema.py`.
  Next state is the next row of the same stay unless `done` is set. `action_bins.json` and
  `impute_medians.json` sit next to it.
- **To workstream 3 (Francisco):** the `stay_id` column of `cohort.parquet` restricts
  EHR2Path's extraction. In return the pipeline needs the released split as a
  `subject_id, split` file named by `split.released_lists` in the config.

## Open decisions

Each is a config change and a rerun unless marked **schema**, which needs all three owners.

| Stage | Item | Question | Where |
|---|---|---|---|
| 02 | A-section | 24 h onset tolerance and comfort-care exclusion against the AI Clinician recipe | `data_choices.md` A |
| 03a | B4 | keep the near-constant vital indicators? | B4 |
| 03a | B5, C5 | is the feature list right for the baselines and for what EHR2Path predicts; add cumulative fluid intake? | B5, C5 |
| 03b | C2 | blood products in or out of the fluid action? | C2 |
| 03b | C4 | fluid bins at hourly resolution: threshold then quartiles, or fixed clinical edges? | C4 |
| 03c | D9 | in-hospital or 90-day mortality? | D9 |
| 03c | D8 | window closing as terminal, or a `truncated` column? **schema** | D8 |
| 03d | D4 | decision step for the main comparison, and the primary evaluation metric | D4 |
| 03d | D5 | state at step start or step mean when aggregating | D5 |
| 03d | D6 | next state by row order or explicit columns? **schema** | D6 |
| 03d | D2 | layout of the released split file | D2 |

Items marked *(verify)* in `data_choices.md` are claims about the AI Clinician paper that
nobody has checked against the supplement yet.

## Not yet done

- Cluster run list for the full data (humans only; see `data/README.md`).
- EHR2Path submodule and the released split lists (workstream 3).
- Resolution of the items above; most are a YAML edit and `python scripts/03_build_tuples.py`.
