# Data pipeline

What runs, in what order, and what each step produces. Why each choice was made:
`docs/data_choices.md`. What the data is: `docs/data_primer.md`. What was decided and
when: `docs/decisions.md`. How to install: `README.md`.

## The idea

The pipeline has two parts.

The first part records **facts**: which patients are in the study, every measurement with
its time, every infusion with its start and end, and which patients are held out for
testing. It is built once per dataset (demo or full) and shared by everyone.

The second part turns the facts into a **learning problem**: which measurements are the
state, how empty hours are filled, which doses are the actions, how long a decision step
is, what the reward is. Every one of those choices lives in one small YAML file called a
variant. Building a variant takes seconds, so trying other choices is a new file and one
command, and every method in a comparison reads the same variant.

```mermaid
flowchart LR
    raw[(raw CSVs)] -->|01| db[(mimic.duckdb)]
    db -->|02| cohort[cohort.parquet]
    cohort -->|03| readings[readings.parquet<br/>what was measured, when]
    cohort -->|03| intervals[intervals.parquet<br/>what was given, from when to when]
    readings -->|04| tuples[variants/name/tuples.parquet]
    intervals -->|04| tuples
    cohort -->|04 split| tuples
    readings -.->|03 views| views[observations.parquet<br/>doses.parquet<br/>per patient-hour, to look at]
    intervals -.-> views
    tuples --> ws2[workstream 2: baselines]
    cohort --> ws3[workstream 3: EHR2Path]
```

## Run it on the demo

```
uv run python scripts/00_download_demo.py  --data demo
uv run python scripts/01_build_db.py       --data demo
uv run python scripts/02_extract_cohort.py --data demo
uv run python scripts/03_build_hourly.py   --data demo
uv run python scripts/04_build_variant.py  --data demo --variant default
uv run pytest
```

Every script takes `--data demo|full`. Steps 00 to 03 read `configs/data/<mode>.yaml`.
Step 04 also reads `configs/variants/<name>.yaml`.

## Steps

| # | Step | What it does | Code |
|---|---|---|---|
| 00 | Download | Gets the public demo and checks the tables we need are there. For the real data a human copies it to the cluster. | `scripts/00_download_demo.py` |
| 01 | Database | Loads every CSV into one DuckDB file and runs the mimic-code recipes, the community's standard way of turning raw charting into clean tables. | `data/build_db.py` |
| 02 | Cohort | Picks the patients: adults with Sepsis-3 sepsis, first ICU stay, onset no more than 24 h before ICU admission. The whole stay is kept; the time of a comfort-care order is recorded so a variant can decide what to do with it. | `data/cohort.py` |
| 03 | Facts | Every measurement with its timestamp (`readings.parquet`) and every infusion or status record with its start and end (`intervals.parquet`), over the whole ICU stay plus 48 h before admission. Impossible readings are dropped here. | `data/facts.py` |
| 03 | Hourly views | The facts summarised per patient-hour, to look at: what was measured (`observations.parquet`, about 100 columns) and what was given (`doses.parquet`, 13 signals). Each measurement type has its own hourly rule: average for monitored vitals, latest value for labs, worst value for the coma score, total for urine. Empty cell = nothing measured. Whole stay, hours counted from sepsis onset. Nothing downstream reads them; variants summarise the facts on their own clock. | `data/observations.py`, `data/doses.py` |
| 04 | Variant | Turns the facts into one learning problem, see below. | `data/variant.py`, `data/tuples.py`, `data/rewards.py` |

Step 04, in order:

1. Pick the part of each stay to use (the window), and drop or cut the stays with a comfort-care order, as the variant says.
2. Lay the clock over it. Fixed: steps of so many hours, aligned to onset. Event: a step at every prompt, where a prompt is a listed lab coming back, a listed vital outside its band, or a dose starting or stopping; prompts within a minimum gap merge, and a step is inserted whenever a maximum gap passes with nothing, standing in for rounds.
3. Give each patient to train, validation or test. Same split for every variant.
4. Summarise the readings in each step with one rule per measurement type, carry values forward into empty steps for a limited time, and mark each value as measured or carried.
5. Keep only the measurements this variant uses as state. Build the two actions from the interval records over each step.
6. Sort each dose into bins, zero plus quantiles, with the cut points chosen on training patients only. Combine the two into one action number.
7. Add the reward: zero every step, plus or minus one (or the chosen scale) at the end.
8. Fill remaining empty state cells with the training median.
9. Write everything to the variant's folder.

## Files

Shared, in `data/<mode>/processed/`:

| File | What |
|---|---|
| `mimic.duckdb` | the database |
| `cohort.parquet`, `cohort_summary.json` | one row per patient with onset, ICU times, outcome, comfort-care time, height and comorbidity index |
| `readings.parquet` | one row per measurement: patient, time, hours since onset, feature, value |
| `intervals.parquet` | one row per infusion or status record: patient, signal, start, end, value |
| `observations.parquet` | the readings per patient-hour, whole stay plus 48 h before admission; a view to look at, not read by step 04 |
| `doses.parquet` | the intervals per patient-hour: rates, volumes, flags; same status |
| `manifest.json` | provenance: raw-file checksums, mimic-code and repo commits, config hash, each output's rows and checksum, and the `data_hash` that names this build |

Per variant, in `data/<mode>/processed/variants/<name>/`:

| File | What |
|---|---|
| `tuples.parquet` | one row per decision step; columns fixed by `sepsis_mpc/data/schema.py`, including `dt_hours`, the step length, for discounting by elapsed time |
| `states.parquet` | one row per step: the state after summarising, carry-forward, flags and feature selection, before bins |
| `actions.parquet` | one row per step: the two composed doses before bins |
| `action_bins.json` | the bin cut points, fitted on training patients |
| `impute_medians.json` | the medians used to fill gaps |
| `tuples_summary.json` | counts, split sizes, the variant's name and a hash of its config |
| `variant.yaml` | a copy of the config that built this folder |
| `manifest.json` | provenance: variant hash, the `data_hash` of the shared layer it was built from, repo commit, each output's rows and checksum |

The variant hash and the `data_hash` together say exactly which dataset a result was trained
on: the variant hash alone does not change when the shared layer does. Record both with
every result. The states and actions files are there to look at: open them to see what the
variant's choices did before anything is binned.

Demo, `default` variant: 47 stays, 2,080 rows, 88 state columns.

## What a variant can change

Everything in `configs/variants/<name>.yaml`. The `default` variant uses the AI Clinician's
72 h window, hourly steps, the 46 draft features, the 5 x 5 action grid and a +1 / -1 reward.
The `event` variant uses the stay from 6 h before onset, event steps, the same features plus
measured flags and recency, for modelling the physician's decision process.

| Key | Choice |
|---|---|
| `window` | which part of the stay: start and end in hours since onset (null = the whole stay), and what a comfort-care order does |
| `step` | the clock: `fixed` steps of `hours` aligned to onset, or `event` steps with `triggers` (readings, bands, dose_change), `min_gap_hours` and `max_gap_hours` |
| `state.features` | which measurements are state (null = all of them) |
| `state.carry_forward_hours` | per measurement type, how long a value stays valid |
| `state.measured_flags` | keep a measured / carried mark per feature |
| `state.recency` | add `<feature>_age_hours`, hours since the feature was last read |
| `state.aggregate` | state of a multi-hour step: its first hour, the whole step, or its last hour |
| `state.summary` | per-type rule overrides for turning readings into a step value |
| `state.impute` | fill gaps with the training median, or leave them |
| `actions.vaso`, `actions.fluid` | which dose columns add up to each action, how they aggregate over a step, how many bins |
| `reward.outcome`, `reward.scale` | what decides the sign, and its size |

What a variant cannot change: the cohort, how the facts are extracted, and the
split. Those define the population and the facts, and a change goes through
`docs/decisions.md`.

## Hand-offs

- **Workstream 2 (Jesuino):** write a variant YAML with your choices, build it, read its
  `tuples.parquet`. The next state is the next row of the same stay unless `done` is set,
  and `dt_hours` is the time to it: discount a step by `GAMMA ** dt_hours`. Record the
  variant name and hash with every result.
- **Workstream 3 (Francisco):** the `stay_id` column of `cohort.parquet` says which stays
  to extract for EHR2Path. In return the pipeline needs EHR2Path's released split, the
  `precomputed_data` folder, named by `split.released_lists` in the mode config.

## Open questions

Each is a YAML edit and a rebuild unless marked **schema**, which needs all three owners.

| Item | Question | Where |
|---|---|---|
| A | onset tolerance and comfort-care exclusion versus the AI Clinician recipe | `data_choices.md` A |
| B4 | keep the near-constant vital flags? | B4 |
| B8 | plausible ranges are a draft; need a clinical read | B8 |
| C2 | blood products in or out of the fluid action? (a variant choice: add `fluid_blood`) | C2 |
| C5 | add cumulative fluid as a state feature? | C5 |
| D4 | the main evaluation metric (step settled: 4 h) | D4 |
| D5 | state at step start or step mean? (a variant choice: `state.aggregate`) | D5 |
| D9 | in-hospital or 90-day mortality? | D9 |

Claims about the AI Clinician paper marked *(verify)* in `data_choices.md` have not been
checked against its supplement yet.

## Not yet done

- The behaviour-with-timing analysis on the `event` variant: at each step, the probability that a dose changes given the state and the prompt, to learn which prompts drive decisions and how often decisions happen with no visible trigger.
- The decisions of 2026-11-05: a 4 h, +/-100 variant as the baseline default; state scaling fitted on train; action components with the action count read from the bins (**schema**); the rule for expanding a step action back into hourly doses for the simulator.
- Download EHR2Path's `precomputed_data.zip` and point `split.released_lists` at it.
- Cluster run list for the full data (humans only).
