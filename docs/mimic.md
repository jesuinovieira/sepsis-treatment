# MIMIC-IV

## Status

- On hold since 2026-11-17: no training on MIMIC-IV.
- Used only to compare real care with the simulator: `scripts/mimic/05_practice_stats.py`, which reads the outputs of scripts 01 to 03.
- Future work, used by no result: `scripts/mimic/04_build_variant.py`, `sepsis/mdp/`, `configs/variants/`.
- Access rules: `CLAUDE.md`. Demo on laptops; full data on the Mila cluster only.

## The data

- ICU records, Beth Israel Deaconess, Boston, 2008-2019.
- Demo: 100 patients, open, same schema. Full: ~300k patients, credentialed.
- IDs: `subject_id` (person) > `hadm_id` (admission) > `stay_id` (ICU stay).
- `hosp/`: labs, cultures, orders. `icu/`: vitals, infusions, urine, procedures.
- Dates shifted per patient. Ages over 89 capped.
- Raw tables are messy; mimic-code (submodule, pinned) cleans them into derived tables.

## Sepsis-3

- Suspicion of infection: antibiotic and culture close in time. Earlier of the two = suspicion time.
- Organ dysfunction: SOFA >= 2 from 48 h before to 24 h after suspicion.
- Time zero (`onset_time`) = suspicion time, as Sepsis-3 and the AI Clinician.

## Cohort (`02_extract_cohort.py`)

- Sepsis-3, age >= 18.
- Earliest Sepsis-3 ICU stay per patient.
- Onset from 24 h before ICU admission to ICU discharge (ED antibiotics often come first).
- Comfort care is not a filter: `cmo_time` recorded, the variant decides.
- Outcome: `died_in_hospital`; `dod` kept for 90-day mortality.
- Demo: 47 stays, mean age 63.5, mortality 21%.

## Actions

- Vasopressor: norepinephrine-equivalent rate (mcg/kg/min).
- Fluid: crystalloids, IV boluses, colloids from `inputevents`. Blood optional.

## Pipeline

```bash
uv run python scripts/mimic/00_download_demo.py  --data demo
uv run python scripts/mimic/01_build_db.py       --data demo   # DuckDB + mimic-code
uv run python scripts/mimic/02_extract_cohort.py --data demo   # cohort.parquet
uv run python scripts/mimic/03_build_facts.py    --data demo   # readings, intervals
uv run python scripts/mimic/04_build_variant.py  --data demo --variant default   # future work
uv run python scripts/mimic/05_practice_stats.py --data demo   # after --data sim
```

- Shared outputs in `data/<mode>/processed/`, built once per mode.
- `readings.parquet`: every measurement with its time.
- `intervals.parquet`: every infusion with start and end.
- A variant (`configs/variants/<name>.yaml`) sets window, clock, features, carry-forward, actions, bins, reward.
- `default`: AI Clinician (72 h, hourly, 46 features, 5 x 5 actions, +/-1).
- `event`: a step at each prompt (lab, abnormal vital, dose change).
- Variant output: `processed/variants/<name>/tuples.parquet`; columns fixed by `sepsis/mdp/schema.py`.
- Record the variant hash and `data_hash` with every result.
- Full data: a human downloads it on the cluster with their own PhysioNet login. Never scripted.

## Open

- Fluid decision: bolus volume vs maintenance drip (`decisions.md`, 2026-11-09).
