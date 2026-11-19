# Decisions

- Dated, newest first. Full wording of older entries: `git log -p docs/decisions.md`.
- Log here: gate outcomes and changes to the simulator, harness, schema, cohort, actions or reward.

## Project

- 2026-11-17: the simulator is the data source. No training on MIMIC-IV; it only grounds the simulator. EHR2Path on hold. (team)

## Simulator

- 2026-11-16: shared harness. Per seed: 3,000 train logs, 1,000 held-out logs, 1,000 test patients, cached. (JV)
- 2026-11-16: same charting noise for every policy (common random numbers). (JV)
- 2026-11-16: clinician logs the probability of each action (`Log.act_prob`). (JV)
- 2026-11-16: fluid leaves as urine (`K_URINE` 0.2/h above normal, less at MAP < 65). Edema stops growing. (JV)
- 2026-11-16: 48 h of decisions, then 120 h follow-up. Mortality = 1 - exp(-damage) at the end. (JV)
- 2026-11-16: FQI undiscounted by default; 0.99/h kept as a check. A 48 h cut with 0.99/h hid fluid's late harm. (JV)
- 2026-11-14: fluid action = litres started in the window, played back as 0.5 L boluses. Same meaning at every bin size. (JV)
- 2026-11-12: simulator starter code copied in, not a submodule. Not settled. (JV)

## Infra

- 2026-11-09: an AI session may run scripts in full mode and read printed aggregates. Never reads the data. (team)
- 2026-11-09: `paths.py` hides error messages in full mode inside an AI session. (JV)
- 2026-11-09: package renamed `sepsis_mpc` -> `sepsis`, grouped by role. (RC, JV)
- 2026-10-28: mimic-code pinned at `303d26c` (DuckDB concepts postdate v3.0.1). (RC)

## MIMIC-IV pipeline (on hold)

- 2026-11-09 open: fluid decision is bolus volume vs maintenance drip. Two components, or bolus as action? (RC)
- 2026-11-09: fluid aggregate is `sum` (mL per step) or `rate` (mL/h); `event` uses `rate`. (RC, JV)
- 2026-11-09: hospital labs joined on `subject_id` + window, so ED labs are kept. (RC, JV)
- 2026-11-09: antibiotics joined on `hadm_id`, so ED and ward orders are kept. (RC, JV)
- 2026-11-08: event clock and `dt_hours` column (schema). Discount by `GAMMA ** dt_hours`. (RC, team)
- 2026-11-08: window and clock are variant choices. Cohort keeps the whole stay. (RC)
- 2026-11-08: facts at native resolution: `readings.parquet`, `intervals.parquet`. (RC, team)
- 2026-11-05: variant layer, one YAML per learning problem. (RC)
- 2026-11-05: AI Clinician first: 4 h step, zero + quartile bins, terminal reward. (WS2, RC)
- 2026-11-01: vasopressor = max norepinephrine-equivalent rate; fluid = crystalloids, boluses, colloids. (RC)
- 2026-10-28: cohort = Sepsis-3 adults, earliest stay, onset from 24 h before ICU; time zero = suspicion. (RC)
