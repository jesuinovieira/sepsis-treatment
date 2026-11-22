# Decisions

- Dated, newest first. Full wording of older entries: `git log -p docs/decisions.md`.
- Log here: gate outcomes and changes to the simulator, harness, schema, cohort, actions or reward.

## Project

- 2026-11-17: the simulator is the data source. No training on MIMIC-IV; it only grounds the simulator. EHR2Path on hold. (team)

## Simulator

- 2026-11-19: M2, outcome-only reward (`tmp/reward/terminal.py`, 5 seeds). FQI on the corrected table with zero reward in every window and -10 x death (or its probability) at the end, as MIMIC-IV studies do: 4 h 0.45 (dense damage reward 0.40), 1 h 0.85 (dense 0.41), clinician as logged 0.42. Our dense hidden-damage reward is optimistic; the finer-bins failure would be worse on real data. (JV)
- 2026-11-19: S1, simulator frozen as tag `sim-v1`: `sepsis/sim/model.py` and `sim.py`, sim hash `e0fa69cea89b` (the hash every run manifest records; sweep v4 ran on it). Any change there means a new tag and rerunning. Not frozen: the tables and action coding (`binning.py`, M3), the learners and the evaluation. (JV)
- 2026-11-19: dose levels in MIMIC-IV septic shock. In windows that start with MAP below 60 on vasopressor, the dose rises in 34/45/57% of 1/2/4-h windows but the level (0.1/0.25 edges) in only 8/13/21%; AI-Clinician-style quartile levels 11/17/26%. Ours: 50/71/83% vs 16/28/43%. So levels hide even more of real titration than of ours; the simulator is conservative, and we do not ground it further (that would only strengthen the finding). Proposed for the finer-bins work: code the vasopressor action as a change (down, hold, small up about +0.05, big up about +0.1), sizes from MIMIC-IV. (JV)
- 2026-11-19: P3, M1, E1, E2. P3: CQL and behaviour cloning on the same tables (`tmp/learners/cql_bc.py`, 5 seeds): 4/2/1 h CQL 0.36/0.38/0.62, BC 0.40/0.44/0.65, FQI 0.40/0.39/0.41. The clinician's own rules deciding every 1/2/4 h: 0.34/0.37/0.45 (every reading 0.32), so finer bins could help, but no learner gets it. Cause: at 1 h the clinician raises the dose in 56% of low-pressure windows on vasopressor, yet the level rises in 16%; learners follow "hold". The action coding (M3) decides the bin-size result. M1: learners see the 7 chart features (checked against `binning.FEATURES`); MPC and learned-model inputs come with P1-P2. E1: 20 seeds, 3,000/1,000/1,000 patients, the same patients and reading errors for every policy (checked in the harness). E2: mortality after the follow-up; off-policy estimates should score each stay by 1 - e^-D, not the summed reward, which tracks damage. (JV)
- 2026-11-19: S3-S5. S3: every harness row reports mortality in six patient groups (fluid response, antibiotic timing, severity); the ranking holds in each. S4: some patients are charted every 30 min after a normal reading (per-patient chance U(0, 1)^2), as in MIMIC-IV septic shock (readings per 48 h 53/58/67 vs 49/55/65); no missed readings or more jitter, real gaps rarely exceed an hour. S5 skipped: SOFA and perfusion restate the chart; our urine is zero 98% of the time vs 0.52 mL/kg/h in MIMIC-IV, and fixing that needs a new volume balance. 20-seed sweep v4: clinician as logged 0.42 (no random actions 0.33); corrected table 4/2/1 h 0.40/0.40/0.42; usual table 0.74/0.65/0.83. Finer bins no longer help. (JV)
- 2026-11-18: 20-seed sweep on the grounded simulator (`outputs/sim/runs/2026-11-18-sweep-v3`). Mortality: no treatment 0.94, clinician as logged 0.40 (no random actions 0.33); FQI corrected table 4 h 0.41, 2 h 0.37, 1 h 0.38; usual table 4 h 0.74, 2 h 0.62, 1 h 0.84; 4 h without the support constraint 0.48. Correcting the table matters most; finer bins now help a little. (JV)
- 2026-11-18: simulator grounded on MIMIC-IV septic shock (vasopressor and lactate > 2 in the first 24 h, cardiac surgery unit excluded, 3,089 stays, clock at the first vasopressor; `scripts/mimic/05_practice_stats.py`, aggregates only). Changed: lactate starts at its steady state and clears at about 14%/h; pressure is charted hourly and a low reading is rechecked after 15 min with probability 0.35; lactate is repeated every 3 h while above 2; the clinician starts the vasopressor at 0.1 and weans 5 mmHg above target. Kept, with reasons: antibiotic timing (a hidden effect onset; earlier onset drops mortality from 0.43 to 0.25), treatment responses (noisy observational estimates; dose and volume levels match), recovery speed, bolus size (volume matches), 20% random actions (MIMIC's actions against the protocol are partly artefacts of charting and drug switching). (JV)
- 2026-11-16: shared harness. Per seed: 3,000 train logs, 1,000 held-out logs, 1,000 test patients, cached. (JV)
- 2026-11-16: same charting noise for every policy (common random numbers). (JV)
- 2026-11-16: clinician logs the probability of each action (`Log.act_prob`). (JV)
- 2026-11-16: fluid leaves as urine (`K_URINE` 0.2/h above normal, less at MAP < 65). Edema stops growing. (JV)
- 2026-11-16: 48 h of decisions, then 120 h follow-up. Mortality = 1 - exp(-damage) at the end. (JV)
- 2026-11-16: FQI undiscounted by default; 0.99/h kept as a check. A 48 h cut with 0.99/h hid fluid's late harm. (JV)
- 2026-11-14: fluid action = litres started in the window, played back as 0.5 L boluses. Same meaning at every bin size. (JV)
- 2026-11-12: simulator starter code copied in, not a submodule. Not settled. (JV)

## Planning (Q3)

- 2026-11-22: oracle with FQI's 12 actions in the harness (`oracle_levels`, search in `sepsis/policies/search.py`): true model and state, the seed's own action coder, no support constraint. 4 h: branch and bound (Poole and Mackworth 3e, 3.6.2) bounded by the damage so far, valid because damage never decreases; a narrow first pass (64 partial plans per patient, ours, no source) gives the bound, a second pass (2,000) proves the plan where the tree fits. 1 h: the tree does not fit (0 of 6 patients), so greedy descent (same book, 4.6.1) runs from two starts and the better result is kept per patient: the 4 h plan rewritten hourly, and the 1 h any-dose plan rounded to the actions (`search.sum_up`: fluid by the volume still owed, the idea of sum-up rounding, Sager, Bock and Diehl 2012; vasopressor to the nearest level, ours). Best found, not proven. Check on seed 0 with 200 test patients (not a result): mortality any dose 1 h 0.120, FQI actions 4 h 0.147 (proven on 94% of patients), FQI actions 1 h 0.142, clinician without random actions 0.342, FQI `align=before` 4 h 0.419 and 1 h 0.456. Most of FQI's distance from the ceiling is not its coarse actions. Rounding alone is poor on the same patients (5-min integration): nearest level 0.247 at 4 h and 0.556 at 1 h, by the volume owed 0.190 and 0.177. Rounding then descent: 0.150 at 4 h, where branch and bound gives 0.1475 and stays alone; 0.1437 at 1 h, where the 4 h start alone gave 0.144, hence both starts. Search time per 200 patients on a laptop: 3 min at 4 h; about 11 min per descent at 1 h, plus one more any-dose search. (EL)
- 2026-11-22: any-dose oracle in the harness (`sepsis/policies/oracle.py`, config `oracle`): true model, true state, one plan per test patient. It decides on FQI's clock and gives fluid as FQI's actions are played: a volume per window (up to 1 L per hour) from the start of the window at the bolus rate, and a vasopressor rate (up to 1.0) held throughout. So every plan with FQI's 12 actions is also an any-dose plan, and the any-dose row is handed that plan and the plan of each longer window: it is never worse than them. A first version held one fluid rate per hour, which FQI's bolus is not a case of; replaced. Check on seed 0 with 200 test patients (not a result): mortality any dose 4 h 0.128, 1 h 0.120, 5 min 0.119. Best plans found, not proven optimal. About 4.5 min of search per 200 patients and row on a laptop: the 20 seeds of 1,000 are a cluster job. (EL)
- 2026-11-21: MPC cost and search fixed (`sepsis/policies/mpc.py`), measured on 6 simulated patients, 48 h, 30-min blocks. The clinician-pace and clinician-dose plans of the first version were removed on 2026-11-22: no row uses them since the ladder took FQI's actions. Integration steps above one tick are refused: a 15-min tail gave NaN with vasopressor running; 5-min steps stay within 0.011 damage of 1-min steps (64 patients). The any-dose search from all zeros stopped short (mean damage 0.055 at 600 steps) and was beaten by narrower plans on 3 patients; from the clinician's treatment or a small constant dose it reaches 0.043, and three starts agree to 0.001. So the ceiling runs from several first guesses (`from_starts`) and keeps any narrower plan that beats it (`keep_best`). Not proven optimal. (EL)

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
