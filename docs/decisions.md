# Decisions

- Dated, newest first. Full wording of older entries: `git log -p docs/decisions.md`.
- Log here: gate outcomes and changes to the simulator, harness, schema, cohort, actions or reward.

## Project

- 2026-11-17: the simulator is the data source. No training on MIMIC-IV; it only grounds the simulator. EHR2Path on hold. (team)

## Simulator

- 2026-11-21: P3 over 20 seeds (`learners.yaml`, runs `2026-11-21-learners-v1`, with sweep v4 for FQI; same patients). Mortality 4/2/1 h: the clinician's rules deciding every window 0.46/0.38/0.34 (every reading 0.33); FQI corrected 0.40/0.40/0.42; CQL 0.36/0.39/0.61; BC 0.40/0.43/0.64; clinician as logged 0.42. Finer bins help the rules but no learner; CQL at 4 h is the best learner. Sampled BC at 4 h 0.49, worse than greedy BC and the clinician it copies. Seed 0 reproduces `tmp/learners/p3.jsonl` exactly for BC and CQL 4 h. Site page Results > Over seeds lists all 21 policies. (JV)
- 2026-11-21: harness policies `cql`, `bc` and `clinician_window` (P3's learners and the grid clinician, moved from `tmp/` to `sepsis/policies/`; config `learners.yaml`). `bc` with `sample: true` draws each window's action from the cloned probabilities and exposes `action_probs`: the WIS control (RC's suggestion). `clinician_window` subclasses `sim.Clinician`, so the simulator and its cache are unchanged; its random stream differs slightly from `tmp/binning/grid_clinician.py`. (JV)
- 2026-11-20: PR #6 review checks, no simulator change. Follow-up cutoff (all infusions stop at 48 h; `tmp/followup/sim_v1.py`, 5 seeds): 24% of the clinician's patients and 62-69% of corrected-table FQI's are still on vasopressor at 48 h, but under 2% of those stable at 48 h then drop below 65; hypotension after the cutoff costs at most 0.25 mortality points (1 point for usual-table FQI), so no clinician takeover in the follow-up. Window counts (`05_practice_stats.py`, MIMIC-IV septic shock vs sim, 4/2/1 h): a vasopressor rise or bolus follows a low MAP inside the same window in 55/42/29% vs 89/81/68% (the simulated clinician answers every low reading); a treatment change comes before the window's first MAP reading in 24/30/41% vs 0% (it acts only at a reading). The first makes the simulator harder for window tables, the second easier; both kept, noted as limitations. Bolus starts in 48 h on the demo: 115 by order category, 153 by mimic-code's 248 mL/h rule, 135 by ours (at least 250 mL within 1 h). Lactate result lag is 30 min in the simulator vs about 1 min (blood gas): a sim-v2 candidate, minor since the clinician does not use lactate. (JV, RC)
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
