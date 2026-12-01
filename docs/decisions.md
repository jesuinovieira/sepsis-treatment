# Decisions

- Major project and design decisions only: one short line each, newest first.
- Results live in the run folders and in `docs/analysis.md`. Older, longer entries: `git log -p docs/decisions.md`.

## Project

- 2026-11-17: the simulator is the data source; MIMIC-IV only grounds it. EHR2Path on hold. (team)

## Simulator

- 2026-11-19: frozen as tag `sim-v1` (sim hash `e0fa69cea89b`). Any change means a new tag and a rerun. (JV)
- 2026-11-18: grounded on MIMIC-IV septic shock (vasopressor and lactate > 2 in 24 h, no CVICU, clock at the first vasopressor). (JV)
- 2026-11-18: the scripted clinician acts at random 20% of the time. (JV)
- 2026-11-16: 48 h of decisions, then 120 h untreated follow-up; mortality = 1 - exp(-damage) at the end. (JV)

## Learning problem

- 2026-11-19 (M3), closed 2026-12-01: code the vasopressor action as a change (down, hold, small up, big up), not a level. Tested in the ablation, not adopted for the window learners; future work. (JV)
- 2026-11-16: reward = minus the damage added in each window, undiscounted. (JV)
- 2026-11-14: fluid action = litres started in the window, given as 0.5 L boluses. (JV)

## Policies

- 2026-11-21: one planner for every model (P1, P2): replan every hour over the learners' 12 actions, minimizing final damage. (JV)
- 2026-11-21: learners FQI, CQL and BC, on the same tables. (JV)

## Evaluation

- 2026-12-01: Q2 figures are drawn from the last run (learners tuned on seeds 100-102); the ablation's level-coded window cells come from the runs before tuning, so every cell keeps one recipe. (RC)
- 2026-12-01: Q2 on the MPC policies: each is replayed on the held-out logs at every hourly decision and scored on previous states with the same WIS and FQE. (RC)
- 2026-12-01: ablation of the event-clock learner: FQI on windows and on the event clock, each with the vasopressor action as a level and as a change (M3), then with the four chart features. (RC)
- 2026-11-28: Q2 on the event clock: one row per clinician decision (each pressure reading), where the clinician's exact probabilities apply; a clinician copy and FQI decide at every reading, which is also Q1's optional step. (RC)
- 2026-11-28: Q2 repeated with the clinician acting at random 0% and 40% of the time, next to 20%. (RC)
- 2026-11-28: Q2 headline: WIS softened to 0.99 with the cross-fitted classifier, replacing strict WIS; FQE with trees. (RC)
- 2026-11-28: Q2 adds the echo, a warning sign of wrong timing that needs no ground truth. (RC)
- 2026-11-23: FQE runs to convergence; earlier FQE numbers are superseded. (RC)
- 2026-11-20: strict WIS is the headline; the AI Clinician's softened WIS is a second column. (RC)
- 2026-11-19: off-policy estimates of mortality: WIS and FQE on the held-out logs; behaviour probabilities from a classifier, cross-fitted by patient. (RC)
- 2026-11-19: 20 seeds; per seed 3,000 train, 1,000 held-out and 1,000 test patients; same patients and charting noise for every policy; score = true mortality. (JV)

## Infra

- 2026-11-23: trained learners cached per seed and retrained when their code changes; every row records training and inference compute. (JV)
- 2026-11-12: simulator code copied in, not a submodule. (JV)
- 2026-11-09: an AI session may run scripts on full data and read printed aggregates; it never reads the data. (team)

## MIMIC-IV pipeline (on hold)

- 2026-11-08: facts at native resolution; window and clock chosen per variant. (RC, team)
- 2026-11-05: AI Clinician setup first: 4 h steps, zero + quartile bins, terminal reward. (WS2, RC)
- 2026-11-01: vasopressor = max norepinephrine-equivalent rate; fluid = crystalloids, boluses and colloids. (RC)
- 2026-10-28: cohort = Sepsis-3 adults, earliest stay; time zero = suspicion of infection. (RC)
