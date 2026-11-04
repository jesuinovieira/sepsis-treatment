# Decisions log

Dated record of gate outcomes and changes to anything shared between workstreams
(tuple schema, cohort definition, action binning, reward, split). Newest first.

Preliminary choices awaiting team review, each with alternatives and what the reference papers
did, are in `docs/data_choices.md`. Confirmed ones move here with a date.

| Date | Area | Decision | By |
|---|---|---|---|
| 2026-11-03 | data | Feature list (B5) compatible with EHR2Path: it predicts all 46 features or inputs they derive from. No change to `states.features`. Workstream 2 still to confirm. | WS3 |
| 2026-11-03 | data | Released split format (review of PR #2 by workstream 3). The lists are not in `third_party/EHR2Path`: they are `train_paths.json`, `val_paths.json`, `test_paths.json` in `precomputed_data.zip` of EHR2Path's public `data` release, unzipped to `outputs/ehr2path/release/precomputed_data/`. Each is a JSON list of `/stay_<subject_id>_<hadm_id>.json`; split = list membership, `subject_id` = first number. The `*_sample_timepoint_paths*` files are not a split. `read_released_split` reads that folder; `split.released_lists` names it. A patient in several lists counts as train. | RC, WS3 |
| 2026-11-01 | data | Tuple file built (`sepsis_mpc/data/tuples.py`, `rewards.py`; keys under `tuples:` and `split:`). Schema unchanged. Reward 0 / +1 / -1 at the last row from `died_in_hospital`; `done` there. Decision step is a config key (default 1 h; state at step start, fluid summed, vasopressor maxed). Next state implied by row order. Split: released lists when configured, else per-subject hash split (seed 0, 70/15/15); demo is all fallback. Bins fitted on training rows. NaN state features filled with the training-split median, indicators kept. Open: D6, D8, D9 in `docs/data_choices.md`. | RC |
| 2026-11-01 | data | Action definition (`sepsis_mpc/data/actions.py`, keys under `actions:` in the configs). Vasopressor = max norepinephrine-equivalent rate (mimic-code) overlapping the hour. Fluid = `inputevents` volume in order categories crystalloids, IV bolus, colloids, prorated over overlapped hours; blood products off (toggle); citrate, KCl/Mg boluses and piggybacks excluded. Bins: 0 plus quartiles of non-zero doses, `action = vaso_bin * 5 + fluid_bin`, edges saved to `action_bins.json`. Preliminary; open points C4 (trivial maintenance volumes) and C5 in `docs/data_choices.md`. | RC |
| 2026-10-28 | data | Cohort definition (`sepsis_mpc/data/cohort.py`, keys under `cohort:` in the configs). Onset = suspected-infection time from mimic-code `sepsis3` (Sepsis-3 time zero). Window = onset - 24 h to onset + 48 h, hours 0..71. Trajectories start at max(window_start, ICU admission) because vitals and infusions are not recorded before the ICU, so pre-ICU hours would show false zero actions (`clip_trajectory_start_to_icu`, flag kept for comparison). Hour numbering still counts from window_start. Onset may precede ICU admission by up to 24 h (ED antibiotics; 43% of demo stays), must precede ICU discharge. First stay = earliest Sepsis-3 ICU stay per `subject_id`, not mimic-code's per-admission flag. Exclude stays whose code status becomes comfort-measures-only inside the window. Demo: 62 Sepsis-3 stays -> 47 in cohort. | RC |
| 2026-10-28 | infra | mimic-code pinned at `303d26c` (2026-09-01, after v3.0.1). Head chosen over the tag because the DuckDB build with translated concepts (`mimic-iv/concepts_duckdb`) postdates v3.0.1. Sepsis-3 cohort, hourly SOFA and norepinephrine-equivalent dose come from its SQL, run unmodified. | RC |
| 2026-10-28 | infra | Repo scaffolded with three workstreams; credentialed data guarded by hook + runtime check | RC |
| 2026-10-28 | data | Split: use EHR2Path's released train/val/test split, read from `third_party/EHR2Path`, not a split of our own. Reason: the released model has seen every patient in its training split, so evaluating it on our cohort requires its own held-out patients. Cohort stays with no split assignment in the released lists are dropped from val/test and must not be used for evaluation. Demo patients are assigned by `subject_id` lookup in the same lists; demo-only patients absent from them fall back to a seeded 70/15/15 split so the demo pipeline still runs. | RC |

## Gates (fill in when reached)

- [ ] EHR2Path port reproduces paper next-step metrics with the released adapter. Date, numbers, upstream commit:
- [ ] Cohort statistics on full data match published AI Clinician cohorts. Date, counts:
- [ ] Counterfactual dose check (later phase). Date, verdict:
