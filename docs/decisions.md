# Decisions log

Dated record of gate outcomes and changes to anything shared between workstreams
(tuple schema, cohort definition, action binning, reward, split). Newest first.

| Date | Area | Decision | By |
|---|---|---|---|
| 2026-10-28 | infra | Repo scaffolded with three workstreams; credentialed data guarded by hook + runtime check | RC |
| 2026-10-28 | data | Split: pending. Own 70/15/15 by `subject_id` vs. EHR2Path's released split (required if the released model is evaluated on our cohort) | open |

## Gates (fill in when reached)

- [ ] EHR2Path port reproduces paper next-step metrics with the released adapter. Date, numbers, upstream commit:
- [ ] Cohort statistics on full data match published AI Clinician cohorts. Date, counts:
- [ ] Counterfactual dose check (later phase). Date, verdict:
