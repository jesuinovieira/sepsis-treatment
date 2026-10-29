# Data pipeline design choices (preliminary, for team review)

Every modelling choice in `sepsis_mpc/data/` that is not forced by the data, with the
alternative(s) and what the reference papers did. Status is **preliminary** until the team
confirms it; confirmed choices move to `docs/decisions.md` with a date. Where a config key
is named, switching is a YAML edit plus a rerun of the affected stages (minutes on the demo,
under an hour on full data); the cost of a late change is retraining downstream, not code.

Reference papers: **AIC** = Komorowski et al., *The AI Clinician*, Nat. Med. 2018 (MIMIC-III,
the design we mirror). **SA** = Wu et al., *SepsisAgent*, 2026 (GRU world model, our other
simulator). **E2P** = Pellegrini et al., *EHR2Path*, TMLR 2026. Statements about AIC are from
memory of the paper and its supplement and are marked *(verify)* where a teammate should
check the exact wording before we cite it on the poster. SA and E2P specifics are to be read
off their code once the submodules are added.

Demo numbers below are from `cohort_summary.json` and the states file (47 stays,
2,080 stay-hours). They show the pipeline works, not what the full cohort looks like.

---

## A. Cohort

### A1. Time zero is the suspected-infection time
- **Choice.** `onset_time` = `suspected_infection_time` from mimic-code `sepsis3`.
- **Why.** It is the Sepsis-3 definition's own time zero (Singer 2016) and what mimic-code
  reports; it is the earliest signal that a clinician acted on infection.
- **Alternative.** The time the SOFA criterion was met (`sofa_time`, also in the cohort
  file). Later by up to 24 h; closer to "organ dysfunction began".
- **Papers.** AIC: "presumed onset of sepsis" defined by the Sepsis-3 criteria *(verify which
  of the two times)*. SA: to check.
- **Change.** One line in `cohort.py` (`_CANDIDATES_SQL`); both timestamps are kept.

### A2. Window is 24 h before to 48 h after onset
- **Choice.** Hours 0..71 with onset at hour 24. Config `window_hours`, `window_hours_before_onset`.
- **Why.** Matches AIC, so results are comparable. The day before captures deterioration;
  the two days after are where dosing decisions matter most.
- **Alternative.** 0 to 72 h after onset (no lead-in); or a longer tail.
- **Papers.** AIC: 24 h before to 48 h after onset *(verify)*. E2P: 72 h rollouts (proposal).
- **Change.** Config keys, rerun from cohort.

### A3. Onset may precede ICU admission by up to 24 h
- **Choice.** Keep stays whose onset is between 24 h before ICU in-time and ICU out-time.
  Config `onset_max_hours_before_icu`.
- **Why.** 43% of demo onsets precede ICU admission (antibiotics start in the ED). Requiring
  onset inside the stay would drop them.
- **Alternative.** Strict inside-the-stay (set the key to 0); or no upper bound.
- **Papers.** AIC *(verify; MIMIC-III has the same ED pattern)*.
- **Change.** Config key.

### A4. Trajectories start at ICU admission when onset preceded it
- **Choice.** `trajectory_start = max(window_start, icu_intime)`. Config `clip_trajectory_start_to_icu`.
- **Why.** Before the ICU there are no vitals (`chartevents`) and no infusion records
  (`inputevents`). Those hours would show a deteriorating patient with a false zero dose, and
  a learner would credit the later dose start for the stabilisation.
- **Alternative.** Keep pre-ICU hours with all-missing features (flag off). AIC did not
  address this explicitly as far as we know *(verify)*.
- **Change.** Config flag. Hour numbering is unaffected either way.

### A5. One stay per patient: the earliest Sepsis-3 ICU stay
- **Choice.** Config `first_icu_stay_only`.
- **Why.** Independent trajectories; the split by `subject_id` cannot leak. mimic-code's
  `first_icu_stay` flag is per *admission* and was not used (bug found by the tests).
- **Alternative.** First-ever ICU stay only (drops patients whose first stay was not septic);
  or all stays with a split by patient.
- **Papers.** AIC *(verify whether first stay only)*.

### A6. Exclude comfort-measures-only inside the window
- **Choice.** Config `exclude_early_withdrawal_of_care`. Uses mimic-code `code_status.cmo`.
- **Why.** After the switch, vasopressors stop regardless of blood pressure and death
  follows; left in, the data says stopping vasopressors causes death.
- **Alternative.** Keep them; or exclude only if CMO within the first 24 h. Removes 0 demo
  stays; the full-data effect is unknown.
- **Papers.** AIC excluded "withdrawal of treatment" *(verify definition and timing)*.

### A7. Outcome is in-hospital death
- **Choice.** `died_in_hospital` from `hospital_expire_flag`, as the proposal specifies.
- **Alternative.** 90-day mortality from `dod`, which the cohort file also carries.
- **Papers.** AIC used 90-day mortality *(verify)*. Switching is a tuples-stage change only.

### A8. Trajectory ends at the earlier of window end and ICU discharge
- **Choice.** A patient discharged at hour 40 has 40 rows. Death ends the stay, so it is covered.
- **Alternative.** Continue after ICU discharge with ward data (sparse; same problem as A4).

## B. States

### B1. Time step is 1 hour
- **Choice.** Fixed by the proposal and by E2P, which predicts hourly states.
- **Alternative.** 4 h as AIC. Fewer, denser steps; actions become 4 h aggregates.
- **Papers.** AIC: 4 h *(verify)*. E2P: 1 h. SA: to check.
- **Cost of change.** Grid, action aggregation and LOCF caps all scale; a config `step_hours`
  could be added but is not there now.

### B2. Within-hour aggregation is the mean
- **Choice.** All readings inside the hour are averaged. SOFA takes the row ending in the hour.
- **Why.** Published default; keeps one column per feature.
- **Alternatives.** Last reading in the hour (state at decision time); mean plus min/max of
  selected vitals (useful for the phase 2 counterfactual check on MAP; adds columns).
- **Papers.** AIC averaged or summed within each 4 h block *(verify)*.
- **Change.** `_hourly_means` in `states.py`; min/max would be additional columns.

### B3. Carry-forward with a cap per feature group
- **Choice.** Config `states.locf_hours`: vitals 6, GCS 12, blood gas 12, chemistry /
  blood count / coagulation 24, liver enzymes 48, SOFA 2, urine 1. After the cap the value
  is NaN again.
- **Why.** Encodes how long a value stays informative. The caps are our judgment, not from
  a paper. Demo availability after carry-forward: vitals 99%, routine labs 93%, blood gases
  56%, lactate 44%, albumin 33%.
- **Alternatives.** No cap (AIC's sample-and-hold *(verify)*; the indicator must then carry
  the staleness information); or hours-since-measured as a feature.
- **Change.** Config keys.

### B4. Binary measured-this-hour indicator per feature
- **Choice.** `<feature>_measured` for every point-in-time feature. Doubles the columns
  (46 features + 42 indicators on the demo).
- **Why.** Lets a model tell a fresh lactate from a day-old one.
- **Caveat.** The indicator also encodes clinical practice: labs are drawn when someone is
  worried, so it correlates with severity. Fine for a world model and for the behaviour
  baseline; a planner cannot order labs, so it should not condition on them as actions.
- **Demo evidence.** Vitals are measured in 95-97% of hours, so their indicators carry
  almost nothing; labs in 7-11%, so theirs matter. Dropping vital indicators would remove
  13 columns at little cost.
- **Alternatives.** No indicators; indicators for labs only; hours-since-measured.
- **Papers.** AIC: none *(verify)*. SA, E2P: to check.
- **Change.** `_carry_forward` in `states.py`; a config list of groups to flag would be easy.

### B5. Feature list
- **Choice.** 46 features: 7 vitals, GCS, 10 chemistry, 4 blood count, 3 coagulation, 6
  arterial blood gas, 3 liver, SOFA total and 6 sub-scores, urine output, invasive
  ventilation flag, weight, age, sex. Config `states.features`.
- **Why.** The AIC 48 minus items we cannot derive cleanly or that are actions (fluid
  balance, vasopressor dose, which the actions stage owns), plus SOFA sub-scores.
- **Open.** Cumulative fluid balance and recent dose are state in AIC; here they will be
  attached at the tuples stage from the actions table so the world-model interface stays
  state-then-action. Elixhauser comorbidity index and mechanical-ventilation settings are
  not included yet.
- **Papers.** AIC: 48 features *(verify the exact list against the supplement)*.

**Full list (46 features; 42 of them also have a `<column>_measured` indicator, so 88 state columns).** "Measured / h" is the fraction of stay-hours with a reading of their own; "Available" is after carry-forward.

| Column | Meaning | Unit | Source table | Hourly rule | Carry cap | Measured / h (demo) | Available (demo) |
|---|---|---|---|---|---|---|---|
| `heart_rate` | heart rate | bpm | `vitalsign` | mean | 6 h | 0.97 | 0.99 |
| `sbp` | systolic BP | mmHg | `vitalsign` | mean | 6 h | 0.96 | 0.99 |
| `dbp` | diastolic BP | mmHg | `vitalsign` | mean | 6 h | 0.96 | 0.99 |
| `mbp` | mean arterial pressure | mmHg | `vitalsign` | mean | 6 h | 0.96 | 0.99 |
| `resp_rate` | respiratory rate | /min | `vitalsign` | mean | 6 h | 0.97 | 0.99 |
| `temperature` | temperature | °C | `vitalsign` | mean | 6 h | 0.35 | 0.94 |
| `spo2` | oxygen saturation | % | `vitalsign` | mean | 6 h | 0.95 | 0.99 |
| `gcs` | Glasgow Coma Scale | 3-15 | `gcs` | mean | 12 h | 0.29 | 0.98 |
| `sodium` | sodium | mEq/L | `chemistry` | mean | 24 h | 0.11 | 0.94 |
| `potassium` | potassium | mEq/L | `chemistry` | mean | 24 h | 0.11 | 0.93 |
| `chloride` | chloride | mEq/L | `chemistry` | mean | 24 h | 0.11 | 0.94 |
| `bicarbonate` | bicarbonate | mEq/L | `chemistry` | mean | 24 h | 0.10 | 0.93 |
| `bun` | blood urea nitrogen | mg/dL | `chemistry` | mean | 24 h | 0.10 | 0.93 |
| `creatinine` | creatinine | mg/dL | `chemistry` | mean | 24 h | 0.10 | 0.93 |
| `glucose` | glucose | mg/dL | `chemistry` | mean | 24 h | 0.10 | 0.90 |
| `calcium` | calcium | mg/dL | `chemistry` | mean | 24 h | 0.09 | 0.87 |
| `aniongap` | anion gap | mEq/L | `chemistry` | mean | 24 h | 0.10 | 0.93 |
| `albumin` | albumin | g/dL | `chemistry` | mean | 24 h | 0.02 | 0.33 |
| `hemoglobin` | hemoglobin | g/dL | `complete_blood_count` | mean | 24 h | 0.10 | 0.94 |
| `hematocrit` | hematocrit | % | `complete_blood_count` | mean | 24 h | 0.11 | 0.94 |
| `wbc` | white cell count | K/uL | `complete_blood_count` | mean | 24 h | 0.10 | 0.94 |
| `platelet` | platelets | K/uL | `complete_blood_count` | mean | 24 h | 0.10 | 0.94 |
| `inr` | INR | ratio | `coagulation` | mean | 24 h | 0.08 | 0.84 |
| `pt` | prothrombin time | s | `coagulation` | mean | 24 h | 0.08 | 0.84 |
| `ptt` | partial thromboplastin time | s | `coagulation` | mean | 24 h | 0.08 | 0.84 |
| `ph` | arterial pH |  | `bg` | mean | 12 h | 0.10 | 0.56 |
| `pco2` | arterial pCO2 | mmHg | `bg` | mean | 12 h | 0.10 | 0.56 |
| `po2` | arterial pO2 | mmHg | `bg` | mean | 12 h | 0.10 | 0.56 |
| `lactate` | lactate | mmol/L | `bg` | mean | 12 h | 0.07 | 0.44 |
| `baseexcess` | base excess | mEq/L | `bg` | mean | 12 h | 0.10 | 0.56 |
| `pao2fio2ratio` | PaO2/FiO2 ratio | mmHg | `bg` | mean | 12 h | 0.09 | 0.50 |
| `bilirubin_total` | total bilirubin | mg/dL | `enzyme` | mean | 48 h | 0.04 | 0.60 |
| `ast` | AST | IU/L | `enzyme` | mean | 48 h | 0.04 | 0.60 |
| `alt` | ALT | IU/L | `enzyme` | mean | 48 h | 0.04 | 0.59 |
| `sofa_24hours` | SOFA total | 0-24 | `sofa` | row ending in hour | 2 h | 0.99 | 0.99 |
| `respiration_24hours` | SOFA respiration sub-score | 0-4 | `sofa` | row ending in hour | 2 h | 0.99 | 0.99 |
| `coagulation_24hours` | SOFA coagulation sub-score | 0-4 | `sofa` | row ending in hour | 2 h | 0.99 | 0.99 |
| `liver_24hours` | SOFA liver sub-score | 0-4 | `sofa` | row ending in hour | 2 h | 0.99 | 0.99 |
| `cardiovascular_24hours` | SOFA cardiovascular sub-score | 0-4 | `sofa` | row ending in hour | 2 h | 0.99 | 0.99 |
| `cns_24hours` | SOFA cns sub-score | 0-4 | `sofa` | row ending in hour | 2 h | 0.99 | 0.99 |
| `renal_24hours` | SOFA renal sub-score | 0-4 | `sofa` | row ending in hour | 2 h | 0.99 | 0.99 |
| `urine_output` | urine output in hour | mL | `urine_output` | sum | 1 h | 0.67 | 0.85 |
| `vent_invasive` | invasive ventilation this hour | 0/1 | `ventilation` | interval overlap | none (0 if no record) | - | 1.00 |
| `weight` | body weight | kg | `weight_durations` | interval overlap | unlimited, both ways | - | 1.00 |
| `age` | age at admission | years | cohort | static | - | - | 1.00 |
| `female` | sex | 0/1 | cohort | static | - | - | 1.00 |

### B6. Arterial blood gases only
- **Choice.** `bg` rows with `specimen = 'ART.'`. Venous and mixed samples are dropped.
- **Why.** Venous pO2 and pH are not comparable to arterial; mixing them adds noise.
- **Alternative.** Any specimen with a specimen-type feature.

### B7. No normalisation, no imputation in the states file
- **Choice.** Clinical units, NaN where unknown after carry-forward.
- **Why.** Scaling statistics must come from the training split, which is assigned at the
  tuples stage; the counterfactual check needs readable units.
- **Open.** Whether the tuples stage fills remaining NaN with the training-split median so
  the file is directly consumable. Leaning yes, keeping the indicator so nothing is lost.
- **Papers.** AIC: z-scored and log-transformed skewed features, kNN imputation *(verify)*.

## C. Actions (not yet built; choices to confirm before building)

### C1. Vasopressor = max norepinephrine-equivalent rate in the hour
- From mimic-code `norepinephrine_equivalent_dose`, mcg/kg/min. AIC used the maximum dose
  in the step *(verify)*, in the same unit.
- **Alternative.** Mean rate over the hour.

### C2. Fluids = total IV volume in the hour
- From `inputevents` with an item list in the config (crystalloids, colloids, blood
  products?). mimic-code's `crystalloid_bolus` is too narrow (boluses over 250 mL only).
- **Open.** Whether maintenance infusions and blood products count. AIC included all IV
  fluids *(verify)*. The item list is the decision.

### C3. Bins: zero plus quartiles of the non-zero values, computed on the training split
- 5 x 5 = 25 actions, as the proposal and AIC. Edges saved to disk so full-data edges apply
  identically to every split and every later run.
- **Alternative.** Fixed clinical thresholds (more interpretable, not comparable to AIC).

## D. Rewards and tuples

### D1. Reward is 0 per step, +1 survival / -1 death at the last hour
- Proposal. AIC used +100/-100 *(verify)*; scale only. The proposal's optional per-step
  penalty for out-of-range vitals is not implemented and is a schema-affecting change.

### D2. Split is EHR2Path's released split
- Confirmed, see `docs/decisions.md` 2026-10-28.

### D3. Discount 0.99
- Proposal and AIC. Lives in `schema.py` as `GAMMA`.

---

## Review checklist for the team

1. A1, A2, A6, A7: confirm against the AIC paper and supplement; fill in the *(verify)* items.
2. B4: keep vital indicators or drop them?
3. B5: is the feature list sufficient for workstream 2 and compatible with what E2P predicts?
4. B7: should the tuples stage impute?
5. C2: which `inputevents` items count as fluid? Needs a clinician-minded look at `d_items`.
6. D1: do we want the per-step penalty in the first tuple file, or later?
