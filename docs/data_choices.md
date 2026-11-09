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

Demo numbers below are from `cohort_summary.json` and the hourly files (47 stays,
2,080 stay-hours). They show the pipeline works, not what the full cohort looks like.

Since 2026-11-07 the choices live in two places. Facts (cohort, hourly extraction, plausible
ranges, split) are keys in `configs/data/<mode>.yaml`, built once. Modelling choices (features,
carry-forward, actions, decision step, bins, reward, imputation) are keys in
`configs/variants/<name>.yaml`, one file per learning problem. The section letters below
predate that split; where an entry names a config key, that is where it now lives. The short
version is `docs/pipeline.md`.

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
- Superseded 2026-11-07 by B8: one rule per group, the mean only for monitored vitals.
- **Choice.** All readings inside the hour are averaged. SOFA takes the row ending in the hour.
- **Why.** Published default; keeps one column per feature.
- **Alternatives.** Last reading in the hour (state at decision time); mean plus min/max of
  selected vitals (useful for the phase 2 counterfactual check on MAP; adds columns).
- **Papers.** AIC averaged or summed within each 4 h block *(verify)*.
- **Change.** The per-group rule (`state.summary` in a variant); min/max would be additional columns.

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
- **Change.** `variant.carry_forward`; since 2026-11-07 the flags and caps are variant keys.

### B5. Feature list
- Confirmed by workstream 3 on 2026-11-03 (PR #2 review): EHR2Path predicts every feature
  below or something it can be computed from, mostly the same items under other names.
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
- **Resolved** by D7: the tuples stage fills NaN with the training-split median and keeps
  the indicators.
- **Papers.** AIC: z-scored and log-transformed skewed features, kNN imputation *(verify)*.

### B8. Shared superset, one hourly rule per group, plausible ranges
Built 2026-11-07; the superset and ranges are keys under `observations:` in the mode configs (`facts.py`), the per-group rule is applied per step by `variant.py`.
- **Choice.** The hourly file holds every clinically meaningful column of the mimic-code derived
  tables (100 on the demo), not one paper's list; a variant selects (`state.features`). Rule per
  group: mean for monitored vitals, `last` for labs and settings (the value at the hour's latest
  reading, readings sharing that time averaged), min for the coma scale, max for flags and
  stages, sum for urine. Extra hourly minima of `mbp`, `sbp`, `spo2`. A reading outside
  `observations.plausible_ranges` is dropped before the rule runs.
- **Why.** Facts are built once per mode and should not be reopened each time a variant wants a
  column. The mean hides the worst-in-hour values clinicians act on and means nothing for an
  ordinal score. One impossible reading must not poison the hour's value.
- **Effect on `default` (demo).** Same 88 state columns in the same order; 33 of 205,920 state
  cells changed: blood-gas hours with two samples now take the latest, and two urine entries above
  5 L in an hour were dropped by the range. Action bins identical.
- **Open.** The range list is a draft of physical bounds, for clinical review. `d_dimer`,
  `methemoglobin` and `ggt` are never measured on the demo. Measurement counts per hour are not
  stored; add them as extra columns if a variant wants them.

## C. Actions

Built 2026-11-01 in what is now `sepsis_mpc/data/facts.py` (interval records; keys under `doses:` in the
mode configs) and `variant.py` (composition and bins; keys under `actions:` in the variant).
What the action space represents, and why only these two levers: `docs/data_primer.md` section 5.

### C1. Vasopressor = max norepinephrine-equivalent rate in the hour
- **Choice.** From mimic-code `norepinephrine_equivalent_dose` (mcg/kg/min), the maximum of
  any interval overlapping the hour; 0 when none. Demo: 64% of stays receive a vasopressor
  at some point, 40% of stay-hours have a non-zero rate.
- **Why.** The maximum is what the clinician was willing to give in that hour, and is robust
  to intervals that start or stop mid-hour.
- **Alternative.** Time-weighted mean rate over the hour.
- **Papers.** AIC: maximum dose in the 4 h step, same unit *(verify)*.

### C2. Fluids = resuscitation volume by order category, prorated over hours
- **Choice.** `inputevents` rows in millilitres whose `ordercategoryname` is in
  `actions.fluids.order_categories`, minus `exclude_items`. A record's amount is spread over
  the hours it overlaps in proportion to the overlap (a bolus lands in one hour, a six-hour
  infusion is split six ways). Blood products are a toggle, off.
- **Why by category rather than by item.** The category is set by the ordering clinician and
  says what the fluid was *for*; the same bag of saline appears as a bolus, a maintenance
  infusion, an antibiotic carrier and a drip diluent under different categories. One config
  line replaces a curated item list.
- **Per category, demo** (`inputevents`, mL rows; volumes are totals over all 140 demo stays):

| Order category | Holds | Demo volume | Decision |
|---|---|---|---|
| 02-Fluids (Crystalloids) | saline, Ringer's, dextrose 5%, mixes; infusions over hours | 460 L | **in** |
| 03-IV Fluid Bolus | the same fluids, 500 to 1000 mL in minutes | 183 L | **in** |
| 04-Fluids (Colloids) | albumin 5% and 25% | 26 L | **in** |
| 07-Blood Products | red cells, plasma, platelets, cryoprecipitate | 68 L | **out, toggle** |
| 01-Drips | drug infusions and their carrier fluid | 184 L | out |
| 08/10 Antibiotics, Prophylaxis | 50 to 100 mL drug carriers | 140 L | out |
| 05-Med Bolus | concentrated dextrose and bicarbonate ampoules | 1 L | out |
| 12-Parenteral Nutrition | intravenous feeding, decided daily | 31 L | out |
| 13-Enteral Nutrition | tube feeds | 113 L | out |
| 14-Oral/Gastric Intake | drinks, tube flushes, free water | 246 L | out |
| 16-Pre Admission/Non-ICU | operating room, recovery, pre-admission lump sums | 172 L | out |

  Items excluded inside the crystalloid category: ACD-A citrate (dialysis or apheresis
  anticoagulant; 30 L over two demo stays), potassium and magnesium 50 mL boluses
  (electrolyte top-ups), piggyback (100 mL drug carrier).
- **Reasons for the exclusions.** Drips: the volume is real but the row is a drug decision,
  often the vasopressor itself, so counting it duplicates the other action. Oral, enteral:
  not intravenous, no effect on pressure within the hour. Parenteral nutrition: a daily plan,
  not an hourly dose. Pre-admission and OR totals: one lump at ICU arrival covering hours we
  cannot see (median 1.6 to 2.2 L per record), which would become a false single bolus.
- **Blood products (open).** They expand volume like a colloid, but the trigger is bleeding or
  low haemoglobin, not pressure; a policy that learns "transfuse" as resuscitation is not
  usable. AIC counted all IV fluids including blood products *(verify)*; flip the toggle to
  match if the team prefers comparability.
- **Not done.** AIC normalised volumes for tonicity *(verify)*; we use raw millilitres.
- **Alternative.** mimic-code's `crystalloid_bolus` concept (boluses over 250 mL only): too
  narrow, drops maintenance fluid entirely.

### C3. Bins: zero plus quantiles of the non-zero values
- **Choice.** Level 0 = no dose; levels 1 to 4 = quartiles of the non-zero doses, so the four
  non-zero levels are equally populated. `action = vaso_bin * 5 + fluid_bin`, 0..24. Edges are
  written to `action_bins.json` next to the parquet and reused by every later run.
- **Fit set.** Should be the training split. The split is assigned at the tuples stage, which
  does not exist yet, so the demo edges are fitted on all cohort rows for now (marked TODO in
  `scripts/03_build_tuples.py`).
- **Alternative.** Fixed clinical thresholds (more interpretable, not comparable to AIC).
- **Papers.** AIC: same scheme on 4 h steps *(verify)*.

### C4. Reopened 2026-11-09: what is the fluid decision?
- Closed 2026-11-05 with workstream 2 by moving the baseline to 4 h steps, where the problem
  below does not arise. Reopened for the event clock: steps run from minutes to hours, so mL
  per step tracks step length (demo event variant: rank correlation 0.33, bin edges 5 / 15 /
  55 mL, bin 1 almost only short steps). Interim: `actions.fluid.aggregate: rate` (mL per
  hour of step) in the `event` variant, so a steady drip reads the same at every step.
- **The real question.** The records hold two different decisions. Boluses: about a quarter of
  demo fluid records, median 500 mL, given fast. Maintenance: the rest, median 75 mL/h, one
  record often running 6 to 20 h. A single number per step mixes them and is dominated by the
  one that is not a decision at that step. Options, both **schema** changes: (a) two fluid
  components, bolus volume and maintenance rate, each binned; (b) bolus volume as the action,
  maintenance rate moved into the state as context. Decide before the `event` variant is used
  for the behaviour-with-timing analysis or any training.
- Original observation, kept for the record:
- **Observation.** On the demo, 86% of stay-hours have some fluid and the non-zero quartile
  edges are about 5, 10 and 100 mL per hour. Banding the selected records by rate shows three
  kinds, none labelled in the data: slow lines (under 20 mL/h, running about 20 h; a saline
  bag kept open so the IV does not clot), maintenance infusions (60 to 200 mL/h for a few
  hours), and boluses (500 to 1000 mL charted in a minute). Prorating turns one 20 h slow
  line into 20 tiny rows and one bolus into a single row, and quartiles are computed over
  rows, so levels 1 and 2 both mean "a line left open" and level 4 cannot separate a
  maintenance rate from a litre bolus.
- **Why AIC did not hit this.** Same recipe, but 4 h steps: a slow line sums to 40 mL per
  step, maintenance to 300 to 500, a bolus stays 1000, so the quartiles fell between kinds
  by luck. The recipe is not robust to the step length; the hourly step chosen for the
  simulator exposes it. The vasopressor side is unaffected (rates do not scale with step
  length; demo edges 0.08, 0.15, 0.34 mcg/kg/min, close to AIC's *(verify)*).
- **Option A: threshold, then quantiles.** Treat hours below a threshold (25 mL, below any
  maintenance rate and above every demo slow line) as zero, then fit quartiles on the rest.
  Keeps the AIC recipe otherwise intact and the levels equally populated. Cost: the
  threshold is our judgement; level 4 still mixes heavy maintenance with boluses.
- **Option B: fixed clinical edges.** Choose edges that line up with the kinds, for example
  0 to 25 (nothing or line open), 25 to 150 (maintenance), 150 to 500 (heavy maintenance or
  small bolus), 500 to 1000 (standard bolus), over 1000 (large or repeated bolus); numbers to
  be checked against the full-data rate table. The policy then chooses between the decisions
  clinicians actually make. Cost: levels are unequally populated (bolus levels rarer, as in
  practice), and the edges are ours rather than data-driven, so the grid no longer matches
  AIC's.
- **Either way.** The 5 x 5 grid, the schema, the continuous dose columns and the saved
  edges file stay the same; the fit rule is a config change (`bins:` gains a `method` and
  either a `min_fluid_ml` or an `edges` list).
- **Note for the comparison.** Both arms (AI Clinician baseline and simulator-based planning)
  consume the same tuple file, so this is one action space applied to both. Comparability
  with the published grid only matters for the claim "same recipe as the paper"; it does not
  affect the comparison between our two arms. Using different action spaces per arm would
  confound the result with the action space itself.
- **Recommendation.** B. Decide with workstream 2 before edges are frozen on full data.

### C5. Open: fluid intake as a state feature
- The excluded categories (nutrition, oral intake, drips) are not in the state either. AIC
  carried total input and cumulative fluid balance as state features *(verify)*. Cheap to add
  once the split and scaling plan are settled; listed here so it is not forgotten.

## D. Rewards and tuples

Since 2026-11-05 the choices in this section are keys of a variant file,
`configs/variants/<name>.yaml`; see `docs/pipeline.md`. Config paths below name the old
`tuples:` keys where they have not been rewritten yet.

Built 2026-11-01 in `sepsis_mpc/data/rewards.py` and `tuples.py`; keys under `tuples:` and
`split:` in the configs. Demo: 2,080 rows, 47 stays, 88 state columns, split 28/8/11 stays.

### D1. Reward is 0 per step, +1 survival / -1 death at the last step
- **Choice.** Sign from `died_in_hospital` (proposal). The last step is the last row of the
  stay however the trajectory ended.
- **Papers.** AIC used +100/-100 *(verify)*; scale only. The proposal's optional per-step
  penalty for out-of-range vitals is not implemented and is a schema-affecting change.

### D2. Split is EHR2Path's released split, with a stable seeded fallback
- Confirmed, see `docs/decisions.md` 2026-10-28 and 2026-11-03. `split.released_lists` names
  the unzipped `precomputed_data` folder of EHR2Path's `data` release: `train_paths.json`,
  `val_paths.json`, `test_paths.json`, each a JSON list of `/stay_<subject_id>_<hadm_id>.json`
  names. A patient's split is the list they are in; a patient in several lists counts as
  train (the model has seen them). The `*_sample_timepoint_paths*` files there are not a
  split (trained hours only, patients missing). Subjects absent from the lists, and every demo
  subject today, get a per-subject hash split with `split.fallback` (seed 0, 70/15/15).
  Hashing rather than shuffling means adding or removing subjects never moves the others.
- **Open.** On full data the fallback must not place an unlisted patient in val or test
  (decision 2026-10-28 drops them from evaluation); today it can. Fix when the lists are
  wired in.
- **Papers.** AIC: random 80/20 by patient *(verify)*.

### D3. Discount 0.99
- Proposal and AIC. Lives in `schema.py` as `GAMMA`.

### D4. Decision step is a knob, separate from the world model's hourly step
- Decided 2026-11-05 (`docs/decisions.md`): 4 h for the baseline, hourly available for the
  EHR2Path comparison. Becomes the default in the variant refactor, together with the fix
  for measured flags at 4 h. The evaluation metric is still open.
- **The question.** AIC decides every 4 h; the proposal's world model predicts hourly. At 1 h
  the fluid action space no longer matches the paper (C4); at 4 h the planner cannot use the
  model's granularity for its decisions.
- **Framing.** Two different needs hide under "baseline". (1) A *reproduction gate*: does
  workstream 2's FQI on our tuples produce something that looks like the published AIC?
  That needs the paper's recipe, 4 h steps and quartile bins. (2) The *main comparison*:
  on the same data and the same action space, does planning against the world model beat a
  policy learned from logs alone? That needs the two arms to match each other, not the
  paper. The published grid constrains (1) only.
- **Choice.** The simulation step and the decision step are decoupled. The model steps
  hourly; the policy commits to an action for `decision_step_hours` and the planner rolls
  the model that many steps holding the action (frame-skip). The tuples stage takes the
  step as a config key: state at step start, fluid summed and vasopressor maxed over the
  step, bins fitted on the aggregated doses, reward at the last step. The hourly states
  file stays as built for the model. At 4 h the C4 problem largely disappears on its own.
- **Experiments this enables.** Reproduction gate at 4 h with quartile bins. Main comparison
  at 4 h (cleanest headline, paper's own action space) and at 1 h as an ablation, both arms
  always on the same tuple file so the action space never differs between arms.
- **Open, and more important than the action space: evaluation.** Neither arm can be
  deployed. "Beats the baseline" means either off-policy evaluation on held-out logs (where
  AIC was most criticised) or evaluation inside the simulator (which favours the planner by
  construction). The primary metric should be fixed now because it shapes the tuple file,
  e.g. behaviour-policy action probabilities for importance weighting.

### D5. Aggregation to the decision step: state at step start, fluid summed, vasopressor maxed
- **Choice.** For `decision_step_hours` = k, step t covers hours kt to kt+k-1 from the window
  start. The state (and its `_measured` indicators) is the row at the step's first available
  hour. Fluid is summed and vasopressor maxed over the step. A partial last step is kept if
  it has one hour. k = 1 is the identity, and is the default.
- **Why step start.** It is what a planner sees at the moment it decides; the hourly states
  file keeps the within-step rows for the model.
- **Alternative.** Mean of the features over the step, which is what AIC did on its 4 h
  bins *(verify)*. One line in `aggregate_steps`.
- **Bins** are fitted on the aggregated training-split doses, so edges depend on k. At k = 4
  the C4 problem largely disappears on its own.

### D6. Next state is the next row, not stored columns
- **Choice.** Rows are sorted by stay and step with no gaps; the next state is the following
  row unless `done` is set. No `s'` columns.
- **Why.** Explicit next-state columns would double the width (88 state columns). Every
  offline RL loader handles the implied form.
- Confirmed by workstream 2 on 2026-11-05 (`docs/decisions.md`).

### D7. NaN state features are filled with the training-split median
- **Choice.** Resolves B7. `tuples.impute: train_median` fills every remaining NaN with the
  training-split median of that column (global median, then 0, if the training split has
  none), keeps the `_measured` indicators, and writes the medians to `impute_medians.json`.
  `none` leaves NaN for consumers to handle.
- **Why.** The file is directly loadable, nothing is lost because the indicators remain, and
  the statistics come only from training rows.
- **Alternative.** Leave NaN; model-based imputation (AIC used kNN *(verify)*).

### D8. Closed 2026-11-05: the trajectory end is terminal, as the paper
- Decided with workstream 2 (`docs/decisions.md`): reward at the end of every trajectory,
  no `truncated` column. Magnitude +100/-100 as the paper, added as a scale key in the
  variant refactor. The concern below is kept for the record.
- A trajectory ends three ways: death, ICU discharge, or hour 71 with the patient still in
  the ICU. The third is a time limit, not an outcome, yet it gets the terminal reward and
  `done`, as in AIC. A learner then credits the state at hour 71 with the eventual outcome.
- **Alternative.** A `truncated` column so the consumer can bootstrap instead of
  terminating; schema change, needs workstreams 2 and 3.

### D9. Open: in-hospital versus 90-day mortality as the outcome
- Proposal says in-hospital. AIC used 90-day mortality *(verify)*. The cohort carries `dod`,
  so 90-day is a config change (`tuples.outcome`) plus a few lines in `rewards.py` once the
  reference time (ICU admission or discharge) is agreed.

---

## Review checklist for the team

1. A1, A2, A6, A7: confirm against the AIC paper and supplement; fill in the *(verify)* items.
2. B4: keep vital indicators or drop them?
3. B5: compatible with what E2P predicts (confirmed 2026-11-03); still to confirm for workstream 2.
4. D7: imputation with the training-split median, keep or revert to NaN?
5. C2: fluid categories and the blood-products toggle. C4: threshold for trivial hourly volumes. C5: fluid intake in the state?
6. D1: do we want the per-step penalty in the first tuple file, or later?
7. D4: decision step for the main comparison (4 h, 1 h, both), and the primary evaluation metric.
8. D5, D6: state at step start, next state implied by row order; confirm with workstream 2.
9. D8, D9: window end as terminal; in-hospital versus 90-day mortality.
