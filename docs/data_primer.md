# Data primer: MIMIC-IV, Sepsis-3, and our cohort

For teammates new to the data. Read this before touching `sepsis_mpc/data/` or opening
`mimic.duckdb`. Operational rules (what may be read where) are in `CLAUDE.md` and
`data/README.md`; this document explains what the data *is*.
The modelling choices in the pipeline, with alternatives, are in `docs/data_choices.md`.

## 1. How MIMIC-IV is organized

MIMIC-IV is the de-identified record of every stay at Beth Israel Deaconess Medical
Center (Boston) from 2008 to 2019. The open **demo** is 100 patients with the same
schema; the **credentialed** release is about 300k patients. Every table hangs off
three nested identifiers:

| Identifier | Meaning | Table | Demo count |
|---|---|---|---|
| `subject_id` | one person | `patients` | 100 |
| `hadm_id` | one hospital admission of that person | `admissions` | 275 |
| `stay_id` | one ICU stay inside an admission | `icustays` | 140 |

A person can have many admissions over the years, and an admission can contain zero,
one, or several ICU stays. Everything else is an event log keyed by these identifiers
and a timestamp.

Two modules, split by where the data was recorded:

- **`hosp/`** is hospital-wide: lab results (`labevents`), cultures
  (`microbiologyevents`), orders (`prescriptions`, `emar`), diagnoses, ward transfers.
  These exist whether or not the patient was in the ICU.
- **`icu/`** comes from the bedside monitoring system and only exists during an ICU stay:
  `chartevents` (vitals and nurse observations, every few minutes), `inputevents` (every
  infusion with start, stop, rate, dose), `outputevents` (urine and drain volumes),
  `procedureevents` (ventilation, lines).

Dates are shifted per patient into the future (years like 2150) to de-identify; intervals
within a patient are preserved. Ages above 89 are capped at 91.

### Why the raw tables are not used directly

They are messy. A blood pressure can appear under several `itemid`s (arterial line vs.
cuff), doses come in mixed units, weight is charted irregularly. The MIT lab that builds
MIMIC maintains [mimic-code](https://github.com/MIT-LCP/mimic-code), SQL that cleans the
raw tables into **derived concepts** the same way for everyone. Using it unmodified is what
makes our cohort comparable to published work. It is pinned as a submodule under
`third_party/mimic-code`; the commit hash is in `docs/decisions.md`.

## 2. The database we build

`scripts/01_build_db.py` loads every raw CSV into one DuckDB file,
`processed_dir(mode) / "mimic.duckdb"`, and runs all mimic-code concepts. Three schemas:

| Schema | Contents | Demo |
|---|---|---|
| `mimiciv_hosp` | the `hosp/` tables, as downloaded | 22 tables |
| `mimiciv_icu` | the `icu/` tables, as downloaded | 9 tables |
| `mimiciv_derived` | mimic-code concepts | 65 tables |

Open it from Python with `duckdb.connect(str(build_db.db_path("demo")), read_only=True)`.
`DESCRIBE mimiciv_derived.sofa` lists a table's columns.

The derived tables the pipeline reads, by stage:

| Table | Grain | Used by | Key columns |
|---|---|---|---|
| `sepsis3` | one row per Sepsis-3 stay | cohort | `suspected_infection_time`, `sofa_time`, `sofa_score` |
| `icustay_detail` | one row per ICU stay | cohort | `admission_age`, `icu_intime`, `icu_outtime`, `hospital_expire_flag`, `dod` |
| `code_status` | one row per code-status charting | cohort | `cmo` (comfort measures only), `dnr` |
| `icustay_hourly` | one row per stay-hour | states | `hr`, `endtime` |
| `vitalsign` | one row per charted vital set | states | heart rate, MAP, SpO2, temperature, respiratory rate |
| `chemistry`, `complete_blood_count`, `coagulation`, `bg` (arterial only), `enzyme` | one row per lab draw | states | creatinine, lactate, platelets, bilirubin, WBC, ... |
| `gcs`, `urine_output`, `ventilation`, `weight_durations` | event-level | states | consciousness, urine volume, ventilation status, weight |
| `sofa` | one row per stay-hour | states | `sofa_24hours` and the six organ sub-scores |
| `norepinephrine_equivalent_dose` | one row per vasopressor interval | actions | `starttime`, `endtime`, dose in mcg/kg/min |
| `vasoactive_agent` | one row per interval | actions | per-drug rates |

Fluid volumes have no derived concept broad enough for us (mimic-code's `crystalloid_bolus`
only counts boluses over 250 mL), so the actions stage reads `inputevents` directly, selecting
rows by order category from the config (section 5).

## 3. Sepsis, in data terms

Sepsis is organ dysfunction caused by the body's response to infection. The Sepsis-3
consensus (Singer et al., 2016) turned that into a computable rule with two parts:

1. **Suspicion of infection.** A clinician ordered antibiotics and took a culture within a
   short interval of each other (culture then antibiotic within 72 h, or antibiotic then
   culture within 24 h). The earlier of the two is the *suspicion time*.
2. **Organ dysfunction.** The **SOFA** score sums six organ systems, each scored 0 to 4:
   respiration, coagulation, liver, cardiovascular, central nervous system, renal.
   mimic-code computes it hourly. Sepsis-3 requires SOFA of 2 or more in the window from
   48 h before to 24 h after the suspicion time.

A stay meeting both is Sepsis-3 positive. mimic-code's `sepsis3` table is that computation,
one row per qualifying stay with the earliest qualifying suspicion. On the demo it is 62 of
140 stays, a high fraction because ICU patients are sick by selection.

**Time zero.** We anchor every trajectory at the suspicion time (`onset_time` in the cohort
file). That is the convention of the Sepsis-3 paper and of the AI Clinician, and the
decision is logged. The alternative is the time the SOFA criterion was met.

## 4. The cohort and its filters

`scripts/02_extract_cohort.py` applies these in order. Thresholds are under `cohort:` in
`configs/data/<mode>.yaml`. Counts are for the demo.

| # | Filter | Why | Demo |
|---|---|---|---|
| 0 | Sepsis-3 positive (`sepsis3` table) | the population of interest | 62 |
| 1 | Age 18 or over | MIMIC includes neonatal and pediatric ICUs; every sepsis RL paper drops them | 62 |
| 2 | Earliest Sepsis-3 ICU stay per patient | one trajectory per person, so the split by `subject_id` cannot leak; later stays are correlated with the first. Note mimic-code's `first_icu_stay` flag is per *admission*, which is why we do not use it | 47 |
| 3 | Onset between 24 h before ICU admission and ICU discharge | vitals and infusions are only charted inside the ICU. Onset often precedes admission because antibiotics start in the emergency department (43% of demo stays), so a strict inside-the-stay rule would discard real cases | 47 |

**Not a filter: comfort care.** After a switch to comfort-measures-only, vasopressors stop
regardless of blood pressure and the patient usually dies. Left in, a learner concludes that
stopping vasopressors causes death. The cohort records the time of the first such order
(`cmo_time`) and keeps the stay; each variant says whether to exclude the patient, truncate
the trajectory there, or keep it (`window.comfort_care`).

**The window is a variant choice.** The cohort keeps the whole ICU stay. A variant picks the
part to use in hours since onset (`window.start_hours`, `window.end_hours`): the `default`
variant takes the AI Clinician's 72 h, from 24 h before onset to 48 h after; the `event`
variant runs from 6 h before onset to discharge. A patient discharged or dying before the
window ends has a shorter trajectory ending with the terminal reward.

**Trajectories start at ICU admission when onset preceded it** (`window.start_at_icu`).
Before the ICU there are no vitals (`chartevents` is ICU-only) and no infusion records
(`inputevents` too), so those hours would show a deteriorating patient with a false zero
vasopressor dose, and a learner would read the later dose start as the cause of
stabilization. Time is always counted from onset, so hour *h* means the same thing for every
stay; an ED-onset patient simply has no rows for the early hours.

**Outcome.** `died_in_hospital` from `admissions.hospital_expire_flag`, the reward the
proposal specifies. `dod` (date of death, any cause) is carried so 90-day mortality can be
computed later without a rebuild.

### Output

`cohort.parquet`, one row per included stay, columns in `cohort.COHORT_COLUMNS`:
identifiers, `gender`, `age`, admission and ICU times, `onset_time`, `sofa_at_onset`,
`died_in_hospital`, `cmo_time`, `height`, `charlson`. It holds no vitals, labs, or doses; it
is the index the later stages expand.

`cohort_summary.json`, aggregates only: counts after each filter, age, sex, mortality,
fraction of onsets before ICU admission. This is the one artifact safe to paste into a chat,
the decisions log, or the poster. Demo: 47 stays, mean age 63.5, mortality 21%.

## 5. Actions: what the policy chooses

Treating sepsis involves antibiotics, source control (draining an abscess, removing an
infected line), ventilation, dialysis, and haemodynamic support. The action space covers
only the last one, the two levers a clinician adjusts hour by hour to keep blood pressure
and organ perfusion up:

- **Intravenous fluids** raise the volume in the circulation. Measured as millilitres given
  in the decision step.
- **Vasopressors** constrict blood vessels to raise pressure when fluid alone is not enough.
  Measured as the norepinephrine-equivalent rate (mcg/kg/min) over the step.

This is the choice the AI Clinician studied and the proposal mirrors. These two are frequent,
continuous, and genuinely debated in practice (how much fluid, how early to start pressors),
so there is a policy worth learning. Antibiotics are given to essentially every sepsis patient
and have no dose question at the step level, so they are not an action; the facts still
record when one was running, as context. Ventilation and dialysis appear in the state the
same way.

Each lever is cut into five levels (zero plus quartiles of the non-zero doses), giving a
5 x 5 grid of 25 discrete actions.

**Which infusions count as fluid.** `inputevents` logs everything given intravenously or by
tube: resuscitation fluids, but also drug carriers, blood, feeds, drinks, and lump sums
charted on arrival from the operating room. Only crystalloids, IV boluses and colloids count,
selected by MIMIC's own order category with a few item exclusions. The full per-category
table with reasons is in `docs/data_choices.md`, C2. Each category is stored as its own
signal, so whether blood products count is a variant choice (C2).

## 6. From facts to the tuple file

Two scripts. The first writes the facts, once per dataset:

```
cohort.parquet --> readings.parquet       one row per measurement, whole ICU stay: time, feature, value
               --> intervals.parquet      one row per infusion or status record: signal, start, end, value
               --> observations.parquet   the readings per patient-hour, ~100 columns, empty when nothing was measured
               --> doses.parquet          the intervals per patient-hour: vasopressor rates, antibiotic flag, fluid per category
```

The last two are views to look at; nothing downstream reads them.

The second turns them into a learning problem, using the choices in `configs/variants/<name>.yaml`:

```
readings + intervals --> variants/<name>/states.parquet    one row per step; gaps filled, measured flags, the chosen features
                     --> variants/<name>/actions.parquet   one row per step; the two chosen doses
                     --> variants/<name>/tuples.parquet    one row per decision step; columns fixed by schema.py
```

In the tuple file each row is one decision step (hourly in the `default` variant). The
columns are the identifiers, `dt_hours` (the step length, constant on a fixed clock), the
action (`action` 0..24, its two bins, the two continuous doses), `reward` (0, or +1 / -1 on
the last row), `done`, `died_in_hospital`, `split`, then every state column. The next state
is the next row of the same stay unless `done` is set.
Missing state values are filled with the training-split median, and the `_measured` flags
say which values were observed rather than carried. Alongside it: the bin edges, the medians,
a summary with the variant's name and a hash of its config, and a copy of the config. The
states and actions files next to it exist so you can see what the variant's choices did
before anything is binned.

Workstream 2 reads a variant's `tuples.parquet` and records the variant name and hash with
every result. Workstream 3 reads the `stay_id` column of `cohort.parquet` to restrict
EHR2Path's extraction. Demo, `default` variant: 2,080 rows, 47 stays. More in `docs/pipeline.md`.

## 7. Reading further

- Johnson et al., *MIMIC-IV, a freely accessible electronic health record dataset*, Sci. Data 2023.
- Singer et al., *The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3)*, JAMA 2016.
- Komorowski et al., *The Artificial Intelligence Clinician*, Nat. Med. 2018, for the cohort, window and action grid we mirror.
- mimic-code `mimic-iv/concepts/README.md` for how each derived table is defined.
