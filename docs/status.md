# Status against the instructions

- Working file for the team, as of 2026-12-01. Remove before the submission.
- One row per thing asked of us, grouped by the five steps of the brief.
- **Sources:**
  - Brief: `docs/project_instructions.md`.
  - Starter: the instructor's `sepsis-timing-starter/README.md` (local, not in the repository).
  - Topic card: "Sepsis treatment from ICU logs" on the course's project page.
- **Status:** ✅ have, 🟡 partial, ❌ missing, ❔ not in the repository.
- **Decision:** filled where the team has decided; `open` otherwise.
- Numbers are true mortality, means over 20 seeds (`docs/analysis.md`).

## 1. A real system

| # | Asked | Source | Status | What we have | Decision |
|---|---|---|---|---|---|
| 1.1 | A paper that gives a model or data | Brief, Topic card | ✅ | AI Clinician (Komorowski 2018) | none needed |
| 1.2 | A simulator, and where it comes from | Starter, Topic card | ✅ | The starter's simulator, adjusted; said in `docs/simulator.md` and walkthrough §1 | Done. Add a phrase on the poster |
| 1.3 | Numbers that ground the simulator on MIMIC-IV | Brief, Topic card | ❌ | `scripts/mimic/05_practice_stats.py` computes them; no number is in a doc | Ask Jesuino |
| 1.4 | How irregular the charting is in real data | Starter | 🟡 | Same script ("charting", "decisions"); not written | With 1.3 |
| 1.5 | How often a window reverses a reading and a dose change | Starter | 🟡 | Same script ("windows", for 1, 2 and 4 h); not written | With 1.3 |
| 1.6 | The reading list | Starter (10 references), Topic card (Tang and Wiens 2021) | ❌ | Only Komorowski 2018 is cited | Added later |

## 2. The control problem

| # | Asked | Source | Status | What we have | Decision |
|---|---|---|---|---|---|
| 2.1 | Observations, controls, timing, dynamics | Brief, Topic card | ✅ | Walkthrough §2 | none needed |
| 2.2 | A horizon objective | Brief, Topic card | ✅ | Mortality from the damage at the end of the follow-up | none needed |
| 2.3 | Constraints | Brief, Topic card ("supported action ranges") | ✅ | Row in walkthrough §2: pressure of 65 mmHg or more (a target, not enforced) and the support from the logs | Done |
| 2.4 | Why one decision at a time misses something | Brief | 🟡 | Stated in walkthrough §2 | open: wording |
| 2.5 | Cost of a state that contains the future | Starter | ✅ | FQI on overlapping states 0.74, corrected 0.39 | none needed |
| 2.6 | Cost of several decisions becoming one | Starter | ✅ | Window copy of the clinician 0.49, clinician 0.42 | none needed |
| 2.7 | Cost of fast events averaged away | Starter | ❌ | Not measured alone. FQI scores 0.39 on 1 h and on 4 h windows; the per-decision table sees every reading | open: one sentence, or leave |
| 2.8 | Confounding and causal assumptions | Topic card | ❌ | Not discussed | open |

## 3. Baselines

| # | Asked | Source | Status | What we have | Decision |
|---|---|---|---|---|---|
| 3.1 | The clinician | Brief, Starter, Topic card | ✅ | 0.42 | none needed |
| 3.2 | A fixed protocol | Topic card | 🟡 | The clinician with 0% random actions, 0.32. The starter calls the clinician "a bedside protocol" | open: present it as the fixed protocol? |
| 3.3 | No treatment | Starter | ✅ | 0.94 | none needed |
| 3.4 | The published controller | Brief, Starter | ✅ | FQI on the usual 4 h table, 0.74 | none needed |
| 3.5 | Same observations and constraints for every policy | Brief | ✅ | Same test patients and reading errors | none needed |
| 3.6 | A hindsight bound (starter task 3, core) | Brief, Starter | ✅ | MPC with the full state 0.15; with the patient fitted to the chart 0.17 | none needed |

## 4. Learning

| # | Asked | Source | Status | What we have | Decision |
|---|---|---|---|---|---|
| 4.1 | Offline RL from logs: FQI or a conservative learner | Brief, Starter, Topic card | ✅ | Clone 0.40, FQI 0.39, CQL 0.36 | none needed |
| 4.2 | Decide at the real event times (starter task 2) | Starter | ✅ | One row per pressure reading; FQI 0.20 | none needed |
| 4.3 | Say how reading times that depend on the hidden condition are handled | Starter | ❌ | No discount, time since the last reading in the state, policy deployed in the simulator. Not written. Not checked: extra rows from sicker patients | open: write it |
| 4.4 | Elapsed time in the discount | Starter | 🟡 | The learner is undiscounted, so it does not apply; not explained | With 4.3 |
| 4.5 | A learned model inside MPC (starter task 4) | Brief, Starter | ✅ | Learned model 0.28, true model 0.15 | none needed |
| 4.6 | Why Trajectory Flow Matching | Starter (asks for EHR2Path) | ❌ | No doc gives the reason | Say why; ask Jesuino |
| 4.7 | Judged on full trajectories | Brief | ✅ | True mortality over the whole stay | none needed |
| 4.8 | Explain why the usual table fails: admission behaviour, tree splits (starter task 1, core) | Starter | ❌ | Not in the docs | Next piece of work |

## 5. Trusting the numbers

| # | Asked | Source | Status | What we have | Decision |
|---|---|---|---|---|---|
| 5.1 | Units and limiting cases | Brief | ✅ | Walkthrough §5 | none needed |
| 5.2 | A reproduced result | Brief | 🟡 | None | Not required: we have our baseline |
| 5.3 | Several seeds | Starter | ✅ | 20 | none needed |
| 5.4 | Intervals | Starter | 🟡 | `02_report.py` computes them; docs give means | Not needed |
| 5.5 | Several log sizes (training patients) | Starter | ❌ | Every run uses 3,000 | Not doing |
| 5.6 | Unseen conditions | Brief | 🟡 | Test patients; clinician with 0, 20 and 40% random actions. No other simulator parameters | open |
| 5.7 | Constraint violations, treatment burden | Brief, Topic card | 🟡 | Hours below 65 mmHg, fluid and vasopressor per policy; no limit set | Covered by 2.3 |
| 5.8 | A justified simulator or defensible estimates, checked on the simulator first | Brief, Topic card | ✅ | Truth in the simulator; WIS and FQE against it | none needed |
| 5.9 | Evaluation assumptions stated | Brief, Topic card | ✅ | Walkthrough §5 | none needed |
| 5.10 | The reward is the hidden damage: revisit | Starter | 🟡 | Listed as an assumption; not revisited | open |

## 6. Hand in

| # | Asked | Source | Status | What we have | Decision |
|---|---|---|---|---|---|
| 6.1 | Repository with a README and tests | Brief | ✅ | On `main` since 2026-12-01; 150 tests pass | none needed |
| 6.2 | One-page website with an interactive figure | Brief, Starter (its explorer page as a base, bin size as the slider) | ❔ | Nothing in the repository | Teammates |
| 6.3 | Poster | Brief | ❔ | Three figures from `08_poster_figures.py` | Teammates |
| 6.4 | One-page proposal by email | Brief | ❔ | Unknown | open |
| 6.5 | Every member can defend every claim | Brief | 🟡 | `docs/walkthrough.md`, in progress | In progress |
| 6.6 | Startup potential pitch | Brief | n/a | The topic is not marked | none needed |

## Waiting on Jesuino

- 1.3 to 1.5: the grounding numbers, from `05_practice_stats.py` on the full data.
- 4.6: why Trajectory Flow Matching.
- `configs/sim/last/tfm_phi.yaml` and the fallback in `sepsis/policies/mpc/tfm.py`: keep or remove.
