# Walkthrough

- Every step from data to figures, in the order of the course brief (`docs/project_instructions.md`, "The project in one minute").
- Results: `docs/analysis.md`. Simulator details: `docs/simulator.md`. Dated decisions: `docs/decisions.md`.

## 1. A real system

- **System:** treatment of septic shock in the ICU with two drugs, fluid and a vasopressor.
- **Starting paper:** the AI Clinician (Komorowski et al., 2018): a policy learned from ICU logs cut into 4 h windows.
- **Simulator:** built on the version the course instructor provided as a starter, adjusted so that a few aggregates match real care.
- **Real data:** MIMIC-IV. It only grounds the simulator; no policy is trained on it.
- **Grounding:** `scripts/mimic/05_practice_stats.py` computes the same statistics on MIMIC-IV and on the simulator's logs (charting, doses, responses, outcomes).
- **Why a simulator:** the true outcome of any policy is known, so a policy and an estimate can both be checked.
- **Limit:** the simulator's parameters are invented. Directions transfer, effect sizes do not.

## 2. The control problem

| Piece | Here | Code |
|---|---|---|
| Hidden state `x` | volume, edema, vasopressor effect, severity, lactate, organ damage | `sepsis/sim/model.py` |
| Controls `u` | fluid rate (L/h), vasopressor rate (mcg/kg/min) | `sepsis/sim/model.py` |
| Not controlled `w` | the patient's hidden parameters, when a reading is charted and its noise | `sepsis/sim/sim.py` |
| Observations | blood pressure when charted (more often when low), lactate 30 min after the order | `sepsis/sim/sim.py` |
| Timing | 5-minute ticks; 48 h of decisions, then 120 h of follow-up with no new treatment | `sepsis/sim/sim.py` |
| Objective | organ damage at the end of the follow-up; mortality = 1 - exp(-damage) | `sepsis/evaluation/true_value.py` |
| Constraints | pressure of 65 mmHg or more: a target, not a hard limit (time below it adds damage, and the hours below it are reported); learners only choose actions the logs support (`support`, CQL's penalty) | `sepsis/sim/model.py`, `sepsis/policies/fqi.py`, `cql.py` |
| Actions offered | window learners and MPC: 12 per decision (3 fluid levels x 4 vasopressor levels), fluid given as 0.5 L boluses; per-decision learners: a bolus or not, and a change of the vasopressor rate | `sepsis/sim/binning.py`, `sepsis/sim/events.py` |

- **Why one decision at a time is not enough:** fluid raises the pressure now, but it leaks into the tissues (edema) and the harm shows hours later. A policy judged on the next reading alone does not see that cost.
- **The project's question:** what is lost when this problem is cut into fixed windows and learned from logs (`README.md`).

## 3. Baselines

| Baseline | What it is | Name in configs |
|---|---|---|
| No treatment | the floor | `no_treatment` |
| Scripted clinician | writes the logs (20% random actions); the reference for every policy | `clinician` |
| Clinician on a window grid | the same rules, deciding every 1, 2 or 4 h: the cost of deciding less often, with no learning | `clinician_window` |
| The usual 4 h table | FQI on 4 h windows whose state overlaps the action (`align: same`), as the AI Clinician | `fqi` |
| MPC with the true model and patient | the hindsight bound: no real controller has either | `mpc_oracle` |

- Every policy treats the same test patients with the same reading errors, so differences are paired.

## 4. Learning

### Steps every method shares

1. **Data.** Per seed, the simulator draws 3,000 training patients, 1,000 held-out and 1,000 test patients. The scripted clinician treats the first two groups; these are the logs. Cached. `sepsis/evaluation/harness.py`.
2. **Run.** `uv run python scripts/sim/01_run.py --config <name>` builds each policy listed in the config and scores it. Configs: `configs/sim/`; the reported runs use the tuned settings in `configs/sim/last/`.
3. **Score.** Each policy treats the test patients in the simulator. `sepsis/evaluation/true_value.py`.
4. **Output.** One row per seed and policy in `outputs/sim/runs/<run>/results.jsonl`.

### Card A: learners on a window table (clone, FQI, CQL)

- **Data:** the training logs.
- **Processing:** `sepsis/sim/binning.py` cuts each stay into windows of 1, 2 or 4 h and writes one row per window: state, action, reward, next state.
  - State: 7 numbers (mean and last pressure, lactate and its age, fluid given, vasopressor rate, hour).
  - `align: same`: the state is the window's own summary. `align: before`: the state is what was charted before the window.
  - Action: one of the 12. Reward: minus the damage added in the window.
- **Model and training:** the three learners differ only here.

| | Clone (`bc`) | FQI (`fqi`) | CQL (`cql`) |
|---|---|---|---|
| Model | decision trees: state to the clinician's action | decision trees: (state, action) to value | small neural network: state to a value per action |
| Training | one classification fit | one regression per sweep, one sweep per decision of a stay | gradient steps on the usual value loss plus a penalty on actions the logs rarely take |
| Stays near the logs by | copying them | only choosing actions the clinician plausibly takes (`support`) | the penalty weight (`alpha`) |
| Code | `sepsis/policies/bc.py` | `sepsis/policies/fqi.py` | `sepsis/policies/cql.py` (needs torch) |

- **Inference:** at the start of each window the policy reads the 7 numbers and picks an action; fluid is queued as boluses and the vasopressor rate is held to the next window (`sim.GridPolicy`).
- **Variants:** the clone that draws its action at random from the cloned probabilities is the "copy of the clinician" (`sample: true`).
- **Configs:** `configs/sim/last/learners.yaml`, `configs/sim/last/ope.yaml`.

### Card B: learners on one row per clinician decision

- **Data:** the same training logs.
- **Processing:** `sepsis/sim/events.py` writes one row each time the pressure is charted (about 58 per stay).
  - State: the 7 numbers plus 4 the clinician reads off the chart (time since the last reading, a bolus running, boluses in the last 3 h, the last bolus's effect).
  - Action: a bolus or not, and a change of the vasopressor rate in steps (down, hold, up).
- **Model and training:** the clone and FQI of card A on this table (`bc_event`, `fqi_event`). `sepsis/evaluation/ope_event.py`, `sepsis/policies/event.py`.
- **Inference:** the policy is asked at every reading, as the clinician is.
- **Ablation:** `fqi_change` keeps the windows but codes the vasopressor as a change (`sepsis/sim/change.py`, `sepsis/policies/change.py`); it separates the clock from the action coding.
- **Configs:** `configs/sim/last/ope_event.yaml`, `configs/sim/last/event_ablation.yaml`.

### Card C: planning with a model (MPC)

- **Shared planner:** at each decision, choose one of the 12 actions for every remaining hour so that the predicted final damage is lowest; give the first action; plan again at the next decision. `sepsis/policies/mpc/`.
  - Search: gradient steps on a relaxed plan, round to the 12 actions, then improve one decision at a time (`planner.py`, `search.py`).
- **The three versions differ in the model of the patient:**

| | True model, true patient (`mpc_oracle`) | True model, fitted patient (`mpc_fit`) | Learned model (`mpc_tfm`) |
|---|---|---|---|
| Data | none | the patient's own chart so far | the training logs |
| Processing | none | none | pairs of consecutive readings, with the doses given between them |
| Model | the simulator's equations | the simulator's equations | a neural network (Trajectory Flow Matching) plus two small networks that predict damage |
| Training | none | none in advance; 8 patient numbers are refitted to the chart at each decision | fitted once per seed on the logs, with early stopping |
| Inference | plans once at admission | every hour: refit the patient, then update the plan | every hour: update the plan from the latest readings |
| Code | `mpc/oracle.py` | `mpc/replan.py`, `sepsis/dynamics/patient.py` | `mpc/tfm.py`, `sepsis/dynamics/tfm.py` (needs torch and a GPU) |

- **What each gap means:** oracle to fitted patient = missing information; fitted patient to learned model = model error.
- **Configs:** `configs/sim/last/oracle.yaml`, `fit.yaml`, `tfm.yaml`, `mpc_ope.yaml`.

## 5. Trusting the numbers

- **Truth.** Every policy is run on the same 1,000 test patients per seed, 20 seeds. `sepsis/evaluation/true_value.py`.
- **Estimates from the logs.** WIS and FQE on the held-out logs, compared with the truth: this is Q2 (`docs/analysis.md`).
  - Window policies: `sepsis/evaluation/ope.py`.
  - Per-decision policies: `sepsis/evaluation/ope_event.py`.
  - MPC policies, replayed on the logs at each decision: `sepsis/evaluation/ope_replay.py`.
  - Estimates a run did not record, from its saved answers: `sepsis/evaluation/rescore.py`.
- **Units.** Hours, litres, mmHg, and mcg/kg/min for the vasopressor, stated at the top of `sepsis/sim/model.py`. A test checks that fluid is conserved.
- **Limiting cases.** No treatment is the worst policy and MPC with the true model and patient the best; the oracle's planned damage equals its simulated damage. Numbers: `docs/analysis.md`, "Reference points and treatment burden".
- **Reproduced result.** None from the paper. We rebuilt the AI Clinician's design (4 h windows, a learner on the logs) in our own simulator, so its numbers cannot be compared with ours. Its headline numbers are also off-policy estimates, and in our simulator such estimates do not follow the truth, so matching them would not show that a policy is good.
- **Unseen conditions.** Policies are scored on test patients that are in no log, on 20 seeds, and the comparison is repeated with a clinician that takes 0% and 40% random actions. Not done: other simulator parameters or damage weights.
- **Treatment burden.** Every run records the hours with pressure below 65 mmHg, the fluid given and the vasopressor rate per policy (same section of `docs/analysis.md`). No policy is held to a hard limit on them.
- **Assumptions.**
  - The simulator's equations and parameters are invented; only aggregates are matched to MIMIC-IV.
  - Mortality is 1 - exp(-damage) at the end of the follow-up.
  - The logs come from a scripted clinician with a known share of random actions.
  - Every learner's reward is the hidden damage added at each step, which real data does not have.
  - The estimators use clinician probabilities estimated by a classifier (never below 0.02), and WIS scores a deterministic policy as taking its own action with probability 0.99.
- **Tests** (`tests/`, `uv run pytest`). Fluid is conserved; rewards add up to the damage that sets mortality; every policy sees the same reading errors; a plan's predicted cost matches the simulation.
- **Tuning.** Settings are tuned on seeds 100 to 102, never on the reported seeds 0 to 19.
  - The sweeps: `configs/sim/tune/`, one config per job, written by `make.py`. `data.yaml` is run first: it simulates the tuning seeds' data.
  - The chosen settings: `configs/sim/last/`, which the reported runs use.
- **Frozen simulator.** Tag `sim-v1`; every run records the simulator's hash, and a changed simulator starts a new data cache.
- **One-off checks.** `scripts/sim/q2_checks/`: who carries the WIS weight (`weights.py`), whether the change coding loses dose (`change_copy.py`).

## Scripts, in order

| Script | What it does |
|---|---|
| `scripts/mimic/00_download_demo.py` to `03_build_facts.py` | MIMIC-IV: download the demo, build the database, the cohort, the readings and infusions |
| `scripts/mimic/05_practice_stats.py` | real care against the simulator (step 1) |
| `scripts/sim/01_run.py` | run a config: data, training, true score, estimates |
| `scripts/sim/02_report.py` | summary table and standard figures of any runs |
| `scripts/sim/04_analysis_figures.py` | the analysis figures |
| `scripts/sim/05_ope_rescore.py` | recompute estimates from a run's saved answers |
| `scripts/sim/06_tfm_curves.py` | training curves of the learned model |
| `scripts/sim/07_compute.py` | training and deciding time per policy |
| `scripts/sim/08_poster_figures.py` | the three poster figures |

## Redraw the figures

- **Poster figures** (three, in `outputs/sim/figures/poster/`): `uv run python scripts/sim/08_poster_figures.py`
- **Analysis figures** (2 to 9 and 11 to 14, in `outputs/sim/figures/analysis/`): `uv run python scripts/sim/04_analysis_figures.py`
- **Inputs.** Both read run folders under `outputs/sim/runs/`. The `inputs` of each figure config (`configs/sim/poster_figures.yaml`, `ope_figures.yaml`, `event_figures.yaml`) list the run sets and the `01_run.py` arguments that make each; a script stops on a missing set and prints its command. The full list: `README.md`, "Reproduce the results".
- **One step is automatic.** Estimates on previous states that a run did not record are computed from its saved answers the first time a script needs them.

## Future work (in the repository, not in the results)

- **Policies on MIMIC-IV.** `scripts/mimic/04_build_variant.py`, `sepsis/mdp/` and `configs/variants/` turn the MIMIC-IV readings into (state, action, reward) tables. On hold since 2026-11-17: nothing is trained on them.
