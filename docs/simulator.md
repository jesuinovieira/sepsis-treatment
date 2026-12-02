# Simulator

## Model (`sepsis/sim/model.py`)

- Continuous-time patient model in JAX. Ground truth for every experiment.
- Built on the simulator the course instructor provided as a starter, adjusted so that a few aggregates match MIMIC-IV septic shock (`scripts/mimic/05_practice_stats.py`).
- Invented parameters, not fitted to patients. Only directions transfer, not effect sizes.
- Hidden state: volume V, edema E, vasopressor effect c, vasodilation severity s, lactate L, organ damage D.
- Controls: fluid rate (L/h), vasopressor rate (mcg/kg/min).
- Fluid leaves only as urine, less when MAP < 65.
- Mortality = 1 - exp(-D) at the end of follow-up.

## Loop (`sepsis/sim/sim.py`)

- 5-minute ticks.
- Blood pressure charted when due, more often when low.
- Lactate results return 30 min after the order.
- Charting noise drawn up front per patient and tick: same reading errors under every policy.
- Scripted clinician logs the exact probability of each action.
- Episode: 48 h of decisions, then 120 h follow-up with no new treatment.

## Binning (`sepsis/sim/binning.py`)

- Turns a chart into (s, a, r, s') rows on a fixed grid.
- `window`: bin size (48 ticks = 4 h).
- `align="same"`: the usual AI Clinician table. State includes readings taken after the action started.
- `align="before"`: state is what was known at the window start.
- Fluid action = litres started in the window, played back as 0.5 L boluses.

## Harness (`sepsis/evaluation/harness.py`)

- Per seed: train logs (3,000), held-out clinician logs (1,000), test patients (1,000).
- Cached in `outputs/sim/cache/<hash>/`. Editing the simulator starts a new cache.
- Trained learners (FQI, CQL, BC) cached next to their data, in `policies/<code hash>/`, one file per seed and settings. Editing `sepsis/sim/`, `sepsis/policies/` or the policy's factory retrains.
- Each result row records compute: training (`train_seconds`, `train_cpu_seconds`, `train_cpus`), deciding on the test patients (`act_seconds`, `act_cpu_seconds`), `cpus`. The manifest records CPUs, Slurm job and peak memory.
- Policies and estimators registered by name, listed in `configs/sim/*.yaml`.
- New policy: copy `sepsis/evaluation/example_plugin.py`, list it under `plugins:`.
- Results: `outputs/sim/runs/<date>-<name>-<id>/results.jsonl`, one row per seed and policy.
- Load all runs: `sepsis.evaluation.results.load()`.

## MPC (`sepsis/policies/mpc/`)

- Modules: `planner` (actions, true-model cost, gradient search), `search` (rounding, polish), `oracle`, `replan` (decision loop, `mpc_fit`), `tfm`. Patient fit: `sepsis/dynamics/patient.py`.
- Plugins: `configs/sim/mpc.yaml` (true model), `mpc_tfm.yaml` (TFM, adds `sepsis.policies.mpc.tfm`). One GPU job per seed; `uv sync --extra ml --extra gpu`.
- Same 12 actions as the learners (1-h dose levels), same playback (`sim.GridPolicy`).
- Plans to the end of the follow-up; minimizes final damage, so mortality too.
- Planner: gradients on relaxed action probabilities, round to the nearest doses, then polish one decision at a time.
- Rounding alone is useless (damage 5-9 vs 0.15 after polishing): never skip the polish.
- `mpc_oracle`: true equations, true patient, one plan at admission. Planned damage equals simulated damage.
- `mpc_oracle` below 1 h starts from the hourly plan, so it is never worse.
- `mpc_fit`: true equations, chart only. Refits 8 numbers per patient each hour (`sepsis/dynamics/patient.py`), then re-polishes the plan.
- `mpc_tfm`: TFM fitted to the training logs, plus heads for damage between readings and over the follow-up.
- Chart TFM needs the litres given so far: without it, edema is invisible and the planner floods patients.
- Damage heads are bounded by what the logs show; the follow-up head learns log(1 + damage). Unbounded, they returned damage 10-20 on drifted states.
- TFM reads 12 readings of history (3 predicts the follow-up badly).
- `support: true`: a plan pays 1 unit of damage per litre above the logs' 99th percentile of fluid given by that hour.
- Gaps: oracle to `mpc_fit` = missing information; `mpc_fit` to chart TFM = model error; oracle to full-state TFM = model error alone.

## Practices

- Keep the model as small as the question needs.
- Conserve volume: every input has an output.
- Every action costs something somewhere.
- Keep true state, observation and observation time separate.
- Knobs in config, not in code.
- Sanity first: no treatment is worst; too much of a treatment hurts.
- Unit-test the equations: conservation, limits, units.
- Look at single trajectories, not only means.
- Match a few real aggregates (`scripts/mimic/05_practice_stats.py`); don't overfit them.
- Many seeds, same patients and noise across compared policies.
- Different patients for logs and for scoring.
- Score after damage levels off.
- Align the training reward with the score, or report the gap.
- References: no treatment at the bottom, MPC on the true model at the top.
- Check the ranking survives other weights and parameters.
- Write the expected result down before tuning.
- Store the simulator version with every result.

## Pitfalls

- Damage weights decide fluid vs vasopressor: report them.
- Learners exploit the simulator: look at what the policy does.
- A short scoring horizon hides delayed harm (edema).
- Too random a clinician makes offline RL look easy; too deterministic leaves nothing to compare.
- Changing the simulator mid-study breaks comparisons.
- Units: per tick vs per hour; discount per step vs per hour.
- Float rounding at bin edges relabels actions.
- Reference: Gottesman et al. 2019, Nature Medicine.
