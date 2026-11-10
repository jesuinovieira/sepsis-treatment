# Workstream 2: policies (AI Clinician baseline first)

Owner: (colleague). This folder is yours; organize it as you see fit.
The only fixed points are the inputs you consume and the outputs the later stages need.

## What the proposal asks for

- Fitted Q-iteration (FQI) on the logged tuples, with a conservative (CQL-style) penalty on
  actions unsupported by the data. Output: a Q-function over the 25 discrete actions and its
  greedy policy. The proposal mentions "Q-learning" loosely; FQI + CQL is the current plan,
  change it if you have a reason and note it in `docs/decisions.md`.
- A behavior-policy classifier `pi_beta(a | s)` for off-policy evaluation and as a feature
  sanity check.
- One figure: clinician vs. FQI action distribution on the 5x5 grid.

## Input you can rely on

A variant's tuple file written by workstream 1 (`sepsis/mdp/tuples.py`), located at
`sepsis.paths.variant_dir(mode, name) / "tuples.parquet"`. The row structure is fixed by
`sepsis/mdp/schema.py`: identifiers, `dt_hours`, `action`, `reward`, `done`, `split`, and
everything else is a state feature (`schema.state_columns(df.columns)`). Read what varies
from the variant folder, not from code: the state columns from the file, the action count
and bin edges from `action_bins.json`, and discount by `dt_hours`. Record the variant name
and hash with every result.

## Output the later stages need

- A saved Q-function with a `q_values(states) -> array[n, n_actions]` entry point. The MPC controller
  uses it as a terminal cost; off-policy evaluation uses it as the doubly-robust control variate.
- A saved behavior policy with `prob(states) -> array[n, n_actions]`.

Where to save: `sepsis.paths.outputs_dir(mode, "policies")`.

## Reminders

- Develop on `--data demo`. Do not run `--data full` from inside any AI tool (see `CLAUDE.md`).
- The demo has ~100 patients, so a cohort of a few stays. Tests check "runs without crashing",
  not metrics.
