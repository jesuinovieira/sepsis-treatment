# Workstream 2: AI Clinician baseline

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

The tuple file written by workstream 1 (`sepsis_mpc/data/tuples.py`), located at
`sepsis_mpc.paths.processed_dir(mode) / "tuples.parquet"`. Columns are defined in
`sepsis_mpc/data/schema.py`: identifiers, `action` (0..24), `reward`, `done`, `split`, and
everything else is a state feature (`schema.state_columns(df.columns)`).

## Output the later stages need

- A saved Q-function with a `q_values(states) -> array[n, 25]` entry point. The MPC controller
  uses it as a terminal cost; off-policy evaluation uses it as the doubly-robust control variate.
- A saved behavior policy with `prob(states) -> array[n, 25]`.

Where to save: `sepsis_mpc.paths.outputs_dir(mode, "baselines")`.

## Reminders

- Develop on `--data demo`. Do not run `--data full` from inside any AI tool (see `CLAUDE.md`).
- The demo has ~100 patients, so a cohort of a few stays. Tests check "runs without crashing",
  not metrics.
