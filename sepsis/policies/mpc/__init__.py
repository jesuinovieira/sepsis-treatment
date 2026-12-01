"""Model predictive control (Q3, Q4): plan the doses against a model of the patient.

A plan picks one of the learners' 12 actions at each decision, every `hours`, and
minimizes the predicted damage at the end of the follow-up (so it plans to the end of
the stay). Damage is minimized, which also minimizes mortality, 1 - exp(-damage), for a
predicted patient.

Modules, by role:

* `planner`: the 12 actions, the clock and horizon, the cost of a plan under the true
  model, gradient search on relaxed plans.
* `search`: from a relaxed plan to the 12 actions: rounding, then polish.
* `oracle`: `mpc_oracle`, the true equations and the true patient; plans once.
* `replan`: the decision loop every chart-based MPC shares, and `mpc_fit` (true
  equations, patient fitted to the chart by `sepsis.dynamics.patient`).
* `tfm`: `mpc_tfm`, a model learned from the logs. Needs torch, so it is not imported
  here: list `sepsis.policies.mpc.tfm` under `plugins:` as well.

Listing `sepsis.policies.mpc` under `plugins:` registers `mpc_oracle` and `mpc_fit`.
"""

from sepsis.policies.mpc import oracle, replan  # noqa: F401  (registers the policies)
