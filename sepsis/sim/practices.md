# rl simulator design: practices and pitfalls

## design

- keep the model as small as the question needs; every new state is one more thing to validate
- conserve what is physical: every volume needs explicit inputs and outputs
- make every action costly somewhere, so no action dominates
- separate the true state, what is observed, and when it is observed
- set time scales on purpose: effect speed vs decision interval is what a timing study measures
- keep knobs in config, not buried in code: weights, horizon, logging randomness

## validation

- sanity checks before any learning: no treatment is worst, more of a treatment eventually hurts
- patients settle once the illness is over; damage stops growing
- unit tests on the equations: conservation, limits, units
- degenerate policies (nothing, always maximum, random) should not look too good
- every logged dose lands in its intended level
- look at single trajectories, not only means
- match a few real aggregates (charting gaps, doses, outcome rate); don't overfit them

## experiments

- many seeds; same patients and noise across the policies you compare
- different patients for the logs and for scoring
- score the outcome you care about, after damage has levelled off
- align the training reward with the score (horizon, discount), or report the gap
- reference policies: no treatment at the bottom, mpc on the true model at the top
- check the ranking survives other weights and parameters
- freeze and version the simulator; store the version with every result
- save the logs, or the seed and version that regenerate them

## pitfalls

- the damage weights decide the right answer (fluid vs vasopressor): report them
- the learner exploits the simulator: look at what the policy does, not just its score
- a short scoring horizon hides delayed harm (edema)
- a too-random logging policy makes offline rl and off-policy evaluation look easy; a too-deterministic one leaves nothing to compare
- tuning the simulator until the expected result appears: write the expectation down first
- reading effect sizes as findings: only directions transfer to patients
- changing the simulator mid-study: earlier results stop being comparable
- unit mismatches: per tick vs per hour, discount per step vs per hour
- float rounding at bin edges silently relabels actions

## reference

- gottesman et al. 2019, guidelines for reinforcement learning in healthcare, nature medicine
