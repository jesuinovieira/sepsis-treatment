# Analysis (Q2): can we trust a policy's score when it comes from the logs alone?

## The question

- In real data we can never run a new treatment policy on patients. We can only **estimate** how it would do, from the clinician's logs.
- In our simulator we can do both: estimate from logs, and run the policy for real.
- Q2 compares the two. If the estimate is far from the truth here, where everything is favourable, we should not trust it on real data.

## The setup

- **Data, per seed:** 3,000 patients to train policies, 1,000 "held-out" stays for the estimates, 1,000 test patients for the truth. 20 seeds.
- **A stay:** 48 h, cut into 12 windows of 4 h. In each window the action is one of 12 (3 fluid levels × 4 vasopressor levels).
- **The clinician:** scripted, with 20% random actions.
- **The truth** of a policy $`\pi`$: run it on the test patients and average their probability of death. $`D_i`$ is patient $`i`$'s final damage.

```math
V(\pi) = \frac{1}{n} \sum_i Y_i \qquad Y_i = 1 - e^{-D_i}
```

## Estimator 1: weighted importance sampling (WIS)

Idea: reuse the clinician's stays, and give more weight to the stays where the clinician happened to act as $`\pi`$ would.

- The weight of stay $`i`$, a product over its 12 windows:

```math
w_i = \prod_{t=1}^{12} \frac{\pi(a_t \mid s_t)}{\pi_b(a_t \mid s_t)}
```

- The estimate, and its effective sample size (ESS):

```math
\hat V_{\text{WIS}} = \frac{\sum_i w_i \, Y_i}{\sum_i w_i} \qquad \text{ESS} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}
```

- $`\pi_b`$ is the clinician's probability of its own action. We don't know it for a window, so a classifier estimates it from the state (never below 0.02).
- **ESS** says how many stays really carry the estimate. 1,000 would be ideal.
- A policy that always picks one action gives a stay weight 0 at the first disagreement. To avoid an empty estimate, the AI Clinician paper "softens" the policy, and so do we:

```math
\pi_{\text{soft}}(a \mid s) = \begin{cases} 0.99 & \text{if } a \text{ is the policy's action} \\ 0.01 / 11 & \text{otherwise} \end{cases}
```

## Estimator 2: fitted Q evaluation (FQE)

Idea: learn to predict the outcome from (state, action), then ask what the prediction is when $`\pi`$ chooses the actions.

- $`Q`$ is fitted backwards through the stay; $`s'`$ is the next state in the logs:

```math
Q(s, a) \approx \begin{cases} Y & \text{in the last window} \\ Q\big(s', \pi(s')\big) & \text{in earlier windows} \end{cases}
```

- The estimate is the prediction at admission, with the policy's first action:

```math
\hat V_{\text{FQE}} = \frac{1}{n} \sum_i Q\big(s_{i,1}, \pi(s_{i,1})\big)
```

- $`Q`$ is a regression (decision trees), refitted until the value at admission stops moving.
- It needs no weights, so it always returns a number, even for actions the clinician rarely took.

## What we found

| Policy | Truth | WIS | FQE |
|---|---|---|---|
| Clinician, as logged | 0.42 | | |
| Copy of the clinician | 0.49 | 0.43 | 0.42 |
| Greedy clone (BC) | 0.40 | 0.49 | 0.33 |
| CQL | 0.36 | 0.34 | 0.26 |
| FQI | 0.39 | 0.48 | 0.28 |
| FQI, free to leave the data | 0.45 | 0.07 | 0.23 |
| FQI, trained on overlapping states | 0.74 | 0.49 | 0.23 |

Means over 20 seeds, 4 h windows. The learners' settings were tuned on three separate seeds (`configs/sim/last/`).

1. **WIS is noisy.** For every learned policy its ESS is 1 to 5 stays out of 1,000, so the estimate is the outcome of a few patients. Its error swings by about 0.2 from seed to seed.
2. **FQE is stable but always too optimistic,** by 0.06 to 0.11 for the usual policies and up to 0.51 for the worst one.
3. **Neither sees a bad policy.** The two worst policies (last two rows) get estimates as good as or better than the good ones.
4. **Picking the policy with the best estimate backfires.** The pick has a true mortality of 0.43 (WIS) or 0.45 (FQE), worse than the clinician (0.42), when the best available policy is at 0.36.

## Why

- **The copy of the clinician is the key case.** It imitates the clinician window by window, yet dies more (0.49 against 0.42), and both estimators score it at the clinician's level.
- **The cause is the window.** A window action sums up about a dozen small decisions that the clinician adjusts as readings come in. A window policy cannot do that, and the table cannot show the difference.
- So the estimates are wrong before any estimator error is added.

## One row per clinician decision

Same logs, cut differently: one row each time the clinician reads the pressure (about 58 per stay, against 12 windows).

| Policy | Truth | WIS | FQE |
|---|---|---|---|
| Copy of the clinician | 0.43 | 0.49 | 0.42 |
| Greedy clone | 0.60 | 0.05 | 0.47 |
| FQI | 0.20 | 0.03 | 0.23 |
| FQI, free to leave the data | 0.19 | 0.22 | 0.25 |

1. **The copy is now the clinician** (0.43 against 0.42). The gap of the window copy is gone.
2. **A learner on this table treats far better:** FQI reaches 0.20, against 0.39 for FQI and 0.36 for CQL on 4 h windows, on all 20 seeds.
3. **FQE follows the truth here,** within 0.01 for the copy and 0.02 to 0.06 for FQI. It is still 0.14 too optimistic for the greedy clone.
4. **WIS gets worse.** A stay has about 60 probability ratios, not 12, so one stay carries the estimate of every learned policy. Using the clinician's exact probabilities from the simulator does not help.
5. **The gain needs two changes together:** deciding at every reading, and choosing a change of the vasopressor rate, not a level. Each alone makes the learner worse (+0.03 to +0.07); together they give -0.23 to -0.26.

## Policies much better than the clinician

The MPC policies plan with a model of the patient and replan every hour.

| Policy | Truth | WIS | FQE |
|---|---|---|---|
| MPC, sees the hidden patient | 0.15 | 0.08 | 0.27 |
| MPC, patient fitted to the chart | 0.17 | 0.04 | 0.28 |
| MPC, learned model | 0.28 | 0.08 | 0.30 |
| FQI, 1 h windows | 0.39 | 0.24 | 0.26 |

1. **Both estimators call the three MPC policies better than the clinician,** on all 20 seeds.
2. **Neither says by how much.** FQE shows a gain of 0.12 to 0.15 where the true gain is 0.14 to 0.27. WIS rests on one stay.
3. **Neither tells them from a window learner.** FQE rates each MPC policy worse than FQI at 1 h on 19 of 20 seeds, although their true mortality is 0.11 to 0.24 lower.

### The learned model is optimistic about its own plans

- At admission the learned-model MPC builds its first plan and predicts its final damage with its own model: 0.21 on average.
- The simulated damage of the same patients is 0.64. It is above the prediction on all 20 seeds, by 1.3 to 4.6 times.
- **A likely reason, not tested:** a planner picks the plan its model scores best, so it may land where the model errs on the good side.
- **Caveat, not like for like:** the prediction is for the first plan only; the controller revises its plan every hour.
- **Caveat, damage is not mortality:** mortality is 1 - exp(-damage) for each patient, then averaged. A few patients with very high damage pull the average damage up (0.64), but each adds at most one death, so mortality is 0.28 and not 1 - exp(-0.64) = 0.47. The model's damage predictions are bounded by what the logs show, so it cannot predict those patients.
- The reported mortality (0.28) is the simulator's, not the model's: this does not change it.

## Clinician randomness

The same run with a clinician that takes 0%, 20% or 40% random actions. Its own mortality moves with it: 0.32, 0.42, 0.57.

- **More randomness helps FQE.** Its optimism for the copy of the clinician goes from 0.14 to 0.07 to 0.01, and for FQI from 0.12 to 0.11 to 0.07.
- **It does not help WIS.** At 0% WIS is steady but 0.10 to 0.20 too optimistic; at 20% and 40% it rests on 1 to 4 stays and its error swings by 0.2 to 0.3.
- **At 0% no learner beats the clinician,** and both estimators still rate the learners as good or better.

## Reference points and treatment burden

True values on the test patients, means over 20 seeds. Hours below 65 mmHg are counted over the 48 h of decisions.

| Policy | Mortality | Hours below 65 mmHg | Fluid (L) | Mean vasopressor rate (mcg/kg/min) |
|---|---|---|---|---|
| No treatment | 0.94 | 46.2 | 0 | 0 |
| Clinician, as logged | 0.42 | 9.1 | 2.65 | 0.19 |
| Greedy clone (BC) | 0.40 | 7.5 | 0.84 | 0.36 |
| FQI | 0.39 | 9.4 | 1.06 | 0.30 |
| CQL | 0.36 | 10.0 | 1.05 | 0.26 |
| FQI, trained on overlapping states | 0.74 | 20.0 | 0.86 | 0.26 |
| FQI, one row per clinician decision | 0.20 | 6.3 | 1.04 | 0.16 |
| MPC, sees the hidden patient | 0.15 | 6.5 | 1.90 | 0.11 |
| MPC, patient fitted to the chart | 0.17 | 6.6 | 1.97 | 0.11 |
| MPC, learned model | 0.28 | 8.7 | 2.09 | 0.11 |

Window policies are on 4 h windows. No treatment: `uv run python scripts/sim/01_run.py --config configs/sim/tune/data.yaml --seeds $(seq 0 19)`.

1. **No treatment is the worst policy,** at 0.94. The worst treating policy in the last run is at 0.83 (FQI on 1 h windows, trained on overlapping states).
2. **That policy also gives the most fluid:** 9.0 L against the clinician's 2.65 L.
3. **The best policies keep the pressure up longest.** The MPC policies and FQI on one row per decision spend 6.3 to 6.6 hours below 65 mmHg, against 9.1 for the clinician and 20.0 for FQI trained on overlapping states.
4. **Every learned or planned policy in the table gives less fluid than the clinician.**
5. **No policy is held to a limit on these.** The learners are kept near the logged actions (support constraint, CQL's penalty), and the learned-model MPC pays for fluid above what the logs contain.

## Still to confirm

- **A warning sign that needs no ground truth (the echo).** It is positive on all 20 seeds for every policy trained on overlapping states and negative for every other, MPC included. The margin is small at 1 h and 2 h, and it is untested outside the simulator.
- **The window learners that choose a change of the vasopressor rate** leave the pressure low for 21 to 24 hours. Part of it is the coding: a change is turned back into a dose as its median number of steps, which loses a third of the clinician's dose on 4 h windows and a tenth on 1 h windows (one seed, `scripts/sim/q2_checks/change_copy.py`). On 1 h windows the learner still gives too little, and why is not tested.
- **The reward.** Every learner trains on the hidden damage added at each step, which real data does not have.
- **Why some estimates move.** Which stays carry the WIS weight was checked before the learners were tuned and not redone (`scripts/sim/q2_checks/weights.py`). The checks of why FQE is optimistic, made on the same runs, are in the git history only.

## Redraw the figures

- Commands and inputs: `README.md` ("Reproduce the results") and `docs/walkthrough.md`.
