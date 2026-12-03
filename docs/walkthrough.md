# Walkthrough

- Every step from data to results, in the order of the course brief (`docs/project_instructions.md`, "The project in one minute").
- Results: `docs/analysis.md`. Simulator details: `docs/simulator.md`. Dated decisions: `docs/decisions.md`.

## 1. A real system

- **System:** treatment of septic shock in the ICU with two drugs, fluid and a vasopressor.
- **Starting paper:** the AI Clinician (Komorowski et al., 2018): a policy learned from ICU logs cut into 4 h windows.
- **Simulator:** built on the version the course instructor provided as a starter.
  - **Why a simulator:** the true outcome of any policy is known, so a policy and an estimate can both be checked.
  - **Adjustments:** match a few aggregates of real care, and make the comparison between policies fair (list below).
  - **Limit:** the simulator's parameters are invented. Directions transfer, effect sizes do not.
- **Grounding in real data:** `scripts/mimic/05_practice_stats.py` compares statistics on MIMIC-IV and on the simulator's logs for seed 0 (charting, doses, responses, outcomes).
  - **Real patients:** adults in septic shock (a vasopressor and a lactate above 2 mmol/L in the first 24 h); milder sepsis is left out.
  - **No cardiac surgery unit:** its stays meet the sepsis definition mostly through preventive antibiotics and vasopressors after surgery.
  - **Hour 0:** we set it at the first vasopressor in the ICU (ICU admission if one is already running). That is when shock is recognised, and simulated patients start in shock.
  - **Limits:** real patients have often had fluid before hour 0, so early pressures differ from ours. MIMIC-IV records only fluid given in the ICU, not in the emergency department.

### Changes to the starter simulator

- **To match real care in MIMIC-IV, we:**
  - started lactate at its steady state for the admission pressure and severity, and slowed its clearance;
  - made the recheck 15 minutes after a low pressure occasional (35% of the time), not systematic;
  - ordered lactate again every 3 h while it is high, not every 6 h;
  - started the vasopressor at a higher rate and weaned it sooner;
  - let some patients be read more often than hourly.
- **To make the comparison between policies fair, we:**
  - let fluid leave the body as urine (in the patient model only; no policy observes it);
  - read mortality after 120 h of follow-up with no treatment, since the harm of edema shows late;
  - removed the discount from the reward and added the follow-up damage to the last window, since mortality counts all damage equally;
  - counted the fluid action as boluses started in the window, so "high" means the same at every window size;
  - drew the reading errors up front, so every policy sees the same ones;
  - logged the clinician's exact probability of each action, for the estimates of section 5;
  - rounded vasopressor doses to the 0.05 grid, to remove a float rounding error.

## 2. The control problem

- **Hidden state `x`** (`sepsis/sim/model.py`): six quantities the model carries from one moment to the next.
  - **Volume:** the blood in circulation. Starts low at admission. Leaks into the tissues, faster when severity is high. The kidneys remove the excess when the pressure is adequate.
  - **Edema:** the fluid that leaked into the tissues. Returns to the blood slowly.
  - **Vasopressor effect:** the drug's action on the vessels. Follows the infusion rate with a lag of about 6 minutes. Weaker when lactate is high.
  - **Severity:** how dilated the vessels are, which lowers the pressure. Grows until the antibiotics act (2 to 10 h after admission), then recovers. Low pressure makes it worse.
  - **Lactate:** a blood marker of poor circulation. Rises with low pressure and severity. Clears slowly.
  - **Damage:** harm to the organs. Only goes up. Three sources: pressure below 65 mmHg, edema above 1 L, the vasopressor itself.
  - **Pressure** is not a state: it is recomputed at every instant from volume, severity and the vasopressor effect.
- **Observations** (`sepsis/sim/sim.py`): what can be seen on the chart, with simulated reading errors.
  - **Pressure:** read at admission, then about every hour. After a normal reading, some patients are read again after 30 minutes. After a low reading, sometimes read again after 15 minutes.
  - **Lactate:** read at admission, then ordered every 6 hours. While it is high, every 3 hours. While the pressure is low, every 2 hours. The result comes 30 minutes after the order.
  - **Doses given:** always known.
  - **Reading times:** a low pressure brings more readings, whatever the policy.
- **Controls `u`:** the rates of the two drugs.
  - **Fluid** (L/h): raises the pressure right away, with diminishing returns. Leaks into the tissues within an hour or two. Adds damage later, as edema.
  - **Vasopressor** (mcg/kg/min): raises the pressure within minutes, up to a ceiling. Adds damage directly, more at high rates.
  - **Actions offered to window learners and MPC** (`sepsis/sim/binning.py`): 12, from 3 fluid levels (no bolus, one, more) and 4 vasopressor levels (none, low, medium, high). A bolus is 0.5 L over 30 minutes.
  - **Actions offered to per-decision learners** (`sepsis/sim/events.py`): 10, from a bolus or not and 5 changes of the vasopressor rate (one step down, hold, one to three steps up).
  - **Why one decision at a time is not enough:** a drug's benefit shows at the next reading; its damage shows later, hours later for fluid. A policy judged on the next reading alone does not see that cost.
- **Not controlled `w`:** what differs between patients, and what chance decides.
  - **The patient:** how ill at admission, and six hidden parameters.
    - **Fluid response factor:** how much pressure volume adds.
    - **Vasopressor resistance:** the dose needed for half the effect.
    - **Leak factor:** how much severity speeds the leak into the tissues.
    - **Severity growth** before the antibiotics act.
    - **Severity decrease** after the antibiotics act.
    - **Antibiotic time:** when they act (2 to 10 h after admission).
  - **The chart:** reading times and reading errors, described under Observations.
- **Timing** (`sepsis/sim/sim.py`): the simulation moves in 5-minute ticks.
  - **Decisions:** the first 48 h. The clinician and per-decision learners decide at each pressure reading; window learners at the start of each window (1, 2 or 4 h); MPC every hour.
  - **Follow-up:** 120 h more, with no treatment and no readings.
- **Objective** (`sepsis/evaluation/true_value.py`): the lowest damage at the end of the follow-up.
  - **Mortality:** 1 - exp(-damage), averaged over the test patients. This is the score of a policy.
- **Constraints:**
  - **Pressure of 65 mmHg or more:** a target, not a hard limit. Time below it adds damage, and the hours below it are reported.
  - **Supported actions:** a learner only chooses actions the clinician plausibly takes in that state. FQI drops the others (`support` in `sepsis/policies/fqi.py`).
- **The project's question:** what is lost when this problem is cut into fixed windows and learned from logs (`README.md`).

## 3. Baselines

- **No treatment** (`no_treatment`): the floor.
- **Scripted clinician** (`clinician`, `sepsis/sim/sim.py`): writes the logs; the reference for every policy.
  - **When:** decides at each pressure reading, and only then.
  - **Below its target:** a 0.5 L bolus while fluid still helps; otherwise one step more vasopressor (0.05 mcg/kg/min). More than 10 mmHg below, one more step as well.
  - **Fluid still helps:** the last bolus raised the pressure by 3 mmHg or more, and the bolus limit is not reached.
  - **More than 5 mmHg above its target:** one step less vasopressor, half the time.
  - **Varies per patient:** the target (60 to 70 mmHg), the bolus limit (1 to 4 in 3 h), how often it reacts to a low reading (50 to 100%).
  - **Random actions:** 20% of decisions are drawn at random (nothing, a bolus, one step up, one step down). Without them the logs would never show what another action does.
  - **As a fixed protocol:** with no random actions (0%), the clinician can be considered a fixed protocol.
- **AI Clinician-style learner** (`fqi`): FQI on 4 h windows whose state overlaps the action (`align: same`).
  - **Same as the paper:** 4 h windows; the state summarises the same window as the action.
  - **Different:** decision trees in place of 750 clustered states; 12 actions in place of 25; a reward at each window in place of one at the end.
  - **Why different:** it follows the structure of the starter simulator. The focus is on the impact of the windows, not on the learner.
- **The hindsight bound, the ceiling** (`mpc_oracle`, `sepsis/policies/mpc/oracle.py`): MPC with the true model and the true patient.
  - **Knows:** the simulator's equations, and the patient's hidden state and parameters. So it knows the patient's whole future under any plan.
  - **Does:** plans once at admission, using the same 12 actions over the 48 h, and gives that plan. No need to replan.
  - **Why a bound:** no controller can know more. It shows how far every other policy is from what these actions can achieve. It is not a method.
  - **Limit:** there are too many plans to try them all. The search stops at a plan that no single change improves, so the best plan could be a little better.

## 4. Learning

### Steps every method shares

1. **Data** (`sepsis/evaluation/harness.py`): per seed, the simulator draws three separate groups of patients.
   - **Training, 3,000:** treated by the scripted clinician. Their logs are what the learners learn from.
   - **Held-out, 1,000:** also treated by the clinician. Their logs are used only for the estimates of section 5, so no estimate uses logs a policy learned from.
   - **Test, 1,000:** treated by each policy in turn. They are in no log.
2. **Run:** `uv run python scripts/sim/01_run.py --config <name>` builds each policy listed in the config, then scores it.
   - **Configs:** `configs/sim/`. The reported runs use the tuned settings in `configs/sim/last/`.
   - **Tuning:** each method's settings were tried on three separate seeds (100 to 102) and the best kept. No setting was chosen on the reported seeds (0 to 19). The sweeps: `configs/sim/tune/`.
3. **Score** (`sepsis/evaluation/true_value.py`): each policy treats the test patients in the simulator, with the same reading errors. The score is the mean mortality.
4. **Output:** one row per seed and policy in `outputs/sim/runs/<run>/results.jsonl`.

### Card A: learners on a window table (clone, FQI)

- **Data:** the training logs.
- **Processing** (`sepsis/sim/binning.py`): each stay is cut into windows of 1, 2 or 4 h. One row per window: state, action, reward, next state.
  - **State, 7 numbers:** mean pressure over the last window, last pressure, last lactate, age of that lactate, fluid given so far, vasopressor rate running, hours since admission.
  - **Action, one of 12:** the fluid level (boluses started in the window: none, one, more) and the vasopressor level (largest rate in the window: none, low, medium, high).
  - **Reward:** minus the damage added during the window. The last window also carries the damage of the follow-up.
  - **Corrected table (`align: before`):** the state is read at the start of the window. It holds only what was known before the action.
  - **AI Clinician-style table (`align: same`):** the state is read at the end of the window. Its pressures were measured after the treatment began, and its fluid and vasopressor numbers include the action itself.
- **FQI** (`sepsis/policies/fqi.py`): learns the value (Q function) of each action in each state, then takes the action with the highest value (approximate dynamic programming / fitted value iteration).
  - **Model:** the Q function is regressed using decision trees. Input: the 7 numbers and an action. Output: the Q value, which is minus the damage still to come if that action is taken.
  - **Training:** the Q function is fitted to targets, in sweeps.
    - **Sweep 1:** the target is the reward of the window alone.
    - **Each later sweep:** the target is the reward of the window, plus the highest Q value of the next state among the allowed actions, from the previous sweep's regression. A new regression is fitted to these targets.
    - **One step per sweep:** each sweep makes the value look one window further ahead. So it is complete for the last window after sweep 1, and for the first window after one sweep per window of a stay (12 at 4 h).
  - **Stays near the logs (`support`):** a second set of trees estimates how likely the clinician is to take each action in a state. FQI may only choose actions that are likely enough compared with the clinician's favourite. Without this it picks actions the logs say nothing about.
- **Clone** (`sepsis/policies/bc.py`): learns what the clinician does, with no notion of value.
  - **Model:** decision trees. Input: the 7 numbers. Output: the probability of each of the 12 actions.
  - **Training:** one fit, on the states and actions of the table. The rewards are not used.
  - **Acts:** takes the most likely action.
  - **Copy of the clinician** (`sample: true`): draws its action from the predicted probabilities. It behaves like the logs, so it is the control for the estimates (section 5).
- **Inference** (`sim.GridPolicy` in `sepsis/sim/sim.py`): how a trained policy treats a patient.
  - **When:** at the start of each window, and not again until the next one.
  - **Reads:** the 7 numbers from the chart so far. No policy can read the end of a window before treating it, even if it was trained on states read at the end of the window.
  - **Gives:** the typical dose of the chosen level in the logs. Fluid as 0.5 L boluses; the vasopressor rate held until the next window.
- **Window size:** finer windows by themselves did not help FQI (0.39 at 4 h, 0.40 at 1 h). Fast events averaged away were not measured alone.
  - **A balance:** a finer window is more precise, but a stay becomes a longer chain of decisions to learn (48 at 1 h, 12 at 4 h).
  - **May be specific to our setup:** the state keeps the last pressure reading as well as the window's mean, and the simplified simulator has few fast events.
- **Tuned:** for FQI, how close to the clinician's actions it must stay (`support`) and the smallest tree leaf. The clone is not tuned.
- **Configs:** `configs/sim/last/learners.yaml`, `configs/sim/last/ope.yaml`.

### Card B: planning with a model (MPC)

- **Idea:** no value is learned. At each decision the controller predicts the rest of the stay with a model of the patient, and chooses the plan with the lowest predicted damage.
- **Shared planner** (`sepsis/policies/mpc/planner.py`, `search.py`): the same for the three versions.
  - **A plan:** one of the 12 actions of card A for each remaining hour of the 48 h.
  - **Its cost:** the model simulates the stay under the plan and returns the damage at the end of the follow-up. The model is the only part that differs between the three versions.
  - **Search, in three steps:** there are too many plans to try them all.
    - **Smooth plan** (trajectory optimization on a relaxed plan): each hour holds a weight on each of the 12 actions, and gives the weighted average of their doses. Gradient steps move the weights to lower the cost.
    - **Round:** each hour's averaged doses are replaced by the action with the nearest doses.
    - **Polish** (local search, one hour at a time): at each hour in turn, try all 12 actions with the rest of the plan fixed, and keep the best. The pass over all hours is repeated a few times, since a change at one hour can change what is best at another. Without this step the plan is poor.
  - **Replanning:** only the first action of the plan is given. At the next decision the plan is updated with what the chart now shows.
- **Three versions:** the same planner, with a different model of the patient.
  - **True model, true patient** (`mpc_oracle`, `mpc/oracle.py`): the hindsight bound of section 3.
    - **Knows:** the simulator's equations, the patient's hidden state at admission and the six hidden parameters.
    - **Plans once:** its prediction of the stay is exact, because chance only affects the readings, not the patient. New readings teach it nothing, so there is no reason to replan.
  - **True model, fitted patient** (`mpc_fit`, `mpc/replan.py`, `sepsis/dynamics/patient.py`): knows the simulator's equations, but sees only the chart.
    - **Unknown, 8 numbers:** the patient's six hidden parameters, and the severity and volume at admission.
    - **Each hour:** the controller fits the patient to the chart so far, plans the rest of the stay for that patient, and gives the first action of the plan.
    - **Fit** (maximum a posteriori): every hour, find the 8 numbers that best explain the chart so far.
      - **Gap to the readings:** for a candidate patient, the model replays the stay so far under the doses actually given. The gap is between its pressures and lactates and the ones read.
      - **Preference for a typical patient:** a penalty on unusual values keeps the fit near a typical patient. It starts at a typical patient and moves away as readings come in.
      - **Search:** gradient steps on the 8 numbers lower the gap plus the penalty. This gradient descent is separate from the one on the plan: one finds the patient, the other finds the doses. Each hour's search starts from the numbers found the hour before, which takes fewer steps than starting over.
    - **Plan:** at admission, the full three-step search. Later, only the polish, on the previous plan, from the current hour on.
    - **No training:** nothing is learned from the logs.
    - **Not usable in practice:** it needs the true equations, which nobody has for a real patient. It shows what is lost by seeing only the chart, with a perfect model.
  - **Learned model** (`mpc_tfm`, `mpc/tfm.py`, `sepsis/dynamics/tfm.py`): knows no equations and sees only the chart. It learns how patients respond from the training logs.
    - **Data:** the training logs, one row per pair of consecutive pressure readings.
    - **Model of the chart** (Trajectory Flow Matching, Zhang et al. 2024): a neural network that learns how the chart moves between two readings.
      - **What it is:** flow matching where the flow runs in clinical time, from one reading to the next. The usual flow matching runs from noise to data.
      - **Formula:** `dx/dt = v(t, x, doses, history)`. `x` is the pressure and last lactate, and `v`, given by the network, is the speed at which they change.
      - **Input:** the time, the current pressure and last lactate, the doses given until the next reading with the fluid given so far, and the 12 readings before.
      - **Prediction:** following `v` from the current reading for a chosen length of time gives the pressure and lactate at the end of it.
      - **Irregular readings:** training uses the real time between two readings, 15 minutes or an hour alike. No windows are needed.
      - **Network:** a plain feed-forward network (three hidden layers of 256 units), as are the damage models. History enters only through the 12 previous readings in the input.
    - **Models of the damage:** the plan's cost is damage, but the chart model predicts only pressure and lactate. Two small neural networks predict damage, one for each part of the stay.
      - **During the 48 h:** the damage added between two readings, from the same input as the chart model. Learned from each pair of readings in the logs.
      - **During the follow-up:** all the damage of the 120 h, from the last reading of the stay. Nothing is read after 48 h, so the chart model cannot step through it. Learned from one row per logged patient.
      - **Bounded:** neither predicts more than 1.5 times the most the logs show. Without the bound, plans far from the logs got absurd costs.
    - **Training:** once per seed, before any test patient is treated. 10% of the training patients are set aside, and training stops when the error on them stops improving.
    - **Each hour:** the controller reads the latest chart and updates its plan. It does not fit a patient: one model serves every patient, and all it knows about this one is the readings in its input.
    - **Cost of a plan:** the chart model steps hour by hour to 48 h under the planned doses, each prediction feeding the next. The cost is the predicted damage of each hour, summed, plus the predicted damage of the follow-up.
    - **Plan:** as for the fitted patient. The full three-step search at admission, then only the polish.
    - **Stays near the logs (`support`):** a plan pays a penalty for giving more fluid by any hour than 99% of logged patients had by then. The model has seen nothing beyond that.
    - **Limit:** the model is optimistic about its own plans. The search keeps the plan the model scores best, which can be one where the model is wrong on the good side (`docs/analysis.md`).
- **What each gap means:** each version gives up one advantage of the one before.
  - **Hindsight bound to fitted patient:** the same equations, but the chart in place of the hidden patient. The gap is the cost of missing information.
  - **Fitted patient to learned model:** the same chart, but a learned model in place of the true equations. The gap is the cost of model error.
- **Tuned:**
  - **Planner:** the number of gradient steps, their size, and the number of polish passes. Tuned on the hindsight bound; the same values are used for all three versions.
  - **Fitted patient:** the number of fit steps and their size.
  - **Learned model:** the width of the network and its learning rate.
- **Configs:** `configs/sim/last/oracle.yaml`, `fit.yaml`, `tfm.yaml`, `mpc_ope.yaml`.

### Card C: learners on one row per clinician decision

- **Idea:** the learner decides when the clinician decides, and chooses the same kind of action.
- **Data:** the same training logs.
- **Processing** (`sepsis/sim/events.py`): one row each time the pressure is read, about 58 per stay (12 per stay with 4 h windows).
  - **State:** the same 7 numbers as card A, computed at the reading.
  - **Action, one of 10:** a bolus or not, and a change of the vasopressor rate (one step down, hold, one to three steps up).
  - **Reward:** minus the damage added until the next reading. The last row also carries the damage of the follow-up.
- **Learners** (`sepsis/evaluation/ope_event.py`): the FQI and the clone of card A, fitted on this table (`fqi_event`, `bc_event`).
  - **Sweeps:** stays have different numbers of rows here, so FQI runs one sweep per row of the longest stay.
- **Inference** (`sepsis/policies/event.py`): how a trained policy treats a patient.
  - **When:** at every pressure reading, as the clinician does.
  - **Gives:** a bolus at once, unless one is already running. The vasopressor rate moves by the chosen steps and is held until the next reading.
- **Reading times depend on the patient:** a low pressure brings the next reading sooner, so sicker patients have more rows.
  - **No discount:** the reward is not discounted, so the number of rows does not change what a stay is worth.
  - **The truth is not affected:** each policy is run in the simulator, at the real reading times.
  - **Not tested:** the regression sees more rows from sick states, and WIS gives less weight to stays with more rows.
- **Ablation:** two things change from card A: when the learner decides, and the kind of vasopressor action. To separate them, the per-decision learner is also trained with a level of the rate, as in card A (`fqi_event` with `action: level`).
  - **Result:** deciding at every reading alone makes the learner worse (+0.07 mortality against 1 h windows). Choosing a change of rate on top of it is what brings the gain (-0.26).
- **Tuned:** nothing. No settings were searched for these learners; FQI keeps a fixed `support`.
- **Configs:** `configs/sim/last/ope_event.yaml`, `configs/sim/last/event_ablation.yaml`.

## 5. Trusting the numbers

- **Truth** (`sepsis/evaluation/true_value.py`): each policy treats the same 1,000 test patients per seed, on 20 seeds. Only a simulator allows this.
- **Estimates from the logs** (`sepsis/evaluation/ope.py`): what real data would allow, since a new policy cannot be tried on patients. Each estimate is compared with the truth (`docs/analysis.md`).
  - **Data:** the held-out logs (1,000 stays per seed), cut into the same kind of table the policy was trained on.
  - **Outcome of a stay, `m`:** its mortality, `1 - exp(-damage)` at the end of the follow-up.
  - **Reference** (`logged`): the mean of `m` over the held-out stays. It ignores the policy.
  - **WIS** (weighted importance sampling): a weighted mean of the logged outcomes. A stay counts if the clinician treated it as the policy would have, and counts more when those actions were unusual for the clinician.
    - **Ratio of a window:** `ratio = pi(a | s) / b(a | s)`, for the action `a` the clinician took in state `s`.
      - **`pi`, the policy's probability of that action:** a learned policy takes one action per state, so `pi` is 1 or 0. One window where the clinician did something else sets the stay's weight to 0.
      - **`b`, the clinician's probability of that action:** estimated by decision trees on the table. The trees are cross-fitted: each stay is scored by trees that did not see it. Never below 0.02, so that one rare action cannot give a stay an enormous weight.
    - **Weight of a stay:** `w = ratio_1 × ratio_2 × ... × ratio_T`, over its T windows.
    - **Estimate:** `sum(w × m) / sum(w)`, over the held-out stays.
    - **Softened version** (`soften: 0.99`, as the AI Clinician): the policy is scored as taking its own action with probability 0.99, and the 11 others share 0.01. Every stay then keeps some weight.
    - **How many stays count:** the effective sample size (ESS), `sum(w)² / sum(w²)`. It is 1,000 when all stays weigh the same, and 1 when one stay carries everything.
    - **Weakness:** with many windows the weight falls on a few stays, and the estimate is those stays' outcome. Softening more (0.9, 0.7) spreads the weight over more stays, but what is scored is then further from the policy.
  - **FQE** (fitted Q evaluation): the regression of FQI, but following the policy's action in place of the best action. `Q(s, a)` is the mortality expected if action `a` is taken in state `s` and the policy treats the patient from then on.
    - **Difference from FQI:** one place. FQI asks what is the best it can get from the next state, and so learns a policy. FQE asks what this policy gets from the next state, and so scores one.
    - **Why it suits FQI:** it reuses the same table and regression, and it can score a policy that takes one action per state, where WIS finds few matching stays.
    - **Reward `r`:** `m` at the last window of a stay, 0 at the others.
    - **Sweep 1:** fit `Q(s, a)` to `r`, on the held-out table.
    - **Each later sweep:** fit `Q(s, a)` to `r + Q_previous(s', pi(s'))`, where `s'` is the next state and `pi(s')` the policy's action there.
    - **Estimate:** the mean of `Q(s_0, pi(s_0))` over the held-out stays, where `s_0` is the state at admission.
    - **Number of sweeps:** each sweep carries the outcome back one window, from the last window toward admission. One sweep per window should be enough, but each regression loses a little of the value on the way, and the estimate came out too low. So the sweeps continue until the estimate moves by less than 0.002.
    - **Regression:** decision trees, as for FQI.
    - **Weakness:** it needs no matching stays, so it always returns a number. Where the policy takes actions the logs rarely show, that number is the regression's guess, with no warning.
    - **Caveat, shared blind spots:** FQE uses the same kind of regression that chose FQI's actions, so it can be optimistic about them for the same reason FQI was. We also ran FQE with another kind of regression (nearest neighbours, `model: knn`): it was optimistic in the same way, and a worse regression.
  - **Opposite failures:** WIS uses only the stays that match the policy, and has few. FQE uses every stay, but fills the gaps with a model.
  - **Control:** the copy of the clinician (card A). It behaves like the logs, so a sound estimate should return the logged mortality for it.
  - **The same estimates for the other policies:** the description above is for window policies. The formulas stay the same; what changes is the table, or how the policy is asked.
    - **Per-decision policies** (`ope_event.py`): the table has one row per pressure reading, so a stay has about 58 ratios in place of 12.
    - **MPC policies** (`ope_replay.py`): an MPC policy decides from the whole chart, not from one row. It is shown each logged stay up to each hour and asked what it would do next. Only its answer is kept, to compare with what the clinician did. The logged stay does not change: that patient was treated by the clinician.
- **Units** (`sepsis/sim/model.py`): hours, litres, mmHg, and mcg/kg/min for the vasopressor.
  - **Check:** a test verifies that fluid is conserved. The fluid given equals the change in blood volume and edema, plus the urine.
- **Limiting cases:** results whose answer is known in advance.
  - **No treatment is the worst policy:** mortality 0.94, against 0.42 for the clinician.
  - **The hindsight bound is the best:** 0.15.
  - **The hindsight bound's prediction is exact:** the damage it plans equals the damage simulated. A test checks this.
  - **FQE on the clinician's own actions returns the logged mortality.** A test checks this.
- **Reproduced result:** none from the paper.
  - **What we rebuilt:** the AI Clinician's design (4 h windows, a learner on the logs), in our own simulator. So its numbers cannot be compared with ours.
  - **Why matching its numbers would show little:** the paper's headline numbers are estimates from the logs. In our simulator such estimates do not follow the truth.
- **Unseen conditions:**
  - **New patients:** every policy is scored on test patients that are in no log, on 20 seeds.
  - **Another clinician:** the comparison is repeated with a clinician that takes 0% and 40% random actions.
    - **Its mortality moves with it:** 0.32, 0.42 (the reported 20%) and 0.57.
    - **At 0%:** no learner beats the clinician, and both estimates still rate the learners as good or better.
  - **Not done:** other simulator parameters, or other weights for the three sources of damage. The results are stable across the 20 seeds, which encourages testing their stability across parameters in future work.
- **Treatment burden:** every run records, per policy, the hours with pressure below 65 mmHg, the fluid given and the vasopressor rate (`docs/analysis.md`, "Reference points and treatment burden"). No policy is held to a hard limit on them.
- **Assumptions:**
  - **The simulator:** its equations and parameters are invented. Only a few aggregates are matched to MIMIC-IV.
  - **Mortality:** `1 - exp(-damage)` at the end of the follow-up.
  - **The logs:** written by a scripted clinician with a known share of random actions (20%).
  - **The reward:** every learner receives the hidden damage added at each step. Real data does not have it.
  - **The estimates:** the clinician's probabilities are estimated by decision trees, never below 0.02. WIS scores a learned policy as taking its own action with probability 0.99.
  - **No hidden cause:** everything learned or estimated from the logs assumes the 7 numbers hold all that drives both the clinician's choice and the outcome. This is only partly true: the clinician also reacts to how the last bolus worked, which the 7 numbers do not show.
    - **Tested:** the per-decision FQI was also trained with four more numbers that hold what the clinician uses (time since the last reading, a bolus running, boluses in the last 3 h, the response to the last bolus). The gain was small: mortality 0.20 against 0.22.
    - **As in real data:** a record rarely holds everything the clinician used to decide.
    - **The truth does not need this assumption:** each policy is run in the simulator.
- **Tests** (`tests/`, run with `uv run pytest`): each checks a claim the results rest on.
  - **Fluid is conserved.**
  - **The rewards of a stay add up to its final damage,** so a learner is trained on what is scored.
  - **Damage levels off during the follow-up,** so mortality is read after the harm has shown.
  - **Every policy sees the same reading errors.**
  - **A plan's predicted cost matches the simulation,** for the true model.
  - **The polish never makes a plan worse.**
  - **FQE on the clinician's own actions returns the logged mortality.**
- **Tuning:** settings are chosen on seeds 100 to 102, never on the reported seeds 0 to 19 (section 4, step 2).
- **Frozen simulator:** tagged `sim-v1`. The patient model, the charting and the window table have not changed since.
  - **Guard:** every run records the simulator's version, and a changed simulator starts a new set of data. Results from two versions cannot be mixed.

## Future work

- **Policies on MIMIC-IV:** the code to turn MIMIC-IV readings into (state, action, reward) tables is in the repository (`scripts/mimic/04_build_variant.py`, `sepsis/mdp/`, `configs/variants/`). On hold since 2026-11-17: nothing is trained on them.
  - **Why on hold:** real data cannot give the true outcome of a policy, and the project's question needs it.
- **Other simulator parameters:** repeat the comparison with other patient parameters and other weights for the three sources of damage (section 5, "Unseen conditions").

## References

- The papers of the starter's reading list and of the topic card. For each: where it aligns with our results, and what stays open.
- Read from each paper's text on 2026-12-02. Figures and supplements were not read.
- **Truth known / No truth:** whether the paper can run its policies in a simulator, as we do, or scores them from the logs alone.
- **Komorowski et al. 2018**, the AI Clinician, *Nature Medicine* (starter, topic card). **No truth:** MIMIC-III and a second database, WIS only; they estimate, we measure. <https://www.nature.com/articles/s41591-018-0213-5>
  - **Aligns:** 4 h windows, WIS softened at 0.99, and headline numbers that are estimates from the logs, as sections 3 and 5 describe.
  - **Open:** the paper averages or sums the readings of a window and does not say how state and action are paired; card A says the state is read at the end of the window. Read from the accepted manuscript, not the journal version.
- **Tang et al. 2026**, "Off by a beat", *npj Digital Medicine* (starter). **No truth in the main text:** MIMIC-III, a doubly robust estimate; they argue, we measure. A simulation study is in a supplement, not read. <https://doi.org/10.1038/s41746-026-02625-2>
  - **Aligns:** pairing a window's action with the state of the same window misleads the learner, and estimates from logs cut the same way hide it. They find this pairing in 49 of 57 sepsis papers; we measure its cost (0.74 against 0.39).
  - **Open:** they count how often a policy gives a vasopressor when the pressure is already high. We have not.
- **Frost et al. 2026**, temporal resampling (starter). **Truth known:** an insulin simulator. The one paper here that measures the cost of windows against a truth, as we do. <https://arxiv.org/abs/2602.06603>
  - **Aligns:** learners on 2 h and 4 h windows do worse than the logged policy, FQE overrates them, and deciding at the logged times avoids both.
  - **Open:** their learners get steadily worse as the windows widen; our FQI is at 0.39 at 4 h and 0.40 at 1 h (card A, "Window size").
- **Sun and Tang 2025**, time-step size (starter). **No truth:** MIMIC-III, WIS and FQE only; they estimate, we measure. <https://arxiv.org/abs/2511.20913>
  - **Aligns:** finer steps leave WIS resting on fewer stays. We also tried softer policies (0.9, 0.7), as they do.
  - **Open:** they find 1 h and 2 h steps best, judged on estimates from the logs only; we find the window size alone changes little. Capped weights and per-step WIS are not tried here.
- **Jeter et al. 2019**, a critique of the AI Clinician, not peer reviewed (starter). **No truth:** MIMIC-III, WIS and one patient's trace; they argue, we measure. <https://arxiv.org/abs/1902.03271>
  - **Aligns:** 4 h windows mislead the learner, and importance sampling does not see a policy that undertreats. In our simulator such a policy has a true mortality of 0.74 and 20.0 h below 65 mmHg, and WIS scores it 0.49.
  - **Open:** their warning sign is an estimate that rates no treatment above the clinician. We have the truth for no treatment (0.94), but no WIS or FQE estimate for it.
- **Luo et al. 2024**, a position paper (starter). **No truth:** MIMIC-III, WIS and doubly robust estimates; they argue, we measure. <https://arxiv.org/abs/2405.18556>
  - **Aligns:** estimates from the logs rate random and other naive policies above the clinician, and the winner changes with the estimator. Their doubly robust estimate is unreliable; ours did not help either, since it rests on the same few stays as WIS (check in the git history, `scripts/sim/q2_checks/dr.py`).
  - **Open:** no WIS or FQE estimate for naive policies here. They show the ranking changes with the reward; we use one reward.
- **Fujimoto et al. 2019**, batch-constrained Q-learning (starter). **Truth known:** robotics simulators, not medical. <https://arxiv.org/abs/1812.02900>
  - **Aligns:** a learner free to pick actions the logs do not show overrates them, and keeping it on logged actions helps (0.45 without `support`, 0.39 with it, on 4 h windows).
  - **Open:** our rule (keep the actions at least 0.3 times as likely as the clinician's favourite) is not in this paper. It is probably from the authors' later version for discrete actions; not verified. The values of `support` tried in tuning are not reported.
- **Tang and Wiens 2021**, model selection for offline RL (topic card). **Truth known:** a small sepsis simulator, exact values. <https://arxiv.org/abs/2107.11003>
  - **Aligns:** WIS varies a lot, and more random logs help FQE (our FQE is 0.14 too optimistic for the copy of the clinician at 0% random actions, 0.01 at 40%).
  - **Open:** they find FQE ranks candidate policies well (rank correlation 0.89), with fully random logs and a fully observed state; ours misses the bad policies. They warn against tuning on the truth; section 4 does not say which score chose our settings.
