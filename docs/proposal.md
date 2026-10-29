# IFT6162 Project Proposal

**Title:** Receding-Horizon Control of ICU Sepsis Treatment with a Pretrained EHR World Model
**Student:** Francisco Emiliano Lopez, Jesuino Vieira, Raphael Casey
**Course:** IFT6162 — Reinforcement Learning, Optimal Control (P.-L. Bacon), Fall 2026
**Deliverable:** Poster, December 3, 2026 (30%)

**In one line:** Test whether a pretrained electronic health record (EHR) model is a sufficient simulator of patient response to treatment to be used in planning, rather than learning a policy from the patient logs alone.

## Motivation

- Vasopressor and fluid dosing for septic intensive care unit (ICU) patients is a sequential decision problem with no simulator: every decision is logged, none can be replayed.
- Existing reinforcement learning (RL) work learns policies directly from logs. Its evaluation is weak because logged trajectories rarely match what a new policy would do.
- EHR2Path (Pellegrini et al., 2026) forecasts full hourly patient states on MIMIC-IV and rolls them out for 72 hours. If it can be driven by treatment actions, it is a planning simulator.

## Relation to prior work

- **AI Clinician** (Komorowski et al., 2018): model-free, tabular Q-learning on a 48-feature state, 4-hour steps, 5×5 action grid. Critiqued for being evaluated only by off-policy estimation (Jeter et al., 2019; Gottesman et al., 2019).
- **SepsisAgent** (Wu et al., 2026): a 4-billion-parameter language model agent planning against a small gated recurrent unit (GRU) world model trained on a 20k-stay sepsis cohort. Their appendix: larger world models on the same cohort gave no gain. This project is the inverse: the pretrained model is the world model, the planner is fixed.
- **ICU-Sepsis** (Choudhary et al., 2024): credential-free tabular Markov decision process (MDP) from MIMIC-III. Contingency if data access is delayed.
- Kept fixed from prior work: cohort, action grid, reward, model-free baseline. Any difference is attributable to the model-based part.

## Decision problem

- **State** $s_t$: Partially observed hourly ICU record (vitals, labs, demographics, recent treatments).
- **Action** $a_t$: vasopressor dose × intravenous fluid volume for the next hour, 5×5 grid (25 actions).
- **Dynamics** $p(s_{t+1} \mid s_t, a_t)$: learned, stochastic.
- **Reward**: +1 survival / −1 in-hospital death at the end of a 72 h window, plus a small per-step penalty when vitals leave MIMIC-derived percentile bounds. $\gamma = 0.99$.

## Method

1. **Behavior dataset.** Sepsis-3 cohort from MIMIC-IV v2.2, hourly $(s, a, r, s')$ tuples. Clinician actions define the behavior policy $\pi_\beta$.
2. **Two world models, one interface** `predict(state, action) -> next_state`:
   - (a) SepsisAgent's GRU, retrained with their code on our split. Compact, task-specific.
   - (b) EHR2Path, text-only variant, **used as released**. Actions are teacher-forced into the generated change log at decode time, before the vitals are emitted. No retraining.
3. **Model-free baseline.** Fitted Q-iteration (FQI) with a conservative Q-learning (CQL) penalty on unsupported actions.
4. **Model-based controller.** Sampling-based model predictive control (MPC): sample $K$ action sequences over horizon $H$, roll out in the world model, score by reward plus the FQI value as terminal cost, execute the first action, replan.
5. **Evaluation.** Off-policy evaluation (OPE): weighted importance sampling and doubly-robust estimates, bootstrap intervals, effective sample size (ESS). Plus model-based rollouts under each policy as a second channel.

## Phase 1 — Data and baseline (Oct 20 – Nov 1)

- Apply for PhysioNet credentials (CITI course, reference, three data use agreements). 
- Confirm Mila cluster access.
- Extract the Sepsis-3 cohort (adults, first ICU stay, 72 h window).
- Build hourly state, actions (norepinephrine-equivalent dose, fluid volume), rewards, and the tuple file.
- Train FQI + CQL, a behavior-policy classifier $\hat\pi_\beta(a \mid s)$, and SepsisAgent's GRU.
- Develop all data scripts on the open MIMIC-IV demo (100 patients). Credentialed data never reaches AI coding tools.
- **Done when:** scripts run on demo and full data; cohort stats match published ones; clinician vs. FQI action heatmap.

## Phase 2 — EHR2Path as simulator (Nov 2 – Nov 15)

- Use the EHR2Path text-only 24 h variant only.
    - Skip summarizer, summary embeddings, outcome fine-tuning
    - Port off Unsloth to `transformers` + `peft` so it runs on any current environment.
    - Gate: reproduce the paper's validation metrics with the released adapter.
- Run EHR2Path's MIMIC extraction filtered to the cohort.
- State pruning check on a few hundred held-out stays to compare next-step error and the counterfactual dose check
- Decode-time action conditioning by splicing the policy's dose lines.
    - Gate: counterfactual dose check. Predicted mean arterial pressure (MAP) and lactate must move in the clinically expected direction under low vs. high vasopressor dose.
    - Fallback: fine-tune the released adapter with the action in the prompt.
- **Done when:** port reproduces paper; conditioning passes the check; both models plug into the controller unchanged.

## Phase 3 — Controller and evaluation (Nov 16 – Nov 26)

- Tune $K$, $H$, number of rollouts on the GRU then swap in EHR2Path.
- Proposal distribution centred on $\hat\pi_\beta$ and safety penalty for out-of-bounds vitals.
- OPE for four policies: clinician, FQI, MPC-GRU, MPC-EHR2Path.
- **Done when:** comparison table is final; both world models have run through the same controller code.

## Phase 4 — Analysis and poster (Nov 27 – Dec 3)

- Five panels: the problem; world-model validation (led by the counterfactual plot); the MPC loop; the comparison table and action heatmaps; what the result does and does not show.
- Negative results are results. If EHR2Path fails the check or MPC-EHR2Path does not beat MPC-GRU, that is the headline.

## Relation to course material

System modeling and partial observation (weeks 1–2), trajectory optimization and MPC (weeks 4–5), fitted value methods (week 7), model uncertainty in planning.

## Resources

- One graphics processing unit (GPU), 24–48 GB (Mila cluster or PhysioNet-supported cloud). 
- EHR2Path inference only; no training unless fallback.
- Data under the PhysioNet Credentialed Health Data License
- No third-party GPU hosts without approval. 
- No hosted LLM APIs.

## Risks and fallback

- **Confounding.** Logged doses track severity, so the model may predict worse vitals under higher doses. 
    - Detect using the counterfactual check. 
    - If it fails: continue with the GRU only and use EHR2Path as a plausibility check on GRU rollouts.
- **OPE variance** is large on this task. Report intervals, not point claims.
- **Pipeline time.** EHR2Path's extraction is the long pole.
- **Data access delay.** If PhysioNet credentials are slow, build and test the FQI/CQL, MPC and OPE code on ICU-Sepsis (no credentials needed) and check FQI against its published returns. Its state space differs, so nothing tuned there transfers; it is a correctness check only.
- **Stretch goal (only if phase 3 ends early):** ICU glycemic control on the same simulators. 
    - Insulin rate as action, hourly deviation from 140–180 mg/dL as a reward. 
    - The GRU must be retrained but EHR2Path already predicts glucose. 
    - The concrete test of one simulator, many tasks.

## References

Pellegrini et al., EHR2Path, TMLR (2026), arXiv:2506.04831. Komorowski et al., The AI Clinician, Nat. Med. (2018). Raghu et al., MLHC (2017). Jeter et al., arXiv (2019). Gottesman et al., Nat. Med. (2019). Wu et al., SepsisAgent, arXiv:2605.14723 (2026). Choudhary et al., ICU-Sepsis, arXiv:2406.05646 (2024). Xiao et al., ETHOS-RL, arXiv:2609.12277 (2026). Johnson et al., MIMIC-IV, Sci. Data (2023). Kumar et al., CQL (2020). Yu et al., MOPO (2020).
