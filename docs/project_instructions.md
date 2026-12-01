# Project instructions

- Source: <https://pierrelucbacon.com/rlbook/interactive/projects.html>, copied verbatim on 2026-12-01.
- The course page is the reference. Check it again if in doubt.

## The project in one minute

1. **Pick a real system.** Start from a paper in the control or domain literature that gives you a model or data, and numbers to compare against. No Atari, MuJoCo, Gym or toy robotics.
2. **Write it as a control problem.** Specify what the policy observes, what it can change and when, and how actions affect later states or information: `x_{t+1} = f(x_t, u_t, w_t)`. Define a horizon objective and constraints. Explain why solving each decision independently would miss something.
3. **Implement a baseline.** The published controller, a PID, a rule, or a myopic policy. Compare policies with the same observations and constraints. A perfect-foresight schedule is a hindsight bound.
4. **Let learning do real work.** A learned model inside MPC, a value function, a policy amortized from a solver, offline RL from logs, a forecast trained for the decision. Evaluate the decisions it changes over full trajectories; prediction accuracy or a one-off ranking alone is not enough.
5. **Show we can trust your numbers.** Check units, limiting cases and a reproduced result, then compare horizon cost and constraint violations on unseen conditions. Logged outcomes alone cannot score actions that were never taken: use a justified action-response simulator or defensible off-policy evaluation, and state the assumptions.

## Facts

- **Team:** Exactly three students; any exception is arranged with the instructor. Mix backgrounds, and pick a field you don't already work in.
- **Proposal:** One page by email, ungraded, any time before the poster session. The earlier you send it, the more feedback you get.
- **Poster:** Thursday, December 3, 13:30–15:30 at Mila. In person; it cannot be done late.
- **Hand in:** A code repository with a README and tests, a one-page project website with at least one interactive figure, the poster, and an oral defense at the poster.
- **Grading:** 30% of the course grade. Real-world grounding 25, Formulation 25, Technical quality 25, Creativity 15, Communication (poster, website, pitch) 10.
- **AI tools:** Allowed. Every member must be able to defend every claim, line of code and plot.

## Poster checklist

- One sentence states your main result; everything on the poster supports it.
- Blocks for the problem, the model, the method, results with verification, and limitations.
- One system diagram showing states, controls, disturbances and constraints.
- Two to four plots, including your method against the baseline, each with a caption that states the conclusion.
- 400 to 700 words in total. Above 800 you are writing a paper.
- A QR code to your project website.
- If your topic is marked **Startup potential**, say who would pay for your controller and roughly what it would save them.
- Print a draft on Letter paper. If it looks like a wall of text, cut.

## Project website

- One page, published from your repository (GitHub Pages is enough) and linked from a QR code on the poster.
- At least one interactive figure that explains your core idea: let the visitor change a disturbance, a horizon or a cost weight and watch the closed loop respond.
- Drive it with your real results. Precomputed traces from your runs are fine; a cartoon is not.
- Show the baseline next to your method, and how you checked the numbers.
- Keep it small: a few days of work. Content beats polish, and you must be able to explain every number it shows.
- For the genre, see the demos in the book, such as the thermoacoustic pull-down in *Iterative Trajectory Optimization* or the aircraft replay in *Model Predictive Path Integral Control*.
