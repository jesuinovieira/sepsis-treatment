"""Conservative Q-learning (Kumar et al., 2020), discrete actions.

A small MLP Q-network trained on a table of `binning.transitions` with a TD loss plus
a penalty, alpha * (logsumexp_a Q(s, a) - Q(s, a_logged)), that pushes Q down on the
actions the logs rarely take. Needs torch (`uv sync --extra ml`).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import torch

from sepsis.policies.fqi import MIN_COUNT
from sepsis.sim.binning import ActionCoder
from sepsis.sim.model import TICK

if TYPE_CHECKING:
    from sepsis.sim.sim import Dose, Policy

BATCH, LR, HIDDEN, TARGET_EVERY = 256, 3e-4, 128, 500
REWARD_SCALE = 0.1  # rewards are summed damage; scaled down for stable TD steps


def fit(
    data: dict[str, np.ndarray],
    coder: ActionCoder,
    alpha: float = 1.0,
    steps: int = 20_000,
    gamma_per_hour: float = 1.0,
    seed: int = 0,
    lr: float = LR,
    hidden: int = HIDDEN,
) -> Policy:
    """Train CQL on the table; return the greedy `choose(features) -> (fluid_l, vaso_rate)`.

    Like FQI, it only chooses among actions seen at least MIN_COUNT times, and
    `gamma_per_hour = 1` (undiscounted; the state holds the time) matches the score.
    """
    torch.manual_seed(seed)
    cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    torch.set_num_threads(min(8, cpus))  # a small net
    gamma = gamma_per_hour ** (coder.window * TICK)
    S, S2 = data["S"], data["S2"]
    mu, sd = S.mean(0), S.std(0) + 1e-6

    def tensor(x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor((x - mu) / sd, dtype=torch.float32)

    s, s2 = tensor(S), tensor(S2)
    a = torch.as_tensor(data["A"], dtype=torch.long)
    r = torch.as_tensor(data["R"] * REWARD_SCALE, dtype=torch.float32)
    done = torch.as_tensor(data["done"], dtype=torch.float32)
    mask = torch.full((coder.n_actions,), float("-inf"))
    mask[torch.as_tensor(np.flatnonzero(coder.counts.ravel() >= MIN_COUNT))] = 0.0

    def net() -> torch.nn.Sequential:
        return torch.nn.Sequential(
            torch.nn.Linear(S.shape[1], hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, coder.n_actions),
        )

    q, q_target = net(), net()
    q_target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    for step in range(steps):
        idx = torch.randint(0, len(a), (BATCH,))
        qs = q(s[idx])
        q_sa = qs.gather(1, a[idx, None]).squeeze(1)
        with torch.no_grad():
            nxt = (q_target(s2[idx]) + mask).max(1).values
            y = r[idx] + gamma * (1 - done[idx]) * nxt
        td = torch.nn.functional.smooth_l1_loss(q_sa, y)
        penalty = (torch.logsumexp(qs + mask, 1) - q_sa).mean()
        loss = td + alpha * penalty
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % TARGET_EVERY == 0:
            q_target.load_state_dict(q.state_dict())

    def q_values(features: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return (q(tensor(features)) + mask).numpy()

    def choose(features: np.ndarray) -> Dose:
        return coder.dose(q_values(features).argmax(axis=1))

    choose.q_values = q_values  # ty: ignore[unresolved-attribute]
    choose.info = {  # ty: ignore[unresolved-attribute]
        "td_loss": td.item(),
        "penalty": penalty.item(),
        "mean_q": q_sa.mean().item(),
    }
    return choose
