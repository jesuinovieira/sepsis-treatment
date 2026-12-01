"""Trajectory Flow Matching (TFM): a continuous-time patient model fitted without
simulating it.

Zhang et al. 2024, "Trajectory Flow Matching with Applications to Clinical Time Series
Modeling", NeurIPS, arXiv 2410.21154. Written from the paper and checked against the
authors' code (github.com/nZhangx/TrajectoryFlowMatching).

Idea. Take two consecutive observations, x_k at t_k and x_{k+1} at t_{k+1}. Pick a
random point on the straight line between them and add noise. From there, a network
predicts the next observation x_{k+1} and the time left until it. Together these give
a velocity v = (x_hat - x) / time_left, and integrating v from x_k over [t_k, t_{k+1}]
predicts x_{k+1}. Training never integrates anything, so it is fast and stable,
unlike a neural ODE or SDE fitted by backpropagating through a solver.

The network also sees
- ``cond``: covariates held fixed over the interval, such as the doses given;
- ``mem``: the ``memory`` observations before x_k, oldest first. Without them, two
  trajectories passing through the same value cannot be told apart, and the flow
  averages them (the paper's crossing oscillators).

A second network predicts the size of the error |x_hat - x_{k+1}| (the paper's
uncertainty head). Sampling uses it as the spread of the next observation.

Two choices follow the authors' code rather than the paper's text: the noise added to
the line has a constant scale ``sigma`` (the paper writes sigma^2 s (1 - s)), and time
enters through their sinusoidal encoding, so the caller scales it to [0, 1].

Shapes: x (n, dim), cond (n, cond_dim), mem (n, memory * dim), t (n,).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

N_FREQS = 10  # sinusoidal time encoding, as in the authors' code
PE_BASE = 0.012


def time_encoding(t: torch.Tensor) -> torch.Tensor:
    """(n,) times in [0, 1] -> (n, 2 * N_FREQS) features in [0, 1]."""
    freqs = PE_BASE ** (-torch.arange(N_FREQS, device=t.device) / N_FREQS)
    angles = t.clamp(0, 1)[:, None] * freqs
    return (torch.stack([angles.sin(), angles.cos()], -1).flatten(1) + 1) / 2


def mlp(n_in: int, n_out: int, width: int) -> nn.Sequential:
    """The authors' network: three hidden layers with SELU."""
    return nn.Sequential(
        nn.Linear(n_in, width), nn.SELU(),
        nn.Linear(width, width), nn.SELU(),
        nn.Linear(width, width), nn.SELU(),
        nn.Linear(width, n_out),
    )  # fmt: skip


class TFM(nn.Module):
    def __init__(
        self,
        dim: int,
        cond_dim: int = 0,
        memory: int = 3,
        width: int = 256,
        sigma: float = 0.1,
        uncertainty: bool = True,
    ) -> None:
        super().__init__()
        self.dim, self.cond_dim, self.memory, self.sigma = dim, cond_dim, memory, sigma
        n_in = dim + cond_dim + memory * dim + 2 * N_FREQS
        self.flow = mlp(n_in, dim + 1, width)  # next observation, time left until it
        self.noise = mlp(n_in, dim, width) if uncertainty else None

    def _inputs(self, t, x, cond, mem) -> torch.Tensor:
        return torch.cat([x, cond, mem, time_encoding(t)], 1)

    def forward(self, t, x, cond, mem) -> tuple[torch.Tensor, torch.Tensor]:
        """Predicted next observation (n, dim) and time left until it (n,)."""
        out = self.flow(self._inputs(t, x, cond, mem))
        return out[:, :-1], out[:, -1]

    @torch.no_grad()
    def spread(self, t, x, cond, mem) -> torch.Tensor:
        """Predicted standard deviation of the next observation (n, dim). The head
        predicts the mean absolute error, which is std * sqrt(2 / pi) for a Gaussian."""
        assert self.noise is not None, "built without the uncertainty head"
        return self.noise(self._inputs(t, x, cond, mem)).abs() * math.sqrt(math.pi / 2)

    def loss(self, x0, x1, t0, t1, cond, mem) -> torch.Tensor:
        """Training loss on a batch of consecutive pairs (x0 at t0, x1 at t1)."""
        s = torch.rand(len(x0), 1, device=x0.device)
        xs = (1 - s) * x0 + s * x1 + self.sigma * torch.randn_like(x0)
        ts = t0 + s[:, 0] * (t1 - t0)
        inputs = self._inputs(ts, xs, cond, mem)
        out = self.flow(inputs)
        x_hat, left = out[:, :-1], out[:, -1]
        loss = ((x_hat - x1) ** 2).mean() + ((left - (t1 - ts)) ** 2).mean()
        if self.noise is not None:  # separate network: the flow does not see this loss
            err = (x_hat.detach() - x1).abs()
            loss = loss + ((self.noise(inputs) - err) ** 2).mean()
        return loss

    def integrate(self, t0, t1, x, cond, mem, n_steps: int = 10) -> torch.Tensor:
        """Integrate the flow from x at t0 to t1; returns x at t1 (n, dim).

        Euler steps written as moving a fraction h / time_left of the way to the
        predicted next observation, capped at all of it. That is the same ODE, without
        the blow-up of v = (x_hat - x) / time_left as time_left reaches zero.
        Differentiable, for planning through the model; `step` is the no-grad version.
        """
        h = (t1 - t0) / n_steps
        t = t0
        for _ in range(n_steps):
            x_hat, left = self(t, x, cond, mem)
            frac = (h / left.clamp(min=1e-6)).clamp(0, 1)
            x, t = x + frac[:, None] * (x_hat - x), t + h
        return x

    @torch.no_grad()
    def step(self, t0, t1, x, cond, mem, n_steps: int = 10, sample: bool = False):
        """`integrate` without gradients. With ``sample``, the end point gets Gaussian
        noise of the predicted spread."""
        x_start = x
        x = self.integrate(t0, t1, x, cond, mem, n_steps)
        if sample:
            x = x + self.spread(t0, x_start, cond, mem) * torch.randn_like(x)
        return x

    @torch.no_grad()
    def rollout(self, x0, mem0, times, cond, n_steps: int = 10, sample: bool = False):
        """Predict a whole trajectory, feeding each prediction back in.

        x0 (n, dim) at times[:, 0], mem0 (n, memory * dim), times (n, K + 1),
        cond (n, K, cond_dim) for each interval. Returns (n, K, dim), the predictions
        at times[:, 1:]. Pad short trajectories by repeating their last time: a
        zero-length interval leaves x unchanged.
        """
        x, mem, out = x0, mem0, []
        for k in range(times.shape[1] - 1):
            nxt = self.step(
                times[:, k], times[:, k + 1], x, cond[:, k], mem, n_steps, sample
            )
            if self.memory:
                mem = torch.cat([mem[:, self.dim :], x], 1)
            x = nxt
            out.append(x)
        return torch.stack(out, 1)


def make_pairs(
    trajectories: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]], memory: int
) -> dict[str, torch.Tensor]:
    """Consecutive pairs from trajectories given as (times (T,), x (T, dim),
    cond (T, cond_dim)), where cond[k] holds over [t_k, t_{k+1}). The first pair of a
    trajectory starts at index ``memory``, the first with a full memory."""
    cols: dict[str, list] = {k: [] for k in ("x0", "x1", "t0", "t1", "cond", "mem")}
    for t, x, c in trajectories:
        for k in range(memory, len(t) - 1):
            cols["x0"].append(x[k])
            cols["x1"].append(x[k + 1])
            cols["t0"].append(t[k])
            cols["t1"].append(t[k + 1])
            cols["cond"].append(c[k])
            cols["mem"].append(x[k - memory : k].reshape(-1))
    return {
        k: torch.as_tensor(np.array(v), dtype=torch.float32) for k, v in cols.items()
    }


def fit(
    model: TFM,
    train: dict[str, torch.Tensor],
    val: dict[str, torch.Tensor] | None = None,
    epochs: int = 1000,
    lr: float = 1e-3,
    batch_size: int = 512,
    patience: int | None = None,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Train with Adam; returns the curves per epoch: ``train``, the flow-matching
    loss, and with ``val``, ``val``, the one-step prediction error on it. With
    ``patience`` too, stop when that error has not improved for ``patience`` epochs,
    and keep the best weights."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n, history, val_history = len(train["x0"]), [], []
    best, best_state, bad = math.inf, None, 0
    for _ in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(n).split(batch_size):
            loss = model.loss(
                *(train[k][idx] for k in ("x0", "x1", "t0", "t1", "cond", "mem"))
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / n)
        if val is None:
            continue
        model.eval()
        x1 = model.step(val["t0"], val["t1"], val["x0"], val["cond"], val["mem"])
        err = ((x1 - val["x1"]) ** 2).mean().item()
        val_history.append(err)
        if patience is None:
            continue
        if err < best:
            best, bad = err, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"train": history, "val": val_history}
