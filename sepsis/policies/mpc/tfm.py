"""MPC on a learned model (Q4): Trajectory Flow Matching (`sepsis.dynamics.tfm`) fitted
to the training logs, planned through with the same 12 actions and 1-h clock as
`mpc_oracle` and `mpc_fit`, and played back by the same loop (`replan.Replanner`).

Two versions, one code path (`state=`):

* "chart": what the chart holds, at each pressure reading: the reading and the last
  lactate result. The counterpart of `mpc_fit`: same information, learned model.
* "full": the hidden state (volume, edema, vasopressor effect, severity, lactate) at the
  same times, with the patient's parameters as fixed covariates. The counterpart of
  `mpc_oracle`: same information, learned model, so the gap is model error alone. The
  training states are recovered by replaying the logged doses through the simulator
  (deterministic), so the simulator itself is unchanged.

Damage is learned by two small networks from the logs: the damage added between two
readings, and the damage of the untreated follow-up from the last reading of the stay
(the logs chart nothing after 48 h). The plan's cost is their sum over the rest of the
stay; damage already done is spent and does not change the decision.

Planning: from the latest observation, hourly steps of the model to 48 h, each with the
planned dose (expected over the relaxed action probabilities); gradients by autograd;
then the first decision is chosen exactly among the 12 actions (`optimizer="grad"`), or
the plan comes from the cross-entropy method (`optimizer="cem"`, a check).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
import torch
from torch import nn

from sepsis.dynamics import tfm
from sepsis.evaluation.harness import SeedData, register
from sepsis.policies.mpc import search
from sepsis.policies.mpc.planner import PER_TICK, Setup
from sepsis.policies.mpc.replan import Replanner
from sepsis.sim import model, sim
from sepsis.sim.model import TICK

HOURS = 48.0  # time is scaled by the stay's length for the network: t / HOURS in [0, 1]
MEMORY = 12  # readings of history (seed 0: follow-up R2 0.90 vs 0.21 with 3); planning gained nothing from it
FULL_DIMS = (0, 1, 2, 3, 4)  # V, E, c, s, L; damage is learned by its own head


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data from the logs
def replay_states(patients: model.Patients, log: sim.Log, upto: int) -> np.ndarray:
    """True states (n, upto + 1, 6) of logged patients, recovered by replaying their
    rates through the simulator (deterministic, so exact)."""
    theta = {k: jnp.asarray(v) for k, v in patients["theta"].items()}
    x = jnp.asarray(patients["x0"])
    out = [np.asarray(x)]
    for j in range(upto):
        u = jnp.stack([log.fluid_rate[:, j], log.vaso_rate[:, j]], axis=1)
        x = model.batched_step(x, u, j * TICK, theta)
        out.append(np.asarray(x))
    return np.stack(out, axis=1)


@dataclass
class Trajectories:
    """Per patient, at each pressure reading k: time (h), x, the doses over [t_k,
    t_{k+1}) as mean rates (the last one: to the end of the stay) with the fluid
    given before t_k, and the damage so far."""

    times: list[np.ndarray]
    x: list[np.ndarray]
    doses: list[np.ndarray]
    damage: list[np.ndarray]
    static: np.ndarray  # (n, s) covariates fixed per patient (none for the chart)
    final: np.ndarray  # (n,) damage after the follow-up


def observations(
    log: sim.Log, i: int, upto: int, states: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Reading ticks (<= upto) of patient i and x there: the chart's (pressure, last
    lactate) or, with `states` (ticks + 1, 6), the hidden state."""
    ticks = np.flatnonzero(~np.isnan(log.map_obs[i, : upto + 1]))
    if states is not None:
        return ticks, states[ticks][:, FULL_DIMS]
    lact = log.lact_obs[i, : upto + 1]
    seen = ~np.isnan(lact)
    last = np.maximum.accumulate(np.where(seen, np.arange(upto + 1), 0))
    return ticks, np.stack([log.map_obs[i, ticks], lact[last[ticks]]], axis=1)


def trajectories(
    log: sim.Log, patients: model.Patients | None, ticks: int
) -> Trajectories:
    """The training data: `patients` given means the full-state version."""
    states = replay_states(patients, log, ticks) if patients is not None else None
    out = Trajectories(
        [], [], [], [], np.zeros((log.n, 0), np.float32), log.final_damage
    )
    for i in range(log.n):
        at, x = observations(log, i, ticks, None if states is None else states[i])
        ends = np.append(at[1:], ticks)
        given = np.concatenate([[0.0], np.cumsum(log.fluid_rate[i]) * TICK])
        doses = np.array(
            [
                [
                    log.fluid_rate[i, a:b].mean() if b > a else 0.0,
                    log.vaso_rate[i, a:b].mean() if b > a else 0.0,
                    given[a],  # litres given so far: edema is not on the chart
                ]
                for a, b in zip(at, ends, strict=True)
            ]
        )
        out.times.append(at * TICK)
        out.x.append(x)
        out.doses.append(doses)
        out.damage.append(log.damage[i, at])
    if patients is not None:
        out.static = np.stack([patients["theta"][k] for k in model.PARAM_NAMES], 1)
    return out


@dataclass
class Norm:
    """Standardization of x, the conditioning (doses, static) and damage."""

    x_mean: np.ndarray
    x_std: np.ndarray
    c_mean: np.ndarray
    c_std: np.ndarray
    d_scale: float  # damage per hour, typical

    @classmethod
    def of(cls, tr: Trajectories) -> Norm:
        x = np.concatenate(tr.x)
        c = np.concatenate(
            [
                np.hstack([d, np.repeat(s[None], len(d), 0)])
                for d, s in zip(tr.doses, tr.static, strict=True)
            ]
        )
        rate = tr.final.mean() / (HOURS + 120.0)
        return cls(x.mean(0), x.std(0) + 1e-6, c.mean(0), c.std(0) + 1e-6, float(rate))

    def xs(self, x):
        return (x - self.x_mean) / self.x_std

    def cs(self, c):
        return (c - self.c_mean) / self.c_std


def _pad(a: np.ndarray, n: int) -> np.ndarray:
    """Repeat the first row n times in front: the model learns to start from a short
    history, as it must at admission."""
    return np.concatenate([np.repeat(a[:1], n, 0), a], 0)


def training_pairs(
    tr: Trajectories, norm: Norm, idx: np.ndarray
) -> dict[str, torch.Tensor]:
    """TFM pairs of the patients `idx`, with the damage added over each interval."""
    trajs = []
    for i in idx:
        x = norm.xs(tr.x[i])
        c = norm.cs(np.hstack([tr.doses[i], np.repeat(tr.static[i][None], len(x), 0)]))
        x_aug = np.hstack([x, tr.damage[i][:, None] / norm.d_scale])
        trajs.append(
            (_pad(tr.times[i], MEMORY) / HOURS, _pad(x_aug, MEMORY), _pad(c, MEMORY))
        )
    p = tfm.make_pairs(trajs, MEMORY)
    d = p["x0"].shape[1] - 1
    out = {
        "x0": p["x0"][:, :d],
        "x1": p["x1"][:, :d],
        "t0": p["t0"],
        "t1": p["t1"],
        "cond": p["cond"],
        "mem": p["mem"]
        .reshape(len(p["mem"]), MEMORY, d + 1)[:, :, :d]
        .reshape(len(p["mem"]), -1),
        "dmg": p["x1"][:, d] - p["x0"][:, d],
    }
    return out


def terminal_rows(
    tr: Trajectories, norm: Norm, idx: np.ndarray
) -> dict[str, torch.Tensor]:
    """Per patient: the last reading of the stay, its history and doses, and the
    damage from then to the end of the follow-up."""
    rows: dict[str, list] = {k: [] for k in ("x", "mem", "cond", "left", "y")}
    for i in idx:
        x = _pad(norm.xs(tr.x[i]), MEMORY)
        c = norm.cs(np.hstack([tr.doses[i][-1], tr.static[i]]))
        rows["x"].append(x[-1])
        rows["mem"].append(x[-1 - MEMORY : -1].reshape(-1))
        rows["cond"].append(c)
        rows["left"].append((HOURS - tr.times[i][-1]) / HOURS)
        rows["y"].append((tr.final[i] - tr.damage[i][-1]) / norm.d_scale)
    return {
        k: torch.as_tensor(np.array(v), dtype=torch.float32) for k, v in rows.items()
    }


# ---------------------------------------------------------------- the learned model
class Heads(nn.Module):
    """Damage over an interval, and damage of the follow-up, in units of
    `Norm.d_scale` (typical damage per hour). Both are bounded by 1.5 times the most
    the logs ever show (per hour for the first), so that states the model drifts into
    cannot produce absurd costs."""

    def __init__(
        self, dim: int, cond_dim: int, rate_max: float, end_max: float
    ) -> None:
        super().__init__()
        n_in = dim * (1 + MEMORY) + cond_dim
        self.step = tfm.mlp(n_in + 2 * tfm.N_FREQS + 1, 1, 128)
        self.end = tfm.mlp(n_in + 1, 1, 128)
        self.rate_max, self.end_max = 1.5 * rate_max, 1.5 * end_max

    def damage(self, t, dt, x, cond, mem):
        """t, dt scaled by HOURS, as the flow sees them."""
        z = torch.cat([x, cond, mem, tfm.time_encoding(t), dt[:, None] * 10], 1)
        return self.rate_max * dt * HOURS * torch.sigmoid(self.step(z))[:, 0]

    def follow_up(self, left, x, cond, mem):
        """Learned on log(1 + damage): most patients add little after 48 h, a few a
        lot, and a bound on the log scale keeps typical values off the flat tail."""
        return torch.expm1(self.log_follow_up(left, x, cond, mem))

    def log_follow_up(self, left, x, cond, mem):
        z = torch.cat([x, cond, mem, left[:, None] * 10], 1)
        return np.log1p(self.end_max) * torch.sigmoid(self.end(z))[:, 0]


def _fit(net_loss, params, n, val_loss, epochs=300, lr=1e-3, patience=20, batch=4096):
    """Adam on minibatches of `n` rows, early stopping on `val_loss()`; restores the
    best weights of `params` (a module) and returns the curves per epoch: `train`, the
    mean minibatch loss, and `val`."""
    opt = torch.optim.Adam(params.parameters(), lr=lr, weight_decay=1e-5)
    best, best_state, bad = float("inf"), None, 0
    curves: dict[str, list[float]] = {"train": [], "val": []}
    for _ in range(epochs):
        total = 0.0
        for idx in torch.randperm(n).split(batch):
            loss = net_loss(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        with torch.no_grad():
            v = val_loss().item()
        curves["train"].append(total / n)
        curves["val"].append(v)
        if v < best:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in params.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        params.load_state_dict(best_state)
    return curves


def _fit_heads(
    heads: Heads, pairs, term, val_pairs, val_term
) -> tuple[dict[str, float], dict[str, dict[str, list[float]]]]:
    """Each head on its own, mean squared error relative to its bound; returns the
    held-out R^2 of each and their curves (`_fit`)."""

    def step_loss(p, idx=None):
        p = p if idx is None else {k: v[idx] for k, v in p.items()}
        d = heads.damage(p["t0"], p["t1"] - p["t0"], p["x0"], p["cond"], p["mem"])
        return (((d - p["dmg"]) / heads.rate_max) ** 2).mean()

    def end_loss(tm, idx=None):
        tm = tm if idx is None else {k: v[idx] for k, v in tm.items()}
        f = heads.log_follow_up(tm["left"], tm["x"], tm["cond"], tm["mem"])
        return ((f - torch.log1p(tm["y"])) ** 2).mean()

    curves = {}
    curves["step"] = _fit(
        lambda i: step_loss(pairs, i),
        heads.step,
        len(pairs["x0"]),
        lambda: step_loss(val_pairs),
    )
    curves["end"] = _fit(
        lambda i: end_loss(term, i),
        heads.end,
        len(term["y"]),
        lambda: end_loss(val_term),
        batch=256,
    )

    with torch.no_grad():
        p, tm = val_pairs, val_term
        d = heads.damage(p["t0"], p["t1"] - p["t0"], p["x0"], p["cond"], p["mem"])
        f = heads.follow_up(tm["left"], tm["x"], tm["cond"], tm["mem"])

    def r2(pred, y):
        return float(1 - ((pred - y) ** 2).mean() / y.var())

    r2s = {"heads_r2_damage": r2(d, p["dmg"]), "heads_r2_follow_up": r2(f, tm["y"])}
    return r2s, curves


@dataclass
class Learned:
    flow: tfm.TFM
    heads: Heads
    norm: Norm
    info: dict[str, float]
    curves: dict[str, dict[str, list[float]]]  # per network: train and val per epoch


def learn(
    data: SeedData,
    state: str,
    seed: int,
    epochs: int = 300,
    width: int = 256,
    model_lr: float = 1e-3,
) -> Learned:
    """Fit TFM (`width` units per layer, Adam at `model_lr`) and the damage heads to
    the training logs, 10% of patients held out for early stopping."""
    started = time.time()
    ticks = int(round(data.cfg["episode_hours"] / TICK))
    tr = trajectories(data.logs, data.train if state == "full" else None, ticks)
    norm = Norm.of(tr)
    rng = np.random.default_rng(seed)
    order = rng.permutation(data.logs.n)
    n_val = data.logs.n // 10
    dev = _device()

    def to(d):
        return {k: v.to(dev) for k, v in d.items()}

    train, val = (
        to(training_pairs(tr, norm, order[n_val:])),
        to(training_pairs(tr, norm, order[:n_val])),
    )
    term, val_term = (
        to(terminal_rows(tr, norm, order[n_val:])),
        to(terminal_rows(tr, norm, order[:n_val])),
    )
    dim, cond_dim = train["x0"].shape[1], train["cond"].shape[1]
    torch.manual_seed(seed)
    flow = tfm.TFM(dim, cond_dim, memory=MEMORY, width=width, uncertainty=False).to(dev)
    keys = ("x0", "x1", "t0", "t1", "cond", "mem")
    flow_curves = tfm.fit(
        flow,
        {k: train[k] for k in keys},
        {k: val[k] for k in keys},
        epochs=epochs,
        lr=model_lr,
        patience=20,
        seed=seed,
    )
    rate = train["dmg"] / ((train["t1"] - train["t0"]) * HOURS).clamp(min=TICK)
    heads = Heads(dim, cond_dim, rate.max().item(), term["y"].max().item()).to(dev)
    head_r2, curves = _fit_heads(heads, train, term, val, val_term)
    flow.eval()
    heads.eval()
    with torch.no_grad():  # one-step error on held-out patients, in the data's units
        x1 = flow.step(val["t0"], val["t1"], val["x0"], val["cond"], val["mem"])
        rmse = ((x1 - val["x1"]) ** 2).mean(0).sqrt().cpu().numpy() * norm.x_std
    info = {f"tfm_rmse_{i}": float(e) for i, e in enumerate(rmse)} | head_r2
    info["tfm_train_seconds"] = time.time() - started  # reused models report it too
    return Learned(flow, heads, norm, info, {"flow": flow_curves} | curves)


# ---------------------------------------------------------------- planning
class Start(NamedTuple):
    """Where a plan starts, per patient: the latest observation x and the 3 before it
    (normalized), its time (h), the litres given so far, and the fixed covariates."""

    x: torch.Tensor
    mem: torch.Tensor
    t: torch.Tensor
    given: torch.Tensor
    static: torch.Tensor

    def repeat(self, r: int) -> Start:
        return Start(*(v.repeat_interleave(r, 0) for v in self))


class Planner:
    """Cost of plans under the learned model, and the optimizers."""

    def __init__(
        self, learned: Learned, st: Setup, cap: np.ndarray | None = None, n_steps=5
    ) -> None:
        """`cap` (hours + 1,): most litres the plan may have given by each hour without
        a penalty (the support check); None for no limit."""
        self.m, self.st, self.n_steps = learned, st, n_steps
        self.cap = None if cap is None else torch.as_tensor(cap, device=_device())
        self.penalty = 1.0 / learned.norm.d_scale  # 1 unit of damage per litre over
        dev = _device()
        self.fluid = torch.as_tensor(st.menu.fluid, device=dev)
        self.vaso = torch.as_tensor(st.menu.vaso, device=dev)
        f32 = {"dtype": torch.float32, "device": dev}
        self.c_mean = torch.as_tensor(learned.norm.c_mean, **f32)
        self.c_std = torch.as_tensor(learned.norm.c_std, **f32)

    def cost(self, probs: torch.Tensor, k: int, s: Start) -> torch.Tensor:
        """Predicted damage (n,) from now to the end of the follow-up of plans whose
        decisions k.. have action probabilities `probs` (n, K, 12)."""
        every_h = self.st.every * TICK
        x, mem, t, given = s.x, s.mem, s.t, s.given
        total = torch.zeros(len(x), device=x.device)
        cond = None
        for j in range(k, probs.shape[1]):
            p = probs[:, j]
            # fluid runs at the bolus rate: what fits in the interval, as a mean rate
            litres = torch.clamp(p @ self.fluid, max=self.st.every * PER_TICK)
            dose = torch.stack([litres / every_h, p @ self.vaso, given], 1)
            cond = (torch.cat([dose, s.static], 1) - self.c_mean) / self.c_std
            t1 = torch.full_like(t, (j + 1) * every_h)
            dt = (t1 - t) / HOURS
            total = total + self.m.heads.damage(t / HOURS, dt, x, cond, mem)
            nxt = self.m.flow.integrate(
                t / HOURS, t1 / HOURS, x, cond, mem, self.n_steps
            )
            mem = torch.cat([mem[:, x.shape[1] :], x], 1)
            x, t, given = nxt, t1, given + litres
            if self.cap is not None:
                over = torch.relu(given - self.cap[j + 1])
                total = total + self.penalty * over
        left = torch.zeros_like(t)
        return total + self.m.heads.follow_up(left, x, cond, mem)

    def onehot(self, actions: torch.Tensor) -> torch.Tensor:
        return nn.functional.one_hot(actions, len(self.st.menu)).float()

    def grad_plan(self, k: int, s: Start, steps: int, lr: float, sweeps: int):
        """A plan from scratch, as `search.plan`: Adam on the logits of decisions k..,
        rounding to the nearest doses, then `sweeps` polish sweeps."""
        n, kk, a = len(s.x), self.st.decisions, len(self.st.menu)
        z = torch.zeros((n, kk, a), device=s.x.device, requires_grad=True)
        opt = torch.optim.Adam([z], lr=lr)
        for _ in range(steps):
            c = self.cost(torch.softmax(z, -1), k, s).sum()
            opt.zero_grad()
            c.backward()
            opt.step()
        with torch.no_grad():
            actions = torch.as_tensor(
                np.asarray(
                    search.nearest(self.st.menu, jnp.asarray(z.detach().cpu().numpy()))
                ),
                dtype=torch.long,
                device=s.x.device,
            )
        for _ in range(sweeps):
            actions = self.polish(actions, k, s)
        return actions

    @torch.no_grad()
    def polish(self, actions: torch.Tensor, k: int, s: Start) -> torch.Tensor:
        """`search.polish` under the learned model: decisions k.. one at a time."""
        n, a = len(s.x), len(self.st.menu)
        sr = s.repeat(a)
        actions = actions.clone()
        for j in range(k, actions.shape[1]):
            rep = actions.repeat_interleave(a, 0)  # (n * 12, K)
            rep[:, j] = torch.arange(a, device=s.x.device).repeat(n)
            costs = self.cost(self.onehot(rep), k, sr).reshape(n, a)
            current = costs.gather(1, actions[:, j : j + 1])[:, 0]
            best = costs.argmin(1)
            keep = costs.min(1).values >= current
            actions[:, j] = torch.where(keep, actions[:, j], best)
        return actions

    @torch.no_grad()
    def cem_plan(self, probs, k: int, s: Start, pop=64, elite=8, iters=5, smooth=0.2):
        """Cross-entropy method over discrete plans: sample `pop` plans per patient
        from per-decision probabilities, refit them to the `elite` best, repeat.
        Returns the best plan found and the final probabilities."""
        n, kk, a = probs.shape
        best_cost = torch.full((n,), float("inf"), device=s.x.device)
        best = torch.zeros((n, kk), dtype=torch.long, device=s.x.device)
        sr = s.repeat(pop)
        for _ in range(iters):
            plans = torch.distributions.Categorical(probs=probs).sample((pop,))
            plans = plans.transpose(0, 1).reshape(n * pop, kk)  # (n * pop, K)
            costs = self.cost(self.onehot(plans), k, sr).reshape(n, pop)
            top = costs.topk(elite, dim=1, largest=False).indices  # (n, elite)
            el = plans.reshape(n, pop, kk).gather(1, top[:, :, None].expand(-1, -1, kk))
            freq = nn.functional.one_hot(el, a).float().mean(1)  # (n, K, 12)
            probs = (1 - smooth) * freq + smooth * probs
            c0 = costs.gather(1, top[:, :1])[:, 0]
            better = c0 < best_cost
            best_cost = torch.where(better, c0, best_cost)
            best = torch.where(better[:, None], el[:, 0], best)
        return best, probs


def _start(
    log: sim.Log, tick: int, norm: Norm, states: np.ndarray | None, static
) -> Start:
    """Per patient: the latest observation (normalized), the 3 before it, its time,
    and the litres given so far."""
    xs, mems, ts = [], [], []
    for i in range(log.n):
        at, x = observations(log, i, tick, None if states is None else states[i])
        if states is not None:  # the full state is known now, not only at readings
            at = np.append(at[at < tick], tick)
            x = states[i][at][:, FULL_DIMS]
        x = _pad(norm.xs(x), MEMORY)
        xs.append(x[-1])
        mems.append(x[-1 - MEMORY : -1].reshape(-1))
        ts.append(at[-1] * TICK)
    given = log.fluid_rate[:, :tick].sum(axis=1) * TICK

    def f(v):
        return torch.as_tensor(np.array(v), dtype=torch.float32, device=_device())

    return Start(f(xs), f(mems), f(ts), f(given), static)


_LEARNED: dict[tuple, Learned] = {}


@register("mpc_tfm")
def _tfm(
    data: SeedData,
    seed: int,
    state: str = "chart",
    hours: float = 1.0,
    optimizer: str = "grad",
    steps: int = 300,
    lr: float = 0.3,
    sweeps: int = 3,
    epochs: int = 300,
    support: bool = False,
    width: int = 256,
    model_lr: float = 1e-3,
) -> sim.Controller:
    """MPC through TFM fitted to the training logs, on the chart or the full state.
    With `support`, plans pay for giving more fluid by any hour than 99% of the logged
    patients had (the model knows nothing beyond that). `width` and `model_lr` set
    TFM's network and training; `lr`, `steps` and `sweeps` set the planner."""
    assert state in ("chart", "full") and optimizer in ("grad", "cem")
    t0 = time.time()
    key = (id(data.logs), seed, state, epochs, width, model_lr)
    if key not in _LEARNED:  # the CEM check plans with the same model as gradients
        # Default settings call `learn` as before, so code that replaces it still works
        tuned = (
            {}
            if (width, model_lr) == (256, 1e-3)
            else {"width": width, "model_lr": model_lr}
        )
        _LEARNED[key] = learn(data, state, seed, epochs, **tuned)
    learned = _LEARNED[key]
    st = Setup.of(data, hours)
    cap = None
    if support:
        given = np.cumsum(data.logs.fluid_rate, axis=1) * TICK
        given = np.concatenate([np.zeros((data.logs.n, 1)), given], axis=1)
        cap = np.percentile(given[:, :: st.every], 99, axis=0)
    planner = Planner(learned, st, cap)
    dev = _device()
    n = data.test["x0"].shape[0]
    a = len(st.menu)
    static = (
        torch.as_tensor(
            np.stack([data.test["theta"][k] for k in model.PARAM_NAMES], 1), device=dev
        )
        if state == "full"
        else torch.zeros((n, 0), device=dev)
    )
    plan: dict[str, Any] = {
        "actions": None,
        "probs": torch.full((n, st.decisions, a), 1.0 / a, device=dev),
    }
    info: dict[str, Any] = learned.info | {
        "curves": learned.curves,  # for scripts/sim/06_tfm_curves.py
        "learn_seconds": time.time() - t0,
        "plan_seconds": 0.0,
    }

    def decide(tick: int, log: sim.Log, queue: np.ndarray) -> sim.Dose:
        t1 = time.time()
        states = replay_states(data.test, log, tick) if state == "full" else None
        s = _start(log, tick, learned.norm, states, static)
        k = tick // st.every
        if optimizer == "grad" and plan["actions"] is None:  # the first plan
            plan["actions"] = planner.grad_plan(k, s, steps, lr, sweeps)
            with torch.no_grad():  # what the model promises, to compare with the truth
                c = planner.cost(planner.onehot(plan["actions"]), k, s)
            info["predicted_damage"] = c.mean().item() * learned.norm.d_scale
        elif optimizer == "grad":  # later: the last plan, polished from now
            plan["actions"] = planner.polish(plan["actions"], k, s)
        else:  # CEM from the last distribution, kept a little open
            probs = 0.7 * plan["probs"] + 0.3 / a
            plan["actions"], plan["probs"] = planner.cem_plan(probs, k, s)
            if k == 0:
                with torch.no_grad():
                    c = planner.cost(planner.onehot(plan["actions"]), k, s)
                info["predicted_damage"] = c.mean().item() * learned.norm.d_scale
        info["plan_seconds"] += time.time() - t1
        return st.dose(plan["actions"][:, k].cpu().numpy())

    controller = Replanner(decide, st.every)
    controller.info = info
    return controller
