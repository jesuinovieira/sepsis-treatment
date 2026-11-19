"""TFM: pairs carry the right history, the integrator lands on the predicted point, a
zero-length interval changes nothing, and a short fit beats carrying the value forward."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from sepsis.dynamics import tfm  # noqa: E402


def _ramps(n=20, points=30):
    """x(t) = a t with a given per trajectory as the covariate."""
    rng = np.random.default_rng(0)
    out = []
    for a in rng.uniform(-1, 1, n):
        t = np.sort(rng.uniform(0, 1, points))
        out.append((t, (a * t)[:, None], np.full((points, 1), a)))
    return out


def test_make_pairs_history():
    t = np.arange(6) / 6
    x = np.arange(6, dtype=float)[:, None]
    p = tfm.make_pairs([(t, x, np.zeros((6, 0)))], memory=2)
    assert p["x0"][:, 0].tolist() == [2, 3, 4]
    assert p["x1"][:, 0].tolist() == [3, 4, 5]
    assert p["mem"].tolist() == [[0, 1], [1, 2], [2, 3]]  # oldest first


class _Oracle(tfm.TFM):
    """Predicts `target` at time `t_end`, exactly."""

    def __init__(self, target, t_end):
        super().__init__(dim=1, memory=0, width=4, uncertainty=False)
        self.target, self.t_end = target, t_end

    def forward(self, t, x, cond, mem):
        return self.target.expand_as(x), self.t_end - t


def test_step_lands_on_prediction():
    target, t0, t1 = torch.tensor([[2.0]]), torch.tensor([0.1]), torch.tensor([0.4])
    model = _Oracle(target, t1)
    x = model.step(t0, t1, torch.zeros(1, 1), torch.zeros(1, 0), torch.zeros(1, 0))
    assert torch.allclose(x, target)
    halfway = model.step(
        t0, (t0 + t1) / 2, torch.zeros(1, 1), torch.zeros(1, 0), torch.zeros(1, 0)
    )
    assert torch.allclose(halfway, target / 2, atol=1e-5)  # on the straight line


def test_zero_interval_is_a_no_op():
    model = tfm.TFM(dim=2, cond_dim=1, memory=1, width=8)
    x = torch.randn(3, 2)
    t = torch.full((3,), 0.5)
    out = model.step(t, t, x, torch.zeros(3, 1), torch.zeros(3, 2))
    assert torch.equal(out, x)


def test_short_fit_beats_carry_forward():
    data = _ramps()
    pairs = tfm.make_pairs(data, memory=1)
    model = tfm.TFM(dim=1, cond_dim=1, memory=1, width=32)
    tfm.fit(model, pairs, epochs=150, lr=3e-3, batch_size=256)
    model.eval()
    pred = model.step(
        pairs["t0"], pairs["t1"], pairs["x0"], pairs["cond"], pairs["mem"]
    )
    mse = ((pred - pairs["x1"]) ** 2).mean().item()
    carry = ((pairs["x0"] - pairs["x1"]) ** 2).mean().item()
    assert mse < 0.5 * carry
    assert (
        model.spread(pairs["t0"], pairs["x0"], pairs["cond"], pairs["mem"]).min() >= 0
    )
