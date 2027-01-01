"""Independent CPU checks, without downloads."""
import unittest

import torch

from algebra import (augmented, dot, exact_orders, features, fields, first_order,
                     forward, orthogonal_signal, probe, residual, secant_change)
from run import DTYPE, forecast, get_optimizer, objective
from windows import adam_mean, momentum_mean

torch.set_num_threads(2)


class DynamicsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1008)
        self.x = torch.randn(2, 160, 4, dtype=DTYPE)
        self.y = torch.nn.functional.one_hot(torch.randint(3, (2, 160)), 3).double()
        dims = [4, 5, 5, 5, 3]
        self.w = [(torch.randn(2, b, a+1, dtype=DTYPE)*0.4).requires_grad_()
                  for a, b in zip(dims, dims[1:])]

    def test_fields_match_autograd_and_first_order(self):
        for act in ("relu", "tanh", "residual"):
            w = self.w
            h, g = forward(w, self.x, act)
            a = residual(h[-1], self.y)
            f = fields(w, h, g, a, act)
            deriv = torch.autograd.grad(objective(h[-1], self.y).sum(), w)
            for u, d in zip(f, deriv):
                torch.testing.assert_close(u, -d)
            delta = [torch.randn_like(p) for p in w]
            df = first_order(w, h, g, delta, act)[-1]
            _, jvp = torch.autograd.functional.jvp(
                lambda *ps: forward(ps, self.x, act)[0][-1], tuple(w), tuple(delta))
            torch.testing.assert_close(df, jvp)

    def test_whole_step_and_history(self):
        for name in ("sgd", "momentum", "adam"):
            w = [p.detach().clone().requires_grad_() for p in self.w]
            opt = get_optimizer(name, w)
            for i in range(4):
                opt.zero_grad(set_to_none=True)
                y = self.y.roll(i, 1)
                with torch.no_grad():
                    delta = forecast(w, opt, "tanh", self.x, y)[-1]
                    predicted = [p+d for p, d in zip(w, delta)]
                f = forward(w, self.x, "tanh")[0][-1]
                objective(f, y).sum().backward()
                opt.step()
                for p, q in zip(w, predicted):
                    torch.testing.assert_close(p, q, rtol=1e-12, atol=1e-14)

    @torch.no_grad()
    def test_old_span_and_head(self):
        h, g = forward(self.w, self.x, "relu")
        r = residual(h[-1], self.y)
        n, _, err = orthogonal_signal(h, r)
        self.assertLess(err.max().item(), 1e-10)
        table = augmented(torch.cat(h[:-1], dim=2))
        projected = table @ torch.linalg.pinv(table) @ r
        torch.testing.assert_close(n, r-projected)
        head = fields(self.w, h, g, n)[-1]
        torch.testing.assert_close(head, torch.zeros_like(head))

    @torch.no_grad()
    def test_exact_transport_and_interactions(self):
        w = self.w
        d = [torch.randn_like(p) for p in w]  # Large steps cross many gates.
        for act in ("relu", "residual", "tanh"):
            h, _ = forward(w, self.x, act)
            end = forward([p+u for p, u in zip(w, d)], self.x, act)[0]
            exact = secant_change(w, h, d, act)
            for a, b, da in zip(h, end, exact):
                torch.testing.assert_close(b-a, da, atol=1e-11, rtol=1e-11)
            parts = exact_orders(w, d, self.x, act, h[-1])
            torch.testing.assert_close(sum(parts), end[-1]-h[-1])
            singles = [forward(w[:i]+[p+d[i]]+w[i+1:], self.x, act)[0][-1]-h[-1]
                       for i, p in enumerate(w)]
            torch.testing.assert_close(parts[0], sum(singles))

    @torch.no_grad()
    def test_access_slope_and_refitting_gain(self):
        a, y = self.x, self.y
        t = y-y.mean(1, keepdim=True)
        v = torch.randn_like(a)
        lam = 1e-3
        def fit(z):
            ident = torch.eye(z.shape[2], dtype=DTYPE)
            return torch.linalg.solve(z.mT @ z + z.shape[1]*lam*ident, z.mT @ t)
        for k in (1, 2):
            score, slope = probe(a, y, k, v, lam)
            eps = 1e-5
            num = (probe(a+eps*v, y, k)[0]-probe(a-eps*v, y, k)[0])/(2*eps)
            torch.testing.assert_close(num, slope, atol=1e-9, rtol=1e-7)
            z, _ = features(a, None, k)
            new, _ = features(a+v, None, k)
            c, cp = fit(z), fit(new)
            diff = (new-z) @ c
            refit = new @ (cp-c)
            gain = (2*dot(t-z@c, diff) - dot(diff, diff) + dot(refit, refit)
                    + lam*(cp-c).square().sum((1, 2)))
            torch.testing.assert_close((probe(a+v, y, k)[0]-score)*dot(t, t), gain)

    @torch.no_grad()
    def test_frozen_momentum(self):
        lr, mu, horizon = .03, .9, 32
        f = torch.randn_like(self.w[0])
        v = torch.randn_like(f)
        d, = momentum_mean([f], [v], lr, mu, horizon)
        acc = torch.zeros_like(v)
        for _ in range(horizon):
            v = mu*v + f
            acc += lr*v
        torch.testing.assert_close(d, acc)

    def test_adam_rollout_one_available_batch(self):
        # With exactly 128 rows every draw is a permutation of the same batch.
        w = self.w
        x, y = self.x[:, :128], self.y[:, :128]
        opt = get_optimizer("adam", w)
        objective(forward(w, x, "residual")[0][-1], y).sum().backward()
        opt.step()
        with torch.no_grad():
            start = [p.clone() for p in w]
            h, g = forward(w, x, "residual")
            a = residual(h[-1], y)
            d = adam_mean(w, opt, h, g, a, "residual", torch.Generator(), 4, (1, 8))
            # Use autograd on the frozen table for the reference gradient.
        opt.zero_grad(set_to_none=True)
        objective(forward(w, x, "residual")[0][-1], y).sum().backward()
        for s in range(1, 9):
            opt.step()
            if s in d:
                for old, p, change in zip(start, w, d[s]):
                    torch.testing.assert_close(p-old, change, rtol=1e-10, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
