"""Numerical and exact checks. All tests run offline."""
from itertools import product
import unittest

import numpy as np
from numpy.testing import assert_allclose
import torch

from branch_posterior import evaluate, spectrum
from design import CONTRASTS, GAMMA, T, access, axes, coupling, coverage, walsh
from posterior import direct_log_mass, feature_solve, integrate, row_solve, tilt_log_mass
from train import branch_metrics, pair_loss


class RepresentationTests(unittest.TestCase):
    def setUp(self):
        self.modes = walsh()[1]
        self.pair = self.modes[:, :2]
        self.rng = np.random.default_rng(71)

    def test_constant_power(self):
        assert_allclose(self.modes.T @ self.modes / 16, np.eye(4))
        for c in CONTRASTS:
            d = coupling(c)
            assert_allclose(d @ d.T, [[1, c], [c, 1]])

    def test_singular_table(self):
        h = np.tile(self.pair[:, :1], (1, 3))
        a = access(h, self.pair)
        assert_allclose(a, np.diag([1 / (1 + GAMMA), 0]))
        assert_allclose(coverage(h, self.pair), np.diag([1, 0]), atol=1e-13)
        assert_allclose(coverage(h * 0., self.pair), np.zeros((2, 2)))

    def test_solver_agreement(self):
        for d in (2, 32):
            h = self.rng.normal(size=(10, len(self.modes), d))
            h[:, :, 0] = h[:, :, 1]
            a, logdet = feature_solve(h, self.modes)
            r, other = row_solve(h, self.modes)
            assert_allclose(a + r, np.broadcast_to(np.eye(4), a.shape), atol=1e-12)
            assert_allclose(a[0], access(h[0], self.modes), atol=1e-12)
            for c in CONTRASTS:
                assert_allclose(tilt_log_mass(a, logdet, c),
                                direct_log_mass(r, other, c), atol=1e-12)

    def test_gaussian_integral_by_quadrature(self):
        # A single shared weight per output, integrated directly on all rows.
        h = self.pair @ np.array([[0.11], [-0.16]])
        nodes, weights = np.polynomial.hermite.hermgauss(64)
        prediction = h * (nodes * np.sqrt(2 / (T * GAMMA)))
        a, det = feature_solve(h[None], self.modes)
        for c in CONTRASTS:
            y = self.pair @ coupling(c)
            log_mass = 0.
            for column in y.T:
                loss = np.square(prediction - column[:, None]).mean(0) / 2
                log_mass += np.log(weights @ np.exp(-T * loss) / np.sqrt(np.pi))
            assert_allclose(log_mass, tilt_log_mass(a, det, c)[0], atol=1e-11, rtol=0.)

    def test_exact_posterior(self):
        rows, checks = integrate("finite")
        for name in ["max_log_mass_error", "max_sign_odds_error", "variance_identity_error"]:
            self.assertLess(checks[name], 1e-11)
        for name in ["first", "final", "early_probe"]:
            self.assertAlmostEqual(checks[name + "_prediction"], checks[name + "_slope"], 10)
        self.assertTrue(0 < checks["first_fraction"] < 1)
        self.assertTrue(np.all(np.diff([r["cross2"] for r in rows]) > 0))
        assert_allclose([r["control2"] for r in rows], 0., atol=1e-13)

    def test_grid_loss_and_gradient(self):
        # Test the contraction on a nonorthogonal design as well.
        a, b, modes, y = [torch.tensor(self.rng.normal(size=(13, d)), requires_grad=True)
                          for d in (3, 3, 2, 2)]
        grid = (a @ b.T - y @ modes.T).square().mean()
        fast = pair_loss(a, b, modes, y)
        torch.testing.assert_close(grid, fast)
        for p, q in zip(torch.autograd.grad(grid, (a, b)), torch.autograd.grad(fast, (a, b))):
            torch.testing.assert_close(p, q)

    def test_axes_and_ablation(self):
        with self.assertRaises(ValueError):
            axes(0.)
        for c in filter(bool, CONTRASTS):
            l, r = axes(c)
            power = np.array([1 + abs(c), 1 - abs(c)])
            assert_allclose((l * np.sqrt(power)) @ r.T, coupling(c), atol=1e-14)
            for rank in (1, 2):
                left = (self.pair @ l * np.sqrt(power))[:, :rank]
                right = (self.pair @ r)[:, :rank]
                stats = branch_metrics(left, right, self.pair, c)
                self.assertAlmostEqual(stats["mse"], stats["floor"])
                for side in ("left", "right"):
                    self.assertAlmostEqual(stats[side + "_ablate_win"], power[0])
                    self.assertAlmostEqual(stats[side + "_ablate_lose"], power[1] if rank == 2 else 0.)

    def test_gap_bound(self):
        for c in filter(bool, CONTRASTS):
            for _ in range(10):
                left, right = [self.rng.normal(size=(16, 1)) for _ in range(2)]
                stats = branch_metrics(left, right, self.pair, c)
                for side in ("left", "right"):
                    deficit = 1 - stats[side + "_win"]
                    self.assertGreaterEqual(stats["mse"] - stats["floor"], 2 * abs(c) * deficit)

    def test_grouped_branch_posterior(self):
        # Materialize all 2^12 pairs for a smaller alphabet and evaluate the
        # product grid from the actual state tables, without the grouped formula.
        x, _ = walsh()
        shell = np.column_stack((self.pair, x[:, 0]*x[:, 2], x[:, 0]*x[:, 3],
                                x[:, 1]*x[:, 2], x[:, 1]*x[:, 3]))
        weights = np.array(list(product((-1, 1), repeat=6)))
        h = weights @ shell.T
        target = self.pair @ coupling(0.8) @ self.pair.T
        pred = h[:, None, :, None] * h[None, :, None, :] / 3
        errors = ((pred - target)**2).mean(axis=(2, 3))
        costs = np.rint(45 * errors).astype(int)
        deficits = []
        for basis in axes(0.8):
            factor = self.pair @ basis[:, 0]
            deficits.append(1 - (h @ factor)**2 / ((h*h).sum(1) * len(factor)))
        missing = np.maximum.outer(*deficits)
        grouped = spectrum((-1, 1))
        for column, values in zip(grouped, (np.ones_like(missing), missing, missing >= .25)):
            assert_allclose(column, np.bincount(costs.ravel(), weights=values.ravel()))
        for row in evaluate():
            self.assertLessEqual(row["tail"], row["tail_bound"])
            self.assertLessEqual(row["mean_deficit"], row["deficit_bound"])


if __name__ == "__main__":
    unittest.main()
