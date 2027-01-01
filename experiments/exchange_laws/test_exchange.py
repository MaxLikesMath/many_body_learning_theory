"""Offline tests of the laws, estimators, and the batched training implementation."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
import torch
import torch.nn.functional as F

from networks import COHORTS, forward, initialize, inputs, losses
from run import exchanged, measure
from summarize import fit_temperature, spectrum


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(2)

    def test_arbitrary_finite_gibbs(self):
        # Independent nonuniform priors. The Hamiltonian is an arbitrary table.
        rng = np.random.default_rng(2026)
        n = 16
        bits = ((np.arange(n)[:, None] >> np.arange(4)) & 1)
        probabilities = rng.uniform(.15, .85, 4)
        prior = np.prod(np.where(bits, probabilities, 1-probabilities), axis=1)
        energy = rng.normal(size=n)
        t = 1.77
        q = prior * np.exp(-t*energy)
        q /= q.sum()
        mass = np.outer(q, q)
        i, j = np.indices((n, n))
        votes = []
        for mask in range(n):
            swap = (i ^ j) & mask
            left, right = i ^ swap, j ^ swap
            diff = energy[left]+energy[right] - (energy[i]+energy[j])
            other = mass[left, right]
            assert_allclose(np.log(mass/other), t*diff, atol=2e-14)
            votes.append((mass*np.sign(diff)).sum())
            self.assertAlmostEqual(votes[-1], np.abs(mass-other).sum()/2)
            self.assertAlmostEqual(votes[-1], (mass*np.tanh(t*abs(diff)/2)).sum())
            a = np.bincount(i[:, 0] & mask, weights=q, minlength=n)
            b = np.bincount(i[:, 0] & ~mask, weights=q, minlength=n)
            product = a[i[:, 0] & mask] * b[i[:, 0] & ~mask]
            sym_kl = ((q-product)*np.log(q/product)).sum()
            self.assertAlmostEqual(t*(mass*diff).sum(), 2*sym_kl)
        for a in range(n):
            for b in range(n):
                self.assertLessEqual(votes[a ^ b], votes[a]+votes[b]+1e-12)
        assert_allclose(votes, votes[::-1], atol=1e-13)
        # Direct discrete transform of the expected votes.
        for k in range(n):
            coef = sum((1-v)*(-1)**((m & k).bit_count()) for m, v in enumerate(votes))/n
            self.assertGreaterEqual(coef, -1e-12)
            if k.bit_count() % 2:
                self.assertAlmostEqual(coef, 0)

    def test_nonposterior_can_fail_spectrum(self):
        # Same two replicas always fit, two single moves tie, the double loses.
        self.assertLess(spectrum(np.array([[0., 0., 1.]]))[0, 3], 0.)

    def test_sign_estimator(self):
        data = np.array([[1., 1., 1., -1., 0.]])
        self.assertAlmostEqual(fit_temperature(data), np.log(3))

    def test_batched_networks(self):
        # Verify vectorized operations against PyTorch layers, including the
        # exact flattening convention for both convolutions.
        for task, arch, _ in COHORTS.values():
            raw = torch.randn(5, 64 if task == "digits" else 10, dtype=torch.double)
            x = inputs(raw, arch)
            w = [z.detach().double() for z in initialize(task, arch, 4, "cpu")]
            out = forward(w, x[None], arch)
            for j in range(4):
                def linear(a, k):
                    return F.linear(a, w[k][j, :, :-1], w[k][j, :, -1])
                if arch == "conv":
                    a = raw.view(-1, 1, 8, 8)
                    for k, (cin, cout, size, pad) in enumerate([(1, 8, 3, 1), (8, 12, 2, 0)]):
                        kernel = w[k][j, :, :-1].reshape(cout, size, size, cin)
                        a = F.conv2d(a, kernel.permute(0, 3, 1, 2), w[k][j, :, -1],
                                     stride=2, padding=pad).relu()
                    h = linear(a.permute(0, 2, 3, 1).reshape(5, -1), 2).relu()
                else:
                    act = torch.tanh if arch == "tanh" else torch.relu
                    a = act(linear(raw, 0))
                    h = act(linear(act(linear(a, 1)), 2) + (a if arch == "residual" else 0))
                torch.testing.assert_close(out[j], linear(h, 3))

    def test_interventions(self):
        w = [z.detach().double() for z in initialize("abalone", "relu", 4, "cpu")]
        x, y = torch.randn(11, 10, dtype=torch.double), torch.randn(11, dtype=torch.double)
        sites = torch.randint(10, (2, 4, 4))
        for local in (None, sites):
            costs = measure(w, "relu", x, y, local)
            for j in range(4 if local is not None else 1):
                for mask in range(1, costs.shape[2]+1):
                    a = [part.clone() for part in w]
                    for k, p in enumerate(a):
                        if (mask >> k) & 1:
                            for idx in (0, 2):
                                if local is None:
                                    p[idx:idx+2] = p[idx:idx+2].flip(0)
                                else:
                                    col = sites[idx//2, j, k]
                                    p[idx:idx+2].flatten(1)[:, col] = p[idx:idx+2].flatten(1)[:, col].flip(0)
                    def summed(weights):
                        return losses(forward(weights, x[None], "relu"), y).reshape(2, 2).sum(1)
                    torch.testing.assert_close(costs[:, j, mask-1], summed(a) - summed(w))
        idx = torch.arange(4)
        mask = torch.tensor([3, 3, 7, 7])
        twice = exchanged(exchanged(w, idx, mask), idx, mask)
        for a, b in zip(twice, w):
            torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
