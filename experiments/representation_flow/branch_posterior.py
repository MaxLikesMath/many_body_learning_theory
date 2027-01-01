"""An exact finite posterior over two copies of the degree-two spin shell."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from design import RESULTS, save_csv


def groups(alphabet):
    # The first two coefficients select x1*x2 and x3*x4. The other four
    # affect squared error and both deficits only through their total power.
    nuisance = np.array(list(product(alphabet, repeat=4)))
    power, counts = np.unique(np.sum(nuisance**2, axis=1), return_counts=True)
    return np.array([(a, b, a*a + b*b + n, count)
                     for a, b in product(alphabet, repeat=2)
                     for n, count in zip(power, counts)], dtype=np.int64).T


def deficit(numerator, denominator):
    return 1 - np.divide(numerator, denominator, where=denominator > 0,
                         out=np.zeros(len(numerator)))


def spectrum(alphabet):
    """Bin program pairs by integer 45 * error. Also sum deficits in each bin."""
    a, b, norm, counts = groups(alphabet)
    dl = deficit((a+b)**2, 2*norm)
    dr = deficit((3*a+b)**2, 10*norm)
    energy = 90 + 5 * np.outer(norm, norm) - 6 * (np.outer(5*a+4*b, a) + np.outer(3*b, b))
    d = np.maximum.outer(dl, dr)
    mult = np.outer(counts, counts)
    if np.min(energy/45 - 0.2 - 1.6*d) < -1e-12:
        raise ArithmeticError("Spectral bound violated")
    return np.stack([np.bincount(energy.ravel(), weights=values.ravel())
                     for values in [mult, mult*d, mult*(d >= 0.25)]])


def evaluate():
    counts, summed_d, tail = spectrum(range(-3, 4))
    total = counts.sum()
    # Target c=4/5, rank-one floor 9/45, tolerance 1/45.
    near = counts[:11].sum()
    if total != 7**12 or near == 0:
        raise ArithmeticError("Incorrect program count or no near-optimal programs")
    log_cost = np.log(total / near)
    eps = 1 / 45
    error = np.arange(len(counts)) / 45
    rows = []
    for t in (0, 4, 8, 16, 32, 64, 128, 160):
        w = np.exp(-0.5 * t * (error - 0.2))
        z = counts @ w
        rows.append(dict(t=t, programs=int(total), near=int(near),
                         mean_error=counts @ (error*w) / z, mean_deficit=summed_d @ w / z,
                         deficit_bound=min(1., (eps+2*log_cost/t)/1.6) if t else 1.,
                         tail=tail @ w / z,
                         tail_bound=min(1., np.exp(log_cost - t*(1.6*0.25-eps)/2))))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    save_csv(parser.parse_args().out / "branch_posterior.csv", evaluate())
