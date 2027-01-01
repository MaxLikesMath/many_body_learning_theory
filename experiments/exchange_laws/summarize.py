"""Pair-clustered estimates. Positive gap means the original matching wins."""
import argparse
import csv
from pathlib import Path

import numpy as np

from datasets import RESULTS

SINGLES = [0, 1, 3, 7]  # column = mask-1
MULTI = [i for i in range(15) if i not in SINGLES]


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def se(a):
    return a.std(ddof=1) / np.sqrt(len(a))


def per_pair(x):
    return x.reshape(len(x), -1).mean(1)


def predicted(costs, t):
    return np.tanh(t * np.abs(costs) / 2)


def fit_temperature(costs):
    # Fit one scalar by matching the observed mean sign on calibration pairs.
    target = np.sign(costs).mean()
    if target <= 0 or target >= (costs != 0).mean():
        raise ValueError("A finite positive temperature cannot be identified")
    lo, hi = 0., 1.
    while predicted(costs, hi).mean() < target:
        hi *= 2
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if predicted(costs, mid).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo+hi) / 2


def moments(costs, t):
    h = predicted(costs, t)
    residuals = per_pair(np.sign(costs) - h)
    slope = (0.5*t*np.abs(costs)*(1-h*h)).mean()  # derivative wrt log t
    return residuals, slope


def held_out(local):
    n = len(local)//2
    fit, test = local[:n, :, SINGLES], local[n:]
    t = fit_temperature(fit)
    train_r, train_s = moments(fit, t)
    log_t_se = se(train_r) / train_s
    results = []
    for name, idx in [("single", SINGLES), ("combined", MULTI),
                      *[(f"layer{j+1}", [i]) for j, i in enumerate(SINGLES)]]:
        values = test[:, :, idx]
        r, s = moments(values, t)
        # Independent calibration and test halves. Propagate the calibration
        # uncertainty through the test moment by the delta method.
        error = np.hypot(se(r), s * log_t_se)
        results.append(dict(group=name, t=t, log_t_se=log_t_se,
                            observed=np.sign(values).mean(), prediction=predicted(values, t).mean(),
                            difference=r.mean(), se=error, pairs=len(test)))
    return results


def spectrum(costs):
    """Coefficients on the swap cube with the implicit remainder left fixed."""
    y = np.sign(costs)
    if y.ndim == 3:
        y = y.mean(1)
    size = y.shape[1] + 1
    had = np.array([[(-1)**((a & b).bit_count()) for a in range(size)]
                    for b in range(size)])
    return (1 - np.column_stack((np.zeros(len(y)), y))) @ had / size


def replication(test, t):
    """The temperature and the threshold are frozen before the fresh runs."""
    x = t * abs(test)
    active = x >= 4
    hits = (active & (test < 0)).sum(axis=(1, 2))
    counts = active.sum(axis=(1, 2))
    if counts.sum() == 0:
        raise ValueError("No large gaps in replication")
    rng = np.random.default_rng(813)
    idx = rng.integers(len(test), size=(10000, len(test)))
    rates = hits[idx].sum(1) / np.maximum(1, counts[idx].sum(1))
    lo, hi = np.quantile(rates, [.025, .975])
    return dict(t=t, pairs=len(test), n=counts.sum(), improved=hits.sum(),
                rate=hits.sum()/counts.sum(), lo=lo, hi=hi,
                prediction=((1-np.tanh(x[active]/2))/2).mean(),
                margin=np.sign(test).mean(), predicted_margin=predicted(test, t).mean())


def information_bound(costs, comparisons):
    """Simultaneous one-sided bounds from strict wins in independent pairs."""
    n = len(costs)
    wins = int((costs > 0).sum())
    # Exact binomial inversion, including the all-wins case.
    import math
    lo, hi = 0., 1.
    for _ in range(60):
        p = (lo + hi)/2
        tail = sum(math.comb(n, i)*p**i*(1-p)**(n-i) for i in range(wins, n+1))
        if tail < .05/comparisons:
            lo = p
        else:
            hi = p
    bits = (1+lo*np.log2(lo)+(1-lo)*np.log2(1-lo))/2 if lo > .5 else 0.
    return dict(pairs=n, wins=wins, mean_cost=costs.mean(), lower_probability=lo,
                lower_bits=bits)


def summarize(out):
    comparison, stats, harmonics, norms, measurements = [], [], [], [], []
    bins, repeats, information = [], [], []
    comparisons = 3 * sum(1 for p in out.glob("*.npz") if p.stem != "gaussian")
    for path in sorted(out.glob("*.npz")):
        name = path.stem
        with np.load(path) as z:
            local = z["local"]
            checked = held_out(local)
            fresh = out / "replication" / path.name
            if fresh.exists() and name != "gaussian":
                with np.load(fresh) as other:
                    all_costs = np.vstack([z["full"], other["full"]])
                    for depth, j in enumerate([0, 2, 6], 1):
                        information.append(dict(cohort=name, depth=depth,
                                                **information_bound(all_costs[:, j], comparisons)))
                    costs = other["local"]
                    repeats.append(dict(cohort=name, **replication(costs[:, :, MULTI],
                                                                  checked[0]["t"])))
                    for j, a in enumerate(spectrum(costs).T):
                        harmonics.append(dict(cohort=name, kind="replication", subset=j,
                                              coefficient=a.mean(), se=se(a)))
                    for j in SINGLES:
                        gaps = costs[..., j]
                        signed = per_pair(np.sign(gaps))
                        measurements.append(dict(cohort=name, kind="replication", mask=j+1,
                                                 mean_cost=gaps.mean(), se_cost=se(per_pair(gaps)),
                                                 mean_sign=signed.mean(), se_sign=se(signed),
                                                 ties=(gaps == 0).mean(), expected_cost=""))
            for row in checked:
                comparison.append(dict(cohort=name, **row))
            test = local[len(local)//2:, :, MULTI]
            x = checked[0]["t"] * abs(test)
            edges = [0, .25, 1, 2, 4, np.inf]
            for lower, upper in zip(edges, edges[1:]):
                active = (x > 0) & (x >= lower) & (x < upper)
                selected = test[active]
                if not len(selected):
                    continue
                # Record both observed and predicted frequencies of improvements.
                actual = (selected < 0).mean()
                forecast = ((1-np.tanh(x[active]/2))/2).mean()
                influence = per_pair(active*((test < 0) - actual)) / active.mean()
                bins.append(dict(cohort=name, lower=lower, upper=upper, n=len(selected),
                                 improves=actual, predicted=forecast, se=se(influence)))
            for kind in ("local", "full"):
                data = z[kind]
                coefs = spectrum(data)
                for j, a in enumerate(coefs.T):
                    harmonics.append(dict(cohort=name, kind=kind, subset=j,
                                          coefficient=a.mean(), se=se(a)))
                for j in range(data.shape[-1]):
                    gaps = data[..., j]
                    signed = per_pair(np.sign(gaps))
                    expected = z["expected"][j] if "expected" in z and kind == "full" else ""
                    measurements.append(dict(cohort=name, kind=kind, mask=j+1,
                                             mean_cost=gaps.mean(), se_cost=se(per_pair(gaps)),
                                             mean_sign=signed.mean(), se_sign=se(signed),
                                             ties=(gaps == 0).mean(), expected_cost=expected))
            if "initial" in z:
                for kind in ("initial", "trained"):
                    for j, a in enumerate(z[kind].transpose(1, 0, 2)):
                        layer = j+1 if name != "digits_residual" else 2
                        d, d2, size = a.T
                        ratio = d2.mean() / size.mean()
                        norms.append(dict(cohort=name, layer=layer, stage=kind,
                                          mean=d.mean(), se=se(d), ratio=ratio,
                                          ratio_se=se(d2 - ratio*size)/size.mean()))
            stats.append(dict(cohort=name, models=2*len(local), test=z["test_metric"].mean(),
                              train_loss=z["train_loss"].mean(), full_positive=(z["full"]>0).mean(),
                              min_coefficient=spectrum(local).mean(0)[1:].min(),
                              min_sign=np.sign(local).mean(axis=(0, 1)).min(),
                              mean_sign=np.sign(local).mean()))
    for filename, rows in [("calibration", comparison), ("summary", stats), ("bins", bins),
                           ("spectra", harmonics), ("balance", norms), ("swaps", measurements),
                           ("replication", repeats), ("cut_information", information)]:
        if rows:
            write(out / (filename + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    summarize(parser.parse_args().out)
