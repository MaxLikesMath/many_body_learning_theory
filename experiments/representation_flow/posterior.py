"""Exact sum over a small prefix and integration under a wider Gaussian prior."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from design import CONTRASTS, GAMMA, RESULTS, T, WIDTHS, coupling, digits, save_csv, spins, walsh

BATCH = 1024
DRAWS = 65536  # per independent integration
DIGIT_DRAWS = 8192


def feature_solve(h, modes):
    """Return mode access and the log determinant using hidden coordinates."""
    _, n, d = h.shape
    ht = h.transpose(0, 2, 1)
    gram = ht @ h / n + GAMMA * d * np.eye(d)
    cross = ht @ modes / n
    a = cross.transpose(0, 2, 1) @ np.linalg.solve(gram, cross)
    return a, np.linalg.slogdet(gram / (GAMMA * d))[1]


def row_solve(h, modes):
    """Integrate the readout in sample coordinates, retaining residuals."""
    _, n, d = h.shape
    gram = np.eye(n) + h @ h.transpose(0, 2, 1) / (GAMMA * n * d)
    residual = modes.T @ np.linalg.solve(gram, np.broadcast_to(modes, (len(h), *modes.shape))) / n
    return residual, np.linalg.slogdet(gram)[1]


def direct_log_mass(residual, logdet, c):
    y = coupling(c)
    err = np.einsum("ij,nik,kj->n", y, residual[:, :2, :2], y)
    return -logdet - 0.5 * T * err  # two independent readers


def tilt_log_mass(a, logdet, c):
    return -logdet + T * ((a[:, 0, 0] + a[:, 1, 1]) / 2 + c * a[:, 0, 1] - 1)


def normalize(logw):
    w = np.exp(logw - logw.max())
    return w / w.sum()


def prior_tables(finite, seed, draws):
    x, modes = walsh()
    if finite:
        a, b = 2, 3
        first = spins(4 * a).reshape(-1, 4, a)
        second = spins(a * b).reshape(-1, a, b)
        draws = len(first) * len(second)
    else:
        a, b = WIDTHS["spins"]
        rng = np.random.default_rng(seed)
    blocks = []
    for start in range(0, draws, BATCH):
        stop = min(draws, start + BATCH)
        if finite:
            ix = np.arange(start, stop)
            w1, w2 = first[ix // len(second)], second[ix % len(second)]
        else:
            w1 = rng.normal(size=(stop-start, 4, a))
            w2 = rng.normal(size=(stop-start, a, b))
        h1 = np.maximum(0, x @ w1 * np.sqrt(2 / 4))
        h2 = np.maximum(0, h1 @ w2 * np.sqrt(2 / a))
        if finite:
            early = feature_solve(h1, modes)[0][:, 0, 1]
        else:
            early = -row_solve(h1, modes)[0][:, 0, 1]
        residual, det = row_solve(h2, modes)
        if finite or seed == 100:
            access, feat_det = feature_solve(h2, modes)
        else:
            access, feat_det = np.eye(4) - residual, det
        blocks.append((early, access, feat_det, residual, det))
    return tuple(np.concatenate(q) for q in zip(*blocks))


def exact_checks(early, a, feat_det, residual, det):
    """Check Bayes odds, backward elimination and local susceptibilities."""
    def posterior(c):
        return normalize(direct_log_mass(residual, det, c))

    def group(values):
        # 64 choices of layer two per first-layer program. Conditional
        # expectations depend on layer one only through its activation table.
        return values.reshape(-1, 64).sum(1)

    error = max(np.max(np.abs(direct_log_mass(residual, det, c)
                              - tilt_log_mass(a, feat_det, c))) for c in CONTRASTS)
    c = 0.8
    x = a[:, 0, 1]
    plus, minus = posterior(c), posterior(-c)
    log_odds_error = np.max(np.abs(np.log(plus / minus) - 2 * T * c * x))
    p = posterior(0)
    first = group(p * x) / group(p)
    var1 = group(p) @ (first - p @ x)**2
    var2 = p @ (x - p @ x)**2
    within = p @ (x - first.repeat(64))**2
    delta = 1e-5
    dp = (posterior(delta) - posterior(-delta)) / (2 * delta)
    return dict(programs=len(p), max_log_mass_error=float(error),
                max_sign_odds_error=float(log_odds_error),
                variance_identity_error=float(abs(var2 - var1 - within)),
                first_fraction=float(var1 / var2),
                early_probe_slope=float(dp @ early),
                early_probe_prediction=float(T * (p @ ((early - p @ early) * x))),
                first_slope=float(group(dp) @ first), first_prediction=float(T * var1),
                final_slope=float(dp @ x), final_prediction=float(T * var2))


def digit_tables(draws):
    """Same priors as the MLP. Only training rows enter the likelihood."""
    splits = digits()
    a, b = WIDTHS["digits"]
    rng = np.random.default_rng(300)
    blocks = []
    for start in range(0, draws, 16):
        count = min(16, draws - start)
        w1 = rng.normal(size=(count, 64, a)) * np.sqrt(2 / 64)
        w2 = rng.normal(size=(count, a, b)) * np.sqrt(2 / a)
        scores = []
        for x, modes in splits:
            h1 = np.maximum(0, x @ w1)
            h2 = np.maximum(0, h1 @ w2)
            scores.append((feature_solve(h1, modes)[0][:, 0, 1], *feature_solve(h2, modes)))
        blocks.append((*scores[0], *scores[1][:2]))
    return tuple(np.concatenate(q) for q in zip(*blocks))


def integrate(method, draws=DRAWS):
    finite = method == "finite"
    # Independent sets of Gaussian prefixes for prediction and verification.
    if method == "digits":
        early, a, feat_det, test_early, test_a = digit_tables(draws)
    else:
        tables = prior_tables(finite, 100 if method == "tilt" else 200, draws)
        early, a, feat_det, residual, det = tables
    x = a[:, 0, 1]
    rows = []
    for c in CONTRASTS:
        logw = (tilt_log_mass(a, feat_det, c) if method in ("tilt", "digits")
                else direct_log_mass(residual, det, c))
        p = normalize(logw)
        avg = p @ x
        rows.append(dict(method=method, c=c, prefixes=len(p), ess=1 / (p @ p),
                         largest_weight=p.max(), cross1=p @ early, cross2=avg,
                         diag2=p @ (a[:, 0, 0] + a[:, 1, 1]) / 2,
                         control2=p @ a[:, 2, 3], slope=T * (p @ (x - avg)**2),
                         mc_se=0. if finite else np.linalg.norm(p * (x - avg)),
                         test_cross1=p @ test_early if method == "digits" else "",
                         test_cross2=p @ test_a[:, 0, 1] if method == "digits" else ""))
    return rows, exact_checks(*tables) if finite else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--digit-draws", type=int, default=DIGIT_DRAWS)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    rows = []
    methods = ["finite", "tilt", "direct"]
    if args.digit_draws:
        methods.append("digits")
    for method in methods:
        new, checks = integrate(method, args.digit_draws if method == "digits" else args.draws)
        rows.extend(new)
        if checks:
            args.out.mkdir(exist_ok=True, parents=True)
            (args.out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
            print(checks)
        print(method, [(r["c"], round(r["cross2"], 5), round(r["ess"])) for r in new])
    save_csv(args.out / "posterior.csv", rows)


if __name__ == "__main__":
    main()
