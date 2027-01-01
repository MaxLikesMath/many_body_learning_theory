"""Measure exchange laws on ordinary training runs and an exact Gaussian posterior."""
import argparse
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from datasets import RESULTS, load_data
from networks import COHORTS, balance, forward, initialize, inputs, losses, train

PAIRS, REPEATS = 64, 24
SEED = 20261231


def exchanged(weights, model, masks, locations=None):
    """Swap selected atoms between adjacent partners (0,1), (2,3), ..."""
    result = []
    for j, w in enumerate(weights):
        flip = (masks >> j) & 1
        if locations is None:
            result.append(w[model ^ flip])
        else:
            z = w[model]
            p = locations[:, j]
            row = torch.arange(len(model), device=w.device)
            z.flatten(1)[row, p] = w.flatten(1)[model ^ flip, p]
            result.append(z)
    return result


def measure(weights, arch, x, y, locations=None):
    """Use identical batching for each original and every crossed pair."""
    pairs = len(weights[0]) // 2
    masks = 8 if locations is None else 16
    repeats = 1 if locations is None else locations.shape[1]
    group = max(1, (64 if arch == "conv" else 256) // (2*masks))
    values = []
    pair = torch.arange(pairs, device=x.device).repeat_interleave(repeats)
    flips = torch.arange(masks, device=x.device).repeat_interleave(2)
    for i in range(0, len(pair), group):
        sub = pair[i:i+group]
        model = 2 * sub.repeat_interleave(2*masks) + torch.arange(2, device=x.device).repeat(masks*len(sub))
        loc = None if locations is None else locations.reshape(-1, 4)[i:i+group].repeat_interleave(2*masks, 0)
        w = exchanged(weights, model, flips.repeat(len(sub)), loc)
        e = losses(forward(w, x[None], arch), y).view(len(sub), masks, 2).sum(-1)
        values.append(e[:, 1:] - e[:, :1])
    return torch.cat(values).view(pairs, repeats, masks-1)


def run_cohort(key, device, pairs, repeats, out, seed_offset=0):
    task, arch, opt = COHORTS[key]
    seed = SEED + seed_offset + 100 * list(COHORTS).index(key)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    data, sd = load_data(task)
    splits = [(inputs(torch.tensor(x, device=device), arch), torch.tensor(y, device=device))
              for x, y in data]
    x, y = splits[0]
    start = time.perf_counter()
    w = initialize(task, arch, pairs * 2, device)
    prior = balance([z.detach().double() for z in w], arch)
    w = train(w, x.float(), y if task == "digits" else y.float(), arch, opt)
    print(key, "trained", round(time.perf_counter()-start, 1), "s", flush=True)
    # A local mask selects one scalar connection per layer, excluding biases.
    # Resample independently of the observed model, with replacement.
    indices = []
    for layer in w:
        n, a, b = layer.shape
        loc = rng.integers(a*(b-1), size=(pairs, repeats))
        indices.append(loc + loc//(b-1))
    locations = torch.as_tensor(np.stack(indices, -1), device=device, dtype=torch.long)
    result = {"locations": locations}
    with torch.no_grad():
        for (xx, yy), split in zip(splits, ("train", "test")):
            pred = forward(w, xx[None], arch)
            cost = losses(pred, yy)
            result[split + "_loss"] = cost
            result[split + "_metric"] = ((pred.argmax(-1) == yy).double().mean(1)
                                        if task == "digits" else (2*cost).sqrt() * sd)
        if prior is not None:
            result.update(initial=prior, trained=balance(w, arch))
        result["full"] = measure(w, arch, x, y)[:, 0]
        result["local"] = measure(w, arch, x, y, locations)
    arrays = {k: v.cpu().numpy() for k, v in result.items()}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ArithmeticError(key)
    np.savez_compressed(out / f"{key}.npz", **arrays)
    print(key, "test", arrays["test_metric"].mean(), "seconds", round(time.perf_counter()-start, 1), flush=True)


def gaussian(out):
    """Closed form Bayesian linear regression on the same real regression data."""
    ((x, y), (test, yt)), sd = load_data("abalone")
    x = np.column_stack((x, np.ones(len(x))))
    test = np.column_stack((test, np.ones(len(test))))
    t = float(len(x))
    gram = x.T @ x
    # All predictors are centered. Preserve the exact separation of the
    # intercept so roundoff cannot turn ties into positive/negative votes.
    gram[-1, :-1] = gram[:-1, -1] = 0.
    precision = gram + np.eye(x.shape[1])
    mean = np.linalg.solve(precision, x.T @ y)
    rng = np.random.default_rng(SEED - 1)
    beta = mean + np.linalg.solve(np.linalg.cholesky(precision).T,
                                 rng.normal(size=(len(mean), 16384))).T
    # Evaluate all per-model mean losses via the empirical quadratic form.
    def risk(z):
        return (np.sum((z @ gram) * z, axis=-1) - 2*(z @ (x.T @ y)) + y @ y)/(2*t)

    pairs = len(beta)//2
    def costs(groups, n_masks):
        masks = np.arange(n_masks)[None, :, None]
        flip = ((masks >> groups[:, None]) & 1).astype(bool)
        diff = beta[::2, None] - beta[1::2, None]
        # The two matched losses cancel all terms except mixed products.
        delta = -np.sum(((flip * diff) @ gram) * (~flip * diff), axis=-1) / t
        return delta[:, 1:]
    partitions = np.array_split(np.arange(len(mean)), 4)
    groups = np.repeat(np.arange(4), list(map(len, partitions)))
    local = np.full((pairs, len(mean)), 4)
    for j, g in enumerate(partitions):
        local[np.arange(pairs), rng.choice(g, size=pairs)] = j
    full = costs(groups[None], 8)
    single = costs(local, 16)[:, None]
    # The mean cost at any split can be computed directly for a Gaussian.
    cov = np.linalg.inv(precision)
    theory = []
    for mask in range(1, 8):
        cross = ((mask >> groups) & 1).astype(bool)
        theory.append(-2 * (precision * cov)[np.ix_(cross, ~cross)].sum() / t)
    test_error = np.concatenate([np.mean((part @ test.T - yt)**2, 1)**.5
                                 for part in np.array_split(beta, 32)]) * sd
    np.savez_compressed(out / "gaussian.npz", full=full, local=single, t=t,
                        expected=theory, test_metric=test_error, train_loss=risk(beta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pairs", type=int, default=PAIRS)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--replicate", action="store_true",
                        help="Use fresh networks for the fixed large-gap check.")
    parser.add_argument("--only", nargs="+", choices=[*COHORTS, "gaussian"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    target = args.out / "replication" if args.replicate else args.out
    target.mkdir(exist_ok=True, parents=True)
    for name in args.only or (list(COHORTS) if args.replicate else ["gaussian", *COHORTS]):
        if name == "gaussian":
            gaussian(target)
        else:
            run_cohort(name, args.device, args.pairs, args.repeats, target,
                       10000 if args.replicate else 0)


if __name__ == "__main__":
    main()
