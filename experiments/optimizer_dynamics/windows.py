"""Forecast the next training window without seeing its batches.

Hold the force table at the current program. Evolve only optimizer memory.
SGD and heavy-ball means are analytic. Adam samples independent batch paths
on that table, using a separate random generator. No network is trained on
those paths. Test-set probes never affect the training stream.
"""
import argparse
from pathlib import Path
import time

from run import (BATCH, DTYPE, HERE, OPTIMIZERS, SEEDS, TASKS, contraction,
                 get_optimizer, initial, objective, save, tables)
from algebra import (dot, fields, first_order, forward, orthogonal_signal,
                     probe, residual)
import numpy as np
import torch

SETTINGS = TASKS + ("digits_residual",)
HORIZONS = (1, 8, 32)
PATHS = 32
WINDOWS = 16


def momentum_mean(forces, buffers, lr, mu, horizon):
    """Expected displacement at frozen weights, signed previous velocities."""
    a = sum(mu**s for s in range(1, horizon+1))
    return [lr*(a*v + (horizon-a)/(1-mu)*f) for f, v in zip(forces, buffers)]


def adam_mean(w, opt, h, gates, r, act, generator, paths, horizons):
    group, = opt.param_groups
    lr, eps = group["lr"], group["eps"]
    b1, b2 = group["betas"]
    p, v = [], []
    for weight in w:
        state = opt.state.get(weight, {})
        step = int(state["step"].item()) if state else 0
        p.append(-state.get("exp_avg", torch.zeros_like(weight)))
        v.append(state.get("exp_avg_sq", torch.zeros_like(weight)))
    # Out-of-place updates keep PyTorch's live optimizer state untouched.
    totals = [torch.zeros_like(x) for x in w]
    forecasts = {}
    runs, count = r.shape[:2]
    idx = torch.arange(runs, device=r.device)[None, :, None]
    for s in range(1, max(horizons)+1):
        k = step+s
        order = torch.rand(paths, runs, count, generator=generator, device=r.device,
                           dtype=DTYPE).topk(BATCH, dim=2).indices
        pick = lambda x: x[idx, order]
        batch = fields(w, list(map(pick, h[:-1])), list(map(pick, gates)),
                       pick(r), act)
        for j, f in enumerate(batch):
            p[j] = b1*p[j] + (1-b1)*f
            v[j] = b2*v[j] + (1-b2)*f.square()
            den = (v[j]/(1-b2**k)).sqrt() + eps
            totals[j] = totals[j] + lr/(1-b1**k)*(p[j]/den).mean(0)
        if s in horizons:
            forecasts[s] = totals.copy()
    return forecasts


def probes(h, y, dh=None):
    values, slopes = {}, {}
    for i in range(1, len(h)-1):
        for k in (1, 2):
            values[f"{i}_{k}"], slopes[f"{i}_{k}"] = probe(
                h[i], y, k, None if dh is None else dh[i])
    return values, slopes


@torch.no_grad()
def forecast_window(w, opt, activation, train, test, rng, paths):
    x, y = train
    h, g = forward(w, x, activation)
    r = residual(h[-1], y)
    n = orthogonal_signal(h, r)[0]
    u = fields(w, h, g, n, activation)
    force = fields(w, h, g, r, activation)
    group, = opt.param_groups
    lr = group["lr"]
    if isinstance(opt, torch.optim.Adam):
        displacements = adam_mean(w, opt, h, g, r, activation, rng, paths, HORIZONS)
    else:
        prev = [-opt.state.get(p, {}).get("momentum_buffer", torch.zeros_like(p)) for p in w]
        displacements = {s: momentum_mean(force, prev, lr, group["momentum"], s)
                         for s in HORIZONS}
    # Direction-only control that discards memory and coordinate scaling.
    displacements[0] = [lr*f for f in force]
    t, gates = forward(w, test[0], activation)
    predicted = {}
    for s, d in displacements.items():
        dh = first_order(w, t, gates, d, activation)
        values, slopes = probes(t, test[1], dh)
        predicted[s] = dict(normal=contraction(u, d), **slopes)
    return h[-1], n, values, predicted


@torch.no_grad()
def score_window(w, act, train, test, before, s):
    f, n, start, pred = before
    end_train = forward(w, train[0], act)[0][-1]
    t = forward(w, test[0], act)[0]
    end = probes(t, test[1])[0]
    actual = dict(normal=dot(n, end_train-f), **{k: end[k]-v for k, v in start.items()})
    return {**{"old"+k: v for k, v in start.items()},
            **{"pred"+k: v for k, v in pred[s].items()},
            **{"gradient"+k: v for k, v in pred[0].items()},
            **{"actual"+k: v for k, v in actual.items()}}


def cohort(task, name, device, runs, windows, paths):
    dataset, act = task.split("_")
    torch.manual_seed(32701 + SETTINGS.index(task))
    rng = torch.Generator(device=device).manual_seed(89210 + SETTINGS.index(task))
    (train, test), sd = tables(task, runs, device)
    x, y = train
    idx = torch.arange(runs, device=device)[:, None]
    w = initial(x.shape[-1], y.shape[-1], act, runs, device)
    opt = get_optimizer(name, w)
    rows = []
    for window in range(windows):
        before = forecast_window(w, opt, act, train, test, rng, paths)
        for s in range(1, max(HORIZONS)+1):
            order = torch.rand(runs, x.shape[1], device=device,
                               dtype=DTYPE).topk(BATCH, dim=1).indices
            opt.zero_grad(set_to_none=True)
            f = forward(w, x[idx, order], act)[0][-1]
            objective(f, y[idx, order]).sum().backward()
            opt.step()
            if s in HORIZONS:
                metrics = score_window(w, act, train, test, before, s)
                a = torch.stack(list(metrics.values()), dim=1).cpu().numpy()
                if not np.isfinite(a).all():
                    raise ArithmeticError(f"Nonfinite in {task} {name} window {window}")
                for seed, row in enumerate(a):
                    rows.append(dict(task=task, optimizer=name, seed=seed,
                                     step=window*max(HORIZONS), horizon=s, **dict(zip(metrics, row))))
    with torch.no_grad():
        f = forward(w, test[0], act)[0][-1]
        val = ((f.argmax(2) == test[1].argmax(2)).double().mean(1)
               if dataset == "digits" else (2*objective(f, test[1])).sqrt() * sd)
        for row in rows:
            row["final_test"] = val[row["seed"]].item()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=HERE / "windows")
    parser.add_argument("--runs", type=int, default=SEEDS)
    parser.add_argument("--windows", type=int, default=WINDOWS)
    parser.add_argument("--paths", type=int, default=PATHS)
    parser.add_argument("--only", nargs="+", choices=SETTINGS, default=SETTINGS)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    for task in args.only:
        for name in OPTIMIZERS:
            start = time.perf_counter()
            rows = cohort(task, name, args.device, args.runs, args.windows, args.paths)
            save(args.out / f"{task}_{name}.csv", rows)
            print(task, name, "test", round(np.mean([r["final_test"] for r in rows]),4),
                  "seconds", round(time.perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    main()
