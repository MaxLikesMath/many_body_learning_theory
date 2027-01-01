"""Conditional branch experiment on the original Study B checkpoints."""
import argparse
from pathlib import Path
import sys
import time
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "optimizer_dynamics"))
from run import (BATCH, DTYPE, SEEDS, OPTIMIZERS, initial, get_optimizer, tables,
                 objective, contraction, save)
from algebra import (forward, fields, first_order, dot, residual, features,
                     orthogonal_signal)
from windows import SETTINGS, momentum_mean, adam_mean

H = (1, 2, 4, 8, 16, 32, 64, 128, 256)
ORIGINS = (32, 128, 256)
NAMES = ("L1","L2","L3","Q1","Q2","Q3","chi","competition","pair",
         "missing","loss","rank","progress")
RAW = HERE / "raw"
BRANCHES = 32


def configure():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def weights(task, name, device, runs=SEEDS, seed=32701):
    torch.manual_seed(seed + SETTINGS.index(task))
    (train, test), _ = tables(task, runs, device)
    w = initial(train[0].shape[-1], train[1].shape[-1], task.split("_")[1], runs, device)
    return w, get_optimizer(name, w), train, test


def draw(train, runs, generator=None, batch=BATCH):
    x, y = train
    pick = torch.rand(runs, x.shape[1], generator=generator, device=x.device,
                      dtype=DTYPE).topk(batch, dim=1).indices
    return x[0][pick], y[0][pick]


def step(w, opt, act, batch):
    opt.zero_grad(set_to_none=True)
    objective(forward(w, batch[0], act)[0][-1], batch[1]).sum().backward()
    opt.step()


def fork(w, opt, copies):
    """Independent batched replicas. Study B optimizers have no other state."""
    dup = lambda x: x.detach().repeat(copies, 1, 1)
    ww = [dup(p).requires_grad_() for p in w]
    new = type(opt)(ww, **opt.defaults)
    for p, q in zip(w, ww):
        for key, val in opt.state.get(p, {}).items():
            new.state[q][key] = dup(val) if val.ndim else val.clone()
    return ww, new


def expand(table, count):
    return tuple(x[:1].expand(count, -1, -1) for x in table)


def fit(z, y, ridge=1e-3):
    gram = z.mT @ z / z.shape[1]
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge)
    rhs = z.mT @ y / z.shape[1]
    chol = torch.linalg.cholesky(gram)
    return torch.cholesky_solve(rhs, chol)


def readers(h, y, ridge=1e-3):
    yc = y - y.mean(1, keepdim=True)
    base = dot(yc, yc)
    scores = []
    for degree in (1, 2):
        for a in h[1:-1]:
            z, _ = features(a, None, degree)
            scores.append(dot(yc, z @ fit(z, yc, ridge))/base)
    return torch.stack(scores, 1)


def pair_signals(x, y):
    # Fixed data probes. Single coordinate and a product of the next two,
    # coupled through the first output. Indices avoid blank image borders.
    i, j, k = (27, 28, 36) if x.shape[-1] == 64 else (0, 1, 2)
    a = torch.zeros_like(y)
    b = torch.zeros_like(y)
    a[..., 0] = x[..., i]
    b[..., 0] = x[..., j]*x[..., k]
    return a, b


@torch.no_grad()
def observe(w, act, train, test, anchor=None):
    """Progress holds the origin normal fixed. All other fields are recomputed."""
    x, y = expand(train, len(w[0]))
    h, gates = forward(w, x, act)
    r = residual(h[-1], y)
    n = orthogonal_signal(h, r)[0]
    field = lambda a: fields(w, h, gates, a, act)
    u = field(n)
    chi = contraction(u, u)
    comp = contraction(u, field(r-n))
    a, b = pair_signals(x, y)
    pair = contraction(field(a), field(b))
    z = h[-2] - h[-2].mean(1, keepdim=True)
    gram = z.mT @ z
    rank = z.square().sum((1,2)).square()/gram.square().sum((1,2)).clamp_min(1e-30)
    if anchor is None:
        anchor = h[-1], n
    f0, n0 = anchor
    reps = len(x)//len(f0)
    progress = dot(n0.repeat(reps,1,1), h[-1]-f0.repeat(reps,1,1))
    extra = [chi, comp, pair, dot(n,n), objective(h[-1], y), rank, progress]
    xx, yy = expand(test, len(x))
    values = readers(forward(w, xx, act)[0], yy)
    return torch.cat([values, torch.stack(extra, 1)], 1), (h[-1], n)


def evaluate(w, act, train, test, anchor, chunk):
    return torch.cat([observe([p[i:i+chunk] for p in w], act, train, test, anchor)[0]
                      for i in range(0, len(w[0]), chunk)])


def generators(device, task, t, stream=0):
    return torch.Generator(device=device).manual_seed(
        730001 + 10000*stream + 1000*SETTINGS.index(task) + t)


def branches(w, opt, task, t, train, test, paths, horizons, out):
    act = task.split("_")[1]
    runs, device = len(w[0]), w[0].device
    rng = generators(device, task, t)
    start, anchor = observe(w, act, train, test)
    wb, ob = fork(w, opt, paths)
    chunk = runs*min(8, paths)
    horizons = sorted(set(horizons) | {3})
    obs, params, times = [], [], []
    sync(device)
    stamp = time.perf_counter()
    for s in range(1, max(horizons)+1):
        step(wb, ob, act, draw(train, runs*paths, rng))
        if s in horizons:
            sync(device)
            now = time.perf_counter()
            values = evaluate(wb, act, train, test, anchor, chunk)
            obs.append(values.reshape(paths, runs, -1).cpu().numpy())
            # Pair independent endpoints, and compare displacement with origin.
            with torch.no_grad():
                delta = [p.reshape(paths, runs, -1) - q.detach().reshape(1,runs,-1)
                         for p, q in zip(wb,w)]
                gap = [a-a.roll(paths//2,0) for a in delta]
                norms = [sum(a.square().sum(-1) for a in group).sqrt() for group in (delta,gap)]
                params.append(torch.stack(norms,-1).cpu().numpy())
            stamp2 = time.perf_counter()
            times.append((now-stamp,stamp2-now))
            stamp = stamp2
    if not np.isfinite(obs).all():
        raise ArithmeticError(f"nonfinite branches at {task} {t}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, start=start.cpu().numpy(), future=np.stack(obs),
                        params=np.stack(params), seconds=times,
                        horizons=horizons, columns=NAMES)


def replay(task, name, device, origins, visit, runs=SEEDS, seed=32701):
    act = task.split("_")[1]
    w, opt, train, test = weights(task, name, device, runs, seed)
    for t in range(max(origins)+1):
        if t in origins:
            visit(w, opt, task, t, train, test)
        if t < max(origins):
            step(w, opt, act, draw(train, runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=RAW)
    parser.add_argument("--only", nargs="+", choices=SETTINGS, default=SETTINGS)
    parser.add_argument("--optimizers", nargs="+", choices=OPTIMIZERS, default=OPTIMIZERS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    configure()
    if args.smoke and args.out == RAW:
        parser.error("give --out a separate scratch location for --smoke")
    origins, paths, horizons, runs = (([2], 4, [1,2,4], 2) if args.smoke else
                                     (ORIGINS, BRANCHES, H, SEEDS))
    for task in args.only:
        for name in args.optimizers:
            def visit(w, opt, task, t, train, test):
                out = args.out / f"branch_{task}_{name}_{t}.npz"
                if args.resume and out.exists():
                    return
                tic = time.perf_counter()
                branches(w, opt, task, t, train, test, paths, horizons, out)
                print(out.name, round(time.perf_counter()-tic,2), "seconds", flush=True)
            replay(task, name, args.device, origins, visit, runs)


if __name__ == "__main__":
    main()
