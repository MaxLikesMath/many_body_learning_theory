"""Paired, fixed-budget Adam runs. No probes or test labels enter training."""
from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn

from design import (CONTRASTS, GAMMA, N_SEEDS, RESULTS, T, WIDTHS, access, axes,
                    coupling, coverage, digits, save_csv, walsh)

STEPS = {"spins": 400, "digits": 400, "pair": 500}
LR = 0.01


class MLP(nn.Module):
    def __init__(self, inputs, widths, outputs):
        super().__init__()
        a, b = widths
        self.layers = nn.ModuleList([nn.Linear(inputs, a, bias=False),
                                     nn.Linear(a, b, bias=False),
                                     nn.Linear(b, outputs, bias=False)])
        for layer in self.layers[:2]:
            nn.init.normal_(layer.weight, std=math.sqrt(2 / layer.in_features))
        nn.init.normal_(self.layers[2].weight, std=1 / math.sqrt(b * T * GAMMA))

    def states(self, x):
        h1 = self.layers[0](x).relu()
        h2 = self.layers[1](h1).relu()
        return h1, h2, self.layers[2](h2)

    def forward(self, x):
        return self.states(x)[-1]


def pair_loss(left, right, modes, targets):
    """Mean squared loss over the entire Cartesian product, without n² rows.

    Both targets and predictions factor. 'targets' is modes @ coupling(c).
    """
    n = len(left)
    pred_sq = ((left.T @ left / n) * (right.T @ right / n)).sum()
    cross = ((left.T @ targets / n) * (right.T @ modes / n)).sum()
    truth_sq = ((targets.T @ targets / n) * (modes.T @ modes / n)).sum()
    return truth_sq + pred_sq - 2 * cross


def direct_metrics(model, x, modes, c):
    h1, h2, pred = [v.cpu().double().numpy() for v in model.states(x)]
    out = dict(mse=float(np.square(pred - modes[:, :2] @ coupling(c)).sum() / len(x)))
    for depth, h in enumerate((h1, h2), 1):
        a = access(h, modes)
        p = coverage(h, modes)
        out.update({f"cross{depth}": a[0, 1], f"control{depth}": a[2, 3],
                    f"diag{depth}": (a[0, 0] + a[1, 1]) / 2,
                    f"hard{depth}": (p[0, 0] + p[1, 1]) / 2,
                    f"hard_cross{depth}": p[0, 1]})
    return out


def branch_metrics(left, right, modes, c):
    """Intervene on a whole mode across rows. Keep the other tower fixed."""
    modes = modes[:, :2]
    targets = modes @ coupling(c)
    base = pair_loss(left, right, modes, targets)
    out = dict(mse=base, floor=1 - abs(c) if left.shape[1] == 1 else 0.)
    for name, h in (("left", left), ("right", right)):
        p = coverage(h, modes)
        out[name + "_cross"] = p[0, 1]
        out[name + "_coverage"] = np.trace(p)
        out[name + "_u_fraction"] = p[0, 0] / np.trace(p) if np.trace(p) else np.nan
        for i, label in enumerate(("win", "lose")):
            out[name + "_" + label] = np.nan
            out[name + "_ablate_" + label] = np.nan
            if c == 0:
                continue
            axis = axes(c)[int(name == "right")][:, i]
            out[name + "_" + label] = axis @ p @ axis
            factor = modes @ axis
            removed = h - np.outer(factor, factor @ h / len(h))
            ablated = (removed, right) if name == "left" else (left, removed)
            out[name + "_ablate_" + label] = pair_loss(*ablated, modes, targets) - base
    return out


def fit(kind, seed, c, splits, device, rank=0, steps=None):
    torch.manual_seed(seed)
    data_name = "digits" if rank else kind
    dataset = {key: (torch.as_tensor(x, dtype=torch.float32, device=device), modes)
               for key, (x, modes) in splits.items()}
    x, modes = dataset["train"]
    truth = torch.as_tensor(modes[:, :2] @ coupling(c), dtype=x.dtype, device=device)
    modes_t = torch.as_tensor(modes[:, :2], dtype=x.dtype, device=device)
    models = nn.ModuleList([MLP(x.shape[1], WIDTHS[data_name], rank or 2)
                            for _ in range(2 if rank else 1)]).to(device)
    optimizer = torch.optim.Adam(models.parameters(), lr=LR)
    steps = STEPS[kind] if steps is None else steps
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        if rank:
            loss = pair_loss(models[0](x), models[1](x), modes_t, truth)
        else:
            loss = (models[0](x) - truth).square().sum(1).mean()
        loss.backward()
        optimizer.step()
    rows = []
    with torch.no_grad():
        for split, (x, modes) in dataset.items():
            if rank:
                left, right = [m(x).cpu().double().numpy() for m in models]
                metrics = branch_metrics(left, right, modes, c)
            else:
                metrics = direct_metrics(models[0], x, modes, c)
            if not np.isfinite(metrics["mse"]):
                raise ArithmeticError(f"Non-finite fit for {kind}, {seed}, {c}, {rank}")
            rows.append(dict(kind=kind, rank=rank, seed=seed, c=c, split=split,
                             steps=steps, device=device, **metrics))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--only", choices=["spins", "digits", "pair"])
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for kind in ([args.only] if args.only else ["spins", "digits", "pair"]):
        splits = ({"train": walsh()} if kind == "spins"
                  else dict(zip(("train", "test"), digits())))
        start = time.perf_counter()
        rows = []
        for seed in range(args.seeds):
            for rank in ([1, 2] if kind == "pair" else [0]):
                for c in CONTRASTS:
                    rows.extend(fit(kind, seed, c, splits, args.device, rank))
            print(f"{kind}, seed {seed}, elapsed {time.perf_counter()-start:.1f}s", flush=True)
        save_csv(args.out / f"{kind}.csv", rows)


if __name__ == "__main__":
    main()
