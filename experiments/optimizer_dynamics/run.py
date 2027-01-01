"""Prospective checks on ordinary trajectories. No posterior or fitted temperature."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import torch.nn.functional as F

from algebra import (dot, exact_orders, fields, first_order, forward,
                     orthogonal_signal, probe, residual, secant_change, step_terms)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exchange_laws"))
from datasets import load_data

RESULTS = HERE / "results"
TASKS = ("digits_relu", "abalone_relu", "abalone_tanh")
OPTIMIZERS = ("sgd", "momentum", "adam")
STEPS = (0, 1, 3, 7, 15, 31, 63, 127, 191, 255, 383, 511)
BATCH = 128
WIDTH = 32
SEEDS = 8
DTYPE = torch.float64


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def objective(logits, y):
    if logits.shape[2] == 1:
        return 0.5*(logits-y).square().mean((1, 2))
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(0, 1).argmax(1),
                           reduction="none").view(logits.shape[:2]).mean(1)


def get_optimizer(name, w):
    if name == "adam":
        return torch.optim.Adam(w, lr=.003, foreach=False)
    return torch.optim.SGD(w, lr=.03, momentum=.9 if name == "momentum" else 0.,
                           foreach=False)


def norm(x):
    return dot(x, x).sqrt()


def contraction(a, b):
    return sum((p*q).sum((1, 2)) for p, q in zip(a, b))


def forecast(w, opt, activation, batch_x, batch_y):
    h, gate = forward(w, batch_x, activation)
    force = fields(w, h, gate, residual(h[-1], batch_y), activation)
    scales, memory = step_terms(w, opt, force)
    immediate = [d*f for d, f in zip(scales, force)]
    delta = [d*(f+m) for d, f, m in zip(scales, force, memory)]
    return force, scales, immediate, delta


@torch.no_grad()
def predict(w, opt, activation, batch, train, test):
    # Everything up to this return is evaluated at the pre-step parameters.
    forces, scales, immediate, delta = forecast(w, opt, activation, *batch)
    old = [p.clone() for p in w]
    x, y = train
    h, gates = forward(w, x, activation)
    r = residual(h[-1], y)
    n, rank, residual_overlap = orthogonal_signal(h, r)
    normal = fields(w, h, gates, n, activation)
    total = fields(w, h, gates, r, activation)
    normal_step = [d*f for d, f in zip(scales, normal)]
    self_term = contraction(normal, normal_step)
    relative_edit = (contraction(normal_step, normal_step)/contraction(delta, delta)).sqrt()
    visible = contraction(normal_step, total) - self_term
    noise = contraction(normal, immediate) - contraction(normal_step, total)
    history = contraction(normal, delta) - contraction(normal, immediate)
    metrics = dict(train_loss=objective(h[-1], y), rank=rank, residual_overlap=residual_overlap,
                   normal_share=dot(n, n)/dot(r, r), self_term=self_term, relative_edit=relative_edit,
                   visible=visible,
                   noise=noise, history=history, predicted=contraction(normal, delta),
                   no_history=contraction(normal, immediate),
                   head_force=normal[-1].abs().amax((1, 2)),
                   all_predicted=contraction(total, delta))
    for i, (p, d) in enumerate(zip(normal, delta), 1):
        metrics[f"layer{i}"] = (p*d).sum((1, 2))
    xx, yy = test
    states, gates = forward(w, xx, activation)
    dh = first_order(w, states, gates, delta, activation)
    simple = first_order(w, states, gates, immediate, activation)
    transported = secant_change(w, states, delta, activation)
    pieces = exact_orders(old, delta, xx, activation, states[-1])
    pred = {}
    for i in range(1, len(w)):
        for degree in (1, 2):
            value, change = probe(states[i], yy, degree, dh[i])
            pred[i, degree] = value, change
    return (old, delta, normal_step, h[-1], n, metrics, states[-1], dh[-1], simple[-1],
            pred, transported[-1], pieces)


@torch.no_grad()
def score(w, activation, train, test, before):
    old, delta, normal_step, original, n, metrics, start, df, basic, pred, finite, pieces = before
    metrics["step_error"] = torch.stack([(p+d-q).abs().amax((1, 2))
                                         for p, d, q in zip(old, delta, w)]).amax(0)
    x, y = train
    final = forward(w, x, activation)[0][-1]
    metrics["actual"] = dot(n, final-original)
    metrics["loss_drop"] = metrics["train_loss"] - objective(final, y)
    # Controlled edit of the already proposed displacement. The scale,
    # history and batch-minus-population discrepancy are held fixed.
    removed = [p-d for p, d in zip(w, normal_step)]
    edited = forward(removed, x, activation)[0][-1]
    metrics["removal_effect"] = dot(n, final-edited)
    # Diagnostic local-limit check. Reduce both displacements by the same factor.
    scale = 1e-4
    small = [p + scale*d for p, d in zip(old, delta)]
    small_removed = [p - scale*d for p, d in zip(small, normal_step)]
    diff = forward(small, x, activation)[0][-1] - forward(small_removed, x, activation)[0][-1]
    metrics["local_effect"] = dot(n, diff)/scale
    xx, yy = test
    post = forward(w, xx, activation)[0]
    change = post[-1]-start
    metrics.update(output_norm=norm(change), linear_error=norm(change-df),
                   secant_error=norm(change-finite),
                   no_history_error=norm(change-basic),
                   single_error=norm(change-pieces[0]),
                   pair_error=norm(change-pieces[0]-pieces[1]),
                   exact_error=norm(change-sum(pieces)))
    for order, piece in enumerate(pieces, 1):
        metrics[f"order{order}"] = norm(piece)
    for (i, k), (value, slope) in pred.items():
        updated, _ = probe(post[i], yy, k)
        metrics[f"access{i}_{k}"] = value
        metrics[f"pred{i}_{k}"] = slope
        metrics[f"actual{i}_{k}"] = updated-value
    return metrics


def initial(inputs, outputs, activation, runs, device):
    dims = (inputs, WIDTH, WIDTH, WIDTH, outputs)
    w = []
    for j, (a, b) in enumerate(zip(dims, dims[1:])):
        var = (1. if activation == "tanh" or j == 3 else 2.)/a
        if activation == "residual" and 0 < j < 3:
            var = .5/a
        w.append((torch.randn(runs, b, a+1, device=device, dtype=DTYPE)*var**.5).requires_grad_())
    return w


def tables(task, runs, device):
    dataset, activation = task.split("_")
    data, sd = load_data(dataset)
    def split(x, y):
        xx = torch.as_tensor(x, device=device, dtype=DTYPE)
        yy = torch.as_tensor(y, device=device)
        yy = F.one_hot(yy, 10).to(DTYPE) if dataset == "digits" else yy[:, None]
        return xx[None].expand(runs, -1, -1), yy[None].expand(runs, -1, -1)
    return [split(x, y) for x, y in data], sd


def cohort(task, name, device, runs, steps):
    dataset, activation = task.split("_")
    torch.manual_seed(19490 + TASKS.index(task))
    (train, test), sd = tables(task, runs, device)
    x, y = train
    idx = torch.arange(runs, device=device)[:, None]
    w = initial(x.shape[-1], y.shape[-1], activation, runs, device)
    optimizer = get_optimizer(name, w)
    logs = []
    step = 0
    # IID batches of distinct rows within a step. All three optimizers use the
    # same initialization and batch schedule for a given task and seed.
    for step in range(max(steps)+1):
        order = torch.rand(runs, x.shape[1], device=device, dtype=DTYPE).topk(BATCH, dim=1).indices
        batch = x[idx, order], y[idx, order]
        optimizer.zero_grad(set_to_none=True)
        if step in steps:
            before = predict(w, optimizer, activation, batch, train, test)
        f = forward(w, batch[0], activation)[0][-1]
        objective(f, batch[1]).sum().backward()
        optimizer.step()
        if step in steps:
            metrics = score(w, activation, train, test, before)
            a = torch.stack(list(metrics.values()), dim=1).cpu().numpy()
            if not np.isfinite(a).all():
                raise ArithmeticError(f"Nonfinite result in {task} {name} at step {step}")
            for seed, row in enumerate(a):
                logs.append(dict(task=task, optimizer=name, seed=seed, step=step,
                                 **dict(zip(metrics, row))))
    with torch.no_grad():
        f = forward(w, test[0], activation)[0][-1]
        val = ((f.argmax(2) == test[1].argmax(2)).double().mean(1)
               if dataset == "digits" else (2*objective(f, test[1])).sqrt() * sd)
        for row in logs:
            row["final_test"] = val[row["seed"]].item()
    return logs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--runs", type=int, default=SEEDS)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--only", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    steps = (0, 1, 7) if args.short else STEPS
    for task in args.only:
        for name in OPTIMIZERS:
            start = time.perf_counter()
            logs = cohort(task, name, args.device, args.runs, steps)
            save(args.out / f"{task}_{name}.csv", logs)
            print(task, name, "test", round(np.mean([r["final_test"] for r in logs]), 4),
                  "max step error", max(r["step_error"] for r in logs),
                  "seconds", round(time.perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    main()
