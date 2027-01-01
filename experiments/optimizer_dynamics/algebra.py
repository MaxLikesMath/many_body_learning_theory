"""Finite sample tables for the interaction algebra. Axis zero indexes runs.

Each affine matrix has an extra bias column. Signals point downhill, so a
positive contraction with a parameter displacement predicts improvement.
"""
from __future__ import annotations

import math
import torch


def dot(x, y):
    """Sum over feature/output columns and average over the data law."""
    return (x*y).sum((1, 2)) / x.shape[1]


def augmented(a):
    return torch.cat((a, torch.ones_like(a[..., :1])), dim=-1)


def forward(w, x, activation):
    """Save states (input through logits) and one multiplier per nonlinearity."""
    h = [x]
    gates = []
    for i, layer in enumerate(w[:-1]):
        z = augmented(h[-1]) @ layer.mT
        if activation == "residual" and i > 0:
            z = z + h[-1]
        if activation in ("relu", "residual"):
            a = z.relu()
            gates.append((z > 0).to(a.dtype))
        elif activation == "tanh":
            a = z.tanh()
            gates.append(1-a.square())
        else:
            raise ValueError(activation)
        h.append(a)
    h.append(augmented(h[-1]) @ w[-1].mT)
    return h, gates


def residual(f, y):
    return y - (f.softmax(-1) if f.shape[2] > 1 else f)


def fields(w, h, gates, signal, activation=None):
    """Contract a data signal with the product of prefix and suffix modes."""
    ret = []
    for j in reversed(range(len(w))):
        ret.append(signal.mT @ augmented(h[j]) / signal.shape[-2])
        if j:
            prev = signal @ w[j][:, :, :-1]
            if activation == "residual" and j < len(w)-1:
                prev = prev + signal
            signal = prev * gates[j-1]
    return ret[::-1]


def step_terms(w, optimizer, forces):
    """Predict the displacement *before* torch.step, from the signed forces.

    D includes the learning rate. D*history is the old first-moment part.
    The same scale, computed on the actual batch, is used for each contribution.
    """
    group, = optimizer.param_groups
    if any(group.get(k) for k in ("weight_decay", "maximize", "nesterov", "amsgrad", "dampening")):
        raise ValueError("Use the unregularized Adam or SGD settings in run.py")
    lr = group["lr"]
    scales, memory = [], []
    for weight, f in zip(w, forces):
        state = optimizer.state.get(weight, {})
        zero = torch.zeros_like(f)
        if isinstance(optimizer, torch.optim.Adam):
            b1, b2 = group["betas"]
            k = int(state["step"].item()) + 1 if state else 1
            v = b2 * state.get("exp_avg_sq", zero) + (1-b2) * f.square()
            den = (v / (1-b2**k)).sqrt() + group["eps"]
            scales.append(lr*(1-b1) / ((1-b1**k)*den))
            memory.append(-b1 * state.get("exp_avg", zero) / (1-b1))
        elif isinstance(optimizer, torch.optim.SGD):
            scales.append(torch.full_like(f, lr))
            memory.append(-group["momentum"] * state.get("momentum_buffer", zero))
        else:
            raise ValueError("Use the unregularized Adam or SGD settings in run.py")
    return scales, memory


def first_order(w, h, gates, delta, activation=None):
    """Product rule through every cut, with gates evaluated at the old program."""
    dh = [torch.zeros_like(h[0])]
    for layer, (p, dp) in enumerate(zip(w, delta)):
        dz = augmented(h[layer]) @ dp.mT + dh[-1] @ p[:, :, :-1].mT
        if activation == "residual" and 0 < layer < len(gates):
            dz = dz + dh[-1]
        dh.append(dz * gates[layer] if layer < len(gates) else dz)
    return dh


def secant_change(w, h, delta, activation):
    """Check the finite transport identity using endpoint secants.

    This decomposition uses the proposed endpoint. It is not a linear forecast.
    """
    updated = [p+d for p, d in zip(w, delta)]
    post, fallback = forward(updated, h[0], activation)
    gates = []
    for i, (p, q) in enumerate(zip(w[:-1], updated[:-1])):
        old = augmented(h[i]) @ p.mT
        new = augmented(post[i]) @ q.mT
        if activation == "residual" and i > 0:
            old = old + h[i]
            new = new + post[i]
        gate = torch.where(new == old, fallback[i], (post[i+1]-h[i+1])/(new-old))
        gates.append(gate)
    return first_order(updated, h, gates, delta, activation)


def orthogonal_signal(h, r):
    """Remove everything in the span of 1, raw inputs, and all hidden units."""
    table = augmented(torch.cat(h[:-1], dim=2))
    gram = table.mT @ table / table.shape[1]
    val, u = torch.linalg.eigh(gram)
    keep = val > val[:, -1:] * 1e-12
    inv = torch.where(keep, val.reciprocal(), 0.)
    coef = u @ (inv.unsqueeze(-1) * (u.mT @ (table.mT @ r / table.shape[1])))
    normal = r - table @ coef
    err = (table.mT @ normal / table.shape[1]).abs().amax((1, 2))
    return normal, keep.sum(1), err


def exact_orders(w, delta, x, activation, start):
    """Part 1 coefficients. All masks use proposed changes, even the full set."""
    count = len(w)
    tables = [start]
    for mask in range(1, 1 << count):
        moved = [p+d if mask & (1 << i) else p
                 for i, (p, d) in enumerate(zip(w, delta))]
        tables.append(forward(moved, x, activation)[0][-1])
    for j in range(count):
        for mask in range(1 << count):
            if mask & (1 << j):
                tables[mask] = tables[mask] - tables[mask ^ (1 << j)]
    return [sum(v for mask, v in enumerate(tables) if mask.bit_count() == k)
            for k in range(1, count+1)]


def features(a, da, degree):
    """Degree 1 or 2 in the state variables. Centering fits a free intercept."""
    width = a.shape[-1]
    z = a / math.sqrt(width)
    dz = da / math.sqrt(width) if da is not None else None
    if degree == 2:
        i, j = torch.triu_indices(width, width, device=a.device)
        # sqrt(2) counts both ordered products without duplicate columns.
        mult = (1 + (i != j).to(a.dtype)).sqrt()
        pair = z[:, :, i] * z[:, :, j] * mult
        if dz is not None:
            dpair = (dz[:, :, i]*z[:, :, j] + z[:, :, i]*dz[:, :, j]) * mult
            dz = torch.cat((dz, dpair), dim=-1)
        z = torch.cat((z, pair), dim=-1)
    elif degree != 1:
        raise ValueError(degree)
    return z-z.mean(1, keepdim=True), None if dz is None else dz-dz.mean(1, keepdim=True)


def probe(a, y, degree, da=None, ridge=1e-3):
    """Penalized label accessibility and its directional derivative."""
    z, dz = features(a, da, degree)
    target = y-y.mean(1, keepdim=True)
    gram = z.mT @ z / z.shape[1]
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge)
    rhs = z.mT @ target / z.shape[1]
    if gram.device.type == "cpu":
        # Ridge makes this matrix positive definite. Avoid the batched LU
        # pivot failure seen on Windows oneMKL for the 560-column table.
        weight = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
    else:
        weight = torch.linalg.solve(gram, rhs)
    fitted = z @ weight
    base = dot(target, target)
    score = dot(target, fitted) / base
    slope = None if dz is None else 2*dot(target-fitted, dz @ weight)/base
    return score, slope
