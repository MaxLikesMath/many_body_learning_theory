"""Standard models trained in parallel. Axis zero indexes independent nets."""
import math

import torch
import torch.nn.functional as F

# Data, architecture, optimizer. Within each cohort all pairs share one task.
COHORTS = {
    "digits_relu": ("digits", "relu", "adam"),
    "digits_sgd": ("digits", "relu", "sgd"),
    "digits_conv": ("digits", "conv", "adam"),
    "digits_residual": ("digits", "residual", "adam"),
    "abalone_relu": ("abalone", "relu", "adam"),
    "abalone_tanh": ("abalone", "tanh", "adam"),
}
EPOCHS, BATCH = 20, 128


def specification(task, arch):
    if arch == "conv":
        # Two strided convolutions, 8 and 12 channels, then two dense layers.
        return [(9, 8), (4*8, 12), (4*12, 48), (48, 10)]
    dims = [64, 64, 64, 64, 10] if task == "digits" else [10, 32, 32, 32, 1]
    return list(zip(dims, dims[1:]))


def variance(arch, layer, fan_in):
    return (1. if layer == 3 or arch == "tanh" else 2.) / fan_in


def initialize(task, arch, count, device):
    # The last column of each matrix is its trainable bias.
    return [(torch.randn(count, b, a+1, device=device) * math.sqrt(variance(arch, i, a)))
            .requires_grad_() for i, (a, b) in enumerate(specification(task, arch))]


def inputs(x, arch):
    if arch == "conv":
        # Materialize first-layer patches once for the entire split.
        return F.unfold(x.view(-1, 1, 8, 8), 3, padding=1, stride=2).transpose(1, 2).contiguous()
    return x


def affine(x, w):
    return x @ w[:, :, :-1].transpose(1, 2) + w[:, None, :, -1]


def forward(w, x, arch):
    # Each network gets a minibatch, or the same complete dataset via broadcast.
    if arch == "conv":
        n, m = len(w[0]), x.shape[1]
        a = affine(x.reshape(len(x), -1, 9), w[0]).relu()
        # 4 x 4 x 8 to four non-overlapping 2 x 2 patches.
        patches = a.view(n, m, 2, 2, 2, 2, 8).transpose(3, 4).reshape(n, m*4, 32)
        b = affine(patches, w[1]).relu().reshape(n, m, 48)
        h = affine(b, w[2]).relu()
    else:
        activation = torch.tanh if arch == "tanh" else torch.relu
        a = activation(affine(x, w[0]))
        h = a
        for j in range(1, len(w)-1):
            h = affine(h, w[j])
            if arch == "residual" and j == 2:
                h = h + a
            h = activation(h)
    return affine(h, w[-1])


def losses(out, y):
    if out.shape[-1] == 1:
        return 0.5 * (out[..., 0] - y).square().mean(1)
    y = y.expand(out.shape[:2])
    return -out.log_softmax(-1).gather(-1, y[..., None]).squeeze(-1).mean(1)


def train(w, x, y, arch, opt, epochs=EPOCHS):
    optimizer = (torch.optim.Adam(w, lr=.003) if opt == "adam"
                 else torch.optim.SGD(w, lr=.04, momentum=.9))
    for _ in range(epochs):
        order = torch.rand(len(w[0]), len(x), device=x.device).argsort(dim=1)
        for idx in order.split(BATCH, dim=1):
            optimizer.zero_grad(set_to_none=True)
            loss = losses(forward(w, x[idx], arch), y[idx])
            loss.sum().backward()  # a separate mean-loss gradient for every net
            optimizer.step()
    return [p.detach().double() for p in w]


def balance(w, arch):
    """Per network, average D, D² and 2(U+V) over units in each hidden layer."""
    if arch == "tanh":
        return None
    results = []
    for i in range(3):
        if arch == "residual" and i != 1:
            continue  # the skip bypasses isolated rescaling of these channels
        incoming, outgoing = w[i], w[i+1]
        b, d, m = incoming.shape
        u = incoming.square().sum(2) / variance(arch, i, m - 1)
        # Output coordinate, spatial position, input channel. Count each
        # distinct convolution parameter once. Outgoing biases are excluded.
        down = outgoing[:, :, :-1].reshape(b, -1, d)
        v = down.square().sum(1) / variance(arch, i+1, outgoing.shape[2]-1)
        diff = u - v - (m - down.shape[1])
        results.append(torch.stack([diff, diff.square(), 2 * (u + v)], dim=-1).mean(1))
    return torch.stack(results, dim=1)
