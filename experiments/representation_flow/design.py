"""Fixed tasks, datasets and measurements for the representation experiments."""
from __future__ import annotations

import csv
import hashlib
import io
import itertools
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CONTRASTS = (-0.8, -0.35, 0.0, 0.35, 0.8)
T = 32.0                     # inverse temperature times sample count
GAMMA = 0.05                 # 1 / (T * reader variance multiplier)
N_SEEDS = 12
WIDTHS = {"spins": (32, 32), "digits": (96, 48)}
DIGITS_URL = ("https://archive.ics.uci.edu/static/public/80/"
              "optical+recognition+of+handwritten+digits.zip")
CHECKSUMS = {
    "optdigits.tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "optdigits.tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
}


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def spins(d):
    return np.array(list(itertools.product((-1., 1.), repeat=d)))


def walsh():
    x = spins(4)
    # The first two columns are the target modes. The other two form a control.
    return x, np.column_stack([x[:, i] * x[:, j] for i, j in
                              [(0, 1), (2, 3), (0, 2), (1, 2)]])


def digits(folder=HERE / "data"):
    """Use balanced subsets of the original writer-disjoint UCI splits."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "optdigits.zip"
    if path.exists():
        blob = path.read_bytes()
    else:
        with urlopen(DIGITS_URL, timeout=60) as response:
            blob = response.read()
    splits = []
    rng = np.random.default_rng(20261231)
    with ZipFile(io.BytesIO(blob)) as archive:
        for (name, digest), count in zip(CHECKSUMS.items(), (350, 165)):
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected contents of {name}")
            raw = np.loadtxt(io.BytesIO(data), delimiter=",")
            ix = np.concatenate([rng.choice(np.flatnonzero(raw[:, -1] == k),
                                            count, replace=False) for k in range(8)])
            images = raw[ix, :-1]
            labels = raw[ix, -1].astype(int)
            bits = 1.0 - 2 * ((labels[:, None] >> np.arange(3)) & 1)
            u, v, w = bits.T
            splits.append((images, np.column_stack((u, v, w, u * w))))
    if not path.exists():
        path.write_bytes(blob)
    mean = splits[0][0].mean(axis=0)
    scale = (splits[0][0] - mean).std()
    return [((x - mean) / scale, modes) for x, modes in splits]


def coupling(c):
    """Rows have unit norm and inner product c."""
    return np.array([[1., 0.], [c, np.sqrt(1. - c*c)]])


def axes(c):
    """Columns give the winning and losing singular directions on each side."""
    if c == 0.0:
        raise ValueError("Equal singular values do not determine a winning axis")
    sign = np.sign(c)
    left = np.array([[1., 1.], [sign, -sign]]) / np.sqrt(2)
    right = coupling(c).T @ left / np.sqrt([1 + abs(c), 1 - abs(c)])
    return left, right


def access(h, modes, gamma=GAMMA):
    """Matrix of soft accessibilities via a feature-space solve."""
    n, width = h.shape
    cross = h.T @ modes / n
    return cross.T @ np.linalg.solve(h.T @ h / n + width * gamma * np.eye(width), cross)


def coverage(h, modes):
    """Matrix of projections on the linear span, with no regularization."""
    basis, s, _ = np.linalg.svd(h, full_matrices=False)
    coords = basis[:, s > 1e-10 * s.max()].T @ modes / np.sqrt(len(modes))
    return coords.T @ coords
