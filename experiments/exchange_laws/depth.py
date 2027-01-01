"""Check an exploratory observation on new depths, separately from the laws."""
import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from datasets import RESULTS, load_data
from networks import forward, losses, train
from run import SEED, exchanged
from summarize import se, write

TASKS = [("digits", "relu"), ("abalone", "relu"), ("abalone", "tanh")]


def probe(task, arch, depth, device, pairs=48, repeats=24):
    seed = SEED + 20000 + 100 * TASKS.index((task, arch)) + depth
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data, sd = load_data(task)
    (x, y), (test, target) = [(torch.tensor(a, device=device), torch.tensor(b, device=device))
                              for a, b in data]
    dims = [x.shape[1]] + [64 if task == "digits" else 32]*(depth-1) + [10 if task == "digits" else 1]
    w, sites = [], []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        scale = math.sqrt((1 if arch == "tanh" or i == depth-1 else 2) / a)
        w.append((torch.randn(2*pairs, b, a+1, device=device)*scale).requires_grad_())
        loc = rng.integers(a*b, size=(pairs, repeats))
        sites.append(loc + loc//a)
    w = train(w, x.float(), y.float() if task == "abalone" else y, arch, "adam")
    sites = torch.as_tensor(np.stack(sites, -1), device=device, dtype=torch.long)
    pred = forward(w, test[None], arch)
    metric = ((pred.argmax(2) == target).double().mean(1) if task == "digits" else
              (2*losses(pred, target)).sqrt()*sd)
    # Same member on both sides of every exchange, with the baseline in slot zero.
    masks = torch.tensor([0]+[1 << i for i in range(depth)], device=device).repeat_interleave(2)
    costs = []
    batch = 256 // len(masks)
    for sub in torch.arange(pairs*repeats, device=device).split(batch):
        model = 2 * (sub//repeats).repeat_interleave(len(masks))
        model += torch.arange(len(model), device=device) % 2
        positions = sites.reshape(-1, depth)[sub].repeat_interleave(len(masks), 0)
        changed = exchanged(w, model, masks.repeat(len(sub)), positions)
        e = losses(forward(changed, x[None], arch), y).view(len(sub), depth+1, 2).sum(-1)
        costs.append(e[:, 1:]-e[:, :1])
    return torch.cat(costs).view(pairs, repeats, depth).cpu().numpy(), metric.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    folder = args.out / "depth"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for task, arch in TASKS:
        for depth in (3, 5, 7):
            path = folder / f"{task}_{arch}_{depth}.npz"
            if not args.summarize_only:
                gaps, metric = probe(task, arch, depth, args.device)
                np.savez_compressed(path, gaps=gaps, metric=metric)
            with np.load(path) as z:
                means = np.sign(z["gaps"]).mean(1)
                quality = z["metric"].mean()
            print(path.stem, quality.round(4), means.mean(0).round(3), flush=True)
            for j, layer in enumerate(means.T):
                diff = layer-means[:, -2]
                rows.append(dict(task=task, arch=arch, depth=depth, layer=j+1,
                                 test=quality, margin=layer.mean(), se=se(layer),
                                 minus_penultimate=diff.mean(), se_difference=se(diff)))
    write(args.out / "depth.csv", rows)


if __name__ == "__main__":
    main()
