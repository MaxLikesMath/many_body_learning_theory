"""Draw the two figures from the summary CSVs, without training."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from datasets import RESULTS

MODELS = ["digits_relu", "digits_sgd", "digits_conv", "digits_residual",
          "abalone_relu", "abalone_tanh"]
NAMES = ["Digits · dense Adam", "Digits · dense SGD", "Digits · CNN",
         "Digits · residual", "Abalone · ReLU", "Abalone · tanh"]
INK, TEAL, AMBER = "#183050", "#007a70", "#c45118"


def rows(folder, stem):
    with (folder / f"{stem}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style(ax, name):
    ax.set_title(name, loc="left", color=INK, fontweight="bold", pad=15, fontsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce5e7")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.spines["bottom"].set_color("#c4cfd7")


def draw(folder):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    cells = {(r["cohort"], int(r["mask"])): float(r["mean_sign"])
             for r in rows(folder, "swaps") if r["kind"] == "local"}
    values = [[cells[name, mask] for mask in [1, 2, 4, 8]] for name in MODELS]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    style(a, "Exchange score for one weight")
    a.grid(False)
    a.imshow(values, aspect="auto", vmin=0, vmax=1, cmap="GnBu")
    for i, row in enumerate(values):
        for j, x in enumerate(row):
            a.text(j, i, f"{x:.2f}", ha="center", va="center",
                   color="white" if x > .63 else INK, fontweight="bold")
    a.set_xticks(range(4), ["Layer 1", "Layer 2", "Layer 3", "Layer 4"])
    a.set_yticks(range(6), NAMES)
    comparison = {r["cohort"]: r for r in rows(folder, "calibration") if r["group"] == "combined"}
    style(b, "Combined exchanges on new pairs")
    b.set_yticks([])
    b.set_ylim(5.5, -.5)
    b.set_xlim(.48, 1)
    b.set_xlabel("Exchange score")
    for i, n in enumerate(MODELS):
        x = float(comparison[n]["observed"])
        y = float(comparison[n]["prediction"])
        b.plot([x, y], [i, i], lw=2, color="#91a7b6")
        b.plot(y, i, "D", color=AMBER, ms=8, label="Predicted" if i == 0 else None)
        b.plot(x, i, "o", color=TEAL, ms=8, label="Observed" if i == 0 else None)
    b.legend(ncol=2, frameon=False, loc="lower right", bbox_to_anchor=(1, -.32))
    fig.subplots_adjust(left=.19, right=.97, wspace=.12, bottom=.24, top=.87)
    fig.savefig(folder / "exchange.png", dpi=170)
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    style(a, "How often did a large exchange help?")
    style(b, "Channel balance after training")
    rep = {r["cohort"]: r for r in rows(folder, "replication")}
    balance = rows(folder, "balance")
    for ax in (a, b):
        ax.set_ylim(5.5, -.5)
    a.set_yticks(range(6), NAMES)
    b.set_yticks([])
    b.set_xscale("log")
    b.set_xticks([.8, 1, 2, 4, 8, 14], ["0.8", "1", "2", "4", "8", "14"])
    b.minorticks_off()
    b.axvline(1, color=AMBER, lw=1.6, linestyle="--")
    b.set_xlabel("Observed / predicted mean squared imbalance")
    a.set_xlabel("Percentage of large exchanges")
    for i, n in enumerate(MODELS):
        stats = rep[n]
        low, high, obs, pred = [100*float(stats[k]) for k in ("lo", "hi", "rate", "prediction")]
        a.plot([low, high], [i, i], color=TEAL, linewidth=2)
        a.plot(pred, i, "D", color=AMBER, label="Predicted" if i == 0 else None)
        a.plot(obs, i, "o", color=TEAL, label="Observed" if i == 0 else None)
        if n == "abalone_tanh":
            b.text(1.45, i, "No rescaling symmetry", va="center", color="#667b89")
        for r in balance:
            if r["cohort"] == n and r["stage"] == "trained":
                offset = (int(r["layer"])-2) * .19
                b.plot(float(r["ratio"]), i+offset, "o", color=TEAL, ms=5)
    a.legend(ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.32))
    a.set_xlim(left=-.5)
    b.set_xlim(.67, 16)
    fig.subplots_adjust(left=.19, right=.98, wspace=.14, bottom=.24, top=.87)
    fig.savefig(folder / "replication.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    draw(parser.parse_args().out)
