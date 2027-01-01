"""Regenerate paired summaries and the two report figures from the run tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from design import CONTRASTS, RESULTS, axes, save_csv

BLUE = "#20578b"
GREEN = "#00766c"
GOLD = "#c25420"
INK = "#192e40"
GRAY = "#e1e7ed"


def load(folder, name):
    return np.genfromtxt(folder / f"{name}.csv", delimiter=",", names=True,
                         dtype=None, encoding="utf-8")


def grid(rows, key):
    """Pair contrasts by seed. A missing or duplicated run is an error."""
    seeds = np.unique(rows["seed"])
    ordered = np.sort(rows, order=["seed", "c"])
    if not (np.array_equal(ordered["seed"], np.repeat(seeds, len(CONTRASTS))) and
            np.array_equal(ordered["c"], np.tile(CONTRASTS, len(seeds)))):
        raise ValueError("Incomplete or duplicate seed/contrast combination")
    return ordered[key].reshape(len(seeds), -1)


def change(table):
    diff = table[:, -1] - table[:, 0]
    rng = np.random.default_rng(17)
    draws = rng.choice(diff, (20000, len(diff))).mean(1)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(seeds=len(diff), mean_delta=diff.mean(), lo=lo, hi=hi,
                increased=int(sum(diff > 0)),
                ordered=int(np.all(np.diff(table, axis=1) > 0, axis=1).sum()))


def angles(rows, side):
    """Recover the angle of a rank-one line modulo a flip of the whole unit."""
    xx = rows[side + "_u_fraction"] * rows[side + "_coverage"]
    xy = rows[side + "_cross"]
    if np.any(rows["rank"] != 1) or np.any(rows[side + "_coverage"] <= 0):
        raise ValueError("Angles require one nonzero projected axis")
    return np.where(xx == 0, 90., np.rad2deg(np.arctan2(xy, xx)))


def summarize(folder, direct, pairs):
    paired, geometry = [], []
    for name, table in direct.items():
        for key in ["cross1", "cross2", "control2", "hard_cross2"]:
            paired.append(dict(dataset=name, metric=key, **change(grid(table, key))))
    save_csv(folder / "changes.csv", paired)
    diagnostics = {}
    for split in ["train", "test"]:
        one = pairs[(pairs["split"] == split) & (pairs["rank"] == 1)]
        tied = one[one["c"] == 0]
        l, r = (angles(tied, side) for side in ("left", "right"))
        cosine_sq = np.cos(np.deg2rad(l[:, None] - r[None, :]))**2
        within = np.diag(cosine_sq)
        diag = dict(tied_cos2=within.mean(),
                    max_tied_gap_deg=np.rad2deg(np.arccos(np.sqrt(np.clip(within, 0, 1)))).max(),
                    min_tied_left_share=tied["left_u_fraction"].min(),
                    max_tied_left_share=tied["left_u_fraction"].max())
        if len(tied) > 1:
            diag["between_seed_cos2"] = cosine_sq[~np.eye(len(tied), dtype=bool)].mean()
        for c in filter(bool, CONTRASTS):
            p = one[one["c"] == c]
            for side, basis in zip(("left", "right"), axes(c)):
                pred = np.rad2deg(np.arctan2(basis[1, 0], basis[0, 0]))
                observed = angles(p, side)
                geometry.append(dict(split=split, c=c, side=side, predicted=pred,
                                     mean=observed.mean(), mean_abs_error=np.abs(observed - pred).mean(),
                                     max_abs_error=np.abs(observed - pred).max(),
                                     win=p[side + "_win"].mean(), lose=p[side + "_lose"].mean()))
        unique = one[one["c"] != 0]
        win = np.minimum(unique["left_win"], unique["right_win"])
        slack = unique["mse"] - unique["floor"] - 2 * np.abs(unique["c"]) * (1 - win)
        if min(slack) < -1e-9 or np.any(tied["mse"] < 2 - within - 1e-9):
            raise ArithmeticError("Spectral bound violated")
        diag.update(min_alignment=win.min(), min_gap_slack=slack.min(),
                    max_angle_error=max(row["max_abs_error"] for row in geometry
                                        if row["split"] == split))
        diagnostics[split] = diag
    save_csv(folder / "angles.csv", geometry)
    (folder / "geometry.json").write_text(json.dumps(diagnostics, indent=2) + "\n")


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRAY)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(length=0, pad=6, labelsize=9)


def plot_response(folder, direct, post):
    fig, panels = plt.subplots(1, 3, figsize=(12, 4.35), sharey=True)
    names = ["All 16 spin inputs", "Digits · train", "Digits · held-out writers"]
    for i, (ax, rows) in enumerate(zip(panels, direct.values())):
        style(ax, names[i])
        ax.axhline(0, color="#9bacbc", lw=1)
        for key, label, color in [("cross2", "Adam · layer 2", BLUE),
                                  ("cross1", "Adam · layer 1", GREEN)]:
            points = grid(rows, key)
            se = points.std(axis=0, ddof=1) / np.sqrt(len(points)) if len(points) > 1 else None
            ax.errorbar(CONTRASTS, points.mean(0), yerr=se, marker="o", markersize=5,
                        capsize=3, linewidth=2, color=color, label=label)
        subset = post[post["method"] == ("tilt" if i == 0 else "digits")]
        ax.plot(subset["c"], subset["test_cross2" if i == 2 else "cross2"], marker="s",
                label="Posterior estimate · layer 2", color=GOLD, linestyle="--", linewidth=2,
                markersize=5)
        ax.set_xticks(CONTRASTS)
        ax.set_xlabel("Task coupling  c", labelpad=8)
        ax.set_ylim(-.145, .17)
    panels[0].set_ylabel("Overlap between patterns", labelpad=8)
    fig.legend(*panels[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(.5, .01), frameon=False)
    fig.subplots_adjust(bottom=.26, top=.88, left=.08, right=.98, wspace=.12)
    fig.savefig(folder / "response.png", dpi=180)
    plt.close(fig)


def plot_branches(folder, pairs):
    test = pairs[pairs["split"] == "test"]
    one = test[test["rank"] == 1]
    fig, panels = plt.subplots(1, 3, figsize=(12, 4.45), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for j, side in enumerate(("left", "right")):
        ax = panels[j]
        style(ax, f"{side.title()} branch · one channel")
        for c in CONTRASTS:
            p = one[one["c"] == c]
            r = np.linspace(-.065, .065, len(p))
            ax.scatter(c + r, angles(p, side), color=BLUE, s=17, alpha=.8,
                       linewidths=0, zorder=3)
            if c:
                axis = axes(c)[j][:, 0]
                y = np.rad2deg(np.arctan2(axis[1], axis[0]))
                ax.plot([c - .12, c + .12], [y, y], color=GOLD, lw=2.5, zorder=1.8)
        ax.set_xticks(CONTRASTS)
        ax.set_xlabel("Task coupling  c", labelpad=8)
        ax.set_yticks([-90, -45, 0, 45, 90], ["−90°", "−45°", "0°", "45°", "90°"])
        ax.set_ylim(-96, 96)
    panels[0].set_ylabel("Direction in the two-pattern plane")
    ax = panels[2]
    style(ax, "Error increase after removal")
    for i, (width, label) in enumerate([(1, "win"), (1, "lose"), (2, "win"), (2, "lose")]):
        for color, strength, offset in [(BLUE, .35, -.18), (GREEN, .8, .18)]:
            p = test[(test["rank"] == width) & (abs(test["c"]) == strength)]
            v = p["left_ablate_" + label].mean()
            ax.bar(i + offset, v, .32, color=color)
            if v > .01:
                ax.text(i + offset, v + .05, f"{v:.2f}", ha="center", fontsize=8)
    ax.text(1, .05, "≈ 0", ha="center", fontsize=9)
    ax.set_xticks(range(4), ["Strong", "Weak", "Strong", "Weak"])
    ax.axvline(1.5, color=GRAY)
    ax.set_ylim(0, 2)
    ax.text(.26, -.17, "1 channel", ha="center", transform=ax.transAxes)
    ax.text(.76, -.17, "2 channels", ha="center", transform=ax.transAxes)
    ax.set_ylabel("Change in squared error")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=GOLD, lw=2.5, label="Predicted direction"),
               Line2D([], [], marker="o", linestyle="", color=BLUE, label="Trained network"),
               Patch(color=BLUE, label="Removal at |c| = 0.35"),
               Patch(color=GREEN, label="Removal at |c| = 0.80")]
    fig.legend(handles=handles, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.5, .01))
    fig.subplots_adjust(bottom=.26, top=.88, left=.073, right=.98, wspace=.32)
    fig.savefig(folder / "branches.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    folder = parser.parse_args().out
    digits = load(folder, "digits")
    direct = {"spins": load(folder, "spins"), "digits_train": digits[digits["split"] == "train"],
              "digits_test": digits[digits["split"] == "test"]}
    pairs = load(folder, "pair")
    summarize(folder, direct, pairs)
    plot_response(folder, direct, load(folder, "posterior"))
    plot_branches(folder, pairs)


if __name__ == "__main__":
    main()
