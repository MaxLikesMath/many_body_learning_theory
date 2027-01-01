"""Regenerate optimizer-dynamics summary tables and the figure from raw CSVs."""
from pathlib import Path
import argparse
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
OPS = ("sgd", "momentum", "adam")
MEASURES = ("linear", "quadratic", "gap")


def load(root):
    files = sorted(p for p in root.glob("*.csv") if p.stem.split("_")[-1] in OPS)
    if not files:
        raise FileNotFoundError(f"No trajectory CSVs in {root}")
    return np.concatenate([np.genfromtxt(p, names=True, dtype=None, encoding="utf-8",
                                         delimiter=",") for p in files])


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def groups(data):
    for name in ("all", *sorted(set(data["task"]))):
        a = data if name == "all" else data[data["task"] == name]
        for opt in ("all", *OPS):
            b = a if opt == "all" else a[a["optimizer"] == opt]
            if len(b):
                yield dict(task=name, optimizer=opt, rows=len(b)), b


def access(t, prefix, kind):
    def get(k):
        return np.stack([t[f"{prefix}{i}_{k}"] for i in (1, 2, 3)], axis=1)
    if kind == "gap":
        return get(2)-get(1)
    return get(1 if kind == "linear" else 2)


def sign(p, y):
    return (np.sign(p) == np.sign(y)).mean()


def top(p, y):
    return (p.argmax(1) == y.argmax(1)).mean()


def relative_l1(p, y):
    return np.abs(p-y).sum()/np.abs(y).sum()


def single(a):
    for meta, t in groups(a):
        # Step 0 has no memory. Only exclude it from memory comparisons.
        b = t[t["step"] > 0]
        flips = b[b["predicted"]*b["no_history"] < 0]
        m = dict(**meta, test=t["final_test"].mean() if meta["task"] != "all" else "",
                 pos=(t["actual"] > 0).mean(), hit=sign(t["predicted"], t["actual"]),
                 decrease=((t["actual"] < 0) & (t["loss_drop"] > 0)).sum(),
                 correct_neg=((t["actual"] < 0) & (t["predicted"] < 0)).sum(),
                 mem_rows=len(b), mem_hit=sign(b["predicted"], b["actual"]),
                 stripped_hit=sign(b["no_history"], b["actual"]), flips=len(flips),
                 flip_hits=(flips["predicted"]*flips["actual"] > 0).sum(),
                 mem_error=np.median(b["linear_error"]/b["output_norm"]),
                 stripped_error=np.median(b["no_history_error"]/b["output_norm"]),
                 pair_helps=(t["pair_error"] < t["single_error"]).sum(),
                 max_weight_error=t["step_error"].max(),
                 max_split_error=np.max(abs(t["predicted"]-t["self_term"]-t["visible"]
                                            -t["noise"]-t["history"])),
                 max_overlap=t["residual_overlap"].max(), max_head_work=max(abs(t["layer4"])),
                 max_finite_error=t["secant_error"].max(), max_exact_error=t["exact_error"].max(),
                 wrong_edits=(t["removal_effect"] < 0).sum(),
                 wrong_local=(t["local_effect"] < 0).sum(),
                 rel_edit=np.median(t["relative_edit"]),
                 median_failed_edit=(np.median(t["relative_edit"][t["removal_effect"] < 0])
                                     if (t["removal_effect"] < 0).any() else ""),
                 median_error_edit=np.median(abs(t["removal_effect"]/t["self_term"]-1)),
                 median_error_local=np.median(abs(t["local_effect"]/t["self_term"]-1)))
        for col in ("linear", "single", "pair"):
            m[col+"_err"] = np.median(t[col+"_error"]/t["output_norm"])
        for name in MEASURES:
            pred, y = (access(t, k, name) for k in ("pred", "actual"))
            m[name+"_pos"] = (y > 0).mean()
            m[name+"_sign"] = sign(pred, y)
            m[name+"_top"] = top(pred, y)
            m[name+"_rel_l1"] = relative_l1(pred, y)
        yield m


def summaries(a):
    for h in sorted(set(a["horizon"])):
        for meta, t in groups(a[a["horizon"] == h]):
            for kind in MEASURES:
                p, g, y = (access(t, k, kind) for k in ("pred", "gradient", "actual"))
                # Best constant choice in the slice, selected with hindsight.
                best = np.bincount(y.argmax(1), minlength=3).max()/len(y)
                yield dict(horizon=h, **meta, measure=kind,
                           test=t["final_test"].mean() if meta["task"] != "all" else "",
                           normal_positive=(t["actualnormal"] > 0).mean(),
                           normal_hit=sign(t["prednormal"], t["actualnormal"]),
                           normal_gradient=sign(t["gradientnormal"], t["actualnormal"]),
                           positive=(y > 0).mean(), hit=sign(p, y), gradient=sign(g, y),
                           winner=top(p, y), grad_winner=top(g, y), best_constant=best,
                           rel_l1=relative_l1(p, y),
                           median_abs_change=np.median(abs(y)))


def profiles(a):
    """Observed organization over whole trajectories, separate from forecasts."""
    a = a[a["horizon"] == max(a["horizon"])]
    for meta, t in groups(a):
        start = t[t["step"] == min(t["step"])]
        end = t[t["step"] == max(t["step"])]
        for kind in MEASURES:
            v = access(start, "old", kind)
            w = access(end, "old", kind) + access(end, "actual", kind)
            for i in range(3):
                yield dict(**meta, measure=kind, layer=i+1, start=v[:, i].mean(),
                           end=w[:, i].mean(), gain=(w[:, i]-v[:, i]).mean())


def switches(a):
    """When does momentum predict a different sign than its first step?"""
    data = a[a["optimizer"] == "momentum"]
    if not len(data):
        return
    def section(h):
        return np.sort(data[data["horizon"] == h], order=["task", "step", "seed"])
    one = section(1)
    for h in sorted(set(data["horizon"])):
        t = section(h)
        for j in ("task", "step", "seed"):
            np.testing.assert_array_equal(t[j], one[j])
        for kind in MEASURES:
            p, y = access(t, "pred", kind), access(t, "actual", kind)
            early = access(one, "pred", kind)
            switched = p*early < 0
            yield dict(horizon=h, measure=kind, cases=p.size, switches=switched.sum(),
                       correct=((p*y > 0) & switched).sum(), hit=sign(p, y),
                       first_hit=sign(early, y))


def bootstrap(a, draws=5000):
    """Paired cluster bootstrap within settings. Keep optimizers and times together."""
    rng = np.random.default_rng(403)
    for h in sorted(set(a["horizon"])):
        t = a[a["horizon"] == h]
        for kind in MEASURES:
            samples = []
            for task in sorted(set(t["task"])):
                u = t[t["task"] == task]
                p, g, y = (access(u, k, kind) for k in ("pred", "gradient", "actual"))
                win = (p.argmax(1) == y.argmax(1)).astype(float)
                hits = (np.sign(p) == np.sign(y)).mean(1)
                diffs = np.column_stack((win, win-(g.argmax(1) == y.argmax(1)),
                                         hits, hits-(np.sign(g) == np.sign(y)).mean(1)))
                scores = np.stack([diffs[u["seed"] == i].mean(0) for i in sorted(set(u["seed"]))])
                indices = rng.integers(len(scores), size=(draws, len(scores)))
                samples.append(scores[indices].mean(1))
            low, high = np.quantile(np.mean(samples, 0), [.025, .975], axis=0)
            for i, metric in enumerate(("winner", "winner_minus_gradient", "sign", "sign_minus_gradient")):
                yield dict(horizon=h, measure=kind, metric=metric, lower=low[i], upper=high[i])


def plot(rows, bounds, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    series = [r for r in rows if r["task"] == r["optimizer"] == "all" and r["measure"] == "gap"]
    fig, panels = plt.subplots(1, 2, figsize=(10.6, 4.5), sharex=True, sharey=True)
    colors = ("#00695C", "#B85419", "#718095")
    low, high = .3, .92
    for ax, key, alt, title in zip(panels, ("hit", "winner"), ("gradient", "grad_winner"),
                                   ("Will products help more or less?", "Which layer gains the most from products?")):
        x = np.arange(len(series))
        y = np.array([r[key] for r in series])
        base = [max(r["positive"], 1-r["positive"]) if key == "hit"
                else r["best_constant"] for r in series]
        metric = "sign" if key == "hit" else "winner"
        b = [r for r in bounds if r["metric"] == metric and r["measure"] == "gap"]
        err = np.stack([y-np.array([r["lower"] for r in b]), np.array([r["upper"] for r in b])-y])
        ax.plot(x, y, "o-", color=colors[0], lw=2.5, label="Optimizer forecast", zorder=3)
        ax.errorbar(x, y, yerr=err.clip(min=0), color=colors[0], fmt="none", capsize=4)
        ax.plot(x, [r[alt] for r in series], "s--", color=colors[1], lw=2,
                label="Full gradient only")
        ax.plot(x, base, "^:", color=colors[2], lw=2, label="Best constant in hindsight")
        controls = base + [r[alt] for r in series]
        low = min(low, max(0., min(min(controls), min(y-err[0]))-.05))
        high = max(high, min(1.05, max(max(controls), max(y+err[1]))+.08))
        for i, v in enumerate(y):
            offset = -.09 if v > .91 else .043
            ax.text(i, v+offset, f"{v:.1%}", color=colors[0], ha="center", weight="bold")
        ax.set_title(title, fontsize=11, loc="left", pad=10, weight="bold")
        ax.set_xticks(x, [str(r["horizon"]) for r in series])
        ax.set_xlabel("Training steps ahead")
        ax.set_xlim(-.24, len(series)-.76)
        ax.set_ylim(low, high)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(length=0, pad=7)
    panels[0].set_ylabel("Correct predictions")
    fig.legend(*panels[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=.24, top=.88, left=.085, right=.98, wspace=.14)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=Path, default=HERE / "results")
    parser.add_argument("--windows", type=Path, default=HERE / "windows")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    a, b = load(args.steps), load(args.windows)
    steps, horizons, bounds = list(single(a)), list(summaries(b)), list(bootstrap(b))
    save(args.out / "steps.csv", steps)
    save(args.out / "horizons.csv", horizons)
    save(args.out / "intervals.csv", bounds)
    save(args.out / "profiles.csv", list(profiles(b)))
    changes = list(switches(b))
    if changes:
        save(args.out / "switches.csv", changes)
    plot(horizons, bounds, args.out / "forecast.png")
    print("Measured steps", len(a), "window endpoints", len(b))
    for r in horizons:
        if r["task"] == r["optimizer"] == "all":
            print(r["horizon"], r["measure"], "direction", round(r["hit"], 4),
                  "layer", round(r["winner"], 4))


if __name__ == "__main__":
    main()
