"""Build paper figures from the archived SDMLP and Maturation split summaries."""
from pathlib import Path

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "sparsity_dead.json"
FIGURES = HERE / "figures"
METHODS = ("SDMLP", "Maturation")
COLORS = {"SDMLP": "#0072B2", "Maturation": "#D55E00", "Neurogenesis": "#009E73"}
KS = (1, 10)
SPLITS = ("_ordinal", "_split3", "_split15", "_split27", "_split97")
PREFIXES = {
    ("SDMLP", 1): "e3e_nopre_k1_s500k",
    ("SDMLP", 10): "e3c_nopre_k10_s500k",
    ("Maturation", 1): "e4a_matur_k1",
    ("Maturation", 10): "e4a_matur_k10",
}
N = 1000
EXAMPLES = 10_000
BINS = np.linspace(-4, 0, 17)
ZERO_X = -4.62
HIST_X = (-4.83, 0.06)
RANK_FLOOR = 1e-5
TASK_LABELS = {"accuracy": "Final 10-class accuracy (%)",
               "forgetting": "Average forgetting (percentage points)",
               "inactive": "Final inference inactivity (%)"}


def load(prefixes=PREFIXES):
    archive = json.loads(SOURCE.read_text())
    data = {}
    for key, prefix in prefixes.items():
        method, k = key
        cell, = [row for row in archive if row["prefix"] == prefix]
        assert (cell["label"], cell["k"], cell["setting"]) == (method, k, f"No-pretrain k={k}")
        by_split = {run["split"]: run for run in cell["runs"]}
        assert len(cell["runs"]) == 5 and set(by_split) == set(SPLITS)
        runs = [by_split[split] for split in SPLITS]
        checkpoints = [run["tasks"][-1] for run in runs]
        archived_rates = np.array([row["rates_sorted"] for row in checkpoints])
        # These data are stored as float32 multiples of 1/10,000. Restore the exact
        # fractions so a rounding artifact cannot move a neuron across a log bin.
        rates = np.rint(archived_rates * EXAMPLES) / EXAMPLES
        np.testing.assert_allclose(rates, archived_rates, rtol=1e-6, atol=1e-10)
        assert rates.shape == (5, N) and np.all(np.diff(rates, axis=1) <= 0)
        assert all(row["n_alive"] == N for row in checkpoints)
        counts = np.array([row["dead"] for row in checkpoints])
        np.testing.assert_array_equal((rates == 0).sum(axis=1), counts)
        np.testing.assert_allclose(rates.sum(axis=1), [row["pop_active_mean"] for row in checkpoints],
                                   atol=2e-5)
        assert all(len(run["tasks"]) == 5 and len(run["A_t"]) == 5 for run in runs)
        np.testing.assert_allclose([run["A"] for run in runs], [run["A_t"][-1] for run in runs])
        data[key] = {
            "accuracy": 100 * np.array([r["A"] for r in runs]),
            "forgetting": 100 * np.array([r["F"] for r in runs]),
            "inactive": 100 * counts / N,
            "counts": counts,
            "rates": rates,
            "eff_frac": np.array([r["eff_frac"] for r in checkpoints]),
        }
    return data


def legend(fig, methods=METHODS):
    handles = [matplotlib.lines.Line2D([], [], color=COLORS[m], lw=2.6, label=m) for m in methods]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(methods), frameon=False)


def bars(ax, data, metric, compact=False, *, methods=METHODS, ks=KS):
    spacing = .78 / len(methods)
    width = .85 * spacing
    jitter = np.linspace(-.21, .21, 5) * spacing
    limits = {"accuracy": (0, 87), "forgetting": (0, 74), "inactive": (0, 23)}
    for group, k in enumerate(ks):
        for index, method in enumerate(methods):
            x = group + (index - (len(methods) - 1) / 2) * spacing
            values = data[method, k][metric]
            avg, sd = values.mean(), values.std(ddof=1)
            color = COLORS[method]
            ax.bar(x, avg, width=width, color=color, alpha=.70, zorder=2)
            ax.errorbar(x, avg, yerr=sd, color="#252A30", capsize=3, elinewidth=1, lw=1,
                        fmt="none", zorder=3)
            if metric in ("accuracy", "forgetting"):
                ax.scatter(x + jitter, values, color=color, edgecolor="white", linewidth=.45,
                           s=14 if compact else 20, zorder=4)
            if metric in ("accuracy", "inactive"):
                label = f"{avg:.1f}%"
                offset = 1.05
                if metric == "inactive":
                    label += f"\n({data[method, k]['counts'].mean():.1f} neurons)"
                    offset = .46
                y = max(avg + sd, values.max()) + offset if metric == "accuracy" else avg + sd + offset
                ax.text(x, y, label, ha="center", va="bottom", fontsize=7.4 if compact else 8.5,
                        linespacing=1.03)
    ax.set(xticks=range(len(ks)), xticklabels=[f"$k={k}$" for k in ks], ylabel=TASK_LABELS[metric],
           xlim=(-.55, len(ks) - .45), ylim=limits[metric])
    ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.grid(axis="y", zorder=0)


def distributions(data):
    hist = {}
    for key, cell in data.items():
        values = cell["rates"]
        positive = np.array([np.histogram(np.log10(row[row > 0]), bins=BINS)[0] / N for row in values])
        zero = (values == 0).mean(axis=1)
        np.testing.assert_allclose(positive.sum(axis=1) + zero, 1)
        hist[key] = (positive.mean(axis=0), zero.mean())
    return hist


def histogram(ax, hist, k, height, compact=False, *, methods=METHODS):
    spacing = .296 / len(methods)
    for index, method in enumerate(methods):
        positive, zero = hist[method, k]
        color = COLORS[method]
        ax.stairs(positive, BINS, color=color, lw=1.45, zorder=3 + index)
        ax.stairs(positive, BINS, color=color, alpha=.12, fill=True, lw=0, zorder=2)
        ax.bar(ZERO_X + (index - (len(methods) - 1) / 2) * spacing, zero,
               width=spacing * .945, color=color, alpha=.8, zorder=3)
    ax.axvline(-4.28, color="#AEB5BF", lw=.7)
    values = [ZERO_X, -4, -3, -2, -1, 0] if not compact else [ZERO_X, -4, -2, 0]
    labels = ["Zero", *[str(x) for x in values[1:]]]
    ax.set(xlim=HIST_X, ylim=(0, height), xticks=values, xticklabels=labels, title=f"$k={k}$")
    ax.tick_params(axis="x", labelsize=7 if compact else 9)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.grid(axis="y", zorder=0)


def ranked(data, *, methods=METHODS, ks=KS):
    fig = plt.figure(figsize=(8.3 if len(ks) > 1 else 5.8, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, len(ks), height_ratios=(4.2, 1))
    ranks = np.arange(1, N + 1)
    main, zero_panel = [], []
    for index, k in enumerate(ks):
        ax = fig.add_subplot(grid[0, index], sharey=main[0] if main else None)
        main.append(ax)
        zero = fig.add_subplot(grid[1, index], sharex=ax, sharey=zero_panel[0] if zero_panel else None)
        zero_panel.append(zero)
        for method in methods:
            rates = data[method, k]["rates"]
            mean, sd = rates.mean(axis=0), rates.std(axis=0, ddof=1)
            positive = mean > 0
            color = COLORS[method]
            ax.plot(ranks[positive], mean[positive], color=color, lw=1.6)
            ax.fill_between(ranks[positive], np.maximum(mean[positive] - sd[positive], RANK_FLOOR),
                            mean[positive] + sd[positive], color=color, alpha=.17, lw=0)
            zero.step(ranks, (rates == 0).sum(axis=0), where="mid", color=color, lw=1.3)
        ax.set(yscale="log", ylim=(RANK_FLOOR, 1), title=f"$k={k}$", xlim=(1, N))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.tick_params(axis="x", labelbottom=False)
        ax.grid(axis="y")
        zero.set(ylim=(-.25, 5.25), yticks=(0, 5), xticks=(1, 250, 500, 750, 1000), xlabel="Neuron rank")
        zero.grid(axis="y")
        if index == 0:
            ax.set_ylabel("Lifetime active fraction")
            zero.set_ylabel("Zero in splits")
        else:
            ax.tick_params(labelleft=False)
            zero.tick_params(labelleft=False)
    legend(fig, methods)
    return fig


def save(fig, stem):
    fig.savefig(FIGURES / f"{stem}.png", dpi=300)
    fig.savefig(FIGURES / f"{stem}.pdf")
    plt.close(fig)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .75,
        "axes.labelsize": 9, "axes.titlesize": 10,
        "grid.color": "#E1E5EA", "grid.linewidth": .65,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def generate(data):
    style()
    for field, filename in (("accuracy", "final_accuracy"), ("forgetting", "average_forgetting"),
                            ("inactive", "final_inference_inactivity")):
        fig, ax = plt.subplots(figsize=(5.0, 3.45), layout="constrained")
        legend(fig)
        bars(ax, data, field)
        save(fig, filename)

    hist = distributions(data)
    hist_top = max(max(freq.max(), zero) for freq, zero in hist.values()) * 1.14
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.6), sharey=True, layout="constrained")
    legend(fig)
    for ax, k in zip(axes, KS):
        histogram(ax, hist, k, hist_top)
    axes[0].set_ylabel("Fraction of neurons")
    fig.supxlabel("Log10 lifetime active fraction", fontsize=9)
    save(fig, "lifetime_activation_distribution")
    save(ranked(data), "ranked_neuron_utilization")

    fig = plt.figure(figsize=(10.6, 7.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, wspace=.11, hspace=.07)
    layout = [((0, 0), "accuracy", "(a) Final validation accuracy"),
              ((0, 1), "forgetting", "(b) Catastrophic forgetting"),
              ((1, 0), "inactive", "(c) Final inference inactivity")]
    for position, metric, title in layout:
        ax = fig.add_subplot(grid[position])
        ax.set_title(title, loc="left")
        bars(ax, data, metric, compact=True)
    sub = fig.add_subfigure(grid[1, 1])
    sub.suptitle("(d) Lifetime activation frequency", x=.015, ha="left", fontsize=10)
    axes = sub.subplots(1, 2, sharey=True, gridspec_kw={"wspace": .11})
    for ax, k in zip(axes, KS):
        histogram(ax, hist, k, hist_top, compact=True)
    axes[0].set_ylabel("Fraction of neurons")
    sub.supxlabel("Log10 lifetime active fraction", fontsize=8)
    legend(fig)
    save(fig, "summary")


def mean_sd(values, digits=2):
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def report(data):
    lines = [
        "# SDMLP and Maturation", "",
        "These figures compare the two methods without SDMLP pretraining. The archived run IDs and launch "
        "scripts specify the same frozen ConvMixer Split CIFAR-10 embeddings, 1,000 neurons, GABA threshold "
        "500,000, seed 0, SGD with learning rate 0.05 and no momentum, batch size 128, and 2,000 epochs per "
        "task. Each cell contains ordinal, 3, 15, 27, and 97. The original per-run configuration logs are "
        "absent from this checkout. Matching is verified using the archived run IDs, settings, and launch metadata.", "",
        "See the [archived split data](../sparsity_dead.json), [metric definitions](../sparsity_dead.md), "
        "[evaluation grid](../../EXPERIMENTS.md), and [Maturation launch settings](../../scripts/e4_queue.txt).", "",
        "## Numerical comparison", "",
        "Values are mean ± sample standard deviation across the five task splits. One training seed was used.", "",
        "| k | Method | Final accuracy (%) | Forgetting (pp) | Final inference inactive (%) | Inactive count | Effective utilization fraction |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in KS:
        for method in METHODS:
            cell = data[method, k]
            values = [mean_sd(cell[name], 3 if name == "eff_frac" else 2)
                      for name in ("accuracy", "forgetting", "inactive", "counts", "eff_frac")]
            lines.append("| " + " | ".join([str(k), method, *values]) + " |")
    lines += ["", "### Paired differences by k", "",
              "Differences are Maturation minus SDMLP, paired on class ordering.", "",
              "| k | Accuracy (pp) | Forgetting (pp) | Final inference inactivity (pp) |",
              "| ---: | ---: | ---: | ---: |"]
    for k in KS:
        deltas = [data["Maturation", k][metric] - data["SDMLP", k][metric]
                  for metric in ("accuracy", "forgetting", "inactive")]
        lines.append("| " + " | ".join([str(k), *[mean_sd(delta) for delta in deltas]]) + " |")

    k1_eff = [data[method, 1]["eff_frac"].mean() for method in METHODS]
    k10_eff = [data[method, 10]["eff_frac"].mean() for method in METHODS]
    top_ten_share = {key: (cell["rates"][:, :10].sum(axis=1) / cell["rates"].sum(axis=1)).mean()
                     for key, cell in data.items()}
    lines += ["", "## Interpretation", "",
              f"- At k=1, final accuracy differed by {(data['Maturation', 1]['accuracy'] - data['SDMLP', 1]['accuracy']).mean():+.2f} pp. "
              f"Maturation had fewer final inactive neurons on every split, and the effective utilization fraction rose "
              f"from {k1_eff[0]:.3f} to {k1_eff[1]:.3f}. The busiest 1% of neurons accounted for "
              f"{top_ten_share['SDMLP', 1]:.1%} of all activations under SDMLP and "
              f"{top_ten_share['Maturation', 1]:.1%} under Maturation, so the change extends beyond the zero bin.",
              f"- At k=10, Maturation had higher accuracy and lower forgetting on every split. Mean inference inactivity "
              f"fell, with a smaller change in effective utilization fraction ({k10_eff[0]:.3f} to {k10_eff[1]:.3f}) "
              f"and in the busiest 1% share ({top_ten_share['SDMLP', 10]:.1%} to "
              f"{top_ten_share['Maturation', 10]:.1%}). "
              "One split had more inactive neurons under Maturation. These comparisons describe the five tested orderings.", "",
              "## Metric and plot definitions", "",
              "- **Final accuracy** is the fraction of all ten-class test examples classified correctly after task 5.",
              "- **Average catastrophic forgetting** is the mean over tasks 1–4 of each task’s best accuracy at earlier task-end "
              "checkpoints since it was learned, minus its accuracy after task 5. Values are plotted in percentage points.",
              "- **Final inference inactivity** is the percentage of the 1,000 neurons with zero positive activations across "
              "the 10,000 held-out test embeddings at the final checkpoint.",
              "- **Lifetime active fraction** is one neuron’s positive activation count divided by 10,000. Histograms are normalized "
              "by 1,000 neurons within each split and then averaged. Each panel shares the same log10 bins and limits; zero is a separate bin.",
              "- **Rank curves** sort neurons within each split, then plot the mean and ±1 sample SD at each rank. The mean includes "
              "zeros. Fully zero ranks appear in the lower strip, which shows the number of splits with zero activation at each rank. "
              "The displayed lower SD band is clipped at the positive plot limit.",
              "- **Effective utilization fraction** is exp(entropy of the normalized neuron firing rates) divided by 1,000.", "",
              "## Figures", "",
              "![Combined SDMLP and Maturation comparison](figures/summary.png)", "",
              "| Figure | PNG (300 DPI) | Vector PDF |", "| --- | --- | --- |"]
    for stem, name in (("summary", "Combined comparison"), ("final_accuracy", "Final accuracy"),
                       ("average_forgetting", "Average forgetting"), ("final_inference_inactivity", "Final inference inactivity"),
                       ("lifetime_activation_distribution", "Lifetime activation distribution"),
                       ("ranked_neuron_utilization", "Ranked neuron utilization")):
        lines.append(f"| {name} | [PNG](figures/{stem}.png) | [PDF](figures/{stem}.pdf) |")
    lines += ["", "Run the plotting script from the repository root.", "",
              "`.aux-venv/bin/python analysis/sdmlp_vs_maturation/plot_comparison.py`", ""]
    (HERE / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    data = load()
    generate(data)
    report(data)
    print(f"Generated six figure pairs in {FIGURES}")
