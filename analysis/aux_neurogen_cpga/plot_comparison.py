"""Build figures from analysis/fourmeth_cpga_sparsity_dead.json: Switch-loss (aux), Neurogenesis,
and CPGA (NGA-4-no_breadth, displayed as "CPGA" here -- see NGA_DESCRIPTION.md for what it
implements), at rho=0.01, k in {1, 10, 25}, 5 orderings each (ordinal, split3, split15, split27,
split97). Modeled on the aux_loss branch's analysis/sdmlp_vs_maturation/plot_comparison.py
(fetched via `git -C . show origin/aux_loss:analysis/sdmlp_vs_maturation/plot_comparison.py`),
generalized from a 2-method x 2-k grid to 3-method x 3-k, with no outside SDMLP baseline.

  python analysis/aux_neurogen_cpga/plot_comparison.py
"""
from pathlib import Path

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "fourmeth_cpga_sparsity_dead.json"
FIGURES = HERE / "figures"
METHODS = ("Switch loss (aux)", "Neurogenesis", "CPGA")
COLORS = {"Switch loss (aux)": "#0072B2", "Neurogenesis": "#D55E00", "CPGA": "#009E73"}
KS = (1, 10, 25)
SPLITS = ("_ordinal", "_split3", "_split15", "_split27", "_split97")
PREFIXES = {
    ("Switch loss (aux)", 1): "fourmeth_aux_k1_rho0p01",
    ("Switch loss (aux)", 10): "fourmeth_aux_k10_rho0p01",
    ("Switch loss (aux)", 25): "fourmeth_aux_k25_rho0p01",
    ("Neurogenesis", 1): "fourmeth_neurogen_k1_rho0p01",
    ("Neurogenesis", 10): "fourmeth_neurogen_k10_rho0p01",
    ("Neurogenesis", 25): "fourmeth_neurogen_k25_rho0p01",
    ("CPGA", 1): "nga4c_nobreadth_k1_rho0p01",
    ("CPGA", 10): "nga4c_nobreadth_k10_rho0p01",
    ("CPGA", 25): "nga4c_nobreadth_k25_rho0p01",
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


def load():
    archive = json.loads(SOURCE.read_text())
    data = {}
    for key, prefix in PREFIXES.items():
        method, k = key
        cell, = [row for row in archive if row["prefix"] == prefix]
        assert (cell["label"], cell["k"]) == (method, k)
        by_split = {run["split"]: run for run in cell["runs"]}
        assert len(cell["runs"]) == 5 and set(by_split) == set(SPLITS)
        runs = [by_split[split] for split in SPLITS]
        checkpoints = [run["tasks"][-1] for run in runs]
        archived_rates = np.array([row["rates_sorted"] for row in checkpoints])
        # Restore exact 1/10,000 fractions so a float32 rounding artifact cannot move a neuron
        # across a log bin (same convention as the reference script).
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


def legend(fig):
    handles = [matplotlib.lines.Line2D([], [], color=COLORS[m], lw=2.6, label=m) for m in METHODS]
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)


def limits(data):
    out = {}
    for metric in ("accuracy", "forgetting", "inactive"):
        top = max(cell[metric].max() for cell in data.values())
        out[metric] = (0, top * 1.3)
    return out


def bars(ax, data, metric, lims, compact=False):
    width = .24
    jitter = np.array([-.072, -.036, 0, .036, .072])
    for group, k in enumerate(KS):
        for index, method in enumerate(METHODS):
            x = group + (index - 1) * .27
            values = data[method, k][metric]
            avg, sd = values.mean(), values.std(ddof=1)
            color = COLORS[method]
            ax.bar(x, avg, width=width, color=color, alpha=.70, zorder=2)
            ax.errorbar(x, avg, yerr=sd, color="#252A30", capsize=3, elinewidth=1, lw=1,
                        fmt="none", zorder=3)
            if metric in ("accuracy", "forgetting"):
                ax.scatter(x + jitter, values, color=color, edgecolor="white", linewidth=.45,
                           s=12 if compact else 17, zorder=4)
            label = f"{avg:.1f}%" if metric != "forgetting" else f"{avg:.1f}pp"
            offset = lims[metric][1] * .015
            if metric == "inactive":
                label += f"\n({data[method, k]['counts'].mean():.1f})"
            y = max(avg + sd, values.max() if metric in ("accuracy", "forgetting") else avg + sd) + offset
            ax.text(x, y, label, ha="center", va="bottom", fontsize=6.3 if compact else 7.3,
                    linespacing=1.0, rotation=0)
    ax.set(xticks=range(len(KS)), xticklabels=[f"$k={k}$" for k in KS], ylabel=TASK_LABELS[metric],
           xlim=(-.55, len(KS) - .45), ylim=lims[metric])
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


def histogram(ax, hist, k, height, compact=False):
    n = len(METHODS)
    for index, method in enumerate(METHODS):
        positive, zero = hist[method, k]
        color = COLORS[method]
        ax.stairs(positive, BINS, color=color, lw=1.45, zorder=3 + index)
        ax.stairs(positive, BINS, color=color, alpha=.12, fill=True, lw=0, zorder=2)
        off = (index - (n - 1) / 2) * (.14 / n) * 2
        ax.bar(ZERO_X + off, zero, width=.13 / n * 2, color=color, alpha=.8, zorder=3)
    ax.axvline(-4.28, color="#AEB5BF", lw=.7)
    values = [ZERO_X, -4, -3, -2, -1, 0] if not compact else [ZERO_X, -4, -2, 0]
    labels = ["Zero", *[str(x) for x in values[1:]]]
    ax.set(xlim=HIST_X, ylim=(0, height), xticks=values, xticklabels=labels, title=f"$k={k}$")
    ax.tick_params(axis="x", labelsize=7 if compact else 9)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.grid(axis="y", zorder=0)


def ranked(data):
    fig = plt.figure(figsize=(11.5, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, len(KS), height_ratios=(4.2, 1))
    ranks = np.arange(1, N + 1)
    main, zero_panel = [], []
    for index, k in enumerate(KS):
        ax = fig.add_subplot(grid[0, index], sharey=main[0] if main else None)
        main.append(ax)
        zero = fig.add_subplot(grid[1, index], sharex=ax, sharey=zero_panel[0] if zero_panel else None)
        zero_panel.append(zero)
        for method in METHODS:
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
    legend(fig)
    return fig


def save(fig, stem):
    fig.savefig(FIGURES / f"{stem}.png", dpi=300)
    fig.savefig(FIGURES / f"{stem}.pdf")
    plt.close(fig)


def generate(data):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .75,
        "axes.labelsize": 9, "axes.titlesize": 10,
        "grid.color": "#E1E5EA", "grid.linewidth": .65,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    lims = limits(data)
    for field, filename in (("accuracy", "final_accuracy"), ("forgetting", "average_forgetting"),
                            ("inactive", "final_inference_inactivity")):
        fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
        legend(fig)
        bars(ax, data, field, lims)
        save(fig, filename)

    hist = distributions(data)
    hist_top = max(max(freq.max(), zero) for freq, zero in hist.values()) * 1.14
    fig, axes = plt.subplots(1, len(KS), figsize=(11.5, 3.6), sharey=True, layout="constrained")
    legend(fig)
    for ax, k in zip(axes, KS):
        histogram(ax, hist, k, hist_top)
    axes[0].set_ylabel("Fraction of neurons")
    fig.supxlabel("Log10 lifetime active fraction", fontsize=9)
    save(fig, "lifetime_activation_distribution")
    save(ranked(data), "ranked_neuron_utilization")

    fig = plt.figure(figsize=(12.5, 7.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, wspace=.11, hspace=.07)
    layout = [((0, 0), "accuracy", "(a) Final validation accuracy"),
              ((0, 1), "forgetting", "(b) Catastrophic forgetting"),
              ((1, 0), "inactive", "(c) Final inference inactivity")]
    for position, metric, title in layout:
        ax = fig.add_subplot(grid[position])
        ax.set_title(title, loc="left")
        bars(ax, data, metric, lims, compact=True)
    sub = fig.add_subfigure(grid[1, 1])
    sub.suptitle("(d) Lifetime activation frequency", x=.015, ha="left", fontsize=10)
    axes = sub.subplots(1, len(KS), sharey=True, gridspec_kw={"wspace": .11})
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
        "# Switch-loss (aux), Neurogenesis, and CPGA", "",
        "These figures compare the three `four_method_sweep`/nga4c methods at the best-performing "
        "setting found so far: rho=0.01 (GABA-switch-point / commitment-c0 fraction of 20,000,000), "
        "no SDMLP pretraining. \"CPGA\" here is NGA-4-no_breadth (Novelty-Gated Assemblies, breadth "
        "ablation) -- renamed only in this comparison's labels; see "
        "[NGA_DESCRIPTION.md](../../NGA_DESCRIPTION.md) for what it implements. All three use the "
        "same frozen ConvMixer Split CIFAR-10 embeddings, 1,000 neurons, SGD lr 0.05, batch 128, "
        "2,000 epochs/task. Each cell has 5 orderings: ordinal, 3, 15, 27, 97.", "",
        "See the [archived split data](../fourmeth_cpga_sparsity_dead.json), "
        "[generator script](../fourmeth_cpga_sparsity_dead.py), "
        "[metric definitions](../sparsity_dead.md) (same definitions, from the aux_loss branch), "
        "and [evaluation grid](../../EXPERIMENTS.md).", "",
        "## Numerical comparison", "",
        "Values are mean ± sample standard deviation across the five task-orderings.", "",
        "| k | Method | Final accuracy (%) | Forgetting (pp) | Final inference inactive (%) | Inactive count | Effective utilization fraction |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in KS:
        for method in METHODS:
            cell = data[method, k]
            values = [mean_sd(cell[name], 3 if name == "eff_frac" else 2)
                      for name in ("accuracy", "forgetting", "inactive", "counts", "eff_frac")]
            lines.append("| " + " | ".join([str(k), method, *values]) + " |")

    lines += ["", "## Interpretation", ""]
    for k in KS:
        best_acc = max(METHODS, key=lambda m: data[m, k]["accuracy"].mean())
        best_f = min(METHODS, key=lambda m: data[m, k]["forgetting"].mean())
        acc_vals = {m: data[m, k]["accuracy"].mean() for m in METHODS}
        f_vals = {m: data[m, k]["forgetting"].mean() for m in METHODS}
        lines.append(
            f"- At k={k}: **{best_acc}** had the highest mean accuracy "
            f"({', '.join(f'{m}={acc_vals[m]:.1f}%' for m in METHODS)}); "
            f"**{best_f}** had the lowest mean forgetting "
            f"({', '.join(f'{m}={f_vals[m]:.1f}pp' for m in METHODS)}).")
    lines.append("")

    k1_eff = {method: data[method, 1]["eff_frac"].mean() for method in METHODS}
    lines.append(
        "- Effective utilization fraction at k=1: " +
        ", ".join(f"{m}={k1_eff[m]:.3f}" for m in METHODS) + ".")
    lines += ["",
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
              "![Combined comparison](figures/summary.png)", "",
              "| Figure | PNG (300 DPI) | Vector PDF |", "| --- | --- | --- |"]
    for stem, name in (("summary", "Combined comparison"), ("final_accuracy", "Final accuracy"),
                       ("average_forgetting", "Average forgetting"), ("final_inference_inactivity", "Final inference inactivity"),
                       ("lifetime_activation_distribution", "Lifetime activation distribution"),
                       ("ranked_neuron_utilization", "Ranked neuron utilization")):
        lines.append(f"| {name} | [PNG](figures/{stem}.png) | [PDF](figures/{stem}.pdf) |")
    lines += ["", "Run the plotting script from the repository root.", "",
              "`python analysis/aux_neurogen_cpga/plot_comparison.py`", ""]
    (HERE / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    data = load()
    generate(data)
    report(data)
    print(f"Generated six figure pairs in {FIGURES}")
