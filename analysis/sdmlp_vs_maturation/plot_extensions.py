"""Plot archived Neurogenesis and wider-read results, without model execution."""
import json

from . import plot_comparison as base

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

DIRECTORY = base.HERE / "extensions"
METHODS = (*base.METHODS, "Neurogenesis")
PREFIXES = {**base.PREFIXES, ("Neurogenesis", 10): "e4d_neurogen_k10"}
READ_SOURCE = base.HERE.parent / "kanerva_readk.json"


def save(fig, stem):
    path = DIRECTORY / f"{stem}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)


def neurogenesis(data):
    ks = (10,)
    subset = {key: cell for key, cell in data.items() if key[1] == 10}
    for metric, output in (("accuracy", "final_accuracy"), ("forgetting", "average_forgetting"),
                           ("inactive", "final_inference_inactivity")):
        fig, ax = plt.subplots(figsize=(5.6, 3.5), layout="constrained")
        base.legend(fig, METHODS)
        base.bars(ax, subset, metric, methods=METHODS, ks=ks)
        save(fig, f"neurogenesis_{output}")

    hist = base.distributions(subset)
    hist_top = max(max(freq.max(), zero) for freq, zero in hist.values()) * 1.14

    def distribution(ax, compact=False):
        base.histogram(ax, hist, 10, hist_top, compact=compact, methods=METHODS)
        if compact:
            ax.set_title("")
        ax.set_ylabel("Fraction of neurons")
        ax.set_xlabel("Log10 lifetime active fraction")

    fig, ax = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
    base.legend(fig, METHODS)
    distribution(ax)
    save(fig, "neurogenesis_lifetime_activation_distribution")
    save(base.ranked(subset, methods=METHODS, ks=ks), "neurogenesis_ranked_neuron_utilization")

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.8), layout="constrained")
    base.legend(fig, METHODS)
    titles = ("(a) Final validation accuracy", "(b) Catastrophic forgetting",
              "(c) Final inference inactivity", "(d) Lifetime activation frequency")
    for ax, metric, title in zip(axes.flat, ("accuracy", "forgetting", "inactive"), titles):
        base.bars(ax, subset, metric, compact=True, methods=METHODS, ks=ks)
        ax.set_title(title, loc="left")
    distribution(axes[1, 1], compact=True)
    axes[1, 1].set_title(titles[-1], loc="left")
    save(fig, "neurogenesis_summary")


def read_accuracy(data):
    archive = json.loads(READ_SOURCE.read_text())
    read = {}
    for key, prefix in PREFIXES.items():
        row = archive[prefix]
        k = key[1]
        assert row["k_write"] == k
        values = np.array(row["per_split"])
        assert values.shape == (5, len(row["k_read"]))
        columns = [row["k_read"].index(read_k) for read_k in (k, 10 * k)]
        read[key] = 100 * values[:, columns]
        np.testing.assert_allclose(read[key][:, 0], data[key]["accuracy"], atol=.01, rtol=0)
        np.testing.assert_allclose(values.mean(0), row["mean"], atol=.0001, rtol=0)
        np.testing.assert_allclose(values.std(0, ddof=1), row["std"], atol=.0001, rtol=0)
    return read


def plot_read_accuracy(read):
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 4.0), sharey=True, layout="constrained")
    base.legend(fig, METHODS)
    for ax, k in zip(axes, base.KS):
        methods = [method for method in METHODS if (method, k) in read]
        spacing = .71 / len(methods)
        for index, method in enumerate(methods):
            color = base.COLORS[method]
            results = read[method, k]
            offset = (index - (len(methods) - 1) / 2) * spacing
            for group in (0, 1):
                x = group + offset
                values = results[:, group]
                mean, sd = values.mean(), values.std(ddof=1)
                ax.bar(x, mean, width=spacing * .84, color=color, alpha=.70, zorder=2)
                ax.errorbar(x, mean, yerr=sd, fmt="none", color="#252A30", capsize=3, lw=1,
                            zorder=3)
                ax.scatter(x + np.linspace(-.21, .21, 5) * spacing, values, color=color,
                           edgecolor="white", linewidth=.45, s=17, zorder=4)
                ax.text(x, max(mean + sd, values.max()) + 1.1, f"{mean:.1f}%", ha="center",
                        va="bottom", fontsize=8)
        ax.set(xticks=(0, 1), xticklabels=(str(k), str(10 * k)), xlim=(-.52, 1.52),
               ylim=(0, 88), xlabel="Inference k", title=f"Trained with $k={k}$")
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.grid(axis="y", zorder=0)
    axes[0].set_ylabel("Final 10-class accuracy (%)")
    save(fig, "read_k_accuracy")


def write_report(data, read):
    lines = [
        "# Neurogenesis and wider inference", "",
        "The figures use the five archived Split CIFAR-10 orderings (ordinal, 3, 15, 27, and 97) "
        "and the no-pretraining runs. Error bars and shaded bands show sample standard deviation across "
        "task orderings at seed 0. Only the saved summaries were used.", "",
        "## Neurogenesis at training k=10", "",
        "The three methods use the 2,000-epoch-per-task protocol, frozen ConvMixer embeddings, and a GABA "
        "threshold of 500,000. Neurogenesis starts with 400 neurons and adds 50 every 700 epochs until it "
        "reaches 1,000. All 1,000 are present at the final checkpoint. There are no saved Neurogenesis runs "
        "at training k=1.", "",
        "![Comparison of Neurogenesis, SDMLP and Maturation at k=10](neurogenesis_summary.png)", "",
        "| Method | Final accuracy (%) | Forgetting (pp) | Final inference inactivity (%) | Inactive neurons | Effective utilization fraction |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        cell = data[method, 10]
        fields = ("accuracy", "forgetting", "inactive", "counts", "eff_frac")
        values = [base.mean_sd(cell[field], digits=3 if field == "eff_frac" else 2) for field in fields]
        lines.append("| " + " | ".join([method, *values]) + " |")
    baseline = data["SDMLP", 10]
    added = data["Neurogenesis", 10]
    top = lambda cell: (cell["rates"][:, :10].sum(axis=1) / cell["rates"].sum(axis=1)).mean()
    lines += ["",
              f"Compared with SDMLP, Neurogenesis gained {(added['accuracy'] - baseline['accuracy']).mean():.2f} accuracy points "
              f"and reduced forgetting by {(baseline['forgetting'] - added['forgetting']).mean():.2f} points. "
              f"Its final inference inactivity was higher ({added['inactive'].mean():.2f}% versus {baseline['inactive'].mean():.2f}%), "
              f"but its busiest 1% accounted for {top(added):.1%} of firing events, versus {top(baseline):.1%} for SDMLP.", "",
              "The [original comparison report](../README.md) defines forgetting, final inference inactivity, and the "
              "histogram and rank-curve treatment of zero activation. The same definitions apply here.", "",
              "- [Final accuracy](neurogenesis_final_accuracy.png)",
              "- [Average forgetting](neurogenesis_average_forgetting.png)",
              "- [Final inference inactivity](neurogenesis_final_inference_inactivity.png)",
              "- [Lifetime activation distribution](neurogenesis_lifetime_activation_distribution.png)",
              "- [Ranked neuron utilization](neurogenesis_ranked_neuron_utilization.png)", "",
              "## Reading at 10 times the training k", "",
              "The saved sweep evaluated the same final checkpoint at both inference settings. Each point is "
              "one split. The change column pairs the two reads of each checkpoint.", "",
              "![Final accuracy using the original or wider read k](read_k_accuracy.png)", "",
              "| Method | Training k | Accuracy at original read k (%) | Accuracy at 10× read k (%) | Paired change (pp) |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for k in base.KS:
        for method in METHODS:
            if (method, k) in read:
                values = read[method, k]
                cells = [base.mean_sd(values[:, 0]), base.mean_sd(values[:, 1]),
                         base.mean_sd(values[:, 1] - values[:, 0])]
                lines.append("| " + " | ".join([method, str(k), *cells]) + " |")
    lines += ["", "The sweep stores final accuracy by split. At the wider inference k, forgetting would require "
              "task-by-task accuracy at the earlier stored checkpoints, and inactivity and lifetime sparsity "
              "would require per-neuron activations on the final test set. Those measurements and the original "
              "continual-learning checkpoints are absent from this checkout.", "",
              "[Archived utilization data](../../sparsity_dead.json) · [Archived read sweep](../../kanerva_readk.json) · "
              "[Launch settings](../../../scripts/e4_queue.txt)", "",
              "Run `.aux-venv/bin/python -m analysis.sdmlp_vs_maturation.plot_extensions` from the repository root "
              "to regenerate the PNGs.", ""]
    (DIRECTORY / "README.md").write_text("\n".join(lines))


def main():
    DIRECTORY.mkdir(exist_ok=True)
    base.style()
    data = base.load(PREFIXES)
    read = read_accuracy(data)
    neurogenesis(data)
    plot_read_accuracy(read)
    write_report(data, read)
    print(f"Generated seven PNGs from archived split summaries in {DIRECTORY}")


if __name__ == "__main__":
    main()
