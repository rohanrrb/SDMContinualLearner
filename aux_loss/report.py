"""Summarize completed AUX runs and draw the diagnostic figures."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import time

import numpy as np

from .metrics import atomic_json

SPLITS = ("ordinal", "3", "15", "27", "97")
FIELDS = {
    "accuracy": "Final accuracy", "forgetting": "Mean forgetting", "population": "Final inference inactive fraction",
    "train_population": "Whole-stream training inactive fraction", "dead": "Historical dead ratio",
    "near_dead": "Historical near-dead ratio (includes zeros)",
    "active_near_dead": "Historical near-dead ratio (active only)", "task_overlap": "Mean training Jaccard",
    "test_inactive": "Final test-set inactive ratio", "test_near_dead": "Final test-set near-dead ratio (includes zeros)",
    "eval_overlap": "Mean checkpoint Jaccard", "weighted_overlap": "Mean training weighted overlap",
    "eval_weighted_overlap": "Mean checkpoint weighted overlap", "runtime": "Runtime (s)",
    "development_inactive": "Development-phase inactive fraction",
    "post_effective_inactive": "Post-effective-Top-K inactive fraction",
    "post_full_inactive": "After-full-maturation inactive fraction",
    "first_task_placement": "Final address fraction nearest task 1",
    "placement_after_task1": "Address fraction nearest task 1 after task 1",
    "coverage": "Final old-class coverage", "prior_used": "Mean new-task activity on previously used neurons",
}
CONTRASTS = [
    ("Does the batch loss improve fixed Top-K?", "AUX-E3", "AUX-E2"),
    ("Does cumulative balancing improve fixed Top-K?", "AUX-E4a", "AUX-E2"),
    ("Does EMA balancing improve fixed Top-K?", "AUX-E4b", "AUX-E2"),
    ("How does annealed batch balancing compare with fixed Top-K?", "AUX-E5a", "AUX-E2"),
    ("How does annealed cumulative balancing compare with fixed Top-K?", "AUX-E5b", "AUX-E2"),
    ("How does batch balancing compare with GABA?", "AUX-E3", "AUX-E1"),
    ("How does cumulative balancing compare with GABA?", "AUX-E4a", "AUX-E1"),
    ("How does EMA balancing compare with GABA?", "AUX-E4b", "AUX-E1"),
    ("Does cumulative history help over batch usage?", "AUX-E4a", "AUX-E3"),
    ("Does EMA history help over batch usage?", "AUX-E4b", "AUX-E3"),
    ("Does annealing help batch balancing?", "AUX-E5a", "AUX-E3"),
    ("Does annealing help cumulative balancing?", "AUX-E5b", "AUX-E4a"),
    ("How does annealed batch balancing compare with GABA?", "AUX-E5a", "AUX-E1"),
    ("How does annealed cumulative balancing compare with GABA?", "AUX-E5b", "AUX-E1"),
]


def read_json(path):
    return json.loads(path.read_text())


def records(path):
    if not path.exists():
        return []
    rows = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            row.pop("counts_u32_zlib_base64", None)
            rows.append(row)
    return rows


def offdiag(matrix):
    return float(matrix[np.triu_indices(matrix.shape[0], 1)].mean())


def mean_optional(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def read_run(directory):
    config = read_json(directory / "config.json")
    if (config["max_batches"] or config["tasks"] != 5 or config["epochs_per_task"] != 200 or config["seed"] != 0
            or config["stage"] not in ("nopre", "pretrained")):
        return None
    done = read_json(directory / "complete.json")
    epochs = records(directory / "epochs.jsonl")
    if len(epochs) != 1000 or done["stage_optimizer_steps"] != 79000 or epochs[-1]["epoch"] != 1000:
        return None
    stages = [read_json(directory / "snapshots" / f"task_{task}_end.json") for task in range(5)]
    final = read_json(directory / "snapshots/final.json")
    with np.load(directory / "snapshots/final.npz") as arrays:
        overlap = {key: offdiag(arrays[key]) for key in
                   ("train_jaccard", "eval_jaccard", "train_weighted_overlap", "eval_weighted_overlap")}
    milestone = done["milestones"].get("effective_topk")
    full = done["milestones"].get("fully_matured")
    active = [r["training_epoch"]["population_active_fraction"] for r in epochs]
    first = milestone["epoch"] if milestone else len(active)
    config_row = {key: config[key] for key in ("stage", "experiment", "k", "split", "seed", "anneal_steps")}
    row = dict(
        **config_row, accuracy=final["validation_accuracy"], forgetting=final["mean_forgetting"],
        population=final["inference_population_inactive_fraction"],
        train_population=1-statistics.mean(active),
        dead=final["training_lifetime"]["inactive_neuron_ratio"],
        near_dead=final["training_lifetime"]["below_uniform_cutoff_ratio"],
        active_near_dead=final["training_lifetime"]["near_dead_ratio"],
        test_inactive=final["inference_utilization"]["inactive_neuron_ratio"],
        test_near_dead=final["inference_utilization"]["below_uniform_cutoff_ratio"],
        task_overlap=overlap["train_jaccard"], eval_overlap=overlap["eval_jaccard"],
        weighted_overlap=overlap["train_weighted_overlap"], eval_weighted_overlap=overlap["eval_weighted_overlap"],
        runtime=done["runtime_seconds"], development_inactive=1-statistics.mean(active[:first]) if config["threshold"] else None,
        post_effective_inactive=1-statistics.mean(active[first:]) if config["threshold"] and first < len(active) else None,
        post_full_inactive=1-statistics.mean(active[full["epoch"]:]) if full and full["epoch"] < len(active) else None,
        final_maturity=epochs[-1].get("gaba", {}).get("matured"),
        first_task_placement=final["task_one_address_fraction"], placement_after_task1=stages[0]["task_one_address_fraction"],
        coverage=final["old_class_coverage"], prior_used=mean_optional([stage["previously_used_activation_fraction"] for stage in stages]),
        initial_addresses=config["initial_addresses_sha256"], initial_output=config["initial_output_sha256"],
        path=str(directory),
    )
    return row, epochs, stages


def fmt(values, digits=3):
    values = [value for value in values if value is not None]
    if not values:
        return "—"
    average = statistics.mean(values)
    return (f"{average:.{digits}f} ± {statistics.stdev(values):.{digits}f}" if len(values) > 1
            else f"{average:.{digits}f}")


def write_table(lines, headers, rows):
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def write_csv(file, rows):
    if not rows:
        return
    temporary = file.with_suffix(".csv.tmp")
    with temporary.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(file)



def complete_findings(groups):
    result = []
    for stage in ("nopre", "pretrained"):
        for k in (1, 10):
            methods = ("AUX-E1", "AUX-E2", "AUX-E3", "AUX-E4a", "AUX-E4b", "AUX-E5a", "AUX-E5b")
            cells = {method: groups.get((method, stage, k), []) for method in methods}
            if any(len(runs) != 5 for runs in cells.values()):
                continue

            def average(method, metric):
                return statistics.mean(run[0][metric] for run in cells[method])

            def delta(a, b, metric):
                return average(a, metric) - average(b, metric)

            best = max(methods[2:], key=lambda method: average(method, "accuracy"))
            batch, cumulative, ema = "AUX-E3", "AUX-E4a", "AUX-E4b"
            gaba, fixed = "AUX-E1", "AUX-E2"
            result += [
                f"### {stage}, k={k}", "",
                f"- **Accuracy and forgetting.** {best} had the highest mean auxiliary accuracy. "
                f"Its accuracy difference was {delta(best, fixed, 'accuracy'):+.3f} versus fixed Top-K and "
                f"{delta(best, gaba, 'accuracy'):+.3f} versus GABA. Its forgetting difference versus GABA "
                f"was {delta(best, gaba, 'forgetting'):+.3f}.",
                f"- **Historical awareness.** With the coefficient held constant, cumulative usage changed "
                f"accuracy by {delta(cumulative, batch, 'accuracy'):+.3f} and forgetting by "
                f"{delta(cumulative, batch, 'forgetting'):+.3f} versus batch usage. "
                f"The EMA differences were {delta(ema, batch, 'accuracy'):+.3f} and "
                f"{delta(ema, batch, 'forgetting'):+.3f}, respectively.",
                f"- **Annealing.** Compared with their constant-loss counterparts, annealing changed "
                f"batch-wise accuracy and forgetting by {delta('AUX-E5a', batch, 'accuracy'):+.3f} and "
                f"{delta('AUX-E5a', batch, 'forgetting'):+.3f}. The cumulative differences were "
                f"{delta('AUX-E5b', cumulative, 'accuracy'):+.3f} and "
                f"{delta('AUX-E5b', cumulative, 'forgetting'):+.3f}.",
                f"- **Utilization.** Historical dead-neuron ratios were "
                f"{average(gaba, 'dead'):.3f} for GABA, {average(fixed, 'dead'):.3f} for fixed Top-K, "
                f"and {average(best, 'dead'):.3f} for {best}. On the fixed test set they were "
                f"{average(gaba, 'test_inactive'):.3f}, {average(fixed, 'test_inactive'):.3f}, and "
                f"{average(best, 'test_inactive'):.3f}.",
                f"- **Placement and overlap.** The final fraction of addresses nearest a first-task class was "
                f"{average(gaba, 'first_task_placement'):.3f} with GABA, "
                f"{average(fixed, 'first_task_placement'):.3f} with fixed Top-K, and "
                f"{average(best, 'first_task_placement'):.3f} with {best}. Mean best-address cosine on old-class "
                f"examples was {average(gaba, 'coverage'):.3f}, {average(fixed, 'coverage'):.3f}, and "
                f"{average(best, 'coverage'):.3f}, respectively. Final checkpoint weighted overlap was "
                f"{average(gaba, 'eval_weighted_overlap'):.3f}, {average(fixed, 'eval_weighted_overlap'):.3f}, and "
                f"{average(best, 'eval_weighted_overlap'):.3f}.",
                "",
            ]
    return result

def markdown(groups, root, links):
    rows = [run[0] for runs in groups.values() for run in runs]
    lines = ["## Main results", ""]
    lines += [f"{len(rows)}/70 full no-pretrain split runs available."
              if not any(r["stage"] == "pretrained" for r in rows) else f"{len(rows)}/140 full split runs available.",
              "Each completed cell is mean ± sample SD over the five class orderings at initialization seed 0. Cells in progress show their current count. Smoke runs are excluded.", ""]
    metrics = ("accuracy", "forgetting", "population", "dead", "near_dead", "task_overlap", "runtime")
    if groups:
        write_table(lines, ["Experiment", "Training", "k", "Splits", *[FIELDS[key] for key in metrics]],
                    [[*key, f"{len(runs)}/5", *[fmt([r[0][field] for r in runs], 1 if field == "runtime" else 3)
                                               for field in metrics]] for key, runs in groups.items()])
        lines += [f"[Per-split raw summary]({root}/split_results.csv) · [Machine-readable summary]({root}/summary.json)", ""]
        write_table(lines, ["Experiment", "Training", "k", *SPLITS],
                    [[*key, *[next((f"{run[0]['accuracy']:.4f}" for run in runs if run[0]["split"] == split), "—")
                              for split in SPLITS]] for key, runs in groups.items()])
        for stage in {r["stage"] for r in rows}:
            matched = [r for r in rows if r["stage"] == stage]
            addresses_match = len({r["initial_addresses"] for r in matched}) == 1
            outputs_match = len({r["initial_output"] for r in matched}) == 1
            lines += [f"Recorded {stage} initialization hashes agree for "
                      f"{'addresses and output weights' if addresses_match and outputs_match else 'output weights' if outputs_match else 'neither parameter tensor'}.", ""]
    else:
        lines += ["Full-grid results are pending. Smoke results are excluded.", ""]

    lines += ["## Sparsity and utilization analysis", "",
              "Training population fractions are based on actual positive post-inhibition activity. Hard Top-K membership is preserved separately in each epoch record.", ""]
    fields = ("train_population", "population", "development_inactive", "post_effective_inactive", "post_full_inactive")
    if groups:
        write_table(lines, ["Experiment", "Training", "k", *[FIELDS[f] for f in fields]],
                    [[*key, *[fmt([r[0][field] for r in runs], 6) for field in fields]] for key, runs in groups.items()])
    if groups:
        field_names = ("dead", "active_near_dead", "test_inactive", "test_near_dead")
        write_table(lines, ["Experiment", "Training", "k", *[FIELDS[name] for name in field_names]],
                    [[*key, *[fmt([r[0][field] for r in runs], 4) for field in field_names]]
                     for key, runs in groups.items()])
    lines += ["The dense GABA phase can make the historical dead ratio zero even when many neurons are inactive under the final checkpoint. The fixed test-set ratios measure this separate condition.", ""]
    lines += ["For GABA, the development phase ends at the first epoch averaging at most 2k active neurons. The strictly fully matured phase requires every coefficient to reach +1. Missing phase values indicate insufficient training after that milestone.", ""]
    for stage in ("nopre", "pretrain"):
        duration = root / f"annealing_{stage}.json"
        if duration.exists():
            values = read_json(duration)
            for k, cell in values.items():
                steps = cell["optimizer_steps"]
                epochs = f", {steps / 79:.2f} CIFAR-10 epochs" if stage == "nopre" else ""
                lines.append(f"- {stage}, k={k}, Tₐ = {steps:,} optimizer steps{epochs}. "
                             f"Baseline steps by split {cell['split_steps']}. Capped splits {cell['right_censored_splits'] or 'none'}.")
            lines.append("")
    gaba = [(key, runs) for key, runs in groups.items() if key[0] == "AUX-E1"]
    if gaba:
        write_table(lines, ["Experiment", "Training", "k", "Final fully matured fraction", "Splits reaching full maturation"],
                    [[*key, fmt([r[0]["final_maturity"] for r in runs]),
                      f"{sum(r[0]['final_maturity'] == 1 for r in runs)}/{len(runs)}"] for key, runs in gaba])

    lines += ["## Historical awareness analysis", "",
              "The differences below are paired within the same split. Positive accuracy differences favor the first arm. Positive forgetting differences indicate greater loss of earlier-task accuracy in that arm.", ""]
    pairs = []
    for stage in ("nopre", "pretrained"):
        for k in (1, 10):
            for question, a, b in CONTRASTS:
                lhs = {r[0]["split"]: r[0] for r in groups.get((a, stage, k), [])}
                rhs = {r[0]["split"]: r[0] for r in groups.get((b, stage, k), [])}
                common = sorted(lhs.keys() & rhs.keys())
                if common:
                    differences = [fmt([lhs[s][field] - rhs[s][field] for s in common])
                                   for field in ("accuracy", "forgetting", "dead", "eval_weighted_overlap", "prior_used")]
                    pairs.append([f"{a} − {b}", stage, k, len(common), *differences])
    if pairs:
        write_table(lines, ["Contrast", "Training", "k", "Paired splits", "Δ accuracy", "Δ forgetting",
                            "Δ dead", "Δ checkpoint weighted overlap", "Δ previously used activity"], pairs)

    lines += ["## Gradient and interference analysis", "",
              "Historical overlap compares activities recorded at different stages during training. Checkpoint overlap compares the same fixed test images under common weights. Their unweighted and frequency-weighted versions are available in the split summaries and snapshot arrays.", ""]
    if links and groups:
        diagnostics = []
        for key, runs in groups.items():
            gradients = [grad for run, _, _ in runs for grad in records(Path(run["path"]) / "gradients.jsonl")]
            positive = [grad for grad in gradients if grad["coefficient"] > 0]
            if positive:
                diagnostics.append([*key, len(positive), fmt([g["weighted_ratio"] for g in positive]),
                                    fmt([g["cosine"] for g in positive]),
                                    fmt([g["nonwinning_aux_gradient_neurons"] for g in positive], 1)])
        if diagnostics:
            write_table(lines, ["Experiment", "Training", "k", "Samples with λ > 0",
                                "Weighted norm ratio", "Cosine", "Inactive neurons receiving auxiliary gradients"], diagnostics)
    if len(rows) > 3 and np.std([r["eval_weighted_overlap"] for r in rows]) > 0 and np.std([r["forgetting"] for r in rows]) > 0:
        r = np.corrcoef([row["eval_weighted_overlap"] for row in rows], [row["forgetting"] for row in rows])[0, 1]
        lines += [f"Across the {len(rows)} available runs, final checkpoint weighted overlap and forgetting have Pearson r={r:.3f}. This descriptive correlation pools methods and k settings.", ""]

    lines += ["## Neuron placement analysis", "",
              "Nearest-class assignment uses cosine similarity to normalized fixed-set class centroids. Coverage uses the mean best-address cosine for examples from earlier tasks.", ""]
    if groups:
        fields = ("placement_after_task1", "first_task_placement", "coverage", "prior_used")
        write_table(lines, ["Experiment", "Training", "k", *[FIELDS[f] for f in fields]],
                    [[*key, *[fmt([r[0][field] for r in runs]) for field in fields]] for key, runs in groups.items()])

    lines += ["## Visualizations", ""]
    lines += [f"- [{label}]({path})" for label, path in links] if links else ["Plots will appear as runs complete."]
    lines += ["", "## Findings and limitations", "",
              "The paired tables test recovery versus fixed Top-K, comparisons with GABA, historical awareness and annealing. Read accuracy alongside forgetting, since an arm that learns a task poorly can also exhibit a small subsequent drop. The actual inference and whole-stream training sparsity table shows which comparisons operate at similar measured activity.", ""]
    lines += complete_findings(groups)
    lines += ["", "The requested matrix has no arm combining GABA with this exact raw-score softmax objective. Existing E5 experiments inform a different loss formulation. Split variation at seed 0 cannot establish equivalence or sensitivity to initialization."]
    if not any(r["stage"] == "pretrained" for r in rows):
        lines += ["The local ImageNet32 tensors needed for method-matched pretraining are unavailable, so the new comparisons cover random SDMLP initialization."]
    return "\n".join(lines) + "\n"


def plot_all(groups, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    links = []
    plot_dir = root / "plots"
    plot_dir.mkdir(exist_ok=True)
    colors = dict(zip(("AUX-E1", "AUX-E2", "AUX-E3", "AUX-E4a", "AUX-E4b", "AUX-E5a", "AUX-E5b"),
                      ("#222222", "#757575", "#0072b2", "#009e73", "#56b4e9", "#d55e00", "#cc79a7")))

    def save(fig, filename, label):
        path = plot_dir / f"{filename}.png"
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        links.append((label, path))

    def boundaries(axis):
        for epoch in (200, 400, 600, 800):
            axis.axvline(epoch, color=".82", lw=.8, zorder=0)

    for stage in ("nopre", "pretrained"):
        stage_groups = [(key, runs) for key, runs in groups.items() if key[1] == stage]
        if not stage_groups:
            continue

        def trajectories(filename, title, metrics):
            fig, axes = plt.subplots(len(metrics), 2, figsize=(12, 2.8 * len(metrics) + 0.7),
                                     squeeze=False, constrained_layout=True, sharex="col", sharey="row")
            for (method, _, k), runs in stage_groups:
                col = 0 if k == 1 else 1
                for i, (name, get) in enumerate(metrics):
                    values = [[float("nan") if get(row) is None else get(row) for row in epochs]
                              for _, epochs, _ in runs]
                    average = np.asarray(values, dtype=float).mean(0)
                    axes[i, col].plot(range(1, len(average) + 1), average, color=colors[method], label=method)
                    axes[i, col].set_ylabel(name)
            for col, k in enumerate((1, 10)):
                axes[0, col].set_title(f"k = {k}")
                axes[-1, col].set_xlabel("CIFAR-10 epoch")
                for axis in axes[:, col]:
                    boundaries(axis)
            for axis in axes[0]:
                if axis.get_legend_handles_labels()[0]:
                    axis.legend(loc="best", fontsize=7)
            fig.suptitle(f"{title} · {stage}")
            save(fig, f"{stage}_{filename}", f"{title} ({stage})")

        trajectories("task_accuracy", "Accuracy by test task", [
            (f"Task {task+1} accuracy", lambda row, task=task: row["task_accuracy"][task]) for task in range(5)
        ])
        trajectories("accuracy_forgetting", "Accuracy and forgetting", [
            ("All-class accuracy", lambda row: row["validation_accuracy"]),
            ("Seen-task average accuracy", lambda row: row["seen_task_accuracy"]),
            ("Mean forgetting", lambda row: row["mean_forgetting"]),
        ])
        trajectories("losses", "Training loss components", [
            ("Classification", lambda row: row["classification_loss"]),
            ("Auxiliary, unweighted", lambda row: row["auxiliary_loss"]),
            ("Auxiliary, weighted", lambda row: row["weighted_auxiliary_loss"]),
            ("Total", lambda row: row["total_loss"]),
        ])
        trajectories("sparsity", "Population activity and neuron inactivity", [
            ("Active fraction, training", lambda row: row["training_epoch"]["population_active_fraction"]),
            ("Active fraction, inference", lambda row: row["inference_population_active_fraction"]),
            ("Historical dead ratio", lambda row: row["training_cumulative"]["inactive_neuron_ratio"]),
            ("Below near-dead cutoff incl. zeros", lambda row: row["training_cumulative"]["below_uniform_cutoff_ratio"]),
            ("Near-dead ratio, active only", lambda row: row["training_cumulative"]["near_dead_ratio"]),
            ("Task-specific inactive ratio", lambda row: row["training_task"]["inactive_neuron_ratio"]),
        ])
        if any(key[0] == "AUX-E1" for key, _ in stage_groups):
            trajectories("gaba", "GABA maturation", [
                ("Excitatory fraction", lambda row: row.get("gaba", {}).get("excitatory")),
                ("Inhibitory fraction", lambda row: row.get("gaba", {}).get("inhibitory")),
                ("Fully matured fraction", lambda row: row.get("gaba", {}).get("matured")),
            ])

        for k in (1, 10):
            cells = [(key[0], runs) for key, runs in stage_groups if key[2] == k]
            if not cells:
                continue
            # Use the same split in each panel so neuron identities and task order can be compared.
            panels = [(method, runs) for method, runs in cells if any(run[0]["split"] == "ordinal" for run in runs)]
            if panels:
                fig, axes = plt.subplots(len(panels), 5, figsize=(16, 2.2 * len(panels)),
                                         squeeze=False, constrained_layout=True)
                for row, (method, runs) in enumerate(panels):
                    representative = next(item[0] for item in runs if item[0]["split"] == "ordinal")
                    with np.load(Path(representative["path"]) / "snapshots/final.npz") as arrays:
                        counts = arrays["train_counts"]
                        axes[row, 0].imshow(np.log10(1 + counts), aspect="auto", cmap="magma")
                        axes[row, 0].set_ylabel(method)
                        axes[row, 0].set_xlabel("Neuron index")
                        axes[row, 0].set_yticks(range(5), labels=range(1, 6))
                        for col, key in enumerate(("train_jaccard", "train_weighted_overlap", "eval_jaccard",
                                                    "eval_weighted_overlap"), 1):
                            heat = axes[row, col].imshow(arrays[key], vmin=0, vmax=1, cmap="viridis")
                            axes[row, col].set_xticks(range(5), labels=range(1, 6))
                            axes[row, col].set_yticks(range(5), labels=range(1, 6))
                for axis, title in zip(axes[0], ("Log training counts", "Training Jaccard", "Training weighted",
                                                  "Checkpoint Jaccard", "Checkpoint weighted")):
                    axis.set_title(title)
                fig.colorbar(heat, ax=axes[:, 1:], location="right", label="Overlap")
                fig.suptitle(f"Neuron utilization and task overlap · {stage} · ordinal · k={k}")
                save(fig, f"{stage}_k{k}_overlap", f"Utilization heatmaps and overlap matrices ({stage}, k={k})")

            fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), constrained_layout=True, sharey=True)
            bins = np.linspace(-8, 0, 33)
            for method, runs in cells:
                histograms = [[], []]
                for run, _, _ in runs:
                    with np.load(Path(run["path"]) / "snapshots/final.npz") as arrays:
                        train_rates = arrays["train_counts"].sum(0) / arrays["train_examples"].sum()
                        eval_rates = arrays["eval_counts"].sum(0) / 10_000
                        for rows, values in zip(histograms, (train_rates, eval_rates)):
                            rows.append(np.histogram(np.log10(np.maximum(values, 1e-8)), bins)[0] / 1000)
                for axis, rows in zip(axes, histograms):
                    axis.stairs(np.mean(rows, axis=0), bins, label=method, color=colors[method])
            for axis, label in zip(axes, ("Training stream", "Fixed inference set")):
                axis.set_title(label)
                axis.set_xlabel("log₁₀ lifetime active fraction (zero at left edge)")
            axes[0].set_ylabel("Fraction of neurons")
            axes[0].legend(fontsize=7)
            save(fig, f"{stage}_k{k}_lifetime", f"Lifetime activity distributions ({stage}, k={k})")

        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        for (method, _, k), runs in stage_groups:
            for col, sparsity in enumerate(("population", "train_population")):
                for row, metric in enumerate(("accuracy", "forgetting")):
                    x = [100 * run[0][sparsity] for run in runs]
                    y = [run[0][metric] for run in runs]
                    axes[row, col].scatter(x, y, color=colors[method], alpha=.75, s=22,
                                           marker="o" if k == 1 else "^", label=f"{method}, k={k}")
                    axes[row, col].set_xlabel(f"{FIELDS[sparsity]} (%)")
                    axes[row, col].set_ylabel(FIELDS[metric])
        axes[0, 0].legend(fontsize=7, ncol=2)
        save(fig, f"{stage}_measured_sparsity", f"Accuracy and forgetting versus measured sparsity ({stage})")

        def event_curves(name, label, metrics, includes_first=False):
            fig, axes = plt.subplots(len(metrics), 2, figsize=(11, 2.8 * len(metrics) + .7),
                                     squeeze=False, constrained_layout=True, sharex="col", sharey="row")
            tasks = range(1 if includes_first else 2, 6)
            for (method, _, k), runs in stage_groups:
                col = 0 if k == 1 else 1
                for i, (ylabel, get) in enumerate(metrics):
                    points = [mean_optional([get(run[2][task-1]) for run in runs]) for task in tasks]
                    axes[i, col].plot(list(tasks), [point if point is not None else float("nan") for point in points],
                                      marker="o", color=colors[method], label=method)
                    axes[i, col].set_ylabel(ylabel)
            for col, k in enumerate((1, 10)):
                axes[0, col].set_title(f"k = {k}")
                axes[-1, col].set_xlabel("Task end")
                axes[-1, col].set_xticks(list(tasks))
                if axes[0, col].get_legend_handles_labels()[0]:
                    axes[0, col].legend(fontsize=7)
            save(fig, f"{stage}_{name}", f"{label} ({stage})")

        event_curves("recruitment", "Neuron recruitment", [
            ("Previously unused", lambda r: r["previously_unused_recruited"]),
            ("Previously underused", lambda r: r["previously_underused_recruited"]),
            ("Previously dormant", lambda r: r["previously_dormant_recruited"]),
            ("Activity on previously used neurons", lambda r: r["previously_used_activation_fraction"]),
        ])
        event_curves("placement", "Address placement and class coverage", [
            ("Addresses nearest task 1", lambda r: r["task_one_address_fraction"]),
            ("Old-class cosine coverage", lambda r: r["old_class_coverage"]),
            ("Minimum class coverage", lambda r: min(r["class_coverage"])),
        ], includes_first=True)
        event_curves("drift", "Address and output drift", [
            (f"{layer.title()} · {group.replace('_', ' ')}",
             lambda r, layer=layer, group=group: r.get("drift_groups", {}).get(group, {}).get(layer))
            for layer in ("address", "output")
            for group in ("previously_high", "previously_underused", "previously_inactive", "earlier_specialists")
        ])

        fig, axes = plt.subplots(2, 2, figsize=(12, 6), squeeze=False, constrained_layout=True, sharex="col", sharey="row")
        has_gradients = False
        for (method, _, k), runs in stage_groups:
            by_epoch = defaultdict(list)
            for run, _, _ in runs:
                for sample in records(Path(run["path"]) / "gradients.jsonl"):
                    by_epoch[sample["epoch"] + 1].append(sample)
            if not by_epoch:
                continue
            has_gradients = True
            col = 0 if k == 1 else 1
            for row, field, label in ((0, "weighted_ratio", "Weighted gradient norm ratio"),
                                      (1, "cosine", "Aux/CE gradient cosine")):
                x = sorted(by_epoch)
                axes[row, col].plot(x, [statistics.mean(item[field] for item in by_epoch[e]) for e in x],
                                    color=colors[method], label=method)
                axes[row, col].set_ylabel(label)
        if has_gradients:
            for col, k in enumerate((1, 10)):
                axes[0, col].set_title(f"k = {k}")
                axes[-1, col].set_xlabel("CIFAR-10 epoch")
                for axis in axes[:, col]:
                    boundaries(axis)
                if axes[0, col].get_legend_handles_labels()[0]:
                    axes[0, col].legend(fontsize=7)
            save(fig, f"{stage}_gradients", f"Gradient norm ratio and alignment ({stage})")
        else:
            plt.close(fig)
    return links


def update(args, plots):
    groups = defaultdict(list)
    for stage in ("nopre", "pretrained"):
        for path in sorted((args.root / stage).glob("*/*/*/seed0/complete.json")):
            run = read_run(path.parent)
            if run is not None:
                key = tuple(run[0][field] for field in ("experiment", "stage", "k"))
                groups[key].append(run)
    rows = [run[0] for runs in groups.values() for run in runs]
    write_csv(args.root / "split_results.csv", rows)
    atomic_json(args.root / "summary.json", dict(
        runs=rows,
        cells=[dict(experiment=key[0], stage=key[1], k=key[2], splits=len(runs),
                    metrics={name: dict(
                        mean=mean_optional([run[0][name] for run in runs]),
                        sd=statistics.stdev(values) if len(values := [
                            run[0][name] for run in runs if run[0][name] is not None
                        ]) > 1 else None,
                    ) for name in FIELDS}) for key, runs in groups.items()],
    ))
    links = plot_all(groups, args.root) if plots and groups else []
    source = args.report.read_text()
    start = "<!-- AUX_RESULTS_START -->"
    end = "<!-- AUX_RESULTS_END -->"
    prefix, _, remaining = source.partition(start)
    _, _, suffix = remaining.partition(end)
    if start not in source or end not in remaining:
        raise ValueError("AUX report markers missing")
    temporary = args.report.with_suffix(".md.tmp")
    temporary.write_text(prefix + start + "\n\n" + markdown(groups, args.root, links) + "\n" + end + suffix)
    temporary.replace(args.report)
    print(f"Report updated with {len(rows)} completed split runs and {len(links)} plots.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/aux_loss"))
    parser.add_argument("--report", type=Path, default=Path("AUX_LOSS_EXPERIMENTS.md"))
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--watch", type=int, metavar="EXPECTED_RUNS",
                        help="refresh on completed runs, then generate figures")
    args = parser.parse_args()
    if args.watch is None:
        update(args, plots=not args.no_plots)
        return
    previous = -1
    while True:
        done = sum(len(list((args.root / stage).glob("*/*/*/seed0/complete.json")))
                   for stage in ("nopre", "pretrained"))
        if done != previous:
            update(args, plots=done >= args.watch and not args.no_plots)
            previous = done
        if done >= args.watch:
            break
        log = args.root / "suite.log"
        if log.exists() and "RuntimeError:" in log.read_text():
            raise RuntimeError(f"Experiment suite failed; see {log}")
        time.sleep(45)


if __name__ == "__main__":
    main()
