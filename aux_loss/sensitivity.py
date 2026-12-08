"""Execute and report the one-parameter ordinal AUX sensitivity study."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

import numpy as np

METHODS = ("AUX-E3", "AUX-E4a")
REFERENCES = ("AUX-E1", "AUX-E2")
BASE = (0.01, 1.0)
VALUES = {"lambda": (0.01, 0.1, 0.5, 1.0, 2.0), "temperature": (1.0, 0.5, 0.1, 0.05, 0.01)}
ROOT = Path("runs/aux_loss_sensitivity")
PREVIOUS = Path("runs/aux_loss")
REPORT = Path("AUX_LOSS_SENSITIVITY.md")


def read_json(path):
    return json.loads(path.read_text())


def journal(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def design():
    for method in METHODS:
        yield method, *BASE
        for value in VALUES["lambda"][1:]:
            yield method, value, BASE[1]
        for value in VALUES["temperature"][1:]:
            yield method, BASE[0], value


def run_directory(root, method, lmb, tau):
    return root / method / f"lambda_{lmb:g}_tau_{tau:g}"


def match(cfg, reference):
    keys = ("stage", "k", "split", "seed", "epochs_per_task", "tasks", "max_batches", "anneal_steps",
            "width", "lr", "optimizer", "momentum", "batch_size", "gradient_clip", "split_classes",
            "initial_addresses_sha256", "initial_output_sha256", "training_data_sha256", "test_data_sha256",
            "device", "torch_version")
    return all(cfg.get(key) == reference[key] for key in keys)


def discover(root):
    reference = read_json(PREVIOUS / "nopre/AUX-E3/k1/ordinal/seed0/config.json")
    valid = {}
    cases = set(design()) | {(name, 0, None) for name in REFERENCES}
    for base in (PREVIOUS, root):
        for file in sorted(base.rglob("complete.json")):
            path = file.parent
            if not (path / "config.json").exists():
                continue
            cfg = read_json(path / "config.json")
            case = (cfg["experiment"], cfg["coefficient"], cfg["temperature"])
            if case not in cases or case in valid or not match(cfg, reference):
                continue
            expected_threshold = 500_000 if case[0] == "AUX-E1" else None
            if cfg["threshold"] != expected_threshold or read_json(file)["stage_optimizer_steps"] != 79000:
                continue
            if all((path / required).is_file() for required in
                   ("epochs.jsonl", "snapshots/final.json", "snapshots/final.npz", "checkpoints/final.pt")):
                valid[case] = path
    return valid


def launch(root, case):
    method, lmb, tau = case
    path = run_directory(root, *case)
    if path.exists():
        attempt = 2
        while path.with_name(f"{path.name}_attempt{attempt}").exists():
            attempt += 1
        path = path.with_name(f"{path.name}_attempt{attempt}")
    log = root / "logs" / f"{method}_{path.name}.log"
    command = [sys.executable, "-m", "aux_loss.run", method, "--k", "1", "--split", "ordinal",
               "--seed", "0", "--stage", "nopre", "--epochs", "200", "--tasks", "5", "--lightweight",
               "--coefficient", str(lmb), "--temperature", str(tau), "--output", str(path)]
    print("Starting", path, flush=True)
    with log.open("x") as stream:
        stream.write(shlex.join(command) + "\n")
        stream.flush()
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    print("Finished", path, flush=True)


def load(path):
    cfg = read_json(path / "config.json")
    final = read_json(path / "snapshots/final.json")
    # Older epoch files also contain compressed utilization vectors. Retain the curves only.
    epochs = [(line["validation_accuracy"], line["task_accuracy"], line["mean_forgetting"])
              for line in journal(path / "epochs.jsonl")]
    assert len(epochs) == 1000
    assert abs(epochs[-1][0] - final["validation_accuracy"]) < 1e-7
    assert abs(epochs[-1][2] - final["mean_forgetting"]) < 1e-7
    with np.load(path / "snapshots/final.npz") as matrices:
        jaccard = matrices["eval_jaccard"]
        weighted = matrices["eval_weighted_overlap"]
    offdiag = np.triu_indices(5, 1)
    ratios = [r["weighted_ratio"] for r in journal(path / "gradients.jsonl") if r["coefficient"] > 0]
    return dict(
        method=cfg["experiment"], coefficient=cfg["coefficient"], temperature=cfg["temperature"],
        final_accuracy=final["validation_accuracy"], forgetting=final["mean_forgetting"],
        jaccard=float(jaccard[offdiag].mean()), weighted=float(weighted[offdiag].mean()),
        median_gradient_ratio=statistics.median(ratios) if ratios else None,
        gradient_samples=len(ratios), epochs=epochs, matrix=weighted, path=path, command=cfg["command"],
    )


def cases_for(method, dimension):
    for value in VALUES[dimension]:
        yield (method, value, BASE[1]) if dimension == "lambda" else (method, BASE[0], value)


def plot(results, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = root / "plots"
    directory.mkdir(exist_ok=True)
    labels = {"AUX-E3": "AUX-E3 · batch-wise", "AUX-E4a": "AUX-E4a · cumulative",
              "AUX-E1": "AUX-E1 · GABA", "AUX-E2": "AUX-E2 · fixed Top-K"}
    colors = {"AUX-E3": "#0072b2", "AUX-E4a": "#d55e00", "AUX-E1": "#20252b", "AUX-E2": "#747e89"}
    ticks = {"lambda": "Auxiliary coefficient (λ)", "temperature": "Softmax temperature (τ)"}
    links = []
    plotted = ("#6a7784", "#009e73", "#0072b2", "#d55e00", "#aa4488")

    def save(fig, name, title):
        path = directory / (name + ".png")
        temporary = path.with_suffix(".tmp.png")
        fig.savefig(temporary, dpi=150, bbox_inches="tight")
        plt.close(fig)
        os.replace(temporary, path)
        links.append((title, path))

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), sharex=True, sharey=True, layout="constrained")
    for row, method in enumerate(METHODS):
        for col, dimension in enumerate(VALUES):
            ax = axes[row, col]
            for baseline in REFERENCES:
                values = np.array([entry[0] for entry in results[(baseline, 0, None)]["epochs"]])
                ax.plot(range(1, len(values) + 1), values, color=colors[baseline], ls="--",
                        lw=1.1, label=labels[baseline])
            for idx, (value, case) in enumerate(zip(VALUES[dimension], cases_for(method, dimension))):
                values = [entry[0] for entry in results[case]["epochs"]]
                ax.plot(range(1, len(values) + 1), values, color=plotted[idx], lw=1,
                        label=f"{'λ' if dimension == 'lambda' else 'τ'}={value:g}")
            for boundary in (200, 400, 600, 800):
                ax.axvline(boundary, color=".84", lw=.8, zorder=0)
            ax.set_title(f"{labels[method]} — {ticks[dimension]}", loc="left")
            ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left")
    fig.supxlabel("Continual-learning epoch")
    fig.supylabel("All-class validation accuracy")
    save(fig, "validation_accuracy", "Validation accuracy throughout training")

    def sensitivity(ax, dimension, metric):
        for method in METHODS:
            values = [results[case][metric] for case in cases_for(method, dimension)]
            ax.plot(VALUES[dimension], values, "-o", lw=1.5, color=colors[method], label=labels[method])
        for baseline in REFERENCES:
            ax.axhline(results[(baseline, 0, None)][metric], ls="--", lw=1.1, color=colors[baseline],
                       label=labels[baseline])
        ax.set_xscale("log")
        ax.set_xticks(VALUES[dimension], labels=[f"{v:g}" for v in VALUES[dimension]])
        ax.minorticks_off()
        ax.grid(axis="y", color=".91")
        ax.set_xlabel(ticks[dimension])
        ax.legend(fontsize=8, frameon=False)

    for dimension in VALUES:
        fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
        sensitivity(ax, dimension, "final_accuracy")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Final validation accuracy")
        save(fig, f"accuracy_vs_{dimension}", f"Final validation accuracy versus {dimension}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, layout="constrained")
    for ax, dimension in zip(axes, VALUES):
        sensitivity(ax, dimension, "forgetting")
    axes[0].set_ylabel("Mean forgetting")
    save(fig, "forgetting_sensitivity", "Mean forgetting versus lambda and temperature")

    fig, axes = plt.subplots(5, 5, figsize=(12, 11), layout="constrained")
    rows = [[(name, 0, None) for name in REFERENCES],
            *[list(cases_for(method, dimension)) for method in METHODS for dimension in VALUES]]
    for row, cases in enumerate(rows):
        for col, ax in enumerate(axes[row]):
            if col >= len(cases):
                ax.set_axis_off()
                continue
            method, lmb, tau = case = cases[col]
            matrix = results[case]["matrix"]
            heat = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
            name = labels[method] if row == 0 else f"{method} · λ={lmb:g}, τ={tau:g}"
            ax.set_title(name, fontsize=8)
            ax.set_xticks(range(5), labels=range(1, 6), fontsize=7)
            ax.set_yticks(range(5), labels=range(1, 6), fontsize=7)
            if col == 0:
                ax.set_ylabel("Task")
    fig.colorbar(heat, ax=axes, shrink=.75, label="Frequency-weighted overlap")
    save(fig, "checkpoint_weighted_overlap", "Final checkpoint weighted overlap matrices")
    return links


def report(root):
    paths = discover(root)
    results = {case: load(path) for case, path in paths.items()}
    new_count = sum(case[1:] != BASE and case[0] in METHODS for case in results)
    ordered = [(name, 0, None) for name in REFERENCES] + list(design())
    complete = len(results) == len(ordered)
    lines = [
        "# Auxiliary loss hyperparameter sensitivity", "",
        f"**Progress.** {new_count}/16 nondefault settings complete. Four ordinal AUX results are reused "
        "for the two original settings and the GABA and fixed Top-K references.", "",
        "## Protocol", "",
        "AUX-E3 uses per-batch hard-selection frequencies. AUX-E4a uses cumulative top-k selections through "
        "the current batch. Both apply softmax over pre-inhibition address scores and train with fixed subtractive "
        "Top-K from the first update. GABA is enabled only for the reused AUX-E1 reference (s = 500,000).", "",
        "Each run uses 1,000 neurons, k=1, the ordinal class ordering, seed 0, and frozen 256-dimensional ConvMixer "
        "CIFAR-10 embeddings. SGD uses learning rate 0.05, zero momentum, batch size 128, gradient norm clipping "
        "at 1.0, nonnegative weights, and L2-normalized inputs and addresses. Five consecutive two-class tasks run "
        "for 200 epochs each (79,000 updates). Epoch validation uses the ten-class head and a read-only forward.", "",
        "The lambda study holds τ=1.0 and uses λ∈{0.01, 0.1, 0.5, 1.0, 2.0}. The temperature study holds λ=0.01 "
        "and uses τ∈{1.0, 0.5, 0.1, 0.05, 0.01}. The common default appears once per method.", "",
        "The lightweight runs retain per-epoch all-class and task-wise accuracy, forgetting, sampled gradients, "
        "one final checkpoint, and final test-set overlap. The table averages the ten off-diagonal task pairs. "
        "Forgetting uses the highest validation accuracy reached since each earlier task was introduced. "
        "Gradient ratios are medians from one batch sampled at task epochs 1, 2, 25, 50, and every 25 thereafter.", "",
        "## Results", "",
        "| Method | Lambda | Temperature | Final accuracy | Mean forgetting | Checkpoint Jaccard | Checkpoint weighted overlap | Median gradient ratio |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, lmb, tau in ordered:
        row = results.get((method, lmb, tau))
        values = [f"{row[key]:.4f}" for key in ("final_accuracy", "forgetting", "jaccard", "weighted")] if row else ["—"] * 4
        ratio = row["median_gradient_ratio"] if row else None
        tau_label = f"{tau:g}" if tau else "—"
        reuse = " (reused)" if lmb == 0 or (lmb, tau) == BASE else ""
        lines.append("| " + " | ".join([method + reuse, f"{lmb:g}", tau_label, *values,
                                         f"{ratio:.3%}" if ratio is not None else "—"]) + " |")
    lines += ["", f"[Machine-readable results]({root}/summary.csv)", "", "## Analysis", ""]
    if complete:
        fixed = results[("AUX-E2", 0, None)]
        gaba = results[("AUX-E1", 0, None)]
        for method in METHODS:
            original = results[(method, *BASE)]
            for dimension in VALUES:
                tested = [results[case] for case in cases_for(method, dimension)]
                best = max(tested, key=lambda row: row["final_accuracy"])
                value = best["coefficient"] if dimension == "lambda" else best["temperature"]
                delta = 100 * (best["final_accuracy"] - original["final_accuracy"])
                ratios = [row["median_gradient_ratio"] for row in tested]
                lines.append(f"- **{method}, {dimension}.** Best observed value {value:g} gave "
                             f"{best['final_accuracy']:.3f} accuracy ({delta:+.1f} percentage points versus the "
                             f"original setting) and {best['forgetting']:.3f} forgetting. Median gradient ratios "
                             f"across the tested settings ranged from {min(ratios):.2%} to {max(ratios):.2%}.")
        best = max((row for row in results.values() if row["method"] in METHODS),
                   key=lambda row: row["final_accuracy"])
        cold_batch = results[("AUX-E3", BASE[0], min(VALUES["temperature"]))]
        cold_history = results[("AUX-E4a", BASE[0], min(VALUES["temperature"]))]
        history_default = results[("AUX-E4a", *BASE)]
        batch_acquisition = statistics.mean(cold_batch["epochs"][200 * (t + 1) - 1][1][t] for t in range(5))
        cold_task_one = cold_history["epochs"][199][1][0]
        default_task_one = history_default["epochs"][199][1][0]
        lines += ["", f"At τ={cold_history['temperature']:g}, final accuracy was {cold_history['final_accuracy']:.3f} "
                  f"with cumulative usage and {cold_batch['final_accuracy']:.3f} with batch-wise usage. The cumulative "
                  f"run improved final forgetting by {history_default['forgetting'] - cold_history['forgetting']:.3f} "
                  f"versus its default, while its own-task accuracy at the end of task 1 fell from "
                  f"{default_task_one:.3f} to {cold_task_one:.3f}. The cold batch-wise run's mean accuracy on "
                  f"each task at the end of learning it was {batch_acquisition:.3f}. Its small forgetting value "
                  "coincided with weak task acquisition.", ""]
        lines += ["", f"The best observed auxiliary setting reached {best['final_accuracy']:.3f} accuracy "
                  f"versus {fixed['final_accuracy']:.3f} for fixed Top-K and {gaba['final_accuracy']:.3f} for GABA. "
                  "These values describe one class ordering and one seed. The same validation data were used to "
                  "compare settings, so the best observed result is exploratory.", ""]
    else:
        lines += ["The full comparison will be available when the pending runs finish.", ""]
    if complete:
        lines += ["## Figures", "", *[f"- [{label}]({path})" for label, path in plot(results, root)], ""]
    lines += ["## Exact execution commands", "",
              "Run the complete study from the checkout root with:", "",
              "```sh", ".aux-venv/bin/python -m aux_loss.sensitivity --workers 6", "```", "",
              "The individual commands and their saved run directories follow.", ""]
    for case in ordered:
        if case in results:
            row = results[case]
            label = row["method"]
            if row["temperature"] is not None:
                label += f" · λ={row['coefficient']:g} · τ={row['temperature']:g}"
            lines += [f"- [{label}]({row['path']}/config.json)",
                      f"  `{shlex.join(row['command'])}`"]
    temp = REPORT.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines) + "\n")
    os.replace(temp, REPORT)
    fields = ("method", "coefficient", "temperature", "final_accuracy", "forgetting", "jaccard",
              "weighted", "median_gradient_ratio", "gradient_samples", "path")
    target = root / "summary.csv"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results[case] for case in ordered if case in results)
    os.replace(temporary, target)
    print(f"Report updated with {new_count}/16 new runs complete.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    existing = discover(ROOT)
    required = {(name, 0, None) for name in REFERENCES} | {(name, *BASE) for name in METHODS}
    if not required.issubset(existing):
        raise RuntimeError("A matching completed ordinal reference is missing")
    report(ROOT)
    if args.report_only:
        return
    missing = sorted(set(design()) - existing.keys())
    print(f"Reusing {len(existing)} matching runs. Starting {len(missing)} missing settings.", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(launch, ROOT, case): case for case in missing}
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as exc:
                failures.append((jobs[job], str(exc)))
                print(failures[-1], flush=True)
            report(ROOT)
    if failures:
        raise RuntimeError(f"Sensitivity runs failed: {failures}")


if __name__ == "__main__":
    main()
