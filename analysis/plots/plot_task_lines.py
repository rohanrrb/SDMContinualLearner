"""Per-task test accuracy through CL training, one panel per run (small multiples).
  .venv/bin/python analysis/plots/plot_task_lines.py OUT.png "Label=runs/<run_id>.log" ...
Vehicle tasks (airplane/automobile/ship/truck in the task) are shaded."""
import ast, json, re, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BG, INK, MUT, GRID, RULE, BAND = "#101211", "#cdd3cc", "#8a938b", "#232825", "#3f4a43", "#1a211d"
COL = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]  # validated on #101211 (dataviz validator)
CN = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
VEH = {0, 1, 8, 9}
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": INK, "axes.labelcolor": MUT,
                     "xtick.color": MUT, "ytick.color": MUT, "font.size": 9, "font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"]})

def load(log):
    rows = []
    for l in open(log):
        if l.startswith("{'val/loss'"):
            d = ast.literal_eval(re.sub(r"tensor\(([^)]*)\)", r"\1", l.strip()))
            rows.append([d.get(f"val/accuracy_split_{i}") for i in range(5)])
    cfg = json.load(open(log[:-4] + "/config.json"))
    return rows, cfg["task_split"]

def main(out, specs):
    fig, axes = plt.subplots(len(specs), 1, figsize=(11, 2.9 * len(specs)), squeeze=False)
    summary = {}
    for ax, spec in zip(axes[:, 0], specs):
        label, log = spec.split("=", 1)
        rows, split = load(log); n = len(rows); E = n // 5
        for t in range(5):
            if VEH & set(split[t]):
                ax.axvspan(t * E, (t + 1) * E, color=BAND, lw=0)
            if t: ax.axvline(t * E, color=RULE, lw=0.8)
        ends = []
        for t in range(5):
            xs = [i + 1 for i in range(n) if rows[i][t] is not None]
            ys = [rows[i][t] for i in range(n) if rows[i][t] is not None]
            ax.plot(xs, ys, color=COL[t], lw=1.6, solid_capstyle="round")
            ends.append([ys[-1], t])
        ends.sort(); gap = 0.065  # push end labels apart so none overlap
        for i in range(1, 5):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for y, t in ends:
            ax.annotate(f"{t+1}: {CN[split[t][0]]}, {CN[split[t][1]]}", (n, rows[-1][t]), xytext=(n * 1.012, y),
                        textcoords="data", va="center", color=INK, fontsize=8,
                        arrowprops=dict(arrowstyle="-", color=COL[t], lw=.8, shrinkA=0, shrinkB=0))
        for t in range(5):  # span header = the task's classes, in its line's colour
            ax.text((t + .5) * E, 1.075, f"{t+1} · {CN[split[t][0]]}, {CN[split[t][1]]}",
                    ha="center", color=COL[t], fontsize=8.5, fontweight="bold", transform=ax.get_xaxis_transform())
            if VEH & set(split[t]):
                ax.text((t + .5) * E, 1.02, "vehicle" + ("s" if set(split[t]) <= VEH else " + animal"),
                        ha="center", color=MUT, fontsize=7.5, transform=ax.get_xaxis_transform())
        ax.set_xlim(0, n * 1.16); ax.set_ylim(0, 1.08)
        ax.set_title(label, loc="left", color=INK, fontsize=10, pad=26) if label else None
        ax.set_ylabel("test accuracy"); ax.grid(axis="y", color=GRID, lw=.8)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(RULE)
        # drop of each earlier task during the last task (end of task 4 -> end of task 5)
        a4, a5 = rows[4 * E - 1], rows[n - 1]
        summary[label] = {f"task{t+1}": round(a5[t] - a4[t], 3) for t in range(4)}
    axes[-1, 0].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(out, dpi=130, facecolor=BG)
    print(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
