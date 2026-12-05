"""E2 summary across the 5 class splits: one panel per metric, one grey line per split joining the 3 arms.
  MPLCONFIGDIR=$TMPDIR .venv/bin/python analysis/plots/plot_heldout.py analysis/page/fig_heldout_splits.png"""
import json, statistics as st, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
VEH = {0, 1, 8, 9}
ARMS = [("full", "short200_preep50_s0", "#338ced"), ("no\nvehicles", "short200_preep50_noveh_s0", "#e76624"),
        ("control", "short200_preep50_randctrl_s0", "#00a888")]
SPL = ["", "_split3", "_split15", "_split27", "_split97"]
def per(rd):
    rec = [json.loads(l) for l in open(f"runs/{rd}/metrics.jsonl") if '"task_end"' in l or '"learning_speed"' in l]
    te = sorted([r for r in rec if r["type"] == "task_end"], key=lambda r: r["task"])
    ls = [r for r in rec if r["type"] == "learning_speed"]
    split = json.load(open(f"runs/{rd}/config.json"))["task_split"]
    P = [{int(k): v for k, v in r["per_class_acc"].items()} for r in te]
    dv, do = [], []
    for t in range(1, 5):
        if VEH & set(split[t]):
            for tp in range(t):
                for c in split[tp]: (dv if c in VEH else do).append(P[t-1][c] - P[t][c])
    return [st.mean(r["test_acc_current_task"] for r in ls if r["epoch_in_task"] == 10 and VEH & set(split[r["task"]])),
            st.mean(dv), st.mean(do),
            st.mean(P[4][c] for c in VEH), st.mean(P[4][c] for c in range(10) if c not in VEH)]
TITLES = ["vehicle tasks: acc\nafter 10 epochs", "drop of old vehicle classes\nduring a vehicle task",
          "drop of old non-vehicle classes\nduring a vehicle task", "final acc,\nvehicle classes", "final acc,\nother classes"]
D = [[per(rd + s) for s in SPL] for _, rd, _ in ARMS]
BG, INK, MUT, GRID = "#101211", "#cdd3cc", "#8a938b", "#232825"
plt.rcParams.update({"font.family": "monospace", "font.size": 10, "text.color": INK, "axes.labelcolor": MUT,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.edgecolor": "#3f4a43"})
fig, axs = plt.subplots(1, 5, figsize=(16, 4), facecolor=BG)
for m, ax in enumerate(axs):
    ax.set_facecolor(BG); ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for s in range(5): ax.plot(range(3), [D[a][s][m] for a in range(3)], color="#5d6a61", lw=1, zorder=1)
    for a, (name, _, col) in enumerate(ARMS):
        ys = [D[a][s][m] for s in range(5)]
        ax.scatter([a]*5, ys, s=34, color=col, edgecolor=BG, lw=1.5, zorder=3)
        mu = st.mean(ys); ax.hlines(mu, a-.22, a+.22, color=col, lw=2.2, zorder=2)
        ax.annotate(f"{mu:.2f}", (a+.26, mu), va="center", fontsize=9, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for n, _, _ in ARMS], fontsize=9); ax.set_xlim(-.4, 2.7)
    ax.set_title(TITLES[m], fontsize=10, color=INK, loc="left")
fig.suptitle("5 class splits per arm · dot = one split, grey line joins the same split, bar = mean", x=.01, ha="left", color=MUT, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, .93), w_pad=3); fig.savefig(sys.argv[1], dpi=110, facecolor=BG)
