"""E2 result as two grouped bar panels (mean over 5 splits, error bar = SEM across splits).
  MPLCONFIGDIR=$TMPDIR .venv/bin/python analysis/plots/plot_heldout_bars.py analysis/page/fig_heldout.png"""
import json, statistics as st, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
VEH = {0, 1, 8, 9}
ARMS = [("full pre-training", "short200_preep50_s0", "#338ced"), ("no vehicles", "short200_preep50_noveh_s0", "#e76624")]
SPL = ["", "_split3", "_split15", "_split27", "_split97"]
def per(rd):
    te = sorted([json.loads(l) for l in open(f"runs/{rd}/metrics.jsonl") if '"task_end"' in l], key=lambda r: r["task"])
    split = json.load(open(f"runs/{rd}/config.json"))["task_split"]
    P = [{int(k): v for k, v in r["per_class_acc"].items()} for r in te]
    dv, do = [], []
    for t in range(1, 5):
        if VEH & set(split[t]):
            for tp in range(t):
                for c in split[tp]: (dv if c in VEH else do).append(P[t-1][c] - P[t][c])
    return dict(lost_veh=st.mean(dv), lost_oth=st.mean(do),
                fin_veh=st.mean(P[4][c] for c in VEH), fin_oth=st.mean(P[4][c] for c in range(10) if c not in VEH))
D = {name: [per(rd + s) for s in SPL] for name, rd, _ in ARMS}
BG, INK, MUT, GRID = "#101211", "#cdd3cc", "#8a938b", "#232825"
plt.rcParams.update({"font.family": "monospace", "font.size": 10, "text.color": INK, "axes.labelcolor": MUT,
                     "xtick.color": INK, "ytick.color": MUT, "axes.edgecolor": "#3f4a43"})
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=BG)
panels = [("accuracy lost by earlier classes\nwhen a vehicle task is learned", ["lost_veh", "lost_oth"], 0.3),
          ("final accuracy", ["fin_veh", "fin_oth"], 1.0)]
for ax, (title, keys, ymax) in zip(axs, panels):
    ax.set_facecolor(BG); ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    w = .26
    for a, (name, _, col) in enumerate(ARMS):
        for g, k in enumerate(keys):
            ys = [r[k] for r in D[name]]; mu = st.mean(ys); se = st.stdev(ys) / len(ys) ** .5
            x = g + (a - (len(ARMS) - 1) / 2) * (w + .02)
            ax.bar(x, mu, w, color=col, label=name if g == 0 else None, zorder=2)
            ax.errorbar(x, mu, yerr=se, color=INK, lw=1, capsize=3, zorder=3)
            ax.text(x, mu + se + ymax * .02, f"{mu:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["vehicle classes", "other classes"])
    ax.set_ylim(0, ymax); ax.set_title(title, loc="left", fontsize=11, color=INK)
axs[1].legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK, bbox_to_anchor=(1, 1.02))
fig.text(.01, .01, "mean over 5 class splits · error bar = standard error across splits", color=MUT, fontsize=9)
fig.tight_layout(rect=(0, .04, 1, 1), w_pad=4); fig.savefig(sys.argv[1], dpi=110, facecolor=BG)
