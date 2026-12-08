"""Dead-neuron figure from analysis/sparsity_dead.json.
  MPLCONFIGDIR=$TMPDIR .venv/bin/python -I analysis/plots/plot_dead.py analysis/page/fig_dead.png
Left: each neuron's firing rate on the 10,000 CIFAR-10 test images, relative to its fair share k/N, sorted
(ordinal ordering); neurons that never fire are drawn on the 'dead' floor.
Right: dead (never used / died) and near-dead neurons at the end of CL, mean over 5 orderings."""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {(r["label"], r["setting"]): r for r in json.load(open("analysis/sparsity_dead.json"))}
BG, INK, MUT, GRID = "#101211", "#cdd3cc", "#8a938b", "#232825"
C = ["#338ced", "#e76624", "#00a888", "#d28e05"]
plt.rcParams.update({"font.family": "monospace", "font.size": 10, "text.color": INK, "axes.labelcolor": MUT,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.edgecolor": "#3f4a43"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=BG, gridspec_kw=dict(width_ratios=[1, 1.15]))
for ax in (a1, a2):
    ax.set_facecolor(BG)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
FLOOR = 3e-3
curves = [("SDMLP", "Pretrain k=10"), ("SDMLP", "No-pretrain k=10"), ("SDMLP", "Pretrain k=1"), ("SDMLP", "No-pretrain k=1")]
for (lab, st), col in zip(curves, C):
    r = R[(lab, st)]
    x = [x for x in r["runs"] if x["split"] == "_ordinal"][0]["tasks"][4]
    rel = np.array(x["rates_sorted"]) / x["fair_share"]
    y = np.where(rel > 0, rel, FLOOR)
    a1.plot(np.arange(len(y)), y, color=col, lw=2, label=st)
a1.set_yscale("log"); a1.set_ylim(FLOOR * .7, 200); a1.set_xlim(0, 1000)
for v, t, x, ha in [(1, "fair share k/N", 990, "right"), (.1, "near-dead below 0.1 x fair share", 10, "left")]:
    a1.axhline(v, color=MUT, lw=.8, ls="--"); a1.text(x, v * (1.15 if ha == "right" else .62), t, ha=ha, fontsize=8.5, color=MUT)
a1.text(10, FLOOR * 1.2, "dead (never fires)", fontsize=8.5, color=MUT)
a1.grid(axis="y", color=GRID, lw=.6); a1.set_axisbelow(True)
a1.set_xlabel("neurons, sorted by firing rate"); a1.set_ylabel("firing rate / fair share")
a1.set_title("SDMLP usage at the end of CL (ordinal order)", loc="left", fontsize=11, color=INK)
a1.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
rows = [("SDMLP", "Pretrain k=10"), ("SDMLP", "Pretrain k=1"), ("SDMLP", "No-pretrain k=10"), ("SDMLP", "No-pretrain k=1"),
        ("SDMLP s=5M", "No-pretrain k=10"), ("Maturation", "No-pretrain k=10"), ("Neurogenesis", "No-pretrain k=10"),
        ("Homeostatic", "No-pretrain k=10"), ("Flyout", "No-pretrain k=10")]
names, parts = [], []
for lab, st in rows:
    r = R[(lab, st)]
    m = lambda k: np.mean([x["tasks"][4][k] / x["tasks"][4]["n_alive"] * 100 for x in r["runs"]])
    names.append(f"{lab}, {st}".replace("SDMLP s=5M, No-pretrain k=10", "SDMLP s=5M, No-pre k=10").replace("No-pretrain", "No-pre"))
    parts.append([m("never_used"), m("died"), m("near_dead")])
P = np.array(parts); yy = np.arange(len(rows))[::-1]
left = np.zeros(len(rows))
for j, (lab, col) in enumerate(zip(["dead: never used", "dead: died during CL", "near-dead"], C[:3])):
    a2.barh(yy, P[:, j], left=left, color=col, height=.62, label=lab, edgecolor=BG, linewidth=2)
    left += P[:, j]
for y, tot in zip(yy, left):
    a2.text(tot + .8, y, f"{tot:.0f}%", va="center", fontsize=9, color=INK)
a2.set_yticks(yy); a2.set_yticklabels(names, color=INK, fontsize=9); a2.set_xlim(0, 65)
a2.set_xlabel("% of neurons"); a2.grid(axis="x", color=GRID, lw=.6); a2.set_axisbelow(True)
a2.set_title("dead and near-dead neurons at the end of CL", loc="left", fontsize=11, color=INK)
a2.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower right")
fig.text(.01, .01, "activity on the 10,000 CIFAR-10 test images (all classes) · right: mean over 5 orderings · 1,000 neurons · k=1: a rate of 1 image = 0.1 x fair share",
         color=MUT, fontsize=8.5)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(sys.argv[1], dpi=150, facecolor=BG)
