"""E7 final accuracy vs rho, one panel per k; SDMLP vs maturation (mean +- sd over 5 orderings) and the joint bound.
  .venv/bin/python analysis/plots/plot_e7.py OUT.png [RESULTS.json, default analysis/e7_results.json]"""
import json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BG, INK, MUT, GRID, RULE = "#101211", "#cdd3cc", "#8a938b", "#232825", "#3f4a43"
COL = {"sdmlp": "#338ced", "matur": "#e76624", "aux": "#00a888", "neurogen": "#d28e05", "nga": "#e24d8b"}
NAME = {"sdmlp": "SDMLP", "matur": "maturation", "aux": "aux loss", "neurogen": "neurogenesis", "nga": "NGA-4 no breadth"}
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": INK, "axes.labelcolor": MUT,
                     "xtick.color": MUT, "ytick.color": MUT, "font.size": 9, "font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"]})
d = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "analysis/e7_results.json")); R = ["0", "0.01", "0.2"]
methods = [m for m in COL if any(r["method"] == m for r in d["table"])]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, k in zip(axes, (1, 10, 25)):
    iid = d["iid"].get(f"e7_iid_k{k}_rho0.01")
    if iid:
        ax.axhline(iid, color=MUT, lw=1, ls=(0, (4, 3)))
        ax.text(2.15, iid + .015, f"joint {iid:.2f}", color=MUT, fontsize=8, ha="right")
    for i, m in enumerate(methods):
        rows = {r["rho"]: r for r in d["table"] if r["method"] == m and r["k"] == k}
        xs = [j + (i - (len(methods) - 1) / 2) * .08 for j in range(3)]
        keep = [j for j, r in enumerate(R) if r in rows]  # cells not run yet are left out
        xs = [xs[j] for j in keep]; ys = [rows[R[j]]["A"][0] for j in keep]; es = [rows[R[j]]["A"][1] for j in keep]
        ax.errorbar(xs, ys, yerr=es, color=COL[m], lw=2, marker="o", ms=6, capsize=0, elinewidth=1.2,
                    mec=BG, mew=2, label=NAME[m])
        if k == 1 and len(methods) <= 2:
            ax.text(xs[1] + .1, ys[1] + (.03 if i else -.06), NAME[m], color=INK, fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(["ρ 0", "ρ 0.01", "ρ 0.2"]); ax.set_xlim(-.3, 2.3)
    ax.set_ylim(0, 1); ax.set_title(f"k = {k}", loc="left", color=INK, fontsize=10)
    ax.grid(axis="y", color=GRID, lw=.8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(RULE)
axes[0].set_ylabel("final accuracy, all 10 classes")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=min(len(methods), 5), labelcolor=INK, fontsize=9)
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(sys.argv[1], dpi=130, facecolor=BG)
