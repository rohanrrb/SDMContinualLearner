"""Our analogue of the paper's Fig. 20: test accuracy of tasks 1-3 through CL, mean ± SEM over 5 class splits.
  .venv/bin/python analysis/plots/plot_fig20.py OUT.png runs/<a>.log runs/<b>.log ..."""
import ast, re, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BG, INK, MUT, GRID, RULE = "#101211", "#cdd3cc", "#8a938b", "#232825", "#3f4a43"
COL = ["#338ced", "#e76624", "#00a888"]
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": INK, "axes.labelcolor": MUT,
                     "xtick.color": MUT, "ytick.color": MUT, "font.size": 9, "font.family": "monospace",
                     "font.monospace": ["DejaVu Sans Mono"]})
def load(log):
    rows = []
    for l in open(log):
        if l.startswith("{'val/loss'"):
            d = ast.literal_eval(re.sub(r"tensor\(([^)]*)\)", r"\1", l.strip()))
            rows.append([d.get(f"val/accuracy_split_{i}", np.nan) for i in range(5)])
    return np.array(rows, dtype=float)
out, logs = sys.argv[1], sys.argv[2:]
A = np.stack([load(l) for l in logs])          # [runs, epochs, 5]
n = A.shape[1]; E = n // 5
mean, sem = np.nanmean(A, 0), np.nanstd(A, 0, ddof=1) / np.sqrt(A.shape[0])
fig, ax = plt.subplots(figsize=(11, 3.4))
for t in range(1, 5): ax.axvline(t * E, color=RULE, lw=0.8)
for t in range(5): ax.text((t + .5) * E, 1.02, f"task {t+1}", ha="center", color=MUT, fontsize=8, transform=ax.get_xaxis_transform())
x = np.arange(1, n + 1)
ends = []
for t in range(3):
    m, s = mean[:, t], sem[:, t]; ok = ~np.isnan(m)
    ax.fill_between(x[ok], (m - s)[ok], (m + s)[ok], color=COL[t], alpha=.18, lw=0)
    ax.plot(x[ok], m[ok], color=COL[t], lw=1.6)
    ends.append([m[-1], t])
ends.sort()
for i in range(1, 3): ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.06)
for y, t in ends:
    ax.annotate(f"task {t+1}: {mean[-1, t]:.2f}", (n, mean[-1, t]), xytext=(n * 1.012, y), textcoords="data", va="center",
                color=INK, fontsize=8, arrowprops=dict(arrowstyle="-", color=COL[t], lw=.8, shrinkA=0, shrinkB=0))
ax.set_xlim(0, n * 1.12); ax.set_ylim(0, 1.02); ax.set_xlabel("epoch"); ax.set_ylabel("test accuracy")
ax.grid(axis="y", color=GRID, lw=.8)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
for s_ in ("left", "bottom"): ax.spines[s_].set_color(RULE)
ax.set_title("Forgetting of the first three tasks · mean ± SEM over 5 splits (cf. paper Fig. 20)", loc="left", color=INK, fontsize=10, pad=18)
fig.tight_layout(); fig.savefig(out, dpi=130, facecolor=BG)
endv = {f"task{t+1}": [round(float(mean[(k + 1) * E - 1, t]), 3) for k in range(t, 5)] for t in range(3)}
print(json.dumps(endv))
