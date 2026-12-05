"""Pre-training and CL loss curves (results-log figure fig0_loss_curves.png).
  MPLCONFIGDIR=$TMPDIR .venv/bin/python analysis/plots/plot_loss.py \
      pretrained/pretrain_s0.log runs/main_pretrained_sdm1k_k10_s0 OUT.png
Pre-training: per-epoch train loss from the {"epoch": ...} lines and val loss from the
{'val/loss': ...} lines of the pre-training log. CL: per-epoch mean of the step train_loss
records in <run>/metrics.jsonl (current task) and the per-epoch val loss on all seen tasks
from <run>.log."""
import json, re, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B, O, T2, GRID, BG = "#e2e7e0", "#7fa58a", "#8a938b", "#232825", "#101211"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": "#cdd3cc", "axes.labelcolor": T2,
                     "legend.labelcolor": "#cdd3cc", "font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"]})
plog, run, out = sys.argv[1:4]
pe, ptr, pva = [], [], []
for l in open(plog):
    if l.startswith('{"epoch"'):
        d = json.loads(l); pe.append(d["epoch"]); ptr.append(d["train_loss"])
    m = re.match(r"\{'val/loss': ([0-9.]+)", l)
    if m: pva.append(float(m.group(1)))
cva = [float(m.group(1)) for m in re.finditer(r"\{'val/loss': ([0-9.]+)", open(run + ".log").read())]
E = len(cva); s = np.zeros(E); n = np.zeros(E)
with open(run + "/metrics.jsonl") as f:
    for l in f:
        if l.startswith('{"type": "step"'):
            d = json.loads(l); s[d["epoch"]] += d["train_loss"]; n[d["epoch"]] += 1
ctr = s / np.maximum(n, 1); per_task = E // 5
def style(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#3f4a43")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.tick_params(which="both", colors=T2, labelsize=9)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8))
a1.plot(pe, ptr, color=B, lw=2, label="train"); a1.plot(range(len(pva)), pva, color=O, lw=2, label="val")
a1.set_title(f"Pretraining loss (ImageNet32, {len(pe)} epochs)", loc="left", fontsize=11)
a1.set_xlabel("epoch"); a1.set_ylabel("cross-entropy loss"); style(a1); a1.legend(frameon=False)
a2.plot(np.arange(E), ctr, color=B, lw=1.2, label="train (current task)")
a2.plot(np.arange(E), cva, color=O, lw=1.2, label="val (all seen tasks)")
for t in range(1, 5): a2.axvline(t * per_task, color="#3f4a43", lw=1, ls="--")
for t in range(5): a2.text(t * per_task + per_task / 2, 1.02, f"task {t}", transform=a2.get_xaxis_transform(), ha="center", color=T2, fontsize=9)
a2.set_yscale("log"); a2.set_yticks([0.8, 1, 1.5, 2, 2.5]); a2.set_yticklabels(["0.8", "1.0", "1.5", "2.0", "2.5"]); a2.minorticks_off()
a2.set_xlabel(f"epoch ({per_task} per task)"); a2.set_ylabel("loss (log scale)")
a2.set_title(f"Continual-learning loss (Split CIFAR-10, {per_task:,} epochs per task)", loc="left", fontsize=11, pad=18)
style(a2); a2.legend(frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(out, dpi=130, facecolor=BG)
