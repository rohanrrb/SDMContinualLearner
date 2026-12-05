"""Step-2 plasticity analysis: metrics + figures over the 5 Split-CIFAR10 runs.

Inputs (produce first):
  analysis/usage/<run>.npz      sdm_logging.usage        (steady-state selection rates per checkpoint)
  analysis/readout.json         sdm_logging.readout_test (Test 6)
  analysis/epoch_series.json, analysis/learning_speed.npy  (per-epoch novelty/dead series, learning speed)

  MPLCONFIGDIR=$TMPDIR .venv/bin/python -m sdm_logging.analyze
Writes analysis/summary.json and analysis/fig*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

RUNS = ["main_pretrained_sdm1k_k10_s0"] + [f"main_pretrained_sdm1k_k10_s0_split{s}" for s in (3, 15, 27, 97)]
LABEL = {RUNS[0]: "ordinal", **{r: "split " + r.rsplit("split", 1)[1] for r in RUNS[1:]}}
OUT = "analysis"
K, N = 10, 1000

# reference palette (light mode)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
    "font.size": 9, "lines.linewidth": 2,
})


def inter(a, b):
    """Histogram intersection of two usage vectors (each normalized to a distribution)."""
    return float(np.minimum(a / a.sum(), b / b.sum()).sum())


def gini(x):
    x = np.sort(x)
    c = np.cumsum(x)
    return float(1 - 2 * c.sum() / (len(x) * c[-1]) + 1 / len(x))


def load(run):
    d = np.load(os.path.join(OUT, "usage", run + ".npz"))
    R = d["rate"]                       # [1+T, 10, N]: h=0 pretrain, h=t+1 end of task t
    ts = [list(map(int, x)) for x in d["task_split"]]
    te = [json.loads(l) for l in open(f"runs/{run}/metrics.jsonl") if l.startswith('{"type": "task_end"')]
    own = np.stack([R[t + 1][ts[t]].mean(0) for t in range(len(ts))])   # task t data, end of task t
    return R, ts, te, own


def main():
    rng = np.random.default_rng(0)
    S = {}
    data = {r: load(r) for r in RUNS}
    T = 5

    # ---------------- Test 1/3: concentration of selection, idle capacity, persistence
    conc = []
    for r, (R, ts, te, own) in data.items():
        for t in range(T):
            p = own[t] / own[t].sum()
            H = -(p[p > 0] * np.log(p[p > 0])).sum()
            conc.append(dict(run=LABEL[r], task=t, n_active_any=int((own[t] > 0).sum()),
                             n_rate_ge_0p1pct=int((own[t] >= 1e-3).sum()), eff_num=float(np.exp(H)),
                             gini=gini(own[t]), top10_share=float(np.sort(p)[-10:].sum()), max_rate=float(own[t].max()),
                             rho_vs_pretrain=float(spearmanr(R[0][ts[t]].mean(0), own[t]).correlation)))
    S["concentration"] = conc
    S["idle_neurons"] = {LABEL[r]: int((R[1:].max(axis=(0, 1)) < 1e-3).sum()) for r, (R, *_ ) in data.items()}
    S["never_active"] = {LABEL[r]: int((R[1:].max(axis=(0, 1)) == 0).sum()) for r, (R, *_ ) in data.items()}

    # ---------------- Test 2: steady-state overlap between tasks vs permutation null, by lag
    lag_obs, lag_null = {l: [] for l in range(1, T)}, {l: [] for l in range(1, T)}
    for r, (R, ts, te, own) in data.items():
        for s in range(T):
            for t in range(s + 1, T):
                lag_obs[t - s].append(inter(own[s], own[t]))
                lag_null[t - s].append(np.mean([inter(own[s], rng.permutation(own[t])) for _ in range(200)]))
    S["overlap_by_lag"] = {l: dict(obs_mean=float(np.mean(lag_obs[l])), null_mean=float(np.mean(lag_null[l])),
                                   frac_pairs_below_null=float(np.mean(np.array(lag_obs[l]) < np.array(lag_null[l]))),
                                   n_pairs=len(lag_obs[l])) for l in lag_obs}

    # ---------------- Test 4/5: assembly stability, capture, forgetting per class
    cls = []
    for r, (R, ts, te, own) in data.items():
        for j in range(T - 1):
            later = own[j + 1:].mean(0)
            for c in ts[j]:
                cls.append(dict(run=LABEL[r], task=j, cls=c,
                                stability=inter(R[j + 1][c], R[T][c]),
                                reuse=inter(R[j + 1][c], later),
                                capture_before=inter(R[j + 1][c], later),
                                capture_after=inter(R[T][c], later),
                                acc_own=te[j]["per_class_acc"][str(c)], acc_final=te[T - 1]["per_class_acc"][str(c)]))
    for d in cls:
        d["forgetting"] = d["acc_own"] - d["acc_final"]
    S["per_class"] = cls
    arr = lambda k: np.array([d[k] for d in cls])  # noqa: E731
    S["forgetting_correlations_spearman"] = {
        k: float(spearmanr(arr(k), arr("forgetting")).correlation) for k in ("stability", "reuse", "capture_after")}
    S["capture_mean"] = dict(before=float(arr("capture_before").mean()), after=float(arr("capture_after").mean()))
    S["weight_drift_top1pct_share"] = {LABEL[r]: [round(e["drift_top1pct_share"], 3) for e in te]
                                       for r, (R, ts, te, own) in data.items()}

    # ---------------- Test 6: readout decomposition
    ro = json.load(open(os.path.join(OUT, "readout.json")))
    dec = {LABEL[r]: {k: ro[r]["rows"][-1][f"{k}_old"] for k in ("model", "refit", "ncm", "input")} for r in RUNS}
    hc = {LABEL[r]: {int(j): v for j, v in ro[r]["hidden_cost"].items()} for r in RUNS}
    S["readout_old_classes_task4"] = dec
    S["hidden_cost_fixed_problem"] = hc
    S["hidden_cost_mean"] = float(np.mean([v["cost"] for h in hc.values() for v in h.values()]))

    # ---------------- Test 7: learning speed + novelty
    ls = np.load(os.path.join(OUT, "learning_speed.npy"))          # [run, task, (1,10,100)]
    S["learning_speed_mean"] = ls.mean(0).round(3).tolist()
    es = json.load(open(os.path.join(OUT, "epoch_series.json")))
    drops = [es[r]["max_sim"][t * 2000 - 1] - es[r]["max_sim"][t * 2000] for r in RUNS for t in range(1, T)]
    S["novelty_drop_at_task_start"] = dict(mean=float(np.mean(drops)), min=float(np.min(drops)), n=len(drops))
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    # ================================================================ figures
    # Fig 1: selection-rate distribution (histogram) + concentration (Lorenz)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    rates = np.concatenate([own.ravel() for (R, ts, te, own) in data.values()])
    zero = (rates == 0).mean()
    pos = rates[rates > 0]
    # rates are multiples of 1/10,000 at the low end, so merge everything below 0.1% into one bar
    bins = np.concatenate([[pos.min() * 0.999], np.logspace(-3, 0, 31)])
    ax[0].hist(pos, bins=bins, weights=np.full(len(pos), 1 / len(rates)), color=C1, edgecolor=SURF, linewidth=0.8)
    ax[0].set_xscale("log")
    ax[0].axvline(K / N, color=INK2, lw=1, ls="--")
    ax[0].text(K / N * 1.12, 0.5, "uniform rate\nk/N = 1%", color=INK2, fontsize=8, transform=ax[0].get_xaxis_transform())
    ax[0].set_xlabel("selection rate: fraction of the task's training inputs that activate the neuron")
    ax[0].set_ylabel("fraction of neurons")
    ax[0].set_title("Per-neuron selection rate on the current task")
    ax[0].text(0.98, 0.97, f"not shown: {zero:.0%} of neurons with rate 0\n25 task-ends × 1,000 neurons, 5 splits\n"
               "first bar = 1–10 of 10,000 inputs", transform=ax[0].transAxes, va="top", ha="right", fontsize=8, color=INK2)
    xs = np.linspace(0, 1, N + 1)
    curves = []
    for (R, ts, te, own) in data.values():
        for t in range(T):
            p = np.sort(own[t])[::-1]
            curves.append(np.concatenate([[0], np.cumsum(p) / p.sum()]))
    curves = np.array(curves)
    ax[1].fill_between(xs * 100, curves.min(0), curves.max(0), color=C1, alpha=0.18, lw=0)
    ax[1].plot(xs * 100, np.median(curves, 0), color=C1, label="median over 25 task-ends (band = range)")
    ax[1].plot(xs * 100, xs, color=INK2, lw=1, ls="--", label="every neuron equally used")
    ax[1].set_xlim(0, 40)
    ax[1].set_xlabel("% of neurons, most-selected first")
    ax[1].set_ylabel("cumulative share of all selections")
    ax[1].set_title("Selections are concentrated in few neurons")
    m10 = np.median(curves[:, 10])
    ax[1].annotate(f"top 1% of neurons → {m10:.0%} of selections", xy=(1, m10), xytext=(8, m10 + 0.05),
                   fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_selection_rate.png"), dpi=160)
    plt.close(fig)

    # Fig 2: entrenchment raster — neuron × checkpoint selection rate on each task's own data (ordinal + one split)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax_, r in zip(axes, [RUNS[0], RUNS[1]]):
        R, ts, te, own = data[r]
        pre = np.stack([R[0][ts[t]].mean(0) for t in range(T)])
        M = np.concatenate([own, ], 0)           # [T, N]
        top = np.argsort(-M.max(0))[:120]
        order = top[np.lexsort((-M[:, top].max(0), M[:, top].argmax(0)))]
        img = M[:, order].T
        im = ax_.imshow(np.clip(img, 1e-4, None), aspect="auto", cmap="Blues", norm=LogNorm(1e-4, 0.5),
                        interpolation="nearest")
        ax_.set_xticks(range(T))
        ax_.set_xticklabels([f"task {t}\n{ts[t]}" for t in range(T)])
        ax_.set_yticks([])
        ax_.grid(False)
        ax_.set_ylabel("top 120 neurons, grouped by the task where they peak")
        ax_.set_title(LABEL[r] + " split" if r == RUNS[0] else LABEL[r])
    fig.suptitle("Each task is won by its own set of neurons (selection rate on each task's data, at that task's end)",
                 x=0.06, ha="left", fontsize=11, fontweight="bold")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("selection rate (log)")
    fig.savefig(os.path.join(OUT, "fig2_entrenchment_raster.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: overlap vs null by lag; capture of old inputs by later tasks' neurons
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lags = list(lag_obs)
    for i, l in enumerate(lags):
        ax[0].scatter(np.full(len(lag_obs[l]), l - 0.12) + rng.uniform(-0.05, 0.05, len(lag_obs[l])), lag_obs[l],
                      s=22, color=C1, edgecolor=SURF, linewidth=1, zorder=3, label="observed" if i == 0 else None)
        ax[0].scatter(np.full(len(lag_null[l]), l + 0.12) + rng.uniform(-0.05, 0.05, len(lag_null[l])), lag_null[l],
                      s=22, color=INK2, alpha=0.6, edgecolor=SURF, linewidth=1, zorder=3,
                      label="shuffled-neuron null" if i == 0 else None)
    ax[0].set_xticks(lags)
    ax[0].set_xticklabels([f"{l} task{'s' if l > 1 else ''} apart" for l in lags])
    ax[0].set_ylabel("overlap of selection distributions\n(histogram intersection)")
    ax[0].set_title("Tasks use different neurons (below chance when far apart)")
    ax[0].legend(loc="upper right")
    cb_ = arr("capture_before")
    ca_ = arr("capture_after")
    for b, a in zip(cb_, ca_):
        ax[1].plot([0, 1], [b, a], color=C2, alpha=0.35, lw=1)
    ax[1].scatter(np.zeros(len(cb_)), cb_, s=22, color=C2, edgecolor=SURF, zorder=3)
    ax[1].scatter(np.ones(len(ca_)), ca_, s=22, color=C2, edgecolor=SURF, zorder=3)
    ax[1].set_xticks([0, 1])
    ax[1].set_xticklabels(["at end of its own task", "after task 4"])
    ax[1].set_xlim(-0.4, 1.4)
    ax[1].set_ylabel("overlap of old class's routing\nwith later tasks' neurons")
    ax[1].set_title("Old inputs get captured by later tasks' neurons")
    ax[1].text(0.02, 0.97, "40 old classes × 5 splits", transform=ax[1].transAxes, va="top", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_overlap_capture.png"), dpi=160)
    plt.close(fig)

    # Fig 4: stability vs forgetting (per class); readout decomposition
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(arr("stability"), arr("forgetting"), s=26, color=C1, edgecolor=SURF, linewidth=1, zorder=3)
    ax[0].set_xlabel("routing stability: overlap of the class's active neurons,\nend of own task vs after task 4")
    ax[0].set_ylabel("forgetting (accuracy drop)")
    rho = S["forgetting_correlations_spearman"]["stability"]
    ax[0].set_title("Classes forget when their inputs get rerouted")
    ax[0].text(0.97, 0.97, f"Spearman ρ = {rho:.2f}, n = 40", transform=ax[0].transAxes, ha="right", va="top",
               fontsize=8, color=INK2)
    names = list(dec)
    y = np.arange(len(names))
    for key, col, lab in [("model", C2, "model's own output layer"), ("refit", C1, "output layer refit (same hidden layer)"),
                          ("input", INK2, "nearest class mean on raw embeddings")]:
        ax[1].scatter([dec[n][key] for n in names], y, s=50, color=col, edgecolor=SURF, linewidth=1.5, zorder=3, label=lab)
    for i, n in enumerate(names):
        ax[1].plot([dec[n]["model"], dec[n]["input"]], [i, i], color=GRID, lw=2, zorder=1)
    ax[1].set_yticks(y)
    ax[1].set_yticklabels(names)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("old-class test accuracy after task 4")
    ax[1].set_title("Old classes are still separable in the hidden layer")
    ax[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.45), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_forgetting_mechanism.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: plasticity over time — learning speed; novelty signal
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, (e, col) in enumerate(zip([1, 10, 100], [C2, C3, C1])):
        m = ls[:, :, i]
        ax[0].fill_between(range(T), m.min(0), m.max(0), color=col, alpha=0.15, lw=0)
        ax[0].plot(range(T), m.mean(0), color=col, marker="o", ms=5, label=f"after {e} epoch{'s' if e > 1 else ''}")
    ax[0].set_xticks(range(T))
    ax[0].set_xticklabels([f"task {t}" for t in range(T)])
    ax[0].set_ylabel("test accuracy on the current task")
    ax[0].set_ylim(-0.03, 1.03)
    ax[0].set_title("New tasks start slower later in the sequence")
    ax[0].legend(loc="lower left")
    ms = np.array(es[RUNS[0]]["max_sim"])
    ax[1].plot(np.arange(len(ms)), ms, color=C1, lw=1.2)
    for t in range(1, T):
        ax[1].axvline(t * 2000, color=INK2, lw=0.8, ls="--")
    ax[1].set_xlabel("epoch (ordinal split; dashed = task start)")
    ax[1].set_ylabel("mean best-match similarity of inputs")
    ax[1].set_title("Novelty signal drops at every task start")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_plasticity_novelty.png"), dpi=160)
    plt.close(fig)
    print(json.dumps({k: v for k, v in S.items() if k not in ("per_class", "concentration")}, indent=1))


if __name__ == "__main__":
    main()
