# Plasticity experiments on SDMLP (fork notes)

This fork adds experiments on top of the original code for
*Sparse Distributed Memory is a Continual Learner* (Bricken et al., ICLR 2023;
upstream: https://github.com/TrentBrick/SDMContinualLearner).

**Upstream files are unchanged.** The fork branches from upstream commit
`948cac164af7ad02c8757d4f9f79a2f565eb6080`. On 2026-12-05 the working tree was compared
(`diff -rq`) against a fresh tarball of that commit: no upstream file was modified or removed.
Everything this fork adds is listed under [What this fork adds](#what-this-fork-adds).

Research question: SDMLP is claimed to be a continual learner. Does its top-k / GABA-switch
design limit plasticity, i.e. the ability to learn something new without overwriting old
knowledge?

All experiments use Split CIFAR-10 (5 tasks × 2 classes, class-incremental: one 10-way head,
no task labels at test) on the frozen ConvMixer embeddings the upstream repo provides, with
the 1k-neuron, k = 10 SDMLP.

---

## Experiments

### E1. Reproduction of the paper's 1k-neuron result

The paper's main pipeline: pre-train SDMLP on ImageNet32 ConvMixer embeddings, swap in a fresh
10-way output head, then learn the five CIFAR-10 tasks in sequence.

| | pre-training | continual learning (CL) |
|---|---|---|
| Model | 1k neurons, top-k k = 10, GABA switch (`GABA_SWITCH_ACT_BIN`), s = 500k | same; GABA counters loaded from pre-training, so pure top-10 |
| Data | ImageNet32 embeddings, 1k classes | Split CIFAR-10 embeddings, 5 tasks × 2 classes |
| Epochs | 300 | 2,000 per task (10k total, 790k steps) |
| Optimiser | SGD, momentum 0.9, lr 0.03, batch 128, grad clip 1.0 | SGD (no momentum), lr 0.05, batch 128, grad clip 1.0 |
| Splits / seed | – | ordinal + upstream random splits 3, 15, 27, 97; seed 0 |

Settings come from `exp_commands/pretrain_on_ImgNet32_embeddings.py` (entry `test_name="SDM"`)
and `exp_commands/cont_learn_on_SplitCIFAR10_embeddings.py`.

```bash
.venv/bin/python pretrain.py --seed 0 --out pretrained/SDM_1K_k10_ImageNet32_s0.ckpt   # ~4 h on CPU
.venv/bin/python run_logged.py --seed 0 --load_path pretrained/SDM_1K_k10_ImageNet32_s0.ckpt \
    --run_id main_pretrained_sdm1k_k10_s0                                            # ~1.2 h on CPU
for S in 3 15 27 97; do
  .venv/bin/python run_logged.py --seed 0 --load_path pretrained/SDM_1K_k10_ImageNet32_s0.ckpt \
      --split_seed $S --run_id main_pretrained_sdm1k_k10_s0_split$S
done
```

**Result.** Final accuracy on all 10 classes, mean ± std over the 5 splits: **0.621 ± 0.020**
(per split: ordinal 0.645, s3 0.602, s15 0.607, s27 0.641, s97 0.613). The paper reports 0.63
(Appendix F.1, Table 5), so we treat it as reproduced. Forgetting of tasks 1–3 has the same
shape as the paper's Fig. 20 (gradual decline), at lower levels (final task 1 / 2 / 3 accuracy
0.38 / 0.54 / 0.52 vs roughly 0.55 / 0.65 / 0.65 read off Fig. 20, which accompanies the 10k
results).

**Known differences from the paper.**
- No author checkpoint is public, so we pre-trained our own with the repo's settings. The repo
  uses s = 500k for the GABA switch; the paper's Appendix B.3 says 250k.
- One training seed (upstream never seeds training); the spread is over class splits.
- 1k neurons only. The paper's 10k headline result (0.71, Table 1) is not reproduced.

### E1b. Plasticity analysis of the E1 runs ("step 2")

Uses the logging in `sdm_logging/` (spec: `docs/LOGGING_SPEC.md`) to ask where forgetting comes from.

```bash
.venv/bin/python -m sdm_logging.summarize runs/<run_id>          # checks a run against the spec
.venv/bin/python -m sdm_logging.usage runs/main_pretrained_sdm1k_k10_s0*/   # -> analysis/usage/*.npz
.venv/bin/python -m sdm_logging.readout_test runs/main_pretrained_sdm1k_k10_s0*/ --out analysis/readout.json
MPLCONFIGDIR=$TMPDIR .venv/bin/python -m sdm_logging.analyze      # -> analysis/summary.json, analysis/fig1-5
```

Findings (analysis/summary.json, analysis/readout.json):
1. No entrenchment: each task gets its own winning neurons; non-adjacent tasks overlap less
   than a shuffled baseline.
2. Forgetting is rerouting: old inputs get captured by later tasks' neurons (overlap 0.06 → 0.24),
   and routing stability predicts per-class forgetting (Spearman −0.99, n = 40).
3. Old classes stay separable in the hidden layer: refitting the output layer gives 0.74 vs the
   model's 0.53, so most forgetting is in the output layer.
4. Selection is concentrated: the top 1% of neurons take ~23% of selections; ~100 neurons stay idle.
5. Max cosine similarity drops ~0.09 at every task start (a usable novelty signal).

### E2. Incomplete training: can SDMLP learn classes that pre-training never covered?

Motivation: if SDMLP is a continual learner, it should learn a new class without catastrophic
forgetting. Hypothesis: the GABA switch (dense → top-k) happens once, during pre-training, since
its counters only increase. A class that pre-training never saw must then be learned by
overwriting neurons other classes use, so learning it should cost the other classes more.

All E2 runs use a **short schedule**: 50 pre-training epochs (GABA switch is complete by epoch 24)
and 200 CL epochs per task. Short-schedule numbers compare only with each other.

| Part | Pre-training data | Pre-training checkpoint | CL run ids |
|---|---|---|---|
| E2-check: shortening CL only | full ImageNet32, 300 epochs (E1 checkpoint) | `pretrained/SDM_1K_k10_ImageNet32_s0.ckpt` | `short200_pre300_s0[_splitS]` |
| E2a: baseline | full ImageNet32, 50 epochs | `pretrained/SDM_1K_k10_ImageNet32_s0_ep50.ckpt` | `short200_preep50_s0[_splitS]` |
| E2b: no vehicles | ImageNet32 minus 73 vehicle classes (−7.4% of images) | `..._ep50_noveh.ckpt` | `short200_preep50_noveh_s0[_splitS]` |
| E2c: control | ImageNet32 minus 73 random classes far from all CIFAR-10 classes | `..._ep50_randctrl.ckpt` | `short200_preep50_randctrl_s0[_splitS]` |

The removed classes are listed in `heldout/classes.json` (built by `heldout/make_heldout.py`).
In E2b, CIFAR-10's airplane, automobile, ship and truck have no near pre-training class
(nearest-class cosine similarity of mean embeddings drops from 0.79–0.84 to 0.68–0.79), while
E2c leaves every CIFAR-10 class's nearest class unchanged. ImageNet32 labels follow
`heldout/map_clsloc.txt` (Downsampled-ImageNet order, 1-indexed; checked against the data by
matching CIFAR-10 class centroids to their nearest ImageNet32 classes).

```bash
.venv/bin/python -I heldout/make_heldout.py heldout/map_clsloc.txt   # writes data/ConvMixerEmbeddings/ImageNet32_{noveh,randctrl}/
scripts/short_cl.sh pretrained/SDM_1K_k10_ImageNet32_s0.ckpt short200_pre300_s0       # E2-check
scripts/pretrain_then_cl.sh ep50 50                                                     # E2a
scripts/pretrain_then_cl.sh ep50_noveh 50 --data_subdir ImageNet32_noveh                # E2b
scripts/pretrain_then_cl.sh ep50_randctrl 50 --data_subdir ImageNet32_randctrl          # E2c
```

**Results so far.**
- E2-check: final accuracy 0.682 ± 0.024 (5 splits) vs 0.621 at 2,000 epochs/task. Neuron
  recruitment, never-used neurons and which tasks get forgotten all match E1; the short schedule
  forgets less. Accepted for iteration.
- E2a / E2b / E2c final accuracy (5 splits): 0.687 ± 0.021 / 0.667 ± 0.031 / 0.690 ± 0.018.
- Analysis: `python3 heldout/analyze_heldout.py --out analysis/heldout_summary.json` (per-class
  accuracy after every task; "drop" = a class's accuracy before a task minus after it) and
  `analysis/plots/plot_heldout.py` (paired per-split figure). Paired over the 5 splits, E2b vs E2c:
  - vehicle-task accuracy after 10 epochs −0.089 (worse in 5/5 splits);
  - drop of earlier vehicle classes during a vehicle task +0.045 (worse in 5/5);
  - final accuracy of vehicle classes −0.056 (worse in 5/5);
  - drop of earlier non-vehicle classes during a vehicle task −0.001 (no effect, 2/5);
  - vehicle classes reach 0.96 by the end of their own task in all arms.
  E2a and E2c agree on every metric, so removing 7.4% of pre-training data is not itself the cause.
- Reading: without vehicle pre-training SDMLP still learns vehicles fully, but more slowly, and
  new vehicle tasks overwrite earlier vehicle classes more. Non-vehicle classes are unaffected, so
  the hypothesis as stated ("costs the other classes more") is not supported; the extra
  forgetting is confined to the classes pre-training did not cover. Short schedule, one seed;
  a full-length rerun would confirm.

### E2d. Vehicles last

Same two checkpoints as E2a/E2b, but the task order puts all vehicle classes after the animals:
bird/cat, deer/dog, frog/horse, airplane/automobile, ship/truck. Then the vehicle tasks can only take
neurons the animal classes already use, so this tests whether learning uncovered classes costs the
*other* classes more. Seed 0, short schedule.

```bash
heldout/make_vehlast_split.sh      # writes data/splits/ConvMixerEmbeddings/CIFAR10_VehLast/
scripts/vehlast_cl.sh              # run ids short200_pre{ep50,ep50_noveh}_vehlast_s0
```

Result (seed 0): final accuracy 0.725 (full) vs 0.698 (no vehicles). The animal tasks do not drop during
the vehicle tasks in either run (mean animal-class accuracy 0.651 → 0.682 full, 0.660 → 0.691 no
vehicles). Ship/truck overwrites airplane/automobile more without vehicle pre-training (0.95 → 0.62
vs 0.97 → 0.47). Same conclusion as E2b, with a larger vehicle-on-vehicle effect: the extra
forgetting stays among the uncovered classes.

### E3. No pre-training: why does 1K SDMLP do so poorly? (running, started 2026-12-06)

The paper (App. E.2) says 1K SDMLP without pre-training does poorly (0.56) because it "lacks
sufficient capacity". But the 1K network does fine with pre-training (E1: 0.62) and as a jointly
trained oracle (0.93). E3 tests whether the gap is really capacity or neuron allocation, and in
particular whether neurons die or get locked onto task 1 at the GABA switch.

**Setup (same as the paper's `exp_commands/cont_learn_on_SplitCIFAR10_embeddings_no_pretrain.py`)**

| | |
|---|---|
| Data | Split CIFAR-10 on the frozen **ConvMixer embeddings** (256-d), 5 tasks × 2 classes, class-incremental |
| Splits / seed | ordinal + random splits 3, 15, 27, 97; seed 0 |
| Init | random. **No ImageNet32 pre-training**: GABA counters start at 0 and the switch happens during task 1 |
| Model | SDMLP 1K neurons, `GABA_SWITCH_ACT_BIN`, positive weights, L2-normalized addresses, no bias |
| Optimizer | SGD (no momentum), lr 0.05, batch 128, grad clip 1.0 |
| Epochs | 2,000 per task, 10,000 total (full schedule, comparable to the paper) |
| Paper (Table 4) | 1K k=1: **0.56**; 1K EWC 0.52; 1K SDMLP+EWC 0.54; 10K k=10 0.77; oracle 0.93 |

**Runs**

| ID | What | k | s (GABA) | Run ids |
|---|---|---|---|---|
| E3a | CL, paper's default k | 10 | 5M | `e3a_nopre_k10_s5M[_splitS]` |
| E3b | CL, **reproduces Table 4 row (1K, k=1, 0.56)** | 1 | 5M | `e3b_nopre_k1_s5M[_splitS]` |
| E3c | CL, early switch (s used for pre-training) | 10 | 500k | `e3c_nopre_k10_s500k[_splitS]` |
| E3-iid10 | Capacity control: same net, all 10 classes jointly, same step budget (2,000 epochs × 50k) | 10 | 5M | `e3_iid_k10_s5M` |
| E3-iid1 | Capacity control | 1 | 5M | `e3_iid_k1_s5M` |

```bash
scripts/e3_launch.sh     # all 17 jobs in parallel, OMP_NUM_THREADS=1 (faster than default threading); ~1.5 h on a 15-core Mac
```

**Diagnostics**
1. Capacity: iid vs CL accuracy. iid near 0.93 means the network has room for all 10 classes and the CL gap is allocation, not capacity.
2. Dead neurons over time, aligned to the GABA-switch epoch and to task boundaries (E3a vs E3c vs pretrained E1).
3. Neuron placement at the switch: cosine of each neuron address to each class centroid. Are nearly all addresses on task-1 classes?
4. Recruitment: fresh neurons won per task, effective number of neurons used, concentration.
5. Hidden layer vs head: refit the output layer on frozen hidden activations (`sdm_logging/readout_test.py`).

Note: the GABA counters also increase on validation passes (upstream `TopK_Act.forward`), so
switch timing includes validation data. This is the same in all runs.

Step 2 (planned, only if the diagnostics point at allocation or dead neurons): alternative sparsity
mechanisms such as a fixed activation threshold or homeostatic per-neuron thresholds.

Results: pending.

### Checkpoints

| File (in `pretrained/`) | Pre-training | Used by |
|---|---|---|
| `SDM_1K_k10_ImageNet32_s0.ckpt` | full ImageNet32, 300 epochs | E1, E2-check |
| `SDM_1K_k10_ImageNet32_s0_ep50.ckpt` | full ImageNet32, 50 epochs | E2a, E2d |
| `SDM_1K_k10_ImageNet32_s0_ep50_noveh.ckpt` | minus 73 vehicle classes, 50 epochs | E2b, E2d |
| `SDM_1K_k10_ImageNet32_s0_ep50_randctrl.ckpt` | minus 73 random classes, 50 epochs | E2c |

All are PyTorch Lightning checkpoints holding `sdm_module.fc1.weight` (1000×256 neuron addresses),
`sdm_module.purkinje_layer.weight` (the 1000-class ImageNet output layer, replaced by a fresh
10-way head in CL) and `neuron_activation_counters` (the GABA-switch counters, all past the switch).

---

## What this fork adds

| Path | What it is |
|---|---|
| `EXPERIMENTS.md` | This file |
| `AGENTS.md` | Pointer to this file for coding agents |
| `docs/LOGGING_SPEC.md` | Spec the logging implements (metrics, files, hard rules) |
| `pretrain.py` | Pre-train SDMLP on ImageNet32 embeddings with the repo's own Lightning loop; `--data_subdir` selects a filtered copy of the embeddings (E2b/E2c) |
| `run_logged.py` | One Split CIFAR-10 CL run with the repo's own loop plus the logging callback; `--load_path` (pretrained checkpoint), `--split_seed`, `--split_subdir` (custom task order), `--epochs_per_task`, `--no_log` (A/B check that logging does not change training) |
| `sdm_logging/callback.py` | Lightning callback writing `runs/<run_id>/` (see below). Side-effect free: `torch.no_grad()`, separate RNG |
| `sdm_logging/summarize.py` | Checks a run directory against the spec and prints per-task metrics |
| `sdm_logging/usage.py`, `readout_test.py`, `analyze.py` | E1b analysis |
| `heldout/make_heldout.py`, `heldout/classes.json`, `heldout/map_clsloc.txt` | E2 removal sets and filtered data |
| `heldout/analyze_heldout.py`, `analysis/heldout_summary.json` | E2 per-class interference analysis and its output |
| `scripts/short_cl.sh`, `scripts/pretrain_then_cl.sh`, `scripts/vehlast_cl.sh`, `heldout/make_vehlast_split.sh` | E2 drivers |
| `run_iid.py` | E3 capacity control: from-scratch SDMLP trained jointly on all 10 CIFAR-10 classes; per-epoch accuracy, dead neurons (train/test), GABA progress → `runs/<run_id>/iid_metrics.jsonl` |
| `scripts/e3_launch.sh` | E3 driver |
| `analysis/` | E1b outputs (`summary.json`, `readout.json`, `fig1-5`), plotting scripts in `analysis/plots/`, and the results page in `analysis/page/` |
| `pretrained/SDM_1K_k10_ImageNet32_s0.ckpt`, `pretrained/*.log` | E1 pre-trained checkpoint (Lightning format, includes GABA counters) and pre-training logs |
| `pretrained/SDM_1K_k10_ImageNet32_s0_ep50{,_noveh,_randctrl}.ckpt` | E2a/b/c 50-epoch checkpoints |

Not committed (large or regenerable): `data/` (see upstream README for CIFAR-10 setup and the
ImageNet32 embeddings download), `runs/` (≈200 MB of metrics per run), `.venv/`.

### Run directory layout (`runs/<run_id>/`)

`config.json` (all hyperparameters, task split, embedding sha256s), `metrics.jsonl` (records of
type `step`, `epoch`, `learning_speed`, `task_end`, `milestone`, `run_end`), `acc_matrix.npy`
(R[t, j] = accuracy on task j after task t), `wins.npy` / `wins_all.npy` (per-task neuron win
counts), `probe_topk_task{t}.npy`, `class_overlap_task{t}.npy`, `weight_drift.csv`,
`checkpoints/task_{t}.pt`. The console log `runs/<run_id>.log` also holds per-epoch validation
accuracy for every seen task (`val/accuracy_split_{i}`), which the per-task plots read.

### Environment

CPU only (Apple Silicon, no CUDA/MPS). Python 3.9.6 with torch 1.9.0, torchvision 0.10.0,
pytorch-lightning 1.5.1, torchmetrics 0.6.2, numpy 1.23.5, scipy 1.13.1, matplotlib 3.9.4,
wandb 0.12.6 (unused; logging is local). Created with `uv venv -p 3.9 .venv`.
