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
a 1k-neuron SDMLP (top-k via the GABA switch in every run).

"Pretrain" = the SDMLP layer is first trained on ImageNet32 embeddings; "No-pretrain" = it starts
from random weights. The ConvMixer that produces the embeddings is frozen in every experiment.
Short IDs (E1, E3a, ...) are kept in brackets because run ids and earlier notes use them.

---

## Experiments

| Experiment | ID | Pre-training | k | s (GABA) | CL epochs/task | Status | Run ids |
|---|---|---|---|---|---|---|---|
| **Evaluation grid** (run for every method) | | | | | | | |
| Pretrain 1k k=10 | E1 | ImageNet32, 300 ep | 10 | 500k | 2,000 | done, 0.621 | `main_pretrained_sdm1k_k10_s0[_splitS]` |
| Pretrain 1k k=1 | E3d | ImageNet32, 300 ep | 1 | 500k | 2,000 | queued | `e3d_pre_k1[_splitS]` |
| No-pretrain 1k k=10 | E3c | none | 10 | 500k | 2,000 | done, 0.545 | `e3c_nopre_k10_s500k[_splitS]` |
| No-pretrain 1k k=1 | E3e | none | 1 | 500k | 2,000 | queued | `e3e_nopre_k1_s500k[_splitS]` |
| **Also running tonight** | | | | | | | |
| No-pretrain 1k k=10, s=5M (paper's s; not run in the paper) | E3a | none | 10 | 5M | 2,000 | done, 0.294 | `e3a_nopre_k10_s5M[_splitS]` |
| No-pretrain 1k k=1, s=5M (paper Table 4) | E3b | none | 1 | 5M | 2,000 | done, 0.560 | `e3b_nopre_k1_s5M[_splitS]` |
| No-pretrain iid 1k k=10 (no tasks) | E3-iid10 | none | 10 | 5M | 2,000 epochs, all classes jointly | done, 0.853 | `e3_iid_k10_s5M` |
| No-pretrain iid 1k k=1 (no tasks) | E3-iid1 | none | 1 | 5M | 2,000 epochs, all classes jointly | done, 0.849 | `e3_iid_k1_s5M` |

Tonight's runs (2026-12-06), plus the finished Pretrain 1k k=10 run that completes the evaluation grid.
Accuracy = final 10-class accuracy, mean over 5 splits. Earlier experiments (E1b, E2) are listed
further down under their original names.

## Evaluation grid: run this for every method

**Every method we try (ours or a teammate's: thresholds, extra loss terms, etc.) is evaluated on
these four settings, and only these four, with everything else fixed.** The SDMLP runs below are
the baseline each method is compared to, cell by cell.

| | k=10 | k=1 |
|---|---|---|
| **Pretrain** | Pretrain 1k k=10 (E1) | Pretrain 1k k=1 (E3d) |
| **No-pretrain** | No-pretrain 1k k=10 (E3c) | No-pretrain 1k k=1 (E3e) |

**Fixed settings (do not change when testing a method):**

| | |
|---|---|
| Data | Split CIFAR-10 on the frozen ConvMixer embeddings, 5 tasks × 2 classes, class-incremental |
| Model | 1k neurons, GABA switch (`GABA_SWITCH_ACT_BIN`) with s = 500k |
| Pre-training (Pretrain rows) | ImageNet32 embeddings, 300 epochs, SGD momentum 0.9, lr 0.03, batch 128, grad clip 1.0 |
| CL | SGD (no momentum), lr 0.05, batch 128, grad clip 1.0, 2,000 epochs per task |
| Splits / seed | ordinal + random splits 3, 15, 27, 97 (5 runs per cell); seed 0 |
| Metric | final accuracy on all 10 classes, mean ± std over the 5 splits |

Moving along a row changes only k; moving down a column changes only pre-training.

**Testing a method:**
- Change only the method. For the Pretrain row, pre-train with the method as well, using the
  settings above, so the checkpoint and the CL run use the same model.
- A method with no k (e.g. a fixed threshold): tune it so the average number of active neurons
  per input is 10 and 1, in place of k.
- Add one row to the results table below, with all four cells filled.

**Results** (final 10-class accuracy, mean ± std over 5 splits)

| Method | Pretrain k=10 | Pretrain k=1 | No-pretrain k=10 | No-pretrain k=1 |
|---|---|---|---|---|
| SDMLP (baseline) | 0.621 ± 0.020 | 0.698 ± 0.032 | 0.545 ± 0.060 | 0.706 ± 0.026 |

### Pretrain 1k k=10 (E1): reproduction of the paper's 1k-neuron result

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

### Pretrain 1k k=1 (E3d) (queued, 2026-12-06)

Identical to Pretrain 1k k=10 (E1) except k = 1, in both pre-training and CL. Needs its own
checkpoint, since E1's was pre-trained with k = 10.

```bash
.venv/bin/python pretrain.py --seed 0 --k 1 --out pretrained/SDM_1K_k1_ImageNet32_s0.ckpt     # ~4 h on CPU
.venv/bin/python run_logged.py --seed 0 --load_path pretrained/SDM_1K_k1_ImageNet32_s0.ckpt --k 1 \
    --run_id e3d_pre_k1 [--split_seed S]                                                     # 5 splits
```

`--k 1` must be passed to `run_logged.py`: command-line settings override the checkpoint's, and
the default is k = 10. Driver: `scripts/e3de_launch.sh`.

**Result:** 0.698 ± 0.032 (ordinal 0.751, s3 0.678, s15 0.671, s27 0.702, s97 0.686); paper 0.70
(Table 5). Pre-training: 300 epochs on 10 threads, final ImageNet32 train acc. 0.165.

### No-pretrain 1k k=10 (E3c) (done 2026-12-06)

Identical to Pretrain 1k k=10 (E1) except the SDMLP starts from random weights: GABA counters
start at 0 and the switch to top-k happens during task 1. s = 500k is the value E1's
pre-training used. Shared setup, motivation and diagnostics for all no-pretrain runs:
[Why the no-pretrain runs](#why-the-no-pretrain-runs-e3). Driver: `scripts/e3_launch.sh`.

**Result:** 0.545 ± 0.060 (ordinal 0.614, s3 0.569, s15 0.457, s27 0.567, s97 0.520).

### No-pretrain 1k k=1 (E3e) (done 2026-12-06)

Identical to No-pretrain 1k k=10 (E3c) except k = 1.

```bash
.venv/bin/python run_logged.py --seed 0 --k 1 --gaba_T 500000 --run_id e3e_nopre_k1_s500k [--split_seed S]
```

Driver: `scripts/e3de_launch.sh`.

**Result:** 0.706 ± 0.026 (ordinal 0.678, s3 0.745, s15 0.696, s27 0.717, s97 0.694). The paper's
same setup at s = 5M gives 0.56, which we reproduce (0.560, E3b).

### Why the no-pretrain runs (E3)

The paper (App. E.2) says 1K SDMLP without pre-training does poorly (0.56) because it "lacks
sufficient capacity". But the 1K network does fine with pre-training (Pretrain 1k k=10: 0.62) and
as a jointly trained oracle (0.93). The no-pretrain runs test whether the gap is really capacity
or neuron allocation, and in particular whether neurons die or get locked onto task 1 at the GABA
switch.

**Shared setup (as in the paper's `exp_commands/cont_learn_on_SplitCIFAR10_embeddings_no_pretrain.py`)**

| | |
|---|---|
| Data | Split CIFAR-10 on the frozen **ConvMixer embeddings** (256-d), 5 tasks × 2 classes, class-incremental |
| Splits / seed | ordinal + random splits 3, 15, 27, 97; seed 0 |
| Init | random. **No ImageNet32 pre-training**: GABA counters start at 0 and the switch happens during task 1 |
| Model | SDMLP 1K neurons, `GABA_SWITCH_ACT_BIN`, positive weights, L2-normalized addresses, no bias |
| Optimizer | SGD (no momentum), lr 0.05, batch 128, grad clip 1.0 |
| Epochs | 2,000 per task, 10,000 total (full schedule, comparable to the paper) |
| Paper (Table 4) | 1K k=1: **0.56**; 1K EWC 0.52; 1K SDMLP+EWC 0.54; 10K k=10 0.77; oracle 0.93 |

The paper's no-pretrain script uses s = 5M for all its runs (1K k=1 and 10K k=10; see the s=5M runs below). The evaluation
grid uses s = 500k so that the only difference from the pretrain runs is pre-training itself.

**Diagnostics**
1. Capacity: iid vs CL accuracy. iid near 0.93 means the network has room for all 10 classes and the CL gap is allocation, not capacity.
2. Dead neurons over time, aligned to the GABA-switch epoch and to task boundaries (s = 5M vs s = 500k vs pretrained).
3. Neuron placement at the switch: cosine of each neuron address to each class centroid. Are nearly all addresses on task-1 classes?
4. Recruitment: fresh neurons won per task, effective number of neurons used, concentration.
5. Hidden layer vs head: refit the output layer on frozen hidden activations (`sdm_logging/readout_test.py`).

Note: the GABA counters also increase on validation passes (upstream `TopK_Act.forward`), so
switch timing includes validation data. This is the same in all runs.

Step 2 (planned, only if the diagnostics point at allocation or dead neurons): alternative sparsity
mechanisms such as a fixed activation threshold or homeostatic per-neuron thresholds.


## Also running tonight

### No-pretrain 1k k=10, s=5M: paper's s, not a paper run (E3a) (done 2026-12-06)

Same as No-pretrain 1k k=10 (E3c) except s = 5M, the paper's no-pretrain value. The paper's
no-pretrain script runs 1K only with k = 1 (and 10K with k = 10), so there is no paper number for
this configuration. Its docstring says s = 5M is "tuned to terminate within the first task". Setup: [Why the no-pretrain runs](#why-the-no-pretrain-runs-e3).
Run ids `e3a_nopre_k10_s5M[_splitS]`.

**Result:** 0.294 ± 0.039 (ordinal 0.284, s3 0.267, s15 0.258, s27 0.356, s97 0.304).

### No-pretrain 1k k=1, s=5M: paper Table 4 (E3b) (done 2026-12-06)

Same as No-pretrain 1k k=10, s=5M (E3a) except k = 1. Reproduces the paper's Table 4 row
(1K, k=1, 0.56). Run ids `e3b_nopre_k1_s5M[_splitS]`.

**Result:** 0.560 ± 0.086 (ordinal 0.617, s3 0.471, s15 0.474, s27 0.666, s97 0.570): matches the paper's 0.56.

### No-pretrain iid 1k k=10 / k=1: capacity control (E3-iid10, E3-iid1) (done 2026-12-06)

Same network and settings as the s=5M runs, but trained on all 10 classes jointly (no tasks) for
the same step budget (2,000 epochs × 50k images). Per-epoch accuracy, dead neurons and GABA
progress go to `runs/<run_id>/iid_metrics.jsonl`. Run ids `e3_iid_k10_s5M`, `e3_iid_k1_s5M`.

**Result:** final test accuracy 0.853 (k=10) and 0.849 (k=1), below the paper's 0.93 oracle.

All s=5M and iid runs (17 jobs, together with No-pretrain 1k k=10 (E3c)):

```bash
scripts/e3_launch.sh     # all 17 jobs in parallel, OMP_NUM_THREADS=1 (faster than default threading); ~1.5 h on a 15-core Mac
```

## New methods, No-pretrain row (E4, started 2026-12-06 overnight)

Each changes one thing relative to No-pretrain 1k k=10 (E3c: no pre-training, k = 10, s = 500k,
2,000 epochs per task, 5 splits; baseline 0.545). Only the No-pretrain row of the evaluation grid
is run tonight (no pre-training allowed); the Pretrain row needs a 4 h pre-training per method.
Code: `run_variant.py` (patches Top-K and the logger at runtime; upstream files untouched).
Queue: `scripts/e4_queue.sh` reads `scripts/e4_queue.txt`, one experiment (5 jobs) at a time.

| ID | Method | Change | Motivation | Run ids |
|---|---|---|---|---|
| E4a | Maturation threshold | per-neuron threshold θ_i = 0.05 · u/(u + 10⁶), u = activations after the neuron's GABA switch; only rises | Tonight: 80–380 neurons are silent on the last task, yet later tasks recruit few new neurons and overwrite the previous task. Biology: excitability falls as neurons mature. | `e4a_matur_k10[_splitS]` |
| E4b | Homeostatic threshold | θ_i += 10⁻⁴ · (firing rate − k/N) per step after the switch, clipped to ±0.1 | Lifetime vs population sparsity (Bricken et al. 2023, noise paper); intrinsic homeostatic plasticity. Contrast to E4a: it can also re-excite silent old-task neurons. | `e4b_homeo_k10[_splitS]` |
| E4c | Fly-style output learning | loss gradient reaches only the target-class logit; active neurons' weights to wrong classes are never decremented | E1b: most forgetting is in the output layer (refit 0.74 vs 0.53). FlyModel (Shen et al. 2021): decrementing wrong classes lets recent classes hijack shared neurons; dopamine acts per compartment. | `e4c_flyout_k10[_splitS]` |
| E4d | Neurogenesis | 400 neurons at the start, +50 every 700 epochs (fixed schedule, not task-aligned); unborn neurons are silent and frozen; each newborn starts excitatory and goes through its own GABA switch | Tonight: with a long dense phase (s = 5M) all neurons collapse onto task 1 (0.29). The GABA switch comes from a model of adult neurogenesis (Gozel & Gerstner 2021). | `e4d_neurogen_k10[_splitS]` |
| E4e | Kanerva read/write asymmetry | no training: evaluate final checkpoints with a larger k at read time than at write time | Kanerva (1993): with noisy or clustered data, store within a small radius and retrieve within a larger one. | analysis only: `analysis/kanerva_readk.py` |

E4e first look (k_read = k_write reproduces the logged results exactly; k_read chosen on the test
set, so treat as an upper bound): Pretrain k=10 0.621 → 0.668 (k_read 200); No-pretrain k=10
s=500k 0.545 → 0.583; No-pretrain k=10 s=5M 0.294 → 0.447; No-pretrain k=1 s=5M 0.560 → 0.583
(k_read 20; larger k_read hurts).

## Usage-weighted switch loss (E5, started 2026-12-08)

**What is tested.** Whether a load-balancing loss of the Switch-Transformer kind can spread new tasks
over less-used neurons without the failure of the homeostatic threshold (E4b, 0.421 vs 0.545). E4b's
failure ("homeostatic trap"): a target firing rate is two-sided, so neurons silent on the current task
(the old tasks' neurons) are made more excitable and recruited for the new task, which overwrites them.

**Loss** (`run_variant.py --variant aux`). L = CE + α · Σ_i g(f_i) · P_i
- P_i = batch mean of neuron i's post-activation. It is nonzero only for winners, so, as in plain
  SDMLP, only winning neurons get a gradient (the logger's sanity check still holds).
- f_i = N · u_i / Σ_j u_j, the neuron's share of usage (mean 1), with u_i = max(0, C_i − s): the
  neuron's lifetime number of activations after its GABA switch, read from the GABA counter C_i that
  SDMLP already keeps. Neurons still in the dense phase have u = 0.
- g(f) = max(0, f − 1): one-sided. Only neurons used more than their fair share are pushed.

Its gradient lowers an over-used winner's response to the current input, so that neuron loses the
top-k competition for inputs it does not match clearly, and the next-best, less-used neuron wins.
Nothing pulls silent neurons toward the data. Compared with the Switch Transformer
(L = α N Σ f_i P_i): f is the lifetime share, not the share in this batch (a continual-learning batch
holds only the current task, so a batch share would balance the current task over every neuron); P is
the winners' activation mass (the top-k competition plays the router; there is no softmax over neurons);
and the hinge replaces the softmax's implicit normalization so under-use is never rewarded.

| ID | What | Runs |
|---|---|---|
| E5cal | α ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}: No-pretrain, k=10, s=500k, 2,000 epochs/task, ordinal *tuning split* (9,000 train / 1,000 held-out training images per task), no validation pass. α picked by held-out accuracy after task 5; the test set is not read. | `e5cal_a{α}` (`scripts/e5_calib_jobs.txt`) |
| E5 | Chosen α on all four grid cells (Pretrain / No-pretrain × k=10 / k=1), 5 orderings, the same protocol as sections 3–4 (test sets, per-epoch validation pass on) | `e5_aux_{pre,nopre}_k{10,1}[_splitS]` |
| E5-abl | No-pretrain k=10, 5 orderings: (a) `--auxf batch` (Switch's in-batch f); (b) `--aux_sided two` (g = f − 1: under-used winners pulled toward the input) | `e5abl_batch_k10…`, `e5abl_two_k10…` |

Predictions, written before the runs: E5 ≥ SDMLP on No-pretrain k=10 (the cell with pile-up onto
task 1); little change at k=1 (one winner per input, little sharing). Ablation (b) moves toward E4b.

**E5cal result (v1, lifetime share f, hinge): the loss hurts, monotonically in α.** Held-out accuracy
after task 5 (ordinal tuning split, seed 0): α = 0: 0.626 · 0.01: 0.603 · 0.03: 0.462 · 0.1: 0.448 ·
0.3: 0.427 · 1: 0.211. Tasks 1–4 are identical across α (≈0.52 after task 4); the damage is all in
task 5, which overwrites task 4 (0.885 → 0.39 at α = 0.03, 0.30) and task 1. Diagnosis from the task-3/4
checkpoints: the previous task's neurons are *young*, so their lifetime share is low (median f 0.3–0.4)
and they are never pushed, while the old hubs are (their drift during task 5 falls from 0.175 to 0.068).
The loss therefore routes the new task onto the previous task's neurons. Low lifetime use marks a
neuron as young, not free: a second form of the homeostatic trap. Not run on the grid.

**E5 v2 (`--auxf sat`).** Same loss with g = u_i / (u_i + U): an importance that saturates (≈0 for a
neuron that has barely fired since its switch, ≈1 for any established one) instead of a share relative
to the mean, so every established neuron is protected and new data is pushed toward idle ones.
Calibration α ∈ {0.03, 0.3} × U ∈ {3·10⁴, 3·10⁵, 3·10⁶} (post-switch use per neuron after task 4:
median 2.3·10⁵, 99th percentile 1.5·10⁷), same protocol as E5cal, run ids `e5cal2_a{α}_U{U}`
(`scripts/e5v2_calib_jobs.txt`). The grid and ablations use whichever version and setting is best here,
and only if it beats α = 0 on the held-out score.

**E5 v3 (`--aux_on threshold`), run alongside v2.** In the Switch Transformer the balancing loss trains
the router, not the experts. In SDMLP the router and the stored keys are the same weights, so v1/v2 write
into old neurons' keys. v3 sends the same loss's gradient only to a per-neuron threshold θ_i (subtracted
before top-k; one SGD step at the run's lr: θ_i += lr · α · g_i · wins_i/B, clipped to [0, b_max]) and
never to the weights. θ rises only while an established neuron keeps winning current inputs, and stops once
it loses them, so it grows just enough to hand marginal inputs to idle neurons. g = u/(u + 3·10⁵).
Calibration α ∈ {0.1, 1} × b_max ∈ {0.03, 0.1}, run ids `e5cal3_a{α}_b{b_max}` (`scripts/e5v3_calib_jobs.txt`).

**E5 v2/v3 calibration result: no setting beats α = 0 (0.626).** Held-out acc after task 5 (ordinal tuning
split, seed 0; per-task final accuracies in brackets; α = 0: [0.84, 0.25, 0.20, 0.885, 0.96]):

| version | setting | acc | per task |
|---|---|---|---|
| v2 weights, g = u/(u+U) | α 0.03, U 3·10⁴ / 3·10⁵ / 3·10⁶ | 0.540 / 0.580 / **0.592** | U 3·10⁶: [0.83, 0.22, 0.17, 0.77, 0.97] |
| v2 | α 0.3, U 3·10⁴ / 3·10⁵ / 3·10⁶ | 0.198 / 0.202 / 0.261 | old tasks ≈ 0 |
| v3 threshold, b_max 0.03 | α 0.1 / 1 | 0.537 / 0.573 | α 1: [0.83, 0.16, 0.15, 0.77, 0.96] |
| v3, b_max 0.1 | α 0.1 / 1 | 0.204 / 0.199 | old tasks ≈ 0 |

Every version, at every strength, loses mostly on the previous task (task 4: 0.885 → 0.77 at best), and
strong settings erase all old tasks. A threshold that can reach 0.1 silences established neurons at test
time too. Whether the gaps of 0.03–0.05 are real depends on seed noise, which has not been measured:
next, SDMLP with seeds 1 and 2 and maturation (the closest working analogue, +0.04 on test) under the
same protocol (`scripts/e5_noise_jobs.txt`, also the two v1 ablations: batch f, two-sided).

**E5 v4 (`--auxf cls`, queued 03:35 ahead of the grid).** v1–v3 fail because "less used" picks the previous
task's young neurons. v4 makes the load class-conditional: for an input of class y,
L_aux = α · mean_b Σ_i g_{i,y_b} · out_{b,i}, g_{i,y} = o_{i,y} / (o_{i,y} + U), where o_{i,y} = neuron i's
lifetime post-switch wins on classes *other than* y (a 10 × N counter). An input is pushed away only from
neurons established for other classes; idle neurons and neurons already used for its own class are free, so
the previous task's neurons are protected even though they are young. Uses labels (available in training),
not task boundaries. Calibration α ∈ {0.03, 0.3} × U ∈ {3·10⁴, 3·10⁵}, run ids `e5cal4_a{α}_U{U}`
(`scripts/e5v4_calib_jobs.txt`). If it beats α = 0 beyond seed noise, it replaces v2 on the grid.

**E5 grid (queued 03:24) despite the negative calibration**, because the grid is the agreed evaluation for
every method and k = 1 or pre-training may behave differently: v2 α = 0.03, U = 3·10⁶, all four cells,
5 orderings, the sections 3–4 protocol (`scripts/e5_grid_jobs.txt`, run ids `e5_aux_{nopre,pre}_k{10,1}[_splitS]`).
Prediction from calibration: slightly below SDMLP in the No-pretrain k = 10 cell.

**Seed noise, matched maturation, v1 ablations (done 04:09).** Same protocol (ordinal tuning split, full
length, held-out score):

| run | acc | per task |
|---|---|---|
| SDMLP seeds 0 / 1 / 2 | 0.626 / 0.613 / 0.631 (mean 0.623, sd 0.009) | seed 1: [0.84, 0.24, 0.18, 0.85, 0.95] |
| maturation seeds 0 / 1 | 0.629 / 0.631 | no gain under this protocol on this ordering (test, 5 orderings: +0.04) |
| v1 ablation (a) batch f, α 0.03 | **0.212** | [0.03, 0.06, 0.00, 0.00, 0.98]: every old task erased |
| v1 ablation (b) two-sided g = f − 1, α 0.03 | **0.670** | [0.89, 0.31, 0.26, 0.93, 0.94]: every old task better |

(a) confirms the within-batch trap: a batch holds only the current task, so balancing within it spreads
the current task over every neuron. (b) contradicts the prediction (it was expected to move toward
homeostatic): +0.047, about 5 seed sd. Under-used winners are also pulled toward the current input, but
only winners get a gradient, so silent neurons are still never pulled: the protection against the
homeostatic trap comes from winners-only P and lifetime f, not from the hinge. Replication (seeds 1, 2)
and α ∈ {0.01, 0.1, 0.3} queued (`scripts/e5v5_jobs.txt`, run ids `e5cal_two_*`).
The v2 grid was cut to the 8 jobs already running (orderings ordinal and 3); the other 12 were cancelled.

## Tuning dependence, stage 1 (E6, started 2026-12-08)

**What is tested.** How much each method depends on good hyperparameters. Methods: SDMLP,
maturation, homeostatic, neurogenesis, aux (E5 v2, `--auxf sat`; added 03:25 with its own α and U ranges). Flyout is dropped (weakest, changes only the output rule).

**Proxy run.** First 3 tasks, 200 epochs per task, 9,000 training images per task, no per-epoch
validation pass (the GABA counters see training images only). Score = seen-class accuracy on the
1,000 held-out training images per task after task 3. The CIFAR-10 test set is not read.
Orderings: ordinal and seed 15 (`data/splits/ConvMixerEmbeddings/{CIFAR10,CIFAR10_RandSeed_15}_tune`,
made by `scripts/make_tune_splits.py`, 500 images per class held out with seed 2026).

**Configs.** Per method: c00 = the method's default translated to relative units, c01–c16 = random.
k and the switch point are the same 16 draws for every method; every knob is log-uniform in relative
units (ranges, conversions and defaults in the docstring of `scripts/make_tune_jobs.py`; resolved values
in `runs/tune/configs.json`). k ∈ [1, 100]; switch point ρ ∈ [0.003, 1] with s = ρ · E · 9,000.
Jobs: `scripts/tune_jobs.txt`, run by `scripts/run_jobs.sh`. Run ids `tune_<method>_c<j>_{ord,o15}`.

**Read-outs** (computed on the proxy scores): median, 10th percentile, best − median, share of configs
within 0.02 of best, variance share of config vs ordering, expected best after n = 1, 2, 4, 8, 16 configs.
Stage 2 (full-length evaluation of the picks) follows from these.

**E6 stage 1 result (4 methods done 04:05; aux pending).** `analysis/tune_stage1.json`:

| method | default | median | p10 | best | E[best of 1 / 4 / 16] | within 0.02 of best | var. share of config |
|---|---|---|---|---|---|---|---|
| SDMLP | 0.606 | 0.706 | 0.554 | 0.865 | 0.689 / 0.814 / 0.865 | 19% | 0.95 |
| maturation | 0.663 | 0.750 | 0.585 | 0.863 | 0.724 / 0.833 / 0.863 | 19% | 0.95 |
| homeostatic | 0.779 | 0.664 | 0.596 | 0.853 | 0.691 / 0.798 / 0.853 | 12% | 0.89 |
| neurogenesis | 0.696 | 0.556 | 0.324 | 0.836 | 0.541 / 0.744 / 0.836 | 6% | 0.98 |

Same ceiling for every method (0.84–0.87). SDMLP, maturation and homeostatic peak at k 4–18 with a late
switch (ρ 0.35–0.6); neurogenesis peaks with an early switch (ρ ≤ 0.07) and gives 0.32 (newest task only)
for every late-switch config. Maturation is the least tuning-dependent, neurogenesis the most. Cross-ordering
transfer at n = 16 equals same-ordering best for all four (the same config wins on both orderings).

**E6 stage 3, proxy check (queued 02:45, before stage 1 finished).** Interim stage-1 scores favour a
late switch (ρ ≈ 0.35–0.6, i.e. top-k in force only after a third to half of task 1). At full length that
regime is the s = 5M one that scored 0.294 on test (ρ ≈ 0.25). If the proxy rewards it, tuning on the proxy
picks configs that fail at full length. Check: the proxy's top configs plus two early-switch ones, run at
full length (5 tasks × 2,000 epochs, ordinal tuning split, held-out score, relative knobs converted with
E = 2,000): SDMLP c03, c04, c14, c08, c13; maturation c01, c03, c15; homeostatic c14 and its default c00.
SDMLP's default at full length is `e5cal_a0` (0.626). Jobs `scripts/fullcheck_jobs.txt` (generator
`scripts/make_fullcheck_jobs.py`), run ids `full_<method>_c<j>_ord`. Prediction: late-switch configs fall
below the default at full length.

**E6 stage 3 result: the prediction was wrong; the proxy mostly ranks configs right.** Full length vs
proxy (ordinal): SDMLP c03 (k 4, ρ 0.48) 0.687 vs proxy 0.848; c14 (k 9, ρ 0.62) 0.672 / 0.826; c04 (k 1,
ρ 0.35) 0.613 / 0.826; c13 (k 1, ρ 0.06) 0.532 / 0.689; c08 (k 10, ρ 0.075) **0.305** / 0.710; maturation c03
0.690 / 0.850; homeostatic c14 0.683 / 0.847, c00 0.574 / 0.746. Default SDMLP 0.623 / 0.619. Late
switches are good at full length too; the proxy's one big miss is c08, which collapses at full length.
So at k ≈ 10 accuracy is not monotone in s: good at ρ 0.025, collapsed at 0.075 (and at 0.25 on test, the
s = 5M run), good again at 0.5–0.6. **k × s map queued** to locate the valley: k ∈ {10, 1} ×
ρ ∈ {0.01, 0.05, 0.1, 0.15, 0.25, 0.35, 0.8}, full length, held-out score (`scripts/smap_jobs.txt`, run ids
`smap_k{k}_r{ρ}`).

## Final results: k × ρ sweep (E7, planned 2026-12-08, written before launch)

**What is tested.** Whether each method's effect holds across k and the switch point, with nothing tuned on the
test set. This is the main results table. Scope decisions (agreed 2026-12-08): no pre-training (a pretrain row
would need one ImageNet32 pre-training per method × k); homeostatic and flyout are not rerun (clear negatives in
E4, homeostatic tuned in E6 only matches tuned SDMLP; shown as the earlier E4 comparison, which used the leaky
protocol); NGA to be added once defined. This departs from the four-cell evaluation grid on purpose.

| | |
|---|---|
| Methods | SDMLP; maturation (U = 10⁶ · k/10, scaled with k as in E6); switch loss (lifetime f, two-sided, α = 0.03, tuned at k = 10 only); neurogenesis (E4d defaults: 400 neurons, +50 every 700 epochs) |
| Grid | k ∈ {1, 10, 25} × ρ ∈ {0, 0.01, 0.2}; 5 orderings each (ordinal, 3, 15, 27, 97), seed 0; 180 runs |
| Switch point | ρ = s / images the counters see in task 1. With no validation pass that is 10,000 × 2,000 = 20M, so s = ρ · 20M: ρ 0 → s = 1 (no switch: only the first batch is dense), ρ 0.01 → 200k (paper: 250k), ρ 0.2 → 4M (inside the dip of the k × s map; E3a's 5M was ρ ≈ 0.21) |
| Protocol | no pre-training, 2,000 epochs/task, SGD lr 0.05, batch 128, CIFAR-10 test sets. **`--no_val`**: upstream's per-epoch validation pass runs test images through the training forward and increments the GABA counters (no `self.training` check in `TopK_Act`), so test images would steer the switch and every counter-based method. Not comparable with E3/E4 numbers, which had the leak; SDMLP is rerun inside the grid. |
| Upper bound | joint training on all 10 classes, same step budget, k ∈ {1, 10, 25}, s = 200k, leak-free (`run_iid.py --no_val`) |
| Logging | `--no_step_log`; `--eval_every 50`: read-only accuracy on every seen task every 50 epochs (record type `eval`), replacing the validation curves; epoch records carry `train_loss_mean`. A/B check: a run with eval every epoch ends with bit-identical weights and accuracy matrix to one without. |
| Jobs | `scripts/make_ks_jobs.py` → `scripts/ks_jobs_A.txt` (SDMLP, maturation, joint bound) and `scripts/ks_jobs_B.txt` (switch loss, neurogenesis); run ids `e7_<method>_k<k>_rho<ρ>[_splitS]`, `e7_iid_k<k>_rho0.01` |

**Metrics (fixed before the results).** Per config, mean ± sd over the 5 orderings:
- A = mean_j R[T, j] (final accuracy) and F (Chaudhry et al. 2018) from `acc_matrix.npy`; plasticity = mean_t R[t, t].
- Dead: zero wins on the 10,000 test images at the final checkpoint; died: active at an earlier task end; near-dead: rate < 0.1 · k/N.
- Lifetime sparsity: per-neuron rate over the 10,000 test images; summarised by Gini and the near-dead fraction.
- Comparison with SDMLP: paired by ordering (same 5 orderings): mean difference ± sd and how many of 5 orderings it wins.
- Secondary: read-k with a **fixed rule, k_read = 10 · k**, on final checkpoints. (The 10× rule was picked in E4e after looking at test accuracy; it is fixed here, not re-chosen.)

**Predictions (Claude's, written before the runs).**
1. ρ 0 vs 0.01: A within ±0.03 for SDMLP at every k; more dead or near-dead neurons at ρ 0.
2. ρ 0.2: SDMLP at k = 10 collapses (≈0.3, as E3a), k = 1 less so (≈0.55); k = 25 like k = 10.
3. Neurogenesis is hurt by a late switch (E6: 0.32 for every late-switch config): worst method at ρ 0.2.
4. Maturation and the switch loss help most at k = 10 and 25, ρ 0.01 (+0.03 to +0.05); little change at k = 1.
5. No method beats SDMLP by more than 0.02 at k = 1.

**Results, file A (SDMLP, maturation, joint bound; done 2026-12-09 06:15).** All 93 runs finished; every run's
re-scored final accuracy matches its logged one. Full table (F, plasticity, dead, near-dead, Gini, read-10k, paired
differences): `analysis/e7_results_A.md` / `.json`; figure `analysis/plots/plot_e7.py`. Per-run `config.json` and
`acc_matrix.npy` are in `runs/e7_*`. Switch loss and neurogenesis (file B) follow.

| A (F), mean of 5 orderings | ρ 0 | ρ 0.01 | ρ 0.2 |
|---|---|---|---|
| SDMLP k 1 | 0.294 (0.65) | 0.669 (0.24) | 0.562 (0.38) |
| maturation k 1 | 0.357 (0.67) | 0.695 (0.19) | 0.566 (0.35) |
| SDMLP k 10 | 0.313 (0.84) | 0.541 (0.54) | 0.315 (0.82) |
| maturation k 10 | 0.380 (0.75) | 0.597 (0.46) | 0.299 (0.84) |
| SDMLP k 25 | 0.283 (0.88) | 0.396 (0.73) | 0.220 (0.95) |
| maturation k 25 | 0.344 (0.80) | 0.463 (0.65) | 0.218 (0.95) |

Joint training (upper bound): 0.838 / 0.854 / 0.888 at k = 1 / 10 / 25.

- ρ 0.01 is best at every k. No switch period (ρ 0) collapses every cell to about 0.3; a late switch (ρ 0.2) is as
  bad as none once k ≥ 10. Smaller k forgets less (SDMLP F at ρ 0.01: 0.24 → 0.54 → 0.73).
- Maturation beats SDMLP on 5/5 orderings in all six ρ 0 and ρ 0.01 cells (+0.027 to +0.068) and ties at ρ 0.2.
- Predictions: (1) wrong: ρ 0 is not within ±0.03 of ρ 0.01, it collapses (dead neurons are higher at ρ 0, as
  predicted: 0.90 vs 0.37 at k = 1). (2) right: k = 10 at 0.315, k = 1 at 0.562, k = 25 like k = 10. (4) right in
  direction, larger than predicted at k = 25 (+0.067). (5) wrong, narrowly: maturation +0.027 at k = 1, 5/5.
  (3) awaits file B.

## NGA: Novelty-Gated Assemblies (started 2026-12-07)

A modular alternative to SDMLP's top-k/GABA-switch, motivated by this fork's own E4 findings:
methods that steer activity away from already-committed neurons and/or add fresh capacity beat
the baseline (Maturation +0.039, Neurogenesis +0.049), while methods that rebalance usage
indiscriminately or protect everything uniformly hurt (Homeostatic −0.124, Flyout −0.048). NGA
generalizes "recruit the uncommitted, protect the committed" into a continuous, task-blind
mechanism that **replaces** the GABA schedule outright (an optional `gaba_mode="compatible"` keeps
the original schedule for controlled recruitment-only comparisons).

For each input, NGA computes SDM's own similarity scores unchanged, estimates novelty from them
(default: `1 - max(similarity)`), reads each neuron's commitment (default: the same
`neuron_activation_counters` buffer the GABA switch already uses), adjusts recruitment scores
toward uncommitted neurons in proportion to novelty, derives a bounded assembly breadth from
novelty, gates activity (adaptive top-k / sparsemax / entmax), and scales each neuron's learning
rate down in proportion to its commitment. Every stage is an independently-selectable module (see
`NGA/config.py:NGAConfig` for the full field list and `NGA/config.py:PRESETS` for every experiment
below). Code: `NGA/` (modules) + `run_nga.py` (CLI/runner, mirrors `run_variant.py`'s pattern) +
`sdm_logging/nga_callback.py` (logger subclass).

### Implementation decisions and deviations

1. **Installed as a `models.TopK_Act.Top_K.forward` monkeypatch**, like `run_variant.py`'s
   existing variants, not a new model class — keeps `model.sdm_module.fc1` / `.top_k` /
   `.purkinje_layer` intact, so `sdm_logging/readout_test.py` and `run_iid.py`'s `IIDLog` work on
   NGA checkpoints unmodified (both hardcode those attribute paths).
2. **Default commitment measure reuses `neuron_activation_counters`.** `k_approach` stays
   `"GABA_SWITCH_ACT_BIN"` even in `gaba_mode="off"` so `Top_K.__init__` still allocates the
   counter and `BaseModel.on_save_checkpoint`/`reload_neuron_activation_counters` keep
   persisting/reloading it through `--load_path` for free. Non-default commitment measures and
   novelty-calibration running stats get their own state (`NGA/state.py:NGAState`), persisted via
   a monkeypatched wrapper around those same two methods — deliberately *not* via
   `register_buffer`, since that would hit strict `load_state_dict` key-matching the moment a
   checkpoint without those exact keys (e.g. a plain pretrained one) is loaded.
3. **Eval/validation passes never mutate commitment or novelty-calibration state** (counter
   increments, novelty running-stat updates, the post-batch commitment update are all guarded by
   `self.training`). This is a deliberate departure from upstream `Top_K.forward`, which increments
   `neuron_activation_counters` on every pass, train or eval — a known, documented quirk
   (`docs/LOGGING_SPEC.md`) shared by every prior SDMLP/E4 result. It matters more for NGA since
   commitment actively drives recruitment/breadth/plasticity, not just a GABA-ramp threshold, so
   the spec's no-eval-mutation requirement is honored exactly rather than reproducing the quirk.
   One consequence: `gaba_mode="compatible"` matches unpatched upstream math exactly in
   **training**-mode (verified by `test_baseline_equivalence`), but not bit-for-bit on eval passes.
4. **Two different gate gradient conventions, deliberately.** `AdaptiveTopKGate` uses the same
   detached-threshold, straight-through convention as the upstream subtract mechanism (and
   `run_variant.py`'s variants) — gradient 1 on survivors, 0 elsewhere, regardless of support size.
   Sparsemax/entmax instead use the textbook-exact analytical gradient (a custom
   `torch.autograd.Function`, not autograd-through-the-bisection-loop, which would be both
   expensive and actually gradient-free through its boolean branching). This is what makes the
   literature's "zero gradient at support size 1" problem genuinely appear in
   `gate_mode="direct"` and genuinely get fixed by `gate_mode="multiplicative"`
   (`h = g * relu(raw)`) — verified by `test_gate_support1_grad`. A detached-threshold sparsemax
   would not exhibit this problem, making the two modes indistinguishable, which is not what the
   spec asks the experiments to isolate.
5. **No `entmax` package is installed** (`requirements.txt` has scipy, not entmax) and this
   environment has no assumed path to install one, so sparsemax and alpha-entmax are implemented
   inline in `NGA/gates.py` (standard bisection forward, closed-form analytical backward).
6. **Selective plasticity is a gradient hook** registered once per model instance on
   `fc1.weight`/`purkinje_layer.weight`, firing inside `manual_backward` — before
   `clip_grad_norm_` and `opt.step()` — so grad clipping and (for SGDM) the optimizer's momentum
   buffer act on the already-scaled gradient, making the per-neuron scaling actually reach the
   parameter update (verified by `test_plasticity_reaches_update`, SGD and SGDM).
7. **The existing logger's hard sanity assertion does not hold for adaptive breadth, and is
   disabled outside `gaba_mode="compatible"`.** The plan originally assumed the parent's check
   (support size among *fully-GABA-switched* neurons ≤ k) would already hold for NGA's default
   commitment measure, reasoning that broad assemblies on novel inputs should be mostly
   *uncommitted* neurons. **This assumption was wrong** — confirmed empirically on the first real
   GPU run (2026-12-07): with `breadth_mode="linear"` (NGA-3 and everything built on NGA-4),
   assemblies routinely widen to 50 neurons for novel inputs, and with `recruitment_lambda=0.5`
   committed neurons regularly make up 11–17 of those 50 just from raw similarity — recruitment's
   additive bonus isn't strong enough to always displace them, and there's no reason it should be:
   the check assumes a fixed-width assembly (plain top-k/GABA-switch, where total active count is
   already capped at k, so trivially at most k of those can be committed), which stops applying
   the moment breadth is allowed to exceed k at all — that's the entire premise of adaptive
   breadth, not a defect in it. `SDMPlasticityLogger.__init__` now sets `self._assert_switched_le_k
   = True` (preserving this check exactly for SDMLP/E4, which never violate it) and the assertion
   is now conditional on that flag; `NGAPlasticityLogger.on_train_epoch_end` sets it to
   `cfg.gaba_mode == "compatible"` fresh each epoch before calling `super()` — true only in
   compatible mode, where breadth genuinely is fixed at k and the check is correct again. The real
   invariant for `gaba_mode="off"` is the ceiling `NGAPlasticityLogger` itself added: raw
   active-neuron count ≤ `breadth_max`, a real hard ceiling for `adaptive_topk` (exact support-size
   control via sort+gather). For sparsemax/entmax, temperature controls support size only
   approximately (the spec's own "fixed temperature does not guarantee fixed support size") — a
   fixed multiplier on `breadth_max` was tried (1.5×) and still fired as a nuisance failure on a
   longer run (76 active vs. a 75 ceiling for a 50 target; an earlier, shorter run had only reached
   51–53), i.e. the overshoot isn't a fixed percentage and grows with schedule length. So for
   sparsemax/entmax specifically, exceeding `breadth_max` is logged (`type="nga_breadth_overshoot"`)
   rather than asserted on, and the only hard assertion left is `max_support <= N/2` — unambiguously
   pathological, matching what the documented s=5M dense-phase failure (near-total collapse)
   actually looks like, nowhere near a few dozen neurons over a 50-neuron target.
   `NGAPlasticityLogger(SDMPlasticityLogger)` otherwise
   calls `super()` first (keeping accuracy/assemblies/drift/checkpoints unchanged) and adds
   per-step/per-task metrics: novelty (raw + calibrated), breadth and support-size distributions
   (mean/p50/p90/p99/max, to catch transient broad phases), commitment distribution and remaining
   capacity, fraction of novel-probe-input activity on uncommitted neurons, and a weight-drift/
   commitment correlation. No file this subclass produces replaces an existing one.
8. **Pretrain-row (SGDM-momentum) NGA runs are deferred**, exactly mirroring E4a–d's own scope
   (No-pretrain row only so far). The plasticity hook is already momentum-correct and tested.
9. Hyperparameter defaults chosen (not derived from prior art, flagged as our choices):
   `recruitment_lambda=0.5`; `breadth_min=10` (=k), `breadth_max=50` (5% of N=1000, deliberately
   far below the s=5M/0.294 regime); `plasticity_p_min=0.1`; `commitment_c0=500000` (matches the
   existing GABA `s`); `entmax_alpha=1.5`; `novelty_topm=5`; gate temperature `= base_temp/breadth`
   (the spec flags "temperature ≠ support size" as unresolved; this is our choice).
10. "No novelty-conditioning" ablation strips only recruitment's `nu` term (breadth stays
    novelty-dependent). Default commitment stays cumulative-count (no decay); `NGA-4-ema_commitment`
    is a side-comparison preset, not an ablation of the shipped default.

### Experiment presets (`NGA/config.py:PRESETS`)

| ID | Config name | Change vs previous | Motivation | Run ids (queued, not yet launched) |
|---|---|---|---|---|
| NGA-0 | `NGA-0` | fixed top-k, no GABA annealing (pure sanity baseline) | isolates the cost of skipping the GABA ramp's dense warm-up phase | `nga0_fixed_k10[_splitS]` |
| NGA-1 | `NGA-1` | + commitment-only recruitment (no novelty term) | tests recruitment alone, the piece most structurally similar to Maturation/Neurogenesis | `nga1_commit_k10[_splitS]` |
| NGA-2 | `NGA-2` | + novelty-conditioned recruitment | adds the E1b-validated novelty signal (~0.09 max-sim drop at task starts) | `nga2_novelty_k10[_splitS]` |
| NGA-3 | `NGA-3` | + novelty-dependent breadth | tests adaptive breadth; highest-risk piece given the documented s=5M failure | `nga3_breadth_k10[_splitS]` |
| NGA-4 | `NGA-4` | + commitment-dependent plasticity = **full NGA** (adaptive top-k) | combines recruitment + protection, our best guess at the strongest variant | `nga4_full_k10[_splitS]`, `nga4_full_k1[_splitS]` |
| NGA-5 | `NGA-5` | full NGA, gated-sparsemax instead of adaptive top-k | smoothness/engineering comparison | `nga5_sparsemax_k10[_splitS]` |
| NGA-6 | `NGA-6` | full NGA, alpha-entmax | smoothness/engineering comparison | `nga6_entmax_k10[_splitS]` |
| NGA-7 | `NGA-7` | full NGA, shuffled novelty (control) | should underperform NGA-4 if novelty is doing real work | `nga7_shufnov_k10[_splitS]` |
| NGA-8 | `NGA-8` | full NGA, shuffled breadth (control) | should underperform NGA-4 if adaptive breadth is doing real work | `nga8_shufbr_k10[_splitS]` |
| — | `NGA-4-no_recruitment` | full NGA minus recruitment bonus | ablation | `nga4a_norecruit_k10[_splitS]` |
| — | `NGA-4-no_novelty` | full NGA minus novelty-conditioning (commitment-only recruitment) | ablation | `nga4b_nonovelty_k10[_splitS]` |
| — | `NGA-4-no_breadth` | full NGA minus adaptive breadth (fixed k) | ablation; plausibly the safest strong performer | `nga4c_nobreadth_k10[_splitS]` |
| — | `NGA-4-no_plasticity` | full NGA minus selective plasticity | ablation | `nga4d_noplastic_k10[_splitS]` |
| — | `NGA-4-ema_commitment` | full NGA, EMA (decaying) commitment instead of cumulative count | robustness side-comparison, not an ablation of the shipped default | `nga4e_emacommit_k10[_splitS]` |

All No-pretrain, k=10, s=500k unless noted (`nga4_full_k1` adds the k=1 cell). Queue:
`scripts/e5_queue.sh` + `scripts/e5_queue.txt`, same structure as `scripts/e4_queue.sh`. **Not yet
launched** — pending review of this table and the feasibility assessment below. Also planned, not
yet queued: the full 4-cell evaluation grid, a stream-length robustness sweep (1/10/100/2000
epochs/task, unchanged hyperparameters), and E2-style incomplete-pretraining reuse.

### Pre-launch correctness tests (`NGA/tests/`, run via `NGA/tests/run_all.py`)

One test per required property in the implementation spec's section 7: `test_baseline_equivalence`
(NGA-0/`gaba_mode=compatible` vs. unpatched upstream, training-mode only — see deviation #3 above),
`test_gate_support1_grad` (sparsemax/entmax zero-gradient-at-support-1 and the multiplicative
fix), `test_plasticity_reaches_update` (per-neuron scaling survives clipping/momentum, SGD and
SGDM), `test_checkpoint_roundtrip` (full NGA state through both the Lightning and logger
checkpoint paths, plus the retain-vs-reset choice), `test_commitment_accumulation` (every measure
× normalizer vs. closed form), `test_recruitment_prefers_uncommitted`, `test_breadth_behavior`
(monotonicity/bounds per mode, the breadth_max regression guard, shuffled preserves the value
multiset), `test_no_leakage` (static source check: no task-ID/label/test-data reference anywhere
in the forward/calibration path), `test_eval_no_mutation`, `test_config_scale_validation`.

**Run status (2026-12-07):** 6/10 pass in this session's environment (`test_commitment_accumulation`,
`test_recruitment_prefers_uncommitted`, `test_breadth_behavior`, `test_gate_support1_grad`,
`test_config_scale_validation`, `test_no_leakage` — everything that doesn't need to construct a
real model). The remaining 4 (`test_baseline_equivalence`, `test_plasticity_reaches_update`,
`test_checkpoint_roundtrip`, `test_eval_no_mutation`) construct a real `SDM`/`BaseModel` instance
and could not be run here: this session's shared environment has no working PyTorch Lightning
(the `pytorch_lightning` package present resolves to an empty/stub module — `pl.LightningModule`,
`pl.Callback` etc. don't exist — and a fresh install is blocked by a system OpenSSL/Python ABI
mismatch unrelated to this repo). They are implemented and manually reviewed but **not yet
verified by execution**; run `.venv/bin/python NGA/tests/run_all.py` on a machine with this repo's
real environment (e.g. the Mac environment in the Environment section below) before trusting
anything built on top of them.

### Feasibility assessment

Grounded in `results.md`: SDMLP 0.545, Maturation 0.584 (+0.039), Neurogenesis 0.594 (+0.049),
Homeostatic 0.421 (−0.124), Flyout 0.497 (−0.048).

- **Likely to help:** NGA-1/NGA-2 are structurally close to what already worked (steering activity
  away from saturated capacity). **NGA-4 (full)** is the highest-confidence candidate to beat
  0.545 and plausibly rival/beat Neurogenesis's 0.594 — it both routes new material away from
  committed neurons *and* slows weight change specifically in committed neurons/output rows, a
  targeted version of what Flyout attempted indiscriminately (and which hurt, likely because it
  protected all wrong-class weights everywhere rather than selectively by commitment).
  `NGA-4-no_breadth` is plausibly the single safest/best performer — recruitment + plasticity
  without NGA-3's dense-phase risk.
- **Likely to hurt or be flat:** NGA-0 removes the GABA ramp's early dense warm-up for
  freshly-initialized random addresses; expect it at or below 0.545. NGA-7/NGA-8 (shuffled
  controls) are expected to underperform NGA-4 by design — if they don't, that undercuts the
  claimed mechanism.
- **Genuinely uncertain:** NGA-3 (adaptive breadth) carries real risk given the documented
  s=5M/0.294 failure; `breadth_max` bounds it, but the net effect of transient widening at task
  boundaries is unclear without running it. NGA-5/NGA-6 are primarily a smoothness/engineering
  comparison against adaptive top-k, with no strong accuracy-direction prior.

## four_method_sweep, Part B (switch-loss + neurogenesis, k × ρ, started 2026-12-08)

*Note (merge, 2026-12-09): these runs used this branch's own copies of `run_logged.py`, `run_variant.py`, `run_iid.py` and `sdm_logging/callback.py` (based on the 2026-12-07 commit, before the E7 lock), not the locked E7 code. They are an independent replication of E7 file B, not rows of the E7 table. The merge keeps the locked versions of those four files.*

A k×ρ sweep, ported from a collaborator's `plasticity-experiments` branch (`e7/` there — renamed
`four_method_sweep` here to avoid colliding with this repo's own unrelated `e7_*`/`make_e7_*`
files, which are the NGA structural-ablation sweep above, not this). The full sweep is 4 methods
(SDMLP, maturation, switch-loss, neurogenesis) × k ∈ {1, 10, 25} × ρ ∈ {0, 0.01, 0.2}, split into
two halves across two people: job A (SDMLP + maturation) and **job B, run here (switch-loss +
neurogenesis)** — 2 methods × 9 configs = 18 configs, each run across 5 orderings (ordinal +
`--split_seed` 3/15/27/97) = 90 runs. No pre-training, 1000-neuron SDMLP, frozen ConvMixer
embeddings, Split-CIFAR10 (5 tasks × 2 classes), SGD lr 0.05, batch 128, 2000 epochs/task, seed 0 —
same base setup as the rest of this fork's no-pretrain row.

ρ is the GABA switch point as a fraction of task-1 image count under `--no_val` (10,000
images/task × 2000 epochs = 20,000,000): `gaba_T = round(ρ × 20,000,000)` → ρ=0→`1`,
ρ=0.01→`200000`, ρ=0.2→`4000000`.

**Protocol change — not comparable to any other row in this file.** `models/Base_Model.py`'s
`validation_step` calls `self.forward(x, ...)`, which runs through `models/TopK_Act.py`'s
unmodified, un-guarded `self.neuron_activation_counters += ...` — so every prior run in this repo
(the evaluation grid, E1–E4, NGA's `gaba_mode="compatible"` runs) has validation-set images
silently counting toward the GABA-switch counter during training, changing *when* the model
switches, not just what gets reported. (NGA's own forward replacement already guards this by
`self.training` for NGA itself — see the NGA section above — but that fix was never ported to
`run_logged.py`/`run_variant.py`.) This sweep instead adds `--no_val` (`limit_val_batches=0`),
skipping validation during training entirely; `sdm_logging/callback.py`'s task-end accuracy
(`overall_acc_seen`) is unaffected either way, since it's computed in `on_train_epoch_end`, a
training-loop hook that fires regardless of whether validation runs. `--eval_every 50` adds a
periodic read-only accuracy check (`type="periodic_eval"` in `metrics.jsonl`) within each task, on
top of the existing task-boundary accuracy. `--no_step_log` skips only the per-step
`metrics.jsonl` I/O; the sanity-check assertions computed from the same per-step stats still run.

Code: `run_variant.py --variant aux` (new; `--auxf life --aux_sided {one,two} --alpha`, minimal
port of the collaborator's switch-loss — only the `life`/`weights`-mode/one-or-two-sided
combination this sweep calls for, not their `batch`/`cls`/`sat` modes or `--aux_on threshold`).
`--variant neurogenesis` already existed (E4d) — no changes.

Queue: `scripts/make_four_method_sweep_queue.py` generates
`scripts/four_method_sweep_{ordinal,rest}_queue.txt` (18 lines each), run through
`scripts/stageC_launch_ordinal.sh` / `scripts/stageC_launch_rest.sh` **unmodified**. Scored by
`analysis/four_method_sweep_results.py` → `analysis/four_method_sweep_results.md`.

### Results

18/18 configs finished all 5 orderings (2026-12-09). Mean ± sd over 5 orderings, from
`analysis/four_method_sweep_results.py` → `analysis/four_method_sweep_results.md`:

| Method | k | ρ | A | F | BWT | plasticity | dead_ever | gini |
|---|---|---|---|---|---|---|---|---|
| Switch loss (aux) | 1 | 0 | 0.279 ± 0.050 | 0.768 ± 0.138 | -0.768 ± 0.138 | 0.893 ± 0.082 | 21.400 ± 4.506 | 0.964 ± 0.004 |
| Switch loss (aux) | 1 | 0.01 | 0.698 ± 0.047 | 0.219 ± 0.076 | -0.219 ± 0.076 | 0.873 ± 0.015 | 6.200 ± 4.147 | 0.817 ± 0.039 |
| Switch loss (aux) | 1 | 0.2 | 0.255 ± 0.059 | 0.406 ± 0.082 | -0.406 ± 0.082 | 0.580 ± 0.116 | 0.000 ± 0.000 | 0.500 ± 0.087 |
| Switch loss (aux) | 10 | 0 | 0.411 ± 0.057 | 0.709 ± 0.080 | -0.709 ± 0.080 | 0.977 ± 0.008 | 2.600 ± 0.548 | 0.822 ± 0.033 |
| Switch loss (aux) | 10 | 0.01 | 0.630 ± 0.036 | 0.421 ± 0.052 | -0.421 ± 0.052 | 0.967 ± 0.006 | 0.000 ± 0.000 | 0.870 ± 0.015 |
| Switch loss (aux) | 10 | 0.2 | 0.232 ± 0.026 | 0.935 ± 0.027 | -0.935 ± 0.027 | 0.980 ± 0.005 | 0.000 ± 0.000 | 0.366 ± 0.064 |
| Switch loss (aux) | 25 | 0 | 0.449 ± 0.058 | 0.662 ± 0.079 | -0.662 ± 0.079 | 0.978 ± 0.007 | 0.200 ± 0.447 | 0.700 ± 0.023 |
| Switch loss (aux) | 25 | 0.01 | 0.523 ± 0.032 | 0.568 ± 0.046 | -0.568 ± 0.046 | 0.977 ± 0.006 | 0.000 ± 0.000 | 0.783 ± 0.005 |
| Switch loss (aux) | 25 | 0.2 | 0.202 ± 0.003 | 0.975 ± 0.005 | -0.975 ± 0.005 | 0.983 ± 0.004 | 0.000 ± 0.000 | 0.260 ± 0.071 |
| Neurogenesis | 1 | 0 | 0.276 ± 0.012 | 0.646 ± 0.122 | -0.646 ± 0.122 | 0.792 ± 0.099 | 9.000 ± 1.000 | 0.990 ± 0.001 |
| Neurogenesis | 1 | 0.01 | 0.828 ± 0.010 | 0.134 ± 0.022 | -0.134 ± 0.022 | 0.935 ± 0.008 | 5.400 ± 3.847 | 0.569 ± 0.010 |
| Neurogenesis | 1 | 0.2 | 0.776 ± 0.041 | 0.228 ± 0.057 | -0.228 ± 0.057 | 0.958 ± 0.009 | 8.800 ± 3.271 | 0.508 ± 0.004 |
| Neurogenesis | 10 | 0 | 0.304 ± 0.038 | 0.846 ± 0.055 | -0.846 ± 0.055 | 0.981 ± 0.007 | 0.000 ± 0.000 | 0.929 ± 0.005 |
| Neurogenesis | 10 | 0.01 | 0.649 ± 0.056 | 0.400 ± 0.078 | -0.400 ± 0.078 | 0.970 ± 0.008 | 0.000 ± 0.000 | 0.752 ± 0.018 |
| Neurogenesis | 10 | 0.2 | 0.566 ± 0.033 | 0.511 ± 0.049 | -0.511 ± 0.049 | 0.975 ± 0.007 | 0.000 ± 0.000 | 0.530 ± 0.007 |
| Neurogenesis | 25 | 0 | 0.284 ± 0.044 | 0.876 ± 0.061 | -0.876 ± 0.061 | 0.985 ± 0.005 | 0.000 ± 0.000 | 0.858 ± 0.007 |
| Neurogenesis | 25 | 0.01 | 0.426 ± 0.098 | 0.693 ± 0.130 | -0.693 ± 0.130 | 0.981 ± 0.007 | 0.000 ± 0.000 | 0.810 ± 0.010 |
| Neurogenesis | 25 | 0.2 | 0.411 ± 0.070 | 0.710 ± 0.092 | -0.710 ± 0.092 | 0.979 ± 0.007 | 0.000 ± 0.000 | 0.546 ± 0.012 |

ρ vs. accuracy is a valley at every k, for both methods: ρ=0.01 beats both ρ=0 and ρ=0.2 in
every one of the 6 (method, k) cells — e.g. aux k=1: 0.279 (ρ=0) → 0.698 (ρ=0.01) → 0.255
(ρ=0.2); neurogenesis k=1: 0.276 → 0.828 → 0.776. Same qualitative shape documented for
SDMLP's own switch-point ratio in E6/E9. k=1 at ρ=0.01 is the best cell for both methods
(neurogenesis 0.828, aux 0.698) — accuracy falls off monotonically as k increases at fixed ρ=0.01
(k=1 → k=10 → k=25: aux 0.698 → 0.630 → 0.523; neurogenesis 0.828 → 0.649 → 0.426).

## NGA-4-no_breadth k × ρ extension (started 2026-12-09)

Extends the earlier k∈{1,10} × c0∈{250k,500k,1M} grid (`scripts/c0k_sweep_queue.txt`) to the same
3×3 (k, ρ) grid as `four_method_sweep` Part B above, so NGA-4-no_breadth can be compared on the
same axes: k∈{1,10,25}, ρ∈{0,0.01,0.2}, with `--nga_commitment_c0 = round(ρ × 20,000,000)` (same
denominator as `four_method_sweep`'s ρ → `gaba_T`), `--gaba_T` held fixed at 500000 (the
vestigial vanilla-SDMLP switch param, same choice `c0k_sweep_queue.txt` made). Uses
`--no_val`/`--no_step_log`/`--eval_every 50` like `four_method_sweep` — **not comparable** to the
earlier 6-cell c0k_sweep (no `--no_val` there).

Code: no changes — `run_nga.py` already passes `--no_val` etc. through to `run_logged.py`
unchanged (confirmed via one smoke test: `--preset NGA-4-no_breadth --no_val`, `WALL 16.7s`, clean).
Queue: `scripts/make_nga4c_k_rho_queue.py` → `scripts/nga4c_k_rho_queue.txt` (9 lines, ordinal
format). Scored by `analysis/nga4c_k_rho_results.py` → `analysis/nga4c_k_rho_results.md`.

**Bug found, not yet fixed:** all 3 ρ=0 configs (`--nga_commitment_c0 1`) fail instantly —
`NGA/config.py`'s `validate()` rejects `commitment_c0=1.0` as out of its plausible range `[100,
1e8]` for `commitment_kind='activation_count'` and raises, before any training starts. Unlike
`four_method_sweep`'s `gaba_T=1` epsilon (which is a plain counter threshold with no such guard),
NGA's `c0` has its own scale-validation check. Fix: use a c0 floor inside NGA's validated range
(e.g. 100) instead of 1 for ρ=0, or pass `--nga_allow_scale_mismatch`; then re-run those 3
configs' ordinal + 4 splits (15 runs).

### Results

6/9 configs finished (4 splits each; ordinal not run yet — queued separately, see
`scripts/stageC_launch_ordinal.sh scripts/nga4c_k_rho_queue.txt`). 3/9 (all ρ=0) failed at
startup per the bug above. Mean ± sd over 4 splits, from `analysis/nga4c_k_rho_results.py` →
`analysis/nga4c_k_rho_results.md`:

| k | ρ | A | F | BWT | plasticity | dead_ever | gini |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | failed† | n/a | n/a | n/a | n/a | n/a |
| 1 | 0.01 | 0.652 ± 0.019 | 0.327 ± 0.033 | -0.327 ± 0.033 | 0.913 ± 0.009 | 3.000 ± 1.414 | 0.796 ± 0.002 |
| 1 | 0.2 | 0.455 ± 0.042 | 0.564 ± 0.068 | -0.564 ± 0.068 | 0.906 ± 0.014 | 46.250 ± 2.217 | 0.948 ± 0.001 |
| 10 | 0 | failed† | n/a | n/a | n/a | n/a | n/a |
| 10 | 0.01 | 0.512 ± 0.035 | 0.562 ± 0.057 | -0.562 ± 0.057 | 0.962 ± 0.011 | 0.000 ± 0.000 | 0.283 ± 0.013 |
| 10 | 0.2 | 0.500 ± 0.037 | 0.587 ± 0.058 | -0.587 ± 0.058 | 0.970 ± 0.010 | 0.000 ± 0.000 | 0.719 ± 0.004 |
| 25 | 0 | failed† | n/a | n/a | n/a | n/a | n/a |
| 25 | 0.01 | 0.234 ± 0.029 | 0.924 ± 0.045 | -0.922 ± 0.048 | 0.972 ± 0.010 | 0.000 ± 0.000 | 0.291 ± 0.044 |
| 25 | 0.2 | 0.489 ± 0.022 | 0.608 ± 0.038 | -0.608 ± 0.038 | 0.975 ± 0.009 | 0.000 ± 0.000 | 0.297 ± 0.014 |

†failed at startup — `NGA/config.py`'s `validate()` rejects `commitment_c0=1` as out of its
plausible range `[100, 1e8]` for `commitment_kind='activation_count'`; see the bug note above.

At k=1, ρ=0.01 (0.652) beats ρ=0.2 (0.455) — same valley direction as `four_method_sweep` — but
is below both switch-loss (0.698) and neurogenesis (0.828) at the same (k=1, ρ=0.01) cell, on
this partial (4-split, no ordinal) slice. At k=10/25 the ρ=0.01 vs. ρ=0.2 gap mostly closes
(10: 0.512 vs. 0.500; 25: 0.234 vs. 0.489 — 25 actually reverses), unlike `four_method_sweep`
where ρ=0.01 beats ρ=0.2 at every k. Preliminary only: 3/9 cells missing and no ordinal ordering
yet in any cell.

## Earlier experiments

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

### Checkpoints

| File (in `pretrained/`) | Pre-training | Used by |
|---|---|---|
| `SDM_1K_k10_ImageNet32_s0.ckpt` | full ImageNet32, 300 epochs, k=10 | E1, E2-check |
| `SDM_1K_k1_ImageNet32_s0.ckpt` | full ImageNet32, 300 epochs, k=1 | Pretrain 1k k=1 (E3d) |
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
| `results.md`, `scripts/make_results.py` | Current results (generated from the run logs; rerun the script to refresh) |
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
| `run_iid.py --no_val --eval_every N` | E7 joint bound without the validation leak: read-only test evaluation every N epochs (`type: eval` records), final GABA counters in `counters_final.pt` |
| `run_logged.py --eval_every N`, `sdm_logging/callback.py` (`EVAL_EVERY`, `train_loss_mean`) | E7: read-only accuracy on every seen task every N epochs (record `eval`), mean training loss in epoch records |
| `scripts/make_ks_jobs.py`, `scripts/ks_jobs_{A,B}.txt` | E7 final-results sweep (k × ρ × method), one job file per machine; `--add NAME "RUNNER KNOBS"` writes a new method's job file (C) from the same template |
| `scripts/env_lock.py`, `scripts/env_lock.json`, `requirements.lock.txt` | E7 lock: Python 3.9, exact core package versions, SHA-256 of every protected code file and data file; checked before every job by `scripts/run_one.sh` and `scripts/queue.sh`. Written only on the reference machine (`--write --i-am-the-reference-machine`) |
| `scripts/golden_check.py`, `scripts/golden_reference.json` | E7: four short jobs (SDMLP, switch loss, neurogenesis, maturation) compared tensor by tensor with the reference machine: PASS (exact) / PASS (close) / FAIL |
| `analysis/e7_results.py`, `analysis/e7_scorers/` | E7 scorer: the pre-registered metrics for every `e7_*` run; re-scores each final checkpoint and refuses runs whose re-scored accuracy differs from the logged one; per-method inference plugins in `analysis/e7_scorers/<method>.py` |
| `e7/` (`README.md`, `GUIDE.md`, `AGENT_PROMPT.md`) | E7 handoff: rules and checks for the second machine and for a new method; the verification prompt for its coding agent |
| `NGA/`, `run_nga.py`, `sdm_logging/nga_callback.py`, `NGA_DESCRIPTION.md` | NGA (Novelty-Gated Assemblies, Thilina): the module, its tests (`NGA/tests/run_all.py`), runner and logger subclass. The shared logger's `_assert_switched_le_k` (default on) lets NGA's adaptive breadth switch off the ≤ k switched check |
| `scripts/e3_launch.sh` | Driver for No-pretrain 1k k=10 (E3c), the s=5M runs (E3a/b) and the iid controls |
| `scripts/e3de_launch.sh` | Driver for Pretrain 1k k=1 (E3d) and No-pretrain 1k k=1 (E3e); waits for the E3 batch to finish |
| `run_variant.py`, `scripts/e4_queue.sh`, `scripts/e4_queue.txt` | E4 method variants (maturation, homeostatic, flyout, neurogenesis) and their queue |
| `analysis/kanerva_readk.py` | E4e: accuracy of final checkpoints when reading with a different k |
| `run_variant.py --variant aux` | E5 usage-weighted switch loss (`--alpha`, `--auxf life|batch`, `--aux_sided one|two`) |
| `run_logged.py --n_tasks/--no_val/--no_step_log` | E6 proxy runs: first n tasks only; no per-epoch validation pass (counters see training images only); no per-step records |
| `scripts/make_tune_splits.py` | Tuning splits: 500 held-out training images per class → `data/splits/ConvMixerEmbeddings/{CIFAR10,CIFAR10_RandSeed_15}_tune` |
| `scripts/make_tune_jobs.py`, `scripts/tune_jobs.txt`, `runs/tune/configs.json` | E6 sweep: ranges and unit conversions (docstring), job list, resolved configs |
| `scripts/queue.sh`, `scripts/run_one.sh`, `scripts/run_jobs.sh` | Job runners: `queue.sh P file` keeps P one-thread jobs running and re-reads the file, so jobs can be appended; finished runs are skipped |
| `analysis/sparsity_dead.py`, `.md`, `.json`; `analysis/plots/plot_dead.py` | Population/lifetime sparsity, dead neurons, average accuracy A_T, forgetting F_T, BWT for finished runs (definitions in the .md) |
| `analysis/tune_analysis.py` | E6 read-outs (median, p10, best − median, expected best of n, cross-ordering transfer) → `analysis/tune_stage1.json` |
| `analysis/` | E1b outputs (`summary.json`, `readout.json`, `fig1-5`), plotting scripts in `analysis/plots/`, and the results page in `analysis/page/` |
| `pretrained/SDM_1K_k10_ImageNet32_s0.ckpt`, `pretrained/*.log` | E1 pre-trained checkpoint (Lightning format, includes GABA counters) and pre-training logs |
| `pretrained/SDM_1K_k10_ImageNet32_s0_ep50{,_noveh,_randctrl}.ckpt` | E2a/b/c 50-epoch checkpoints |
| `NGA/config.py`, `NGA/state.py` | NGA config dataclass + presets (`PRESETS`), and persistent commitment/novelty-calibration state not covered by the reused `neuron_activation_counters` buffer |
| `NGA/novelty.py`, `commitment.py`, `recruitment.py`, `breadth.py`, `gates.py`, `plasticity.py` | NGA's independently-selectable modules (similarity→novelty, commitment+normalizers, recruitment, breadth, adaptive-top-k/sparsemax/entmax gates, selective plasticity) |
| `NGA/layer.py` | Installs NGA by monkeypatching `Top_K.forward`, `SDMBase.__init__`, `BaseModel.training_step`/`on_save_checkpoint`/`reload_neuron_activation_counters`, and `sdm_logging.callback.readonly_forward` — upstream files are not edited on disk |
| `NGA/calibrate.py` | Read-only bisection to match average active-neuron count to a sparsity budget using validation data only |
| `NGA/tests/`, `NGA/tests/run_all.py` | Pre-launch correctness tests (see NGA section) |
| `run_nga.py` | CLI/runner for NGA, mirrors `run_variant.py`'s pattern |
| `sdm_logging/nga_callback.py` | `NGAPlasticityLogger(SDMPlasticityLogger)`: NGA-specific metrics and the breadth_max ceiling assertion, additive to the parent logger |
| `scripts/e5_queue.sh`, `scripts/e5_queue.txt` | NGA experiment queue, same structure as `scripts/e4_queue.sh` (not yet launched) |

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

All results above: CPU only (Apple Silicon, no CUDA/MPS). Python 3.9.6 with torch 1.9.0,
torchvision 0.10.0, pytorch-lightning 1.5.1, torchmetrics 0.6.2, numpy 1.23.5, scipy 1.13.1,
matplotlib 3.9.4, wandb 0.12.6 (unused; logging is local). Created with `uv venv -p 3.9 .venv`.

**2026-12-07: GPU support added** for running the NGA queue on a NERSC A100 node. `run_logged.py`,
`pretrain.py`, `run_iid.py` now pass `gpus=[0] if torch.cuda.is_available() else None` to their
`pl.Trainer`s instead of a hardcoded `gpus=None` (matching the convention `test_runner.py` already
used). `py_scripts/combine_params.py` already auto-selects `params.device = cuda if available`, so
no other change was needed. This only changes where computation runs, not the model, data,
hyperparameters, or schedule — see the chat log for the full environment setup used on NERSC if it
differs from the Mac venv above.
