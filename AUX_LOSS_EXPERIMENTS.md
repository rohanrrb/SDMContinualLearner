# SDMLP auxiliary-loss experiments

## Research objective

Test whether a differentiable neuron-utilization objective can replace the GABA switch in SDMLP while retaining the ability to learn new classes and preserve old ones. A batch from a sequential stream contains examples from the current task. The professor's concern was that balancing within that batch can redirect previously specialized neurons toward the new task. Cumulative and exponential-moving-average usage test whether history changes that behavior. Annealing tests whether a penalty limited to early development causes less interference.

## Experimental configurations

| Experiment | GABA | Auxiliary frequency | Coefficient |
| --- | --- | --- | --- |
| AUX-E1 | Original activity-dependent switch, s = 500,000 | None | 0 |
| AUX-E2 | Fixed subtractive Top-K from update one | None | 0 |
| AUX-E3 | Fixed subtractive Top-K | Current minibatch | 0.01 |
| AUX-E4a | Fixed subtractive Top-K | Cumulative selection counts, including current minibatch | 0.01 |
| AUX-E4b | Fixed subtractive Top-K | EMA initialized uniformly, β = 0.999 | 0.01 |
| AUX-E5a | Fixed subtractive Top-K | Current minibatch | 0.01, linearly annealed |
| AUX-E5b | Fixed subtractive Top-K | Cumulative selection counts, including current minibatch | 0.01, linearly annealed |

The head uses 1,000 hidden units, nonnegative weights, L2-normalized addresses and inputs, and no biases. The input is a frozen 256-dimensional ConvMixer embedding. Both training and inference use the same k, either 1 or 10. CIFAR-10 has five sequential two-class tasks, 200 epochs per task and 79 updates per full epoch (79,000 over five tasks). Training uses seed 0, the ordinal split and random splits 3, 15, 27, and 97, batch size 128, SGD without momentum at 0.05, and gradient norm clipping at 1.0. There is no replay or task identity input. Parameter initialization and per-epoch batch order match across arms. A dedicated epoch-seeded shuffle stream is used for repeatability across arms and resume. The local runtime uses Python 3.10 and PyTorch 2.5.1 instead of the historical Python 3.9 and PyTorch 1.9 combination.

The pretraining protocol uses ImageNet32 ConvMixer embeddings for 300 epochs, batch size 128, SGD with momentum 0.9 at 0.03, and the same clipping. Pretraining applies each arm's assigned objective and transfers the hidden weights, historical state, and annealing step into continual learning. The 10-way head is freshly initialized. The ImageNet32 embedding tensors are absent from this checkout. The fork's GABA-pretrained checkpoints serve as historical references for this study.

For the auxiliary objective, softmax temperature is 1.0 and initial coefficient λ is 0.01, the fixed values specified for this study. The teammate's E5 coefficient operated on a different loss and is therefore a different scale. The EMA decay of 0.999 gives a 1,000-update effective window, about 12.66 CIFAR-10 epochs, and a half-life of about 693 updates, or 8.77 epochs. There is one fixed annealing duration per k and pretraining condition, shared by both annealed arms. Duration is the median checkpointed step for the first GABA training epoch with at most 2k actual active neurons per image. A baseline that never meets this criterion contributes its run-end step as a capped observation, recorded explicitly. This operational sparsity milestone differs from every neuron reaching coefficient +1.

### Execution

Run from the repository root using the AUX environment. The tested runtime was set up with:

```sh
uv venv --python 3.10 .aux-venv
uv pip install --python .aux-venv/bin/python torch==2.5.1 torchvision==0.20.1 \
  numpy==1.26.4 matplotlib==3.9.4 pytorch-lightning==1.5.1 torchmetrics==0.6.2 \
  wandb==0.12.6 protobuf==3.20.3 setuptools==69.5.1 'pandas<3' ipdb
```

Seven focused checks passed on CPU and Apple MPS. Two bounded CPU runs crossed a real task transition. The cumulative annealed arm reproduced its final state exactly when resumed from a task-boundary checkpoint. Full runs use CPU. [MPS validation log](runs/aux_loss/mps_validation.log)

```sh
.aux-venv/bin/python -m aux_loss.test_study -v
.aux-venv/bin/python -m aux_loss.test_study --device mps -v
.aux-venv/bin/python -m aux_loss.run AUX-E5b --k 10 --anneal-steps 3 --tasks 2 --epochs 2 --max-batches 2 --output runs/aux_loss/smoke/cumulative
.aux-venv/bin/python -m aux_loss.run AUX-E1 --k 1 --tasks 2 --epochs 1 --max-batches 2 --output runs/aux_loss/smoke/gaba_verified
.aux-venv/bin/python -m aux_loss.suite --workers 6
.aux-venv/bin/python -m aux_loss.report --watch 70
.aux-venv/bin/python -m aux_loss.verify --expected 70
```

The suite skips completed AUX runs. Exact per-run commands are recorded in each `config.json` and `execution.log`. With both ImageNet32 tensors available, the suite accepts `--pretrained --imagenet <directory>`.

## Implementation details

The AUX runner reuses the upstream SDM model, optimizer factory, cross-entropy and post-step constraints. For GABA it applies the original per-neuron coefficient `clip(-1 + 2 C_i/s, -1, 1)` and updates it from positive post-inhibition activations during optimization. Fixed Top-K rectifies raw scores and subtracts the detached (k+1)-th value before the final ReLU. The model's prediction still passes through the subtractive activation and linear readout. Softmax of the raw scores occurs only in the auxiliary objective. Detached hard selection frequencies multiply the batch-mean softmax probabilities, so gradients can reach addresses outside the hard winners.

For each training batch, hard memberships yield counts mᵢ with sum Bk. Batch frequency is mᵢ/(Bk). Cumulative frequency is (cᵢ + mᵢ)/Σⱼ(cⱼ + mⱼ), using the new counts for the same update. EMA frequency is β times the previous EMA plus (1 − β) times the current batch frequency. Every arm uses Pᵢ = mean over examples of softmax(raw scores / τ)ᵢ. The unweighted auxiliary loss is N Σᵢ fᵢPᵢ, and the optimized objective is cross-entropy plus λ(t) times that loss. The schedule is λ(t) = λ₀ max(0, 1 − t/Tₐ), with t equal to the global optimizer step before the update.

Every epoch evaluates all 10,000 fixed CIFAR-10 test embeddings using the entire ten-class output. The evaluation forward is read-only for all methods. The teammate's original runner incremented GABA counters on validation, which changes the training trajectory. Forgetting uses the running peak since each task was encountered, measured over all epoch evaluations, and averages over previous tasks only. Learning speed is available from the first-update snapshot and each per-task epoch. Historical activity for continual-learning utilization and overlap starts with the CIFAR-10 stream. The inherited AUX frequency, or inherited GABA counters, remains part of the model state.

Raw epoch records separate hard membership from actual positive activity and store both 1,000-element vectors. The `counts_u32_zlib_base64` field decodes to two rows of little-endian uint32 in that order of actual activity followed by hard membership. Divide counts by examples to obtain lifetime active fractions and subtract from one for inactive fractions. The near-dead ratio counts all firing rates below 1% of k/N, including zeros. A separate active-only statistic isolates neurons that fired at least once. Equivalent GABA measures use observed population activity. Historical dead, per-task inactive, previously dormant, and previously underused neurons have separate fields. Fixed-set snapshots contain activation counts and mass, historical and evaluation overlap matrices, per-neuron location and drift, and GABA state where applicable. Gradient norms, cosine, and the count of nonwinning neurons with an auxiliary address gradient are sampled at the first batch of task epochs 1, 2, 25, 50, and every 25 thereafter.

The fork additions are under [aux_loss/](aux_loss/). Run artifacts are organized under [runs/aux_loss/](runs/aux_loss/) by pretraining condition, experiment, k, split and training seed.

## Existing versus newly generated results

- E1 and E3 use the full 2,000-epoch continual-learning schedule. Their scores provide context for the original protocol.
- E2-check reports 0.682 ± 0.024 across five splits for GABA with k=10, a 300-epoch checkpoint and 200 epochs per task. E2a reports 0.687 ± 0.021 with a 50-epoch checkpoint. E2-check is the closest historical accuracy reference. Its stateful validation and available metrics differ from this study.
- E5 measured an auxiliary penalty on winning post-inhibition activations alongside GABA. The new AUX loss uses raw-score softmax and disables GABA. E6 uses a three-task held-out proxy. Neither covers a requested AUX replacement run.
- The local checkout contains the summaries and pretrained checkpoints but lacks the raw historical continual-learning logs. No documented run qualified for reuse as a matched result with the required metrics.

<!-- AUX_RESULTS_START -->

## Main results

70/70 full no-pretrain split runs available.
Each completed cell is mean ± sample SD over the five class orderings at initialization seed 0. Cells in progress show their current count. Smoke runs are excluded.

| Experiment | Training | k | Splits | Final accuracy | Mean forgetting | Final inference inactive fraction | Historical dead ratio | Historical near-dead ratio (includes zeros) | Mean training Jaccard | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AUX-E1 | nopre | 1 | 5/5 | 0.733 ± 0.018 | 0.091 ± 0.042 | 0.999 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.778 ± 0.059 | 434.4 ± 1.4 |
| AUX-E1 | nopre | 10 | 5/5 | 0.703 ± 0.049 | 0.265 ± 0.082 | 0.990 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.963 ± 0.031 | 516.6 ± 13.8 |
| AUX-E2 | nopre | 1 | 5/5 | 0.328 ± 0.026 | 0.586 ± 0.102 | 0.999 ± 0.000 | 0.054 ± 0.002 | 0.296 ± 0.016 | 0.595 ± 0.025 | 375.9 ± 52.9 |
| AUX-E2 | nopre | 10 | 5/5 | 0.345 ± 0.042 | 0.794 ± 0.060 | 0.990 ± 0.000 | 0.000 ± 0.000 | 0.176 ± 0.014 | 0.946 ± 0.007 | 364.3 ± 16.6 |
| AUX-E3 | nopre | 1 | 5/5 | 0.325 ± 0.025 | 0.601 ± 0.101 | 0.999 ± 0.000 | 0.046 ± 0.001 | 0.233 ± 0.008 | 0.616 ± 0.024 | 366.9 ± 6.4 |
| AUX-E3 | nopre | 10 | 5/5 | 0.351 ± 0.042 | 0.786 ± 0.059 | 0.990 ± 0.000 | 0.000 ± 0.000 | 0.159 ± 0.011 | 0.950 ± 0.009 | 419.0 ± 1.7 |
| AUX-E4a | nopre | 1 | 5/5 | 0.299 ± 0.022 | 0.649 ± 0.100 | 0.999 ± 0.000 | 0.047 ± 0.002 | 0.245 ± 0.007 | 0.617 ± 0.028 | 400.9 ± 5.9 |
| AUX-E4a | nopre | 10 | 5/5 | 0.339 ± 0.041 | 0.801 ± 0.058 | 0.990 ± 0.000 | 0.000 ± 0.000 | 0.165 ± 0.010 | 0.952 ± 0.009 | 404.1 ± 19.7 |
| AUX-E4b | nopre | 1 | 5/5 | 0.326 ± 0.029 | 0.615 ± 0.085 | 0.999 ± 0.000 | 0.049 ± 0.001 | 0.254 ± 0.015 | 0.613 ± 0.026 | 364.5 ± 15.0 |
| AUX-E4b | nopre | 10 | 5/5 | 0.352 ± 0.046 | 0.785 ± 0.066 | 0.990 ± 0.000 | 0.000 ± 0.000 | 0.167 ± 0.014 | 0.951 ± 0.009 | 351.8 ± 81.6 |
| AUX-E5a | nopre | 1 | 5/5 | 0.346 ± 0.053 | 0.609 ± 0.085 | 0.999 ± 0.000 | 0.049 ± 0.001 | 0.262 ± 0.011 | 0.608 ± 0.023 | 385.3 ± 0.9 |
| AUX-E5a | nopre | 10 | 5/5 | 0.348 ± 0.045 | 0.790 ± 0.065 | 0.990 ± 0.000 | 0.000 ± 0.000 | 0.167 ± 0.015 | 0.945 ± 0.008 | 422.0 ± 5.5 |
| AUX-E5b | nopre | 1 | 5/5 | 0.344 ± 0.053 | 0.618 ± 0.081 | 0.999 ± 0.000 | 0.048 ± 0.001 | 0.255 ± 0.010 | 0.613 ± 0.027 | 394.7 ± 12.3 |
| AUX-E5b | nopre | 10 | 5/5 | 0.346 ± 0.046 | 0.792 ± 0.066 | 0.990 ± 0.000 | 0.000 ± 0.000 | 0.166 ± 0.016 | 0.947 ± 0.008 | 360.2 ± 114.5 |

[Per-split raw summary](runs/aux_loss/split_results.csv) · [Machine-readable summary](runs/aux_loss/summary.json)

| Experiment | Training | k | ordinal | 3 | 15 | 27 | 97 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AUX-E1 | nopre | 1 | 0.7368 | 0.7531 | 0.7328 | 0.7037 | 0.7393 |
| AUX-E1 | nopre | 10 | 0.6614 | 0.7742 | 0.6660 | 0.7349 | 0.6790 |
| AUX-E2 | nopre | 1 | 0.3278 | 0.3655 | 0.3371 | 0.3118 | 0.2957 |
| AUX-E2 | nopre | 10 | 0.4067 | 0.3131 | 0.3238 | 0.3688 | 0.3104 |
| AUX-E3 | nopre | 1 | 0.3308 | 0.3578 | 0.3352 | 0.3084 | 0.2922 |
| AUX-E3 | nopre | 10 | 0.4096 | 0.3241 | 0.3240 | 0.3815 | 0.3167 |
| AUX-E4a | nopre | 1 | 0.3076 | 0.3234 | 0.3034 | 0.2951 | 0.2635 |
| AUX-E4a | nopre | 10 | 0.4000 | 0.3115 | 0.3174 | 0.3631 | 0.3045 |
| AUX-E4b | nopre | 1 | 0.3491 | 0.3585 | 0.3305 | 0.3042 | 0.2895 |
| AUX-E4b | nopre | 10 | 0.4173 | 0.3220 | 0.3184 | 0.3826 | 0.3195 |
| AUX-E5a | nopre | 1 | 0.4292 | 0.3591 | 0.3379 | 0.3103 | 0.2938 |
| AUX-E5a | nopre | 10 | 0.4122 | 0.3158 | 0.3179 | 0.3793 | 0.3135 |
| AUX-E5b | nopre | 1 | 0.4269 | 0.3588 | 0.3309 | 0.3123 | 0.2912 |
| AUX-E5b | nopre | 10 | 0.4146 | 0.3137 | 0.3151 | 0.3743 | 0.3129 |

Recorded nopre initialization hashes agree for addresses and output weights.

## Sparsity and utilization analysis

Training population fractions are based on actual positive post-inhibition activity. Hard Top-K membership is preserved separately in each epoch record.

| Experiment | Training | k | Whole-stream training inactive fraction | Final inference inactive fraction | Development-phase inactive fraction | Post-effective-Top-K inactive fraction | After-full-maturation inactive fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AUX-E1 | nopre | 1 | 0.950801 ± 0.000211 | 0.998646 ± 0.000065 | 0.885128 ± 0.025187 | 0.998120 ± 0.000210 | — |
| AUX-E1 | nopre | 10 | 0.942297 ± 0.000110 | 0.989624 ± 0.000190 | 0.593704 ± 0.041222 | 0.987032 ± 0.000601 | — |
| AUX-E2 | nopre | 1 | 0.999000 ± 0.000000 | 0.999000 ± 0.000000 | — | — | — |
| AUX-E2 | nopre | 10 | 0.990000 ± 0.000000 | 0.990000 ± 0.000000 | — | — | — |
| AUX-E3 | nopre | 1 | 0.999000 ± 0.000000 | 0.999000 ± 0.000000 | — | — | — |
| AUX-E3 | nopre | 10 | 0.990000 ± 0.000000 | 0.990000 ± 0.000000 | — | — | — |
| AUX-E4a | nopre | 1 | 0.999000 ± 0.000000 | 0.999000 ± 0.000000 | — | — | — |
| AUX-E4a | nopre | 10 | 0.990000 ± 0.000000 | 0.990000 ± 0.000000 | — | — | — |
| AUX-E4b | nopre | 1 | 0.999000 ± 0.000000 | 0.999000 ± 0.000000 | — | — | — |
| AUX-E4b | nopre | 10 | 0.990000 ± 0.000000 | 0.990000 ± 0.000000 | — | — | — |
| AUX-E5a | nopre | 1 | 0.999000 ± 0.000000 | 0.999000 ± 0.000000 | — | — | — |
| AUX-E5a | nopre | 10 | 0.990000 ± 0.000000 | 0.990000 ± 0.000000 | — | — | — |
| AUX-E5b | nopre | 1 | 0.999000 ± 0.000000 | 0.999000 ± 0.000000 | — | — | — |
| AUX-E5b | nopre | 10 | 0.990000 ± 0.000000 | 0.990000 ± 0.000000 | — | — | — |

| Experiment | Training | k | Historical dead ratio | Historical near-dead ratio (active only) | Final test-set inactive ratio | Final test-set near-dead ratio (includes zeros) |
| --- | --- | --- | --- | --- | --- | --- |
| AUX-E1 | nopre | 1 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0734 ± 0.0167 | 0.0734 ± 0.0167 |
| AUX-E1 | nopre | 10 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0018 ± 0.0015 | 0.0018 ± 0.0015 |
| AUX-E2 | nopre | 1 | 0.0536 ± 0.0023 | 0.2424 ± 0.0166 | 0.8686 ± 0.0773 | 0.8686 ± 0.0773 |
| AUX-E2 | nopre | 10 | 0.0000 ± 0.0000 | 0.1758 ± 0.0143 | 0.4712 ± 0.0792 | 0.4712 ± 0.0792 |
| AUX-E3 | nopre | 1 | 0.0460 ± 0.0010 | 0.1866 ± 0.0088 | 0.8494 ± 0.0870 | 0.8494 ± 0.0870 |
| AUX-E3 | nopre | 10 | 0.0000 ± 0.0000 | 0.1586 ± 0.0107 | 0.4094 ± 0.0994 | 0.4094 ± 0.0994 |
| AUX-E4a | nopre | 1 | 0.0466 ± 0.0015 | 0.1984 ± 0.0078 | 0.8084 ± 0.1142 | 0.8084 ± 0.1142 |
| AUX-E4a | nopre | 10 | 0.0000 ± 0.0000 | 0.1652 ± 0.0097 | 0.4806 ± 0.1428 | 0.4806 ± 0.1428 |
| AUX-E4b | nopre | 1 | 0.0488 ± 0.0013 | 0.2050 ± 0.0154 | 0.8380 ± 0.0937 | 0.8380 ± 0.0937 |
| AUX-E4b | nopre | 10 | 0.0000 ± 0.0000 | 0.1668 ± 0.0142 | 0.4450 ± 0.0864 | 0.4450 ± 0.0864 |
| AUX-E5a | nopre | 1 | 0.0494 ± 0.0011 | 0.2124 ± 0.0100 | 0.8766 ± 0.0584 | 0.8766 ± 0.0584 |
| AUX-E5a | nopre | 10 | 0.0000 ± 0.0000 | 0.1674 ± 0.0154 | 0.4564 ± 0.0895 | 0.4564 ± 0.0895 |
| AUX-E5b | nopre | 1 | 0.0482 ± 0.0013 | 0.2070 ± 0.0100 | 0.8728 ± 0.0570 | 0.8728 ± 0.0570 |
| AUX-E5b | nopre | 10 | 0.0000 ± 0.0000 | 0.1662 ± 0.0160 | 0.4842 ± 0.1308 | 0.4842 ± 0.1308 |

The dense GABA phase can make the historical dead ratio zero even when many neurons are inactive under the final checkpoint. The fixed test-set ratios measure this separate condition.

For GABA, the development phase ends at the first epoch averaging at most 2k active neurons. The strictly fully matured phase requires every coefficient to reach +1. Missing phase values indicate insufficient training after that milestone.

- nopre, k=1, Tₐ = 37,841 optimizer steps, 479.00 CIFAR-10 epochs. Baseline steps by split [32627, 38473, 38236, 23779, 37841]. Capped splits none.
- nopre, k=10, Tₐ = 9,085 optimizer steps, 115.00 CIFAR-10 epochs. Baseline steps by split [8295, 7900, 10428, 9638, 9085]. Capped splits none.

| Experiment | Training | k | Final fully matured fraction | Splits reaching full maturation |
| --- | --- | --- | --- | --- |
| AUX-E1 | nopre | 1 | 0.489 ± 0.046 | 0/5 |
| AUX-E1 | nopre | 10 | 0.584 ± 0.041 | 0/5 |

## Historical awareness analysis

The differences below are paired within the same split. Positive accuracy differences favor the first arm. Positive forgetting differences indicate greater loss of earlier-task accuracy in that arm.

| Contrast | Training | k | Paired splits | Δ accuracy | Δ forgetting | Δ dead | Δ checkpoint weighted overlap | Δ previously used activity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AUX-E3 − AUX-E2 | nopre | 1 | 5 | -0.003 ± 0.004 | 0.015 ± 0.009 | -0.008 ± 0.002 | 0.003 ± 0.004 | -0.000 ± 0.001 |
| AUX-E4a − AUX-E2 | nopre | 1 | 5 | -0.029 ± 0.010 | 0.063 ± 0.045 | -0.007 ± 0.002 | 0.039 ± 0.012 | -0.001 ± 0.001 |
| AUX-E4b − AUX-E2 | nopre | 1 | 5 | -0.001 ± 0.013 | 0.029 ± 0.028 | -0.005 ± 0.002 | 0.005 ± 0.005 | -0.001 ± 0.001 |
| AUX-E5a − AUX-E2 | nopre | 1 | 5 | 0.018 ± 0.046 | 0.023 ± 0.031 | -0.004 ± 0.003 | -0.010 ± 0.031 | 0.000 ± 0.001 |
| AUX-E5b − AUX-E2 | nopre | 1 | 5 | 0.016 ± 0.046 | 0.032 ± 0.029 | -0.005 ± 0.001 | -0.008 ± 0.031 | -0.001 ± 0.001 |
| AUX-E3 − AUX-E1 | nopre | 1 | 5 | -0.408 ± 0.022 | 0.510 ± 0.122 | 0.046 ± 0.001 | 0.369 ± 0.091 | -0.026 ± 0.049 |
| AUX-E4a − AUX-E1 | nopre | 1 | 5 | -0.435 ± 0.025 | 0.558 ± 0.130 | 0.047 ± 0.002 | 0.404 ± 0.094 | -0.026 ± 0.051 |
| AUX-E4b − AUX-E1 | nopre | 1 | 5 | -0.407 ± 0.025 | 0.524 ± 0.099 | 0.049 ± 0.001 | 0.371 ± 0.092 | -0.026 ± 0.051 |
| AUX-E4a − AUX-E3 | nopre | 1 | 5 | -0.026 ± 0.008 | 0.048 ± 0.041 | 0.001 ± 0.001 | 0.036 ± 0.013 | -0.001 ± 0.003 |
| AUX-E4b − AUX-E3 | nopre | 1 | 5 | 0.001 ± 0.010 | 0.014 ± 0.029 | 0.003 ± 0.001 | 0.002 ± 0.006 | -0.001 ± 0.002 |
| AUX-E5a − AUX-E3 | nopre | 1 | 5 | 0.021 ± 0.043 | 0.008 ± 0.032 | 0.003 ± 0.002 | -0.013 ± 0.028 | 0.000 ± 0.000 |
| AUX-E5b − AUX-E4a | nopre | 1 | 5 | 0.045 ± 0.042 | -0.031 ± 0.060 | 0.002 ± 0.001 | -0.047 ± 0.035 | 0.000 ± 0.000 |
| AUX-E5a − AUX-E1 | nopre | 1 | 5 | -0.387 ± 0.050 | 0.518 ± 0.098 | 0.049 ± 0.001 | 0.355 ± 0.113 | -0.025 ± 0.049 |
| AUX-E5b − AUX-E1 | nopre | 1 | 5 | -0.389 ± 0.050 | 0.527 ± 0.096 | 0.048 ± 0.001 | 0.358 ± 0.115 | -0.026 ± 0.051 |
| AUX-E3 − AUX-E2 | nopre | 10 | 5 | 0.007 ± 0.005 | -0.008 ± 0.006 | 0.000 ± 0.000 | -0.015 ± 0.045 | -0.000 ± 0.000 |
| AUX-E4a − AUX-E2 | nopre | 10 | 5 | -0.005 ± 0.002 | 0.007 ± 0.003 | 0.000 ± 0.000 | -0.002 ± 0.028 | 0.000 ± 0.000 |
| AUX-E4b − AUX-E2 | nopre | 10 | 5 | 0.007 ± 0.007 | -0.009 ± 0.009 | 0.000 ± 0.000 | -0.024 ± 0.043 | 0.000 ± 0.000 |
| AUX-E5a − AUX-E2 | nopre | 10 | 5 | 0.003 ± 0.006 | -0.004 ± 0.007 | 0.000 ± 0.000 | -0.001 ± 0.028 | -0.000 ± 0.000 |
| AUX-E5b − AUX-E2 | nopre | 10 | 5 | 0.002 ± 0.006 | -0.002 ± 0.008 | 0.000 ± 0.000 | -0.007 ± 0.051 | -0.000 ± 0.000 |
| AUX-E3 − AUX-E1 | nopre | 10 | 5 | -0.352 ± 0.070 | 0.521 ± 0.104 | 0.000 ± 0.000 | 0.375 ± 0.083 | -0.000 ± 0.000 |
| AUX-E4a − AUX-E1 | nopre | 10 | 5 | -0.364 ± 0.072 | 0.536 ± 0.106 | 0.000 ± 0.000 | 0.389 ± 0.092 | -0.000 ± 0.000 |
| AUX-E4b − AUX-E1 | nopre | 10 | 5 | -0.351 ± 0.074 | 0.520 ± 0.109 | 0.000 ± 0.000 | 0.367 ± 0.104 | -0.000 ± 0.000 |
| AUX-E4a − AUX-E3 | nopre | 10 | 5 | -0.012 ± 0.004 | 0.015 ± 0.005 | 0.000 ± 0.000 | 0.014 ± 0.019 | 0.000 ± 0.000 |
| AUX-E4b − AUX-E3 | nopre | 10 | 5 | 0.001 ± 0.005 | -0.001 ± 0.008 | 0.000 ± 0.000 | -0.008 ± 0.024 | 0.000 ± 0.000 |
| AUX-E5a − AUX-E3 | nopre | 10 | 5 | -0.003 ± 0.004 | 0.004 ± 0.006 | 0.000 ± 0.000 | 0.015 ± 0.021 | -0.000 ± 0.000 |
| AUX-E5b − AUX-E4a | nopre | 10 | 5 | 0.007 ± 0.007 | -0.008 ± 0.009 | 0.000 ± 0.000 | -0.005 ± 0.025 | -0.000 ± 0.000 |
| AUX-E5a − AUX-E1 | nopre | 10 | 5 | -0.355 ± 0.074 | 0.525 ± 0.110 | 0.000 ± 0.000 | 0.390 ± 0.093 | -0.000 ± 0.000 |
| AUX-E5b − AUX-E1 | nopre | 10 | 5 | -0.357 ± 0.076 | 0.527 ± 0.111 | 0.000 ± 0.000 | 0.384 ± 0.104 | -0.000 ± 0.000 |

## Gradient and interference analysis

Historical overlap compares activities recorded at different stages during training. Checkpoint overlap compares the same fixed test images under common weights. Their unweighted and frequency-weighted versions are available in the split summaries and snapshot arrays.

| Experiment | Training | k | Samples with λ > 0 | Weighted norm ratio | Cosine | Inactive neurons receiving auxiliary gradients |
| --- | --- | --- | --- | --- | --- | --- |
| AUX-E3 | nopre | 1 | 250 | 0.048 ± 0.210 | -0.663 ± 0.594 | 985.2 ± 26.8 |
| AUX-E3 | nopre | 10 | 250 | 0.006 ± 0.020 | -0.565 ± 0.571 | 899.2 ± 108.5 |
| AUX-E4a | nopre | 1 | 250 | 0.049 ± 0.209 | -0.302 ± 0.508 | 985.1 ± 26.8 |
| AUX-E4a | nopre | 10 | 250 | 0.005 ± 0.020 | -0.277 ± 0.495 | 902.7 ± 109.9 |
| AUX-E4b | nopre | 1 | 250 | 0.011 ± 0.032 | -0.633 ± 0.633 | 985.4 ± 26.5 |
| AUX-E4b | nopre | 10 | 250 | 0.003 ± 0.002 | -0.570 ± 0.600 | 902.8 ± 108.7 |
| AUX-E5a | nopre | 1 | 125 | 0.088 ± 0.290 | -0.631 ± 0.612 | 980.9 ± 30.3 |
| AUX-E5a | nopre | 10 | 30 | 0.034 ± 0.049 | -0.642 ± 0.376 | 827.6 ± 174.0 |
| AUX-E5b | nopre | 1 | 125 | 0.086 ± 0.277 | -0.366 ± 0.607 | 980.7 ± 30.4 |
| AUX-E5b | nopre | 10 | 30 | 0.033 ± 0.049 | -0.666 ± 0.388 | 827.8 ± 174.1 |

Across the 70 available runs, final checkpoint weighted overlap and forgetting have Pearson r=0.939. This descriptive correlation pools methods and k settings.

## Neuron placement analysis

Nearest-class assignment uses cosine similarity to normalized fixed-set class centroids. Coverage uses the mean best-address cosine for examples from earlier tasks.

| Experiment | Training | k | Address fraction nearest task 1 after task 1 | Final address fraction nearest task 1 | Final old-class coverage | Mean new-task activity on previously used neurons |
| --- | --- | --- | --- | --- | --- | --- |
| AUX-E1 | nopre | 1 | 0.666 ± 0.106 | 0.660 ± 0.099 | 0.736 ± 0.013 | 1.000 ± 0.000 |
| AUX-E1 | nopre | 10 | 0.591 ± 0.129 | 0.575 ± 0.112 | 0.696 ± 0.025 | 1.000 ± 0.000 |
| AUX-E2 | nopre | 1 | 0.157 ± 0.126 | 0.155 ± 0.126 | 0.581 ± 0.021 | 0.974 ± 0.050 |
| AUX-E2 | nopre | 10 | 0.166 ± 0.125 | 0.158 ± 0.118 | 0.593 ± 0.008 | 1.000 ± 0.000 |
| AUX-E3 | nopre | 1 | 0.159 ± 0.129 | 0.159 ± 0.128 | 0.580 ± 0.021 | 0.974 ± 0.049 |
| AUX-E3 | nopre | 10 | 0.172 ± 0.128 | 0.163 ± 0.123 | 0.591 ± 0.014 | 1.000 ± 0.000 |
| AUX-E4a | nopre | 1 | 0.158 ± 0.128 | 0.158 ± 0.127 | 0.573 ± 0.025 | 0.974 ± 0.051 |
| AUX-E4a | nopre | 10 | 0.171 ± 0.127 | 0.162 ± 0.122 | 0.591 ± 0.012 | 1.000 ± 0.000 |
| AUX-E4b | nopre | 1 | 0.159 ± 0.128 | 0.159 ± 0.128 | 0.579 ± 0.021 | 0.974 ± 0.051 |
| AUX-E4b | nopre | 10 | 0.171 ± 0.128 | 0.162 ± 0.123 | 0.595 ± 0.004 | 1.000 ± 0.000 |
| AUX-E5a | nopre | 1 | 0.159 ± 0.128 | 0.158 ± 0.128 | 0.587 ± 0.008 | 0.975 ± 0.049 |
| AUX-E5a | nopre | 10 | 0.168 ± 0.126 | 0.160 ± 0.120 | 0.593 ± 0.013 | 1.000 ± 0.000 |
| AUX-E5b | nopre | 1 | 0.158 ± 0.128 | 0.157 ± 0.127 | 0.587 ± 0.009 | 0.974 ± 0.051 |
| AUX-E5b | nopre | 10 | 0.167 ± 0.125 | 0.158 ± 0.120 | 0.592 ± 0.013 | 1.000 ± 0.000 |

## Visualizations

- [Accuracy by test task (nopre)](runs/aux_loss/plots/nopre_task_accuracy.png)
- [Accuracy and forgetting (nopre)](runs/aux_loss/plots/nopre_accuracy_forgetting.png)
- [Training loss components (nopre)](runs/aux_loss/plots/nopre_losses.png)
- [Population activity and neuron inactivity (nopre)](runs/aux_loss/plots/nopre_sparsity.png)
- [GABA maturation (nopre)](runs/aux_loss/plots/nopre_gaba.png)
- [Utilization heatmaps and overlap matrices (nopre, k=1)](runs/aux_loss/plots/nopre_k1_overlap.png)
- [Lifetime activity distributions (nopre, k=1)](runs/aux_loss/plots/nopre_k1_lifetime.png)
- [Utilization heatmaps and overlap matrices (nopre, k=10)](runs/aux_loss/plots/nopre_k10_overlap.png)
- [Lifetime activity distributions (nopre, k=10)](runs/aux_loss/plots/nopre_k10_lifetime.png)
- [Accuracy and forgetting versus measured sparsity (nopre)](runs/aux_loss/plots/nopre_measured_sparsity.png)
- [Neuron recruitment (nopre)](runs/aux_loss/plots/nopre_recruitment.png)
- [Address placement and class coverage (nopre)](runs/aux_loss/plots/nopre_placement.png)
- [Address and output drift (nopre)](runs/aux_loss/plots/nopre_drift.png)
- [Gradient norm ratio and alignment (nopre)](runs/aux_loss/plots/nopre_gradients.png)

## Findings and limitations

The paired tables test recovery versus fixed Top-K, comparisons with GABA, historical awareness and annealing. Read accuracy alongside forgetting, since an arm that learns a task poorly can also exhibit a small subsequent drop. The actual inference and whole-stream training sparsity table shows which comparisons operate at similar measured activity.

### nopre, k=1

- **Accuracy and forgetting.** AUX-E5a had the highest mean auxiliary accuracy. Its accuracy difference was +0.018 versus fixed Top-K and -0.387 versus GABA. Its forgetting difference versus GABA was +0.518.
- **Historical awareness.** With the coefficient held constant, cumulative usage changed accuracy by -0.026 and forgetting by +0.048 versus batch usage. The EMA differences were +0.001 and +0.014, respectively.
- **Annealing.** Compared with their constant-loss counterparts, annealing changed batch-wise accuracy and forgetting by +0.021 and +0.008. The cumulative differences were +0.045 and -0.031.
- **Utilization.** Historical dead-neuron ratios were 0.000 for GABA, 0.054 for fixed Top-K, and 0.049 for AUX-E5a. On the fixed test set they were 0.073, 0.869, and 0.877.
- **Placement and overlap.** The final fraction of addresses nearest a first-task class was 0.660 with GABA, 0.155 with fixed Top-K, and 0.158 with AUX-E5a. Mean best-address cosine on old-class examples was 0.736, 0.581, and 0.587, respectively. Final checkpoint weighted overlap was 0.180, 0.546, and 0.535.

### nopre, k=10

- **Accuracy and forgetting.** AUX-E4b had the highest mean auxiliary accuracy. Its accuracy difference was +0.007 versus fixed Top-K and -0.351 versus GABA. Its forgetting difference versus GABA was +0.520.
- **Historical awareness.** With the coefficient held constant, cumulative usage changed accuracy by -0.012 and forgetting by +0.015 versus batch usage. The EMA differences were +0.001 and -0.001, respectively.
- **Annealing.** Compared with their constant-loss counterparts, annealing changed batch-wise accuracy and forgetting by -0.003 and +0.004. The cumulative differences were +0.007 and -0.008.
- **Utilization.** Historical dead-neuron ratios were 0.000 for GABA, 0.000 for fixed Top-K, and 0.000 for AUX-E4b. On the fixed test set they were 0.002, 0.471, and 0.445.
- **Placement and overlap.** The final fraction of addresses nearest a first-task class was 0.575 with GABA, 0.158 with fixed Top-K, and 0.162 with AUX-E4b. Mean best-address cosine on old-class examples was 0.696, 0.593, and 0.595, respectively. Final checkpoint weighted overlap was 0.243, 0.634, and 0.610.


The requested matrix has no arm combining GABA with this exact raw-score softmax objective. Existing E5 experiments inform a different loss formulation. Split variation at seed 0 cannot establish equivalence or sensitivity to initialization.
The local ImageNet32 tensors needed for method-matched pretraining are unavailable, so the new comparisons cover random SDMLP initialization.

<!-- AUX_RESULTS_END -->
