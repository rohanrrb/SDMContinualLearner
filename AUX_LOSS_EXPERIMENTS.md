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

43/70 full no-pretrain split runs available.
Each completed cell is mean ± sample SD over the five class orderings at initialization seed 0. Cells in progress show their current count. Smoke runs are excluded.

| Experiment | Training | k | Splits | Final accuracy | Mean forgetting | Final inference inactive fraction | Historical dead ratio | Historical near-dead ratio | Mean training Jaccard | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AUX-E1 | nopre | 1 | 5/5 | 0.733 ± 0.018 | 0.091 ± 0.042 | 0.999 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.778 ± 0.059 | 434.4 ± 1.4 |
| AUX-E1 | nopre | 10 | 5/5 | 0.703 ± 0.049 | 0.265 ± 0.082 | 0.990 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.963 ± 0.031 | 516.6 ± 13.8 |
| AUX-E2 | nopre | 1 | 5/5 | 0.328 ± 0.026 | 0.586 ± 0.102 | 0.999 ± 0.000 | 0.054 ± 0.002 | 0.242 ± 0.017 | 0.595 ± 0.025 | 375.9 ± 52.9 |
| AUX-E2 | nopre | 10 | 5/5 | 0.345 ± 0.042 | 0.794 ± 0.060 | 0.990 ± 0.000 | 0.000 ± 0.000 | 0.176 ± 0.014 | 0.946 ± 0.007 | 364.3 ± 16.6 |
| AUX-E3 | nopre | 1 | 5/5 | 0.325 ± 0.025 | 0.601 ± 0.101 | 0.999 ± 0.000 | 0.046 ± 0.001 | 0.187 ± 0.009 | 0.616 ± 0.024 | 366.9 ± 6.4 |
| AUX-E3 | nopre | 10 | 5/5 | 0.351 ± 0.042 | 0.786 ± 0.059 | 0.990 ± 0.000 | 0.000 ± 0.000 | 0.159 ± 0.011 | 0.950 ± 0.009 | 419.0 ± 1.7 |
| AUX-E4a | nopre | 1 | 5/5 | 0.299 ± 0.022 | 0.649 ± 0.100 | 0.999 ± 0.000 | 0.047 ± 0.002 | 0.198 ± 0.008 | 0.617 ± 0.028 | 400.9 ± 5.9 |
| AUX-E4a | nopre | 10 | 5/5 | 0.339 ± 0.041 | 0.801 ± 0.058 | 0.990 ± 0.000 | 0.000 ± 0.000 | 0.165 ± 0.010 | 0.952 ± 0.009 | 404.1 ± 19.7 |
| AUX-E4b | nopre | 1 | 3/5 | 0.346 ± 0.014 | 0.640 ± 0.076 | 0.999 ± 0.000 | 0.048 ± 0.002 | 0.198 ± 0.013 | 0.618 ± 0.028 | 354.2 ± 7.5 |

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
| AUX-E4b | nopre | 1 | 0.3491 | 0.3585 | 0.3305 | — | — |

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

For GABA, the development phase ends at the first epoch averaging at most 2k active neurons. The strictly fully matured phase requires every coefficient to reach +1. Missing phase values indicate insufficient training after that milestone.

| Experiment | Training | k | Final fully matured fraction | Splits reaching full maturation |
| --- | --- | --- | --- | --- |
| AUX-E1 | nopre | 1 | 0.489 ± 0.046 | 0/5 |
| AUX-E1 | nopre | 10 | 0.584 ± 0.041 | 0/5 |

## Historical awareness analysis

The differences below are paired within the same split. Positive accuracy differences favor the first arm. Positive forgetting differences indicate greater loss of earlier-task accuracy in that arm.

| Contrast | Training | k | Paired splits | Δ accuracy | Δ forgetting | Δ dead | Δ checkpoint weighted overlap | Δ previously used activity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AUX-E3 − AUX-E2 | nopre | 1 | 5 | -0.003 ± 0.004 | 0.015 ± 0.009 | -0.008 ± 0.002 | 0.003 ± 0.004 | -0.000 ± 0.001 |
| AUX-E3 − AUX-E1 | nopre | 1 | 5 | -0.408 ± 0.022 | 0.510 ± 0.122 | 0.046 ± 0.001 | 0.369 ± 0.091 | -0.026 ± 0.049 |
| AUX-E4a − AUX-E1 | nopre | 1 | 5 | -0.435 ± 0.025 | 0.558 ± 0.130 | 0.047 ± 0.002 | 0.404 ± 0.094 | -0.026 ± 0.051 |
| AUX-E4b − AUX-E1 | nopre | 1 | 3 | -0.395 ± 0.007 | 0.535 ± 0.118 | 0.048 ± 0.002 | 0.373 ± 0.114 | -0.041 ± 0.066 |
| AUX-E4a − AUX-E3 | nopre | 1 | 5 | -0.026 ± 0.008 | 0.048 ± 0.041 | 0.001 ± 0.001 | 0.036 ± 0.013 | -0.001 ± 0.003 |
| AUX-E4b − AUX-E3 | nopre | 1 | 3 | 0.005 ± 0.012 | 0.021 ± 0.038 | 0.002 ± 0.001 | 0.001 ± 0.008 | -0.001 ± 0.003 |
| AUX-E3 − AUX-E2 | nopre | 10 | 5 | 0.007 ± 0.005 | -0.008 ± 0.006 | 0.000 ± 0.000 | -0.015 ± 0.045 | -0.000 ± 0.000 |
| AUX-E3 − AUX-E1 | nopre | 10 | 5 | -0.352 ± 0.070 | 0.521 ± 0.104 | 0.000 ± 0.000 | 0.375 ± 0.083 | -0.000 ± 0.000 |
| AUX-E4a − AUX-E1 | nopre | 10 | 5 | -0.364 ± 0.072 | 0.536 ± 0.106 | 0.000 ± 0.000 | 0.389 ± 0.092 | -0.000 ± 0.000 |
| AUX-E4a − AUX-E3 | nopre | 10 | 5 | -0.012 ± 0.004 | 0.015 ± 0.005 | 0.000 ± 0.000 | 0.014 ± 0.019 | 0.000 ± 0.000 |

## Gradient and interference analysis

Historical overlap compares activities recorded at different stages during training. Checkpoint overlap compares the same fixed test images under common weights. Their unweighted and frequency-weighted versions are available in the split summaries and snapshot arrays.

Across the 43 available runs, final checkpoint weighted overlap and forgetting have Pearson r=0.961. This descriptive correlation pools methods and k settings.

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
| AUX-E4b | nopre | 1 | 0.179 ± 0.158 | 0.178 ± 0.157 | 0.572 ± 0.027 | 0.959 ± 0.066 |

## Visualizations

Plots will appear as runs complete.

## Findings and limitations

The paired tables test recovery versus fixed Top-K, comparisons with GABA, historical awareness and annealing. Read accuracy alongside forgetting, since an arm that learns a task poorly can also exhibit a small subsequent drop. The actual inference and whole-stream training sparsity table shows which comparisons operate at similar measured activity.

- At k=1, AUX-E3 leads the 2 auxiliary arms with five completed splits (0.325 mean final accuracy). GABA scored 0.733 and fixed Top-K scored 0.328.
- At k=10, AUX-E3 leads the 2 auxiliary arms with five completed splits (0.351 mean final accuracy). GABA scored 0.703 and fixed Top-K scored 0.345.

The requested matrix has no arm combining GABA with this exact raw-score softmax objective. Existing E5 experiments inform a different loss formulation. Split variation at seed 0 cannot establish equivalence or sensitivity to initialization.
The local ImageNet32 tensors needed for method-matched pretraining are unavailable, so the new comparisons cover random SDMLP initialization.

<!-- AUX_RESULTS_END -->
