# SDMLP logging spec

Instructions for adding logging to our SDMLP continual-learning runs. Adapt names and paths to the existing codebase.

## Context

- Model: single hidden layer of N neurons on frozen 256-d encoder embeddings. Inputs and weights are L2-normalized, there are no biases, weights are positive, and the activation is top-k with subtraction of the (k+1)-th value.
- Setting: class-incremental and task-free. Tasks are presented in sequence, but the model never receives task IDs or boundary signals.
- Goal of the logging: test whether top-k limits plasticity. Concretely, check for entrenched winners, dead neurons, little recruitment of idle neurons for new tasks, and assembly drift.

## Hard rules

1. Logging must not change training. Compute every metric under `torch.no_grad()`, and use a separate RNG for anything random in logging, so the training RNG stream is untouched.
2. Task boundaries may be used for evaluation and logging only. Never pass them to the model or optimizer.
3. Log to Weights & Biases if a project is configured. Always also write local files under `runs/<run_id>/` (layout at the bottom).
4. Keep embeddings and the probe set on the GPU. Compute heavy metrics only at task ends.

## Definitions

- **Win:** a neuron is in the active set for an input. That is the top-k set, or the sampled set for randomized variants.
- **Jaccard(A, B)** = |A ∩ B| / |A ∪ B|.
- **Old neuron (at task t):** won at least once during tasks before t. **Fresh neuron:** never won before task t.

## 1. Run metadata (once, at start) → `config.json`

- Git commit hash and dirty flag
- Seed
- All hyperparameters: N, k, learning rate, optimizer, momentum, weight decay, epochs per task, batch size, and GABA-switch / k-annealing settings
- Selection variant and its parameters (e.g. randomization α or noise τ, usage penalty β and EMA rate λ)
- Encoder checkpoint path, plus the sha256 of every embedding file used
- Class order and task split
- Device and start time

## 2. Fixed probe set (once, at start) → `probe_indices.json`

- Choose 100 held-out test examples per class, deterministically from the seed.
- Save the indices and a hash of them. The same probe set is used for every task-end measurement.

## 3. Checkpoints → `checkpoints/`

Save after pretraining or the GABA switch, and at the end of every task:
- Model state dict
- Optimizer state
- Cumulative per-neuron win counters

## 4. Per step (cheap scalars) → `metrics.jsonl` and W&B

- `train_loss`
- `n_grad_neurons`: number of hidden neurons with a nonzero gradient on their incoming weights
- `max_sim_mean`: mean over the batch of each input's largest similarity sᵢ (a novelty signal)
- `topk_gap_mean`: mean over the batch of s₍ₖ₎ − s₍ₖ₊₁₎
- `k_current`: the current k (it changes during annealing)
- Randomized variants only: `n_explored` (selected neurons outside the deterministic top-k) and `n_explored_with_grad` (how many of those got a nonzero gradient)

## 5. Per epoch

- Current-task training accuracy
- `dead_current_task`: neurons with zero wins on the current task's training data this epoch
- Accumulate per-neuron win counts for the current task

## 6. Learning speed (during each task)

Log current-task test accuracy after 1, 10 and 100 epochs of that task. This is the direct measure of plasticity.

## 7. Task end (task t)

### Accuracy
- `acc_matrix.npy`: R[t, j] = test accuracy on task j's classes after training task t, for j ≤ t. Prediction is always over all classes seen so far, never restricted to task j's classes.
- Overall accuracy on all seen classes
- `recent_bias`: fraction of test predictions (over all seen classes) that fall in task t's classes
- Per-class accuracy

### Neuron usage → `wins.npy`
- Save the shape [num_tasks, N] array of per-neuron win counts on each task's training data.
- `frac_ever_used`: fraction of neurons with at least one win so far
- `usage_eff_num`: exp(entropy) of the normalized cumulative win distribution
- `recruited_t`: neurons with zero wins in all tasks before t and at least one win in task t
- `dead_ever`: neurons with zero wins in every task so far

### Assemblies (probe set)
- Save `probe_topk_task{t}.npy`, shape [P, k]: the active indices for every probe input.
- `assembly_drift[j]`: for each earlier task j < t, the mean over task j's probe inputs of Jaccard(active set now, active set at the end of task j)
- Class assemblies: for each seen class, take the 2k neurons most often active over its probe inputs. Save the class-by-class Jaccard matrix as `class_overlap_task{t}.npy`.
- Summary: `overlap_within_task` and `overlap_between_task`, the mean off-diagonal overlap for class pairs from the same task and from different tasks

### Weight drift (vs end of task t−1) → `weight_drift.csv`
- Per neuron: the L2 norm of the change in incoming weights, and the cosine similarity between old and new incoming weights
- Summaries: mean drift for old neurons and for fresh neurons, and the share of total drift carried by the top 1% of neurons
- Output layer: change in the weight row for each class, and the norm of each class's row

## 8. Sanity assertions (fail loudly)

- Deterministic top-k runs: `n_grad_neurons` ≤ k × batch-unique-winners. Per input, at most k neurons get gradient.
- Randomized runs: `n_explored_with_grad` > 0 on most steps. If it's 0, the subtraction/ReLU is zeroing the explored neurons. Fix that before trusting any result.
- Plain SGD with no weight decay: a neuron with zero wins across an epoch has unchanged weights. Spot-check about 20 such neurons.
- The probe-set hash is identical at every task end.

## Output layout

```
runs/<run_id>/
  config.json
  metrics.jsonl
  probe_indices.json
  acc_matrix.npy
  wins.npy
  probe_topk_task{t}.npy
  class_overlap_task{t}.npy
  weight_drift.csv
  checkpoints/{pretrain,task_0,...}.pt
```

## Done when

- One baseline SDMLP run (N = 1000, k = 10, Split CIFAR-10 embeddings) produces every file above.
- All sanity assertions pass.
- Logging overhead is under 10% of wall-clock time.
