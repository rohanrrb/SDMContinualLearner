# Prompt for the coding agent on the second machine

Paste everything below the line into the agent, from the repo root.

---

We're running part of a shared experiment ("E7", the final results of a project on SDMLP continual learning)
on two machines. This machine runs job file B and adds one new method (job file C). All results are scored
together, so the goal here is to confirm that this machine and the new method use exactly the same evaluation
as the reference machine, and to show the evidence. Please be thorough and prefer running a check to
reasoning about it. If a check fails, report it with the output rather than working around it: a failing
check usually points at something we'd want to know about.

## Context to read first

1. `e7/GUIDE.md`: the protocol and conventions in short.
2. `EXPERIMENTS.md`: "Final results: k × ρ sweep (E7)" (protocol, metrics, predictions), "Evaluation grid",
   and "What this fork adds"; also `AGENTS.md`.
3. Code: `run_logged.py`, `sdm_logging/callback.py` (`readonly_forward`, `_predict_seen`, the sanity
   assertions in `on_train_epoch_end`, `EVAL_EVERY`, `_task_end`), `run_variant.py` (the pattern new methods
   follow), `models/TopK_Act.py` (upstream top-k and GABA switch), `scripts/make_ks_jobs.py`,
   `scripts/env_lock.py`, `scripts/golden_check.py`, `scripts/run_one.sh`, `scripts/queue.sh`,
   `analysis/e7_results.py`.

## Conventions that keep the two machines comparable

- The lock (`scripts/env_lock.json`, `scripts/golden_reference.json`, `requirements.lock.txt`) is maintained on
  the reference machine. If it disagrees with this machine, fix the environment or ask, rather than
  regenerating it; a regenerated lock would no longer compare against the other machine.
- Files listed under `"code"` in `scripts/env_lock.json` are shared by every method, so changes to them go
  through the reference machine. The new method lives in new files: a runner at the repo root (e.g.
  `run_<name>.py`) and, if needed, `analysis/e7_scorers/<name>.py`.
- Job file C comes from `scripts/make_ks_jobs.py --add`, so its lines match the other methods'.
- The logger's sanity assertions, the env check and the scorer's self-check stay as they are. If one blocks
  the method, that's a question for the user.
- Training and tuning code doesn't read the CIFAR-10 test set or use the validation pass; tuning uses
  `--split_subdir CIFAR10_tune --no_val`.
- The full E7 queue starts only after Parts 1–3 pass and the user says go.

## Part 1: this machine matches the reference

Paste outputs into the report.

1. `.venv/bin/python --version` (3.9.x) and `.venv/bin/python scripts/env_lock.py`; expect
   `env lock OK, lock sha256 e21d643a57b54560`. Include any WARN lines.
2. `.venv/bin/python scripts/golden_check.py`; expect `PASS (exact)`. Include the per-job lines. On
   `PASS (close)` or `FAIL`, stop and report the numbers.
3. Data present: `data/splits/ConvMixerEmbeddings/` has `CIFAR10`, `CIFAR10_RandSeed_{3,15,27,97}`,
   `CIFAR10_tune`, `CIFAR10_RandSeed_15_tune` (each `split_{train,test}_{0..4}.pt`), and
   `data/ConvMixerEmbeddings/CIFAR10/all_data_{train,test}.pt`.
4. Job file B: 90 run lines plus header and `#END`; each has `--seed 0 --k <1|10|25> --gaba_T <1|200000|4000000>`
   and `--no_val --no_step_log --eval_every 50`; all 5 orderings of each config present (ordinal = no
   `--split_seed`).
5. Performance cores: `sysctl -n hw.perflevel0.physicalcpu`; suggest P = that − 1.

## Part 2: the new method, read through

For each point, quote the relevant lines and give PASS / CONCERN / QUESTION.

1. **Scope.** It patches what the method needs (as `run_variant.py` does) and runs `run_logged.py` via
   `runpy`; optimizer, lr, batch size, epochs, data, seed, k, s and the head are unchanged, and the logger is
   unchanged apart from replacing `readonly_forward` if inference differs.
2. **No task information.** `grep -nE "curr_index|task|epochs_per_dataset|2000|num_data_splits"` over its
   files and explain each hit; no schedule should line up with the 2,000-epoch task length.
3. **No test data.** grep for `split_test`, `all_data_test`, `test_x`, `limit_val`; explain each hit.
4. **State is checkpointed.** List its `register_buffer`s (or other `state_dict` entries).
5. **Counters.** Does it change how `neuron_activation_counters` are incremented? If so, is that part of the
   method's description?
6. **Randomness.** Random draws use a private, fixed-seed `torch.Generator` rather than the global RNG
   (which sets minibatch order).
7. **Inference.** If eval-mode inference differs from plain SDMLP, `readonly_forward` is replaced with a
   same-signature, side-effect-free version, as in `run_variant.py`.
8. **Knob scaling.** Which knobs depend on k or on the switch point, and are they scaled (as maturation's
   U = 10⁶ · k / 10)?
9. **Gradient flow.** Which parameters get gradient from the method's term? The logger asserts that neurons
   inactive for the whole batch get none.

## Part 3: the new method, run

Use run ids starting with `check_`, and move them to `runs/_check/` afterwards.

1. **Smoke runs**: k ∈ {1, 25} × ρ ∈ {0, 0.2} (s = 1, 4,000,000), plus k = 10, ρ 0.01 on `--split_seed 3`,
   with the E7 flags and `--epochs_per_task 3 --eval_every 1`:
   `OMP_NUM_THREADS=1 .venv/bin/python run_<name>.py <knobs> --seed 0 --k K --gaba_T S [--split_seed 3]
   --no_val --no_step_log --eval_every 1 --epochs_per_task 3 --run_id check_<...>`. All finish cleanly (the
   logger's sanity assertions run every epoch).
2. **Counter check**: first `"type": "epoch"` record has `gaba_response_mean` = −1 + 2 × 10,000 / s to 1e-6
   (s = 1 → 1.0), unless the method changes the counter rule by design.
3. **Read-only inference**: load a smoke run's final checkpoint (build the model as `analysis/test_eval.py`
   does, then apply the method's patches), take 512 test embeddings, and check (a) `readonly_forward` leaves
   all buffers and counters unchanged, and (b) in eval mode under `no_grad`, the patched forward gives the
   same post-activations and logits as `readonly_forward` (restore counters afterwards).
4. **Logging doesn't change training**: the k = 10, ρ 0.01 smoke config with and without `--eval_every 1`,
   both with `--save_final_weights <path>`; tensors bit-identical.
5. **Determinism**: the same config twice; final checkpoints bit-identical.
6. **The method is active**: show its buffers or loss term actually change during training.
7. **Scorer**: import `analysis/e7_results.py` with `importlib` and call `score_run(<dir>, "<name>")` on each
   smoke run. If it reports unknown state keys or re-scored ≠ logged, write `analysis/e7_scorers/<name>.py`
   (`post_acts(ck, k, s, X) -> (post, alive)`) and rerun until it passes.
8. **Speed**: wall time per epoch vs `run_logged.py` on the same smoke config; if over 1.5×, give the
   projected time for file C.
9. **Job file C**: `.venv/bin/python scripts/make_ks_jobs.py --add <name> "run_<name>.py <fixed knobs>"`;
   45 runs, and apart from the runner and knobs each line matches the corresponding SDMLP line.

## Part 4: tuning and write-up (if the knobs aren't fixed yet)

- Tune with `--split_subdir CIFAR10_tune --no_val --no_step_log`, k = 10, `--gaba_T 180000`, full length,
  seed 0, scored by `overall_acc_seen` in the task-4 `task_end` record (held-out training images). Keep a
  table of every tuning run (id, knobs, score). For reference: the switch loss had about 16 tuning runs on
  this split; maturation and neurogenesis used defaults.
- Draft a section for `EXPERIMENTS.md`: what the method does, its knobs and how they were chosen (with the
  table), how knobs scale with k, and predictions for the grid.

## Part 5: running (after the user says go)

- `caffeinate -i scripts/queue.sh <P> scripts/ks_jobs_B.txt > runs/queue_B.out 2>&1 &`, then file C as the
  user decides.
- After ~15 minutes: the counter check from Part 3.2 on one run per method and ρ, `"type": "eval"` records
  present, `runs/<id>.envcheck` shows lock sha `e21d643a57b54560`, no Traceback, no `ENVLOCK-FAIL`.
- Periodically: finished runs `grep -l '^WALL' runs/e7_*.log | wc -l`; crashes `grep -l Traceback
  runs/e7_*.log` (report the traceback; rerun only with the same flags).
- At the end, `rsync` the `runs/e7_*` directories with `.log` and `.envcheck`, the queue outputs and the
  method's files back to the user, as is.

## Report

In order: (1) Part 1 outputs; (2) Part 2 points with quoted lines and verdicts; (3) Part 3 results with
numbers; (4) tuning table and draft write-up, if any; (5) open questions for the user. Mark anything you
didn't actually run as not run.
