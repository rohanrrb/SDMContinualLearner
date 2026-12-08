# 8-hour plan (started 2026-12-08 ~01:50)

Goals, in priority order. Every experiment is documented in EXPERIMENTS.md and on the results-log
artifact before it starts (what is tested, exact commands) and after it ends (results, reading).

1. **Usage-weighted switch loss (aux loss).** Design (no homeostatic trap), implement in run_variant.py,
   calibrate its one coefficient on held-out training images (not test), then evaluate it in the
   main ways: all four grid cells of section 3 (Pretrain / No-pretrain x k=10 / k=1, 5 orderings),
   which also covers section 4 (No-pretrain k=10 and k=1).
2. **Ablations of the aux loss** (No-pretrain k=10, 5 orderings): batch f instead of lifetime f
   (the Switch Transformer original), and two-sided instead of one-sided. These test the claim
   that the two design choices avoid the trap.
3. **Tuning sweep, stage 1** (SDMLP, maturation, homeostatic, neurogenesis, aux): 16 random configs
   + the default per method x 2 orderings; k, s and each method's own knobs are sampled; tuning runs
   are 3 tasks x 200 epochs, scored on 500 held-out training images per class; no per-epoch
   validation pass (counters see training images only).
4. **Analysis of finished runs (no new training):** population and lifetime sparsity per method;
   a dead-neuron definition and figure; formal average accuracy and forgetting for every run.
5. Iterate: read results as they land, fix what is wrong, document, push.

Compute: the Mac sustains about 6 full runs per hour. Priority queue: calibration (minutes) ->
aux grid (20 full runs) -> sweep (170 short runs, ~10 full-run equivalents) -> ablations (10 full runs).
