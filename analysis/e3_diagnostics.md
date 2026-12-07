# E3/E4 diagnostics (2026-12-07)

Generated with `analysis/e3_diagnostics.py` and `analysis/kanerva_readk.py` (outputs:
`analysis/e3_diagnostics.json`, `analysis/kanerva_readk.json`). All numbers are means over the 5
splits, measured on the CIFAR-10 test set at the end of each task. 1k neurons, s = 500k unless
noted.

## Key diagnostics

| Run | Acc. | Top-k in force from epoch | Neurons nearest a task-1 class, after task 1 → end (chance 0.20) | Old-class coverage at end | Neurons idle on all test inputs at end |
|---|---|---|---|---|---|
| Pretrain k=10 (E1) | 0.621 | 0 (pre-trained) | 0.20 → 0.17 | 0.70 | 88 |
| Pretrain k=1 (E3d) | 0.698 | 0 (pre-trained) | 0.16 → 0.15 | 0.73 | 540 |
| No-pretrain k=10 (E3c) | 0.545 | ~80 | 0.76 → 0.78 | 0.64 | 29 |
| No-pretrain k=10, s=5M (E3a) | 0.294 | ~1,350 | 0.84 → 0.94 | 0.54 | 3 |
| No-pretrain k=1 (E3e) | 0.706 | ~730 | 0.80 → 0.84 | 0.71 | 135 |
| No-pretrain k=1, s=5M (E3b) | 0.560 | ~2,340 | 0.84 → 0.93 | 0.66 | 100 |
| + Maturation threshold (E4a) | 0.584 | ~80 | 0.77 → 0.80 | 0.60 | 6 |
| + Homeostatic threshold (E4b) | 0.421 | ~80 | 0.84 → 0.91 | 0.50 | 1 |
| + Fly-style output (E4c) | 0.497 | ~43 | 0.89 → 0.37 | 0.75 | 105 |
| + Neurogenesis (E4d) | 0.594 | ~65 | 0.90 → 0.51 | 0.70 | 49 |

- **Top-k in force from epoch:** first epoch with at most 2k neurons active on average (logged).
- **Neurons nearest a task-1 class:** fraction of neurons whose nearest CIFAR-10 class centroid is
  one of the first task's two classes. Measures how much the network has collapsed onto task 1.
- **Old-class coverage:** mean cosine similarity between each test input of an already-seen class
  and its closest neuron. Low means old classes have lost their neurons.
- **Idle:** neurons that fire for no test input (alive neurons only, for neurogenesis).

## Findings

1. **Without pre-training, the network collapses onto task 1.** After task 1, 76–90% of neurons
   sit nearest one of task 1's two classes (chance 20%). With ImageNet32 pre-training it is 20%,
   exactly chance: pre-training spreads neurons over the whole image manifold before Top-K starts.
2. **The later the switch, the worse the collapse.** At s = 5M the network stays effectively dense
   for ~1,350 of task 1's 2,000 epochs (k=10) or past the end of task 1 (k=1), and collapse grows
   over training (0.84 → 0.94). The paper's App. E.2 says s = 5M switches "at epoch ∼50" and is
   fully Top-K "by epoch ∼100"; in our 1k runs it takes ~1,300+ epochs.
3. **Old classes lose coverage in the worst runs.** End-of-training coverage of seen classes is
   lowest for the two worst no-pretrain k=10 runs (homeostatic 0.50, acc. 0.42; s = 5M 0.54,
   acc. 0.29) and highest among SDMLP-readout runs for neurogenesis (0.70, acc. 0.59). It is not a
   strict ranking. Maturation (0.60, acc. 0.58) helps by keeping old neurons from firing for new
   inputs, not by keeping them close to old inputs. Fly-style output has the highest coverage
   (0.75, acc. 0.50) but fails in the readout.
4. **Dead neurons are not the bottleneck.** The homeostatic threshold eliminated idle neurons
   (1 of 1000) and was the worst method; SDMLP with 29 idle neurons and k=1 with 135 idle neurons
   do better. Pretrain k=1 matches the paper (0.698) with 540 of 1000 neurons never firing on test
   data: half the network is held in reserve. Idle neurons act as a protected reserve, not a waste.
5. **Neurogenesis is the only method that undoes the collapse** (0.90 → 0.51 of neurons nearest
   task 1) while keeping old-class coverage at the pre-trained level (0.70).
6. **The fly-style output rule moves neurons but cannot learn new classes.** Neurons spread out
   (0.89 → 0.37) and old classes stay covered (0.75), but without decrements old classes keep
   large logits and the newest task reaches only 0.39–0.57.

## Reading with a larger k than was used for writing (E4e, Kanerva)

Final checkpoints, test accuracy when reading with k_read (k_read = k_write reproduces the logged
accuracy exactly for every run). Fixed rule k_read = 10 · k_write (not chosen on test data):

| Run | k_write | read at k_write | read at 10 · k_write | change |
|---|---|---|---|---|
| Pretrain k=10 | 10 | 0.621 | 0.656 | +0.035 |
| Pretrain k=1 | 1 | 0.698 | 0.734 | +0.036 |
| No-pretrain k=10 | 10 | 0.545 | 0.578 | +0.033 |
| No-pretrain k=10, s=5M | 10 | 0.294 | 0.419 | +0.125 |
| No-pretrain k=1 | 1 | 0.706 | 0.730 | +0.024 |
| No-pretrain k=1, s=5M | 1 | 0.560 | 0.574 | +0.014 |
| Maturation k=10 | 10 | 0.584 | 0.617 | +0.033 |
| Maturation k=1 | 1 | 0.708 | **0.748** | +0.040 |
| Homeostatic k=10 | 10 | 0.421 | 0.500 | +0.079 |
| Fly-style output k=10 | 10 | 0.497 | 0.452 | −0.045 |
| Neurogenesis k=10 | 10 | 0.594 | 0.609 | +0.015 |

Reading denser than writing helps in 10 of 11 configurations, most where forgetting is worst. The
exception is the fly-style output rule, whose output weights were never trained to cancel the
extra neurons. Best no-pretrain number of the night: maturation k=1 read at k=10, 0.748.
