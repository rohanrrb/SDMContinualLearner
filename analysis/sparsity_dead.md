# Sparsity, dead neurons, average accuracy and forgetting (finished runs, no new training)

Script: `analysis/sparsity_dead.py` (read-only; definitions in its docstring) → `analysis/sparsity_dead.json`.
Figure: `analysis/plots/plot_dead.py` → `analysis/page/fig_dead.png`. All numbers: mean over the 5
orderings, seed 0, measured at the end of CL (after task 5) unless stated.

## Definitions

Reference set: the 10,000 CIFAR-10 test embeddings (all 10 classes), pushed through each checkpoint's
own selection rule (GABA switch from its counters, the variant's threshold or birth mask). A neuron is
*active* for an input when its post-activation r > 0. N_a = alive neurons (N = 1,000 except neurogenesis
before its last cohort), M = 10,000.

- **Population sparsity** (per input, over neurons): active/input = number of active neurons, and the
  Treves–Rolls measure S_pop = [1 − (Σ_i r_i/N)² / (Σ_i r_i²/N)] / (1 − 1/N), averaged over inputs.
- **Lifetime sparsity** (per neuron, over inputs): rate_i = fraction of inputs neuron i is active for;
  Treves–Rolls S_life over inputs, averaged over neurons that fire at least once. How lifetime use is
  spread *across* neurons: Gini of rate_i, and eff. frac = exp(entropy of rate_i / Σ rate) / N_a
  (1 = all neurons used equally).
- **Fair share** = k / N_a, the rate every neuron would have if use were uniform.
- **Dead**: alive and active for none of the M inputs. With no wins it gets no gradient (verified every
  epoch by the logger's sanity check), so it stays dead unless the competition around it changes.
  *Died* = dead now but active at an earlier task end; *never used* = dead at every task end so far.
- **Near-dead**: active, but rate < 0.1 × fair share (k = 10: fewer than 10 of 10,000 images). For k = 1
  the threshold is 1 image, so near-dead is 0 by construction: this reference set cannot resolve rates
  below 1/M.
- **Accuracy matrix**: R[t, j] = accuracy on task j's test set after training task t, argmax over the
  classes seen so far (the logger's `acc_matrix.npy`).
- **Average accuracy** A_T = (1/T) Σ_{j=1..T} R[T, j]. Equal test sizes, so A_T equals the logged
  `overall_acc_seen` (the number reported everywhere as "final acc").
- **Average forgetting** F_T = 1/(T−1) Σ_{j<T} max_{l ∈ {j..T−1}} (R[l, j] − R[T, j]) (Chaudhry et al.
  2018): for each old task, the drop from its best accuracy to its final accuracy.
- **Backward transfer** BWT = 1/(T−1) Σ_{j<T} (R[T, j] − R[j, j]) (Lopez-Paz & Ranzato 2017).
  Here F ≈ −BWT everywhere: an old task's best accuracy is the one right after it was learned.

## Results

| Method | Setting | A_5 | F_5 | BWT | active/input | pop. TR | life. TR | Gini | eff. frac | dead | of which died | near-dead | > 5× fair |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SDMLP | Pretrain k=10 | 0.621 | 0.435 | -0.435 | 10.00 | 0.994 | 0.993 | 0.78 | 0.29 | 8.8% | 4.0% | 35.3% | 4.7% |
| SDMLP | Pretrain k=1 | 0.698 | 0.301 | -0.301 | 1.00 | 1.000 | 0.999 | 0.89 | 0.14 | 54.0% | 14.9% | 0.0% | 6.3% |
| SDMLP | No-pretrain k=10 | 0.545 | 0.527 | -0.527 | 10.00 | 0.994 | 0.994 | 0.80 | 0.15 | 2.9% | 2.9% | 16.5% | 3.7% |
| SDMLP | No-pretrain k=1 | 0.706 | 0.173 | -0.173 | 1.00 | 1.000 | 0.999 | 0.76 | 0.17 | 13.5% | 8.7% | 0.0% | 2.9% |
| SDMLP s=5M | No-pretrain k=10 | 0.294 | 0.851 | -0.850 | 10.00 | 0.996 | 0.994 | 0.68 | 0.19 | 0.3% | 0.3% | 8.8% | 1.3% |
| SDMLP s=5M | No-pretrain k=1 | 0.560 | 0.362 | -0.355 | 1.01 | 1.000 | 0.999 | 0.80 | 0.06 | 10.0% | 7.6% | 0.0% | 1.3% |
| Maturation | No-pretrain k=10 | 0.584 | 0.475 | -0.475 | 10.00 | 0.993 | 0.993 | 0.80 | 0.16 | 0.6% | 0.6% | 15.4% | 3.8% |
| Maturation | No-pretrain k=1 | 0.708 | 0.152 | -0.152 | 1.00 | 1.000 | 0.999 | 0.73 | 0.23 | 9.4% | 6.4% | 0.0% | 3.2% |
| Homeostatic | No-pretrain k=10 | 0.421 | 0.659 | -0.653 | 10.00 | 0.996 | 0.994 | 0.68 | 0.22 | 0.1% | 0.1% | 5.3% | 2.1% |
| Flyout | No-pretrain k=10 | 0.497 | 0.157 | -0.151 | 10.00 | 0.994 | 0.993 | 0.49 | 0.63 | 10.5% | 8.7% | 6.7% | 1.2% |
| Neurogenesis | No-pretrain k=10 | 0.594 | 0.472 | -0.472 | 10.00 | 0.994 | 0.993 | 0.73 | 0.32 | 4.9% | 3.5% | 20.5% | 4.8% |

| Method | Setting | dead / near-dead (% of neurons) after task 1 · 2 · 3 · 4 · 5 |
|---|---|---|
| SDMLP | Pretrain k=10 | 8 / 33 · 9 / 35 · 10 / 34 · 10 / 34 · 9 / 35 |
| SDMLP | Pretrain k=1 | 43 / 0 · 48 / 0 · 50 / 0 · 52 / 0 · 54 / 0 |
| SDMLP | No-pretrain k=10 | 0 / 0 · 1 / 8 · 2 / 12 · 4 / 17 · 3 / 16 |
| SDMLP | No-pretrain k=1 | 8 / 0 · 9 / 0 · 10 / 0 · 11 / 0 · 14 / 0 |
| SDMLP s=5M | No-pretrain k=10 | 0 / 0 · 0 / 0 · 0 / 1 · 2 / 13 · 0 / 9 |
| SDMLP s=5M | No-pretrain k=1 | 5 / 0 · 6 / 0 · 7 / 0 · 8 / 0 · 10 / 0 |
| Maturation | No-pretrain k=10 | 0 / 0 · 0 / 6 · 0 / 7 · 1 / 12 · 1 / 15 |
| Maturation | No-pretrain k=1 | 7 / 0 · 8 / 0 · 7 / 0 · 8 / 0 · 9 / 0 |
| Homeostatic | No-pretrain k=10 | 0 / 0 · 0 / 1 · 0 / 2 · 1 / 12 · 0 / 5 |
| Flyout | No-pretrain k=10 | 4 / 13 · 9 / 11 · 10 / 9 · 10 / 9 · 10 / 7 |
| Neurogenesis | No-pretrain k=10 | 0 / 0 · 0 / 1 · 1 / 7 · 4 / 17 · 5 / 20 |

## Reading

1. **Population sparsity is not a free variable here.** Top-k fixes active/input at exactly k after the
   switch (10.00 or 1.00 in every run), and both Treves–Rolls measures sit at 0.99–1.00 for every method.
   They cannot separate methods. What differs is how lifetime use is spread across neurons (Gini, eff.
   frac, the dead and near-dead tail).
2. **A dead-neuron problem exists, mostly with pre-training.** Pretrain k=10: 9% dead + 35% near-dead,
   44% of the network nearly unused on CIFAR-10. Pretrain k=1: 54% dead, 39% never used: neurons placed by
   ImageNet pre-training that no CIFAR-10 input reaches. Without pre-training every neuron is used in the
   dense phase (0 never used); dead neurons there are ones that *died* during CL (k=10: 0% → 3%; k=1:
   8% → 14% over the 5 tasks).
3. **Fewer dead neurons does not mean better accuracy.** Within No-pretrain k=10, the two worst
   networks have the fewest dead or near-dead neurons (homeostatic 5%, 0.421; s=5M 9%, 0.294), and the
   two best have more (neurogenesis 25%, 0.594; maturation 16%, 0.584). Idle neurons act as a reserve;
   forcing everyone into use (homeostatic) spends the reserve on the current task.
4. **Flyout is the outlier**: the most even use (Gini 0.49, eff. 0.63) and the lowest forgetting
   (F 0.16), but A only 0.497, because it learns the newest task poorly (its F is low partly because
   R[j, j] is low).
5. **Maturation removes deaths without adding idle neurons**: dead 0.6% vs SDMLP's 2.9%, near-dead about
   the same; its gain comes from reassigning use, not from waking dead neurons.
