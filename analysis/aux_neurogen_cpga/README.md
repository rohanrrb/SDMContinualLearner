# Switch-loss (aux), Neurogenesis, and CPGA

These figures compare the three `four_method_sweep`/nga4c methods at the best-performing setting found so far: rho=0.01 (GABA-switch-point / commitment-c0 fraction of 20,000,000), no SDMLP pretraining. "CPGA" here is NGA-4-no_breadth (Novelty-Gated Assemblies, breadth ablation) -- renamed only in this comparison's labels; see [NGA_DESCRIPTION.md](../../NGA_DESCRIPTION.md) for what it implements. All three use the same frozen ConvMixer Split CIFAR-10 embeddings, 1,000 neurons, SGD lr 0.05, batch 128, 2,000 epochs/task. Each cell has 5 orderings: ordinal, 3, 15, 27, 97.

See the [archived split data](../fourmeth_cpga_sparsity_dead.json), [generator script](../fourmeth_cpga_sparsity_dead.py), [metric definitions](../sparsity_dead.md) (same definitions, from the aux_loss branch), and [evaluation grid](../../EXPERIMENTS.md).

## Numerical comparison

Values are mean ± sample standard deviation across the five task-orderings.

| k | Method | Final accuracy (%) | Forgetting (pp) | Final inference inactive (%) | Inactive count | Effective utilization fraction |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Switch loss (aux) | 69.83 ± 4.74 | 21.91 ± 7.59 | 32.90 ± 1.35 | 329.00 ± 13.47 | 0.159 ± 0.042 |
| 1 | Neurogenesis | 82.76 ± 0.99 | 13.40 ± 2.17 | 10.58 ± 0.32 | 105.80 ± 3.19 | 0.587 ± 0.018 |
| 1 | CPGA | 65.69 ± 1.95 | 31.69 ± 3.55 | 22.96 ± 7.03 | 229.60 ± 70.28 | 0.153 ± 0.043 |
| 10 | Switch loss (aux) | 63.04 ± 3.63 | 42.12 ± 5.17 | 11.18 ± 2.50 | 111.80 ± 24.99 | 0.201 ± 0.021 |
| 10 | Neurogenesis | 64.93 ± 5.64 | 40.03 ± 7.77 | 6.90 ± 2.07 | 69.00 ± 20.72 | 0.362 ± 0.070 |
| 10 | CPGA | 56.30 ± 11.72 | 49.59 ± 15.50 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.413 ± 0.060 |
| 25 | Switch loss (aux) | 52.32 ± 3.17 | 56.75 ± 4.57 | 6.88 ± 2.29 | 68.80 ± 22.88 | 0.209 ± 0.026 |
| 25 | Neurogenesis | 42.60 ± 9.79 | 69.33 ± 13.05 | 9.96 ± 6.29 | 99.60 ± 62.93 | 0.150 ± 0.075 |
| 25 | CPGA | 23.16 ± 2.60 | 92.57 ± 3.95 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.543 ± 0.146 |

## Interpretation

- At k=1: **Neurogenesis** had the highest mean accuracy (Switch loss (aux)=69.8%, Neurogenesis=82.8%, CPGA=65.7%); **Neurogenesis** had the lowest mean forgetting (Switch loss (aux)=21.9pp, Neurogenesis=13.4pp, CPGA=31.7pp).
- At k=10: **Neurogenesis** had the highest mean accuracy (Switch loss (aux)=63.0%, Neurogenesis=64.9%, CPGA=56.3%); **Neurogenesis** had the lowest mean forgetting (Switch loss (aux)=42.1pp, Neurogenesis=40.0pp, CPGA=49.6pp).
- At k=25: **Switch loss (aux)** had the highest mean accuracy (Switch loss (aux)=52.3%, Neurogenesis=42.6%, CPGA=23.2%); **Switch loss (aux)** had the lowest mean forgetting (Switch loss (aux)=56.8pp, Neurogenesis=69.3pp, CPGA=92.6pp).

- Effective utilization fraction at k=1: Switch loss (aux)=0.159, Neurogenesis=0.587, CPGA=0.153.

## Metric and plot definitions

- **Final accuracy** is the fraction of all ten-class test examples classified correctly after task 5.
- **Average catastrophic forgetting** is the mean over tasks 1–4 of each task’s best accuracy at earlier task-end checkpoints since it was learned, minus its accuracy after task 5. Values are plotted in percentage points.
- **Final inference inactivity** is the percentage of the 1,000 neurons with zero positive activations across the 10,000 held-out test embeddings at the final checkpoint.
- **Lifetime active fraction** is one neuron’s positive activation count divided by 10,000. Histograms are normalized by 1,000 neurons within each split and then averaged. Each panel shares the same log10 bins and limits; zero is a separate bin.
- **Rank curves** sort neurons within each split, then plot the mean and ±1 sample SD at each rank. The mean includes zeros. Fully zero ranks appear in the lower strip, which shows the number of splits with zero activation at each rank. The displayed lower SD band is clipped at the positive plot limit.
- **Effective utilization fraction** is exp(entropy of the normalized neuron firing rates) divided by 1,000.

## Figures

![Combined comparison](figures/summary.png)

| Figure | PNG (300 DPI) | Vector PDF |
| --- | --- | --- |
| Combined comparison | [PNG](figures/summary.png) | [PDF](figures/summary.pdf) |
| Final accuracy | [PNG](figures/final_accuracy.png) | [PDF](figures/final_accuracy.pdf) |
| Average forgetting | [PNG](figures/average_forgetting.png) | [PDF](figures/average_forgetting.pdf) |
| Final inference inactivity | [PNG](figures/final_inference_inactivity.png) | [PDF](figures/final_inference_inactivity.pdf) |
| Lifetime activation distribution | [PNG](figures/lifetime_activation_distribution.png) | [PDF](figures/lifetime_activation_distribution.pdf) |
| Ranked neuron utilization | [PNG](figures/ranked_neuron_utilization.png) | [PDF](figures/ranked_neuron_utilization.pdf) |

Run the plotting script from the repository root.

`python analysis/aux_neurogen_cpga/plot_comparison.py`
