# SDMLP and Maturation

These figures compare the two methods without SDMLP pretraining. The archived run IDs and launch scripts specify the same frozen ConvMixer Split CIFAR-10 embeddings, 1,000 neurons, GABA threshold 500,000, seed 0, SGD with learning rate 0.05 and no momentum, batch size 128, and 2,000 epochs per task. Each cell contains ordinal, 3, 15, 27, and 97. The original per-run configuration logs are absent from this checkout. Matching is verified using the archived run IDs, settings, and launch metadata.

See the [archived split data](../sparsity_dead.json), [metric definitions](../sparsity_dead.md), [evaluation grid](../../EXPERIMENTS.md), and [Maturation launch settings](../../scripts/e4_queue.txt).

## Numerical comparison

Values are mean ± sample standard deviation across the five task splits. One training seed was used.

| k | Method | Final accuracy (%) | Forgetting (pp) | Final inference inactive (%) | Inactive count | Effective utilization fraction |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | SDMLP | 70.63 ± 2.57 | 17.28 ± 5.82 | 13.54 ± 2.74 | 135.40 ± 27.44 | 0.173 ± 0.043 |
| 1 | Maturation | 70.83 ± 3.02 | 15.25 ± 5.48 | 9.38 ± 2.96 | 93.80 ± 29.63 | 0.232 ± 0.040 |
| 10 | SDMLP | 54.55 ± 5.97 | 52.69 ± 8.13 | 2.94 ± 2.36 | 29.40 ± 23.65 | 0.153 ± 0.015 |
| 10 | Maturation | 58.41 ± 5.22 | 47.49 ± 7.20 | 0.60 ± 0.60 | 6.00 ± 6.04 | 0.157 ± 0.028 |

### Paired differences by k

Differences are Maturation minus SDMLP, paired on class ordering.

| k | Accuracy (pp) | Forgetting (pp) | Final inference inactivity (pp) |
| ---: | ---: | ---: | ---: |
| 1 | 0.20 ± 1.74 | -2.03 ± 1.27 | -4.16 ± 1.22 |
| 10 | 3.87 ± 1.30 | -5.19 ± 1.65 | -2.34 ± 2.52 |

## Interpretation

- At k=1, final accuracy differed by +0.20 pp. Maturation had fewer final inactive neurons on every split, and the effective utilization fraction rose from 0.173 to 0.232. The busiest 1% of neurons accounted for 38.2% of all activations under SDMLP and 30.8% under Maturation, so the change extends beyond the zero bin.
- At k=10, Maturation had higher accuracy and lower forgetting on every split. Mean inference inactivity fell, with a smaller change in effective utilization fraction (0.153 to 0.157) and in the busiest 1% share (33.9% to 33.5%). One split had more inactive neurons under Maturation. These comparisons describe the five tested orderings.

## Metric and plot definitions

- **Final accuracy** is the fraction of all ten-class test examples classified correctly after task 5.
- **Average catastrophic forgetting** is the mean over tasks 1–4 of each task’s best accuracy at earlier task-end checkpoints since it was learned, minus its accuracy after task 5. Values are plotted in percentage points.
- **Final inference inactivity** is the percentage of the 1,000 neurons with zero positive activations across the 10,000 held-out test embeddings at the final checkpoint.
- **Lifetime active fraction** is one neuron’s positive activation count divided by 10,000. Histograms are normalized by 1,000 neurons within each split and then averaged. Each panel shares the same log10 bins and limits; zero is a separate bin.
- **Rank curves** sort neurons within each split, then plot the mean and ±1 sample SD at each rank. The mean includes zeros. Fully zero ranks appear in the lower strip, which shows the number of splits with zero activation at each rank. The displayed lower SD band is clipped at the positive plot limit.
- **Effective utilization fraction** is exp(entropy of the normalized neuron firing rates) divided by 1,000.

## Figures

![Combined SDMLP and Maturation comparison](figures/summary.png)

| Figure | PNG (300 DPI) | Vector PDF |
| --- | --- | --- |
| Combined comparison | [PNG](figures/summary.png) | [PDF](figures/summary.pdf) |
| Final accuracy | [PNG](figures/final_accuracy.png) | [PDF](figures/final_accuracy.pdf) |
| Average forgetting | [PNG](figures/average_forgetting.png) | [PDF](figures/average_forgetting.pdf) |
| Final inference inactivity | [PNG](figures/final_inference_inactivity.png) | [PDF](figures/final_inference_inactivity.pdf) |
| Lifetime activation distribution | [PNG](figures/lifetime_activation_distribution.png) | [PDF](figures/lifetime_activation_distribution.pdf) |
| Ranked neuron utilization | [PNG](figures/ranked_neuron_utilization.png) | [PDF](figures/ranked_neuron_utilization.pdf) |

Run the plotting script from the repository root.

`.aux-venv/bin/python analysis/sdmlp_vs_maturation/plot_comparison.py`
