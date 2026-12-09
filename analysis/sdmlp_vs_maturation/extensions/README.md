# Neurogenesis and wider inference

The figures use the five archived Split CIFAR-10 orderings (ordinal, 3, 15, 27, and 97) and the no-pretraining runs. Error bars and shaded bands show sample standard deviation across task orderings at seed 0. Only the saved summaries were used.

## Neurogenesis at training k=10

The three methods use the 2,000-epoch-per-task protocol, frozen ConvMixer embeddings, and a GABA threshold of 500,000. Neurogenesis starts with 400 neurons and adds 50 every 700 epochs until it reaches 1,000. All 1,000 are present at the final checkpoint. There are no saved Neurogenesis runs at training k=1.

![Comparison of Neurogenesis, SDMLP and Maturation at k=10](neurogenesis_summary.png)

| Method | Final accuracy (%) | Forgetting (pp) | Final inference inactivity (%) | Inactive neurons | Effective utilization fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| SDMLP | 54.55 ± 5.97 | 52.69 ± 8.13 | 2.94 ± 2.36 | 29.40 ± 23.65 | 0.153 ± 0.015 |
| Maturation | 58.41 ± 5.22 | 47.49 ± 7.20 | 0.60 ± 0.60 | 6.00 ± 6.04 | 0.157 ± 0.028 |
| Neurogenesis | 59.42 ± 4.08 | 47.20 ± 6.17 | 4.86 ± 1.87 | 48.60 ± 18.68 | 0.325 ± 0.079 |

Compared with SDMLP, Neurogenesis gained 4.87 accuracy points and reduced forgetting by 5.49 points. Its final inference inactivity was higher (4.86% versus 2.94%), but its busiest 1% accounted for 17.2% of firing events, versus 33.9% for SDMLP.

The [original comparison report](../README.md) defines forgetting, final inference inactivity, and the histogram and rank-curve treatment of zero activation. The same definitions apply here.

- [Final accuracy](neurogenesis_final_accuracy.png)
- [Average forgetting](neurogenesis_average_forgetting.png)
- [Final inference inactivity](neurogenesis_final_inference_inactivity.png)
- [Lifetime activation distribution](neurogenesis_lifetime_activation_distribution.png)
- [Ranked neuron utilization](neurogenesis_ranked_neuron_utilization.png)

## Reading at 10 times the training k

The saved sweep evaluated the same final checkpoint at both inference settings. Each point is one split. The change column pairs the two reads of each checkpoint.

![Final accuracy using the original or wider read k](read_k_accuracy.png)

| Method | Training k | Accuracy at original read k (%) | Accuracy at 10× read k (%) | Paired change (pp) |
| --- | ---: | ---: | ---: | ---: |
| SDMLP | 1 | 70.63 ± 2.57 | 72.98 ± 2.73 | 2.35 ± 1.25 |
| Maturation | 1 | 70.83 ± 3.02 | 74.82 ± 2.31 | 3.99 ± 0.84 |
| SDMLP | 10 | 54.55 ± 5.97 | 57.78 ± 4.48 | 3.23 ± 3.20 |
| Maturation | 10 | 58.41 ± 5.22 | 61.67 ± 3.27 | 3.26 ± 2.26 |
| Neurogenesis | 10 | 59.42 ± 4.08 | 60.93 ± 3.40 | 1.51 ± 1.00 |

The sweep stores final accuracy by split. At the wider inference k, forgetting would require task-by-task accuracy at the earlier stored checkpoints, and inactivity and lifetime sparsity would require per-neuron activations on the final test set. Those measurements and the original continual-learning checkpoints are absent from this checkout.

[Archived utilization data](../../sparsity_dead.json) · [Archived read sweep](../../kanerva_readk.json) · [Launch settings](../../../scripts/e4_queue.txt)

Run `.aux-venv/bin/python -m analysis.sdmlp_vs_maturation.plot_extensions` from the repository root to regenerate the PNGs.
