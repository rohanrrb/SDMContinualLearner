# Auxiliary loss hyperparameter sensitivity

**Progress.** 16/16 nondefault settings complete. Four ordinal AUX results are reused for the two original settings and the GABA and fixed Top-K references.

## Protocol

AUX-E3 uses per-batch hard-selection frequencies. AUX-E4a uses cumulative top-k selections through the current batch. Both apply softmax over pre-inhibition address scores and train with fixed subtractive Top-K from the first update. GABA is enabled only for the reused AUX-E1 reference (s = 500,000).

Each run uses 1,000 neurons, k=1, the ordinal class ordering, seed 0, and frozen 256-dimensional ConvMixer CIFAR-10 embeddings. SGD uses learning rate 0.05, zero momentum, batch size 128, gradient norm clipping at 1.0, nonnegative weights, and L2-normalized inputs and addresses. Five consecutive two-class tasks run for 200 epochs each (79,000 updates). Epoch validation uses the ten-class head and a read-only forward.

The lambda study holds τ=1.0 and uses λ∈{0.01, 0.1, 0.5, 1.0, 2.0}. The temperature study holds λ=0.01 and uses τ∈{1.0, 0.5, 0.1, 0.05, 0.01}. The common default appears once per method.

The lightweight runs retain per-epoch all-class and task-wise accuracy, forgetting, sampled gradients, one final checkpoint, and final test-set overlap. The table averages the ten off-diagonal task pairs. Forgetting uses the highest validation accuracy reached since each earlier task was introduced. Gradient ratios are medians from one batch sampled at task epochs 1, 2, 25, 50, and every 25 thereafter.

## Results

| Method | Lambda | Temperature | Final accuracy | Mean forgetting | Checkpoint Jaccard | Checkpoint weighted overlap | Median gradient ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AUX-E1 (reused) | 0 | — | 0.7368 | 0.1540 | 0.3550 | 0.1946 | — |
| AUX-E2 (reused) | 0 | — | 0.3278 | 0.4782 | 0.0924 | 0.4457 | — |
| AUX-E3 (reused) | 0.01 | 1 | 0.3308 | 0.4902 | 0.0957 | 0.4439 | 0.419% |
| AUX-E3 | 0.1 | 1 | 0.3187 | 0.4819 | 0.1357 | 0.4496 | 42.875% |
| AUX-E3 | 0.5 | 1 | 0.1418 | 0.0221 | 0.5336 | 0.4684 | 3289.548% |
| AUX-E3 | 1 | 1 | 0.1344 | 0.0259 | 0.5338 | 0.4698 | 6650.382% |
| AUX-E3 | 2 | 1 | 0.1275 | 0.0299 | 0.5381 | 0.4752 | 13356.954% |
| AUX-E3 | 0.01 | 0.5 | 0.3325 | 0.4902 | 0.1021 | 0.4340 | 1.205% |
| AUX-E3 | 0.01 | 0.1 | 0.2099 | 0.1253 | 0.5430 | 0.4265 | 530.841% |
| AUX-E3 | 0.01 | 0.05 | 0.1504 | 0.0289 | 0.5454 | 0.4643 | 1482.470% |
| AUX-E3 | 0.01 | 0.01 | 0.1050 | 0.0166 | 0.5794 | 0.4876 | 18386.874% |
| AUX-E4a (reused) | 0.01 | 1 | 0.3076 | 0.4925 | 0.1131 | 0.4907 | 0.157% |
| AUX-E4a | 0.1 | 1 | 0.3010 | 0.4958 | 0.1719 | 0.4504 | 1.375% |
| AUX-E4a | 0.5 | 1 | 0.2711 | 0.4574 | 0.2330 | 0.3130 | 6.319% |
| AUX-E4a | 1 | 1 | 0.2547 | 0.3674 | 0.2994 | 0.2937 | 12.817% |
| AUX-E4a | 2 | 1 | 0.1759 | 0.1011 | 0.4055 | 0.4717 | 453.345% |
| AUX-E4a | 0.01 | 0.5 | 0.3034 | 0.5000 | 0.1297 | 0.4946 | 0.380% |
| AUX-E4a | 0.01 | 0.1 | 0.3945 | 0.5079 | 0.2243 | 0.2747 | 7.489% |
| AUX-E4a | 0.01 | 0.05 | 0.4362 | 0.4029 | 0.3554 | 0.2147 | 69.693% |
| AUX-E4a | 0.01 | 0.01 | 0.4546 | 0.3449 | 0.2840 | 0.3024 | 547.013% |

[Machine-readable results](runs/aux_loss_sensitivity/summary.csv)

## Analysis

- **AUX-E3, lambda.** Best observed value 0.01 gave 0.331 accuracy (+0.0 percentage points versus the original setting) and 0.490 forgetting. Median gradient ratios across the tested settings ranged from 0.42% to 13356.95%.
- **AUX-E3, temperature.** Best observed value 0.5 gave 0.333 accuracy (+0.2 percentage points versus the original setting) and 0.490 forgetting. Median gradient ratios across the tested settings ranged from 0.42% to 18386.87%.
- **AUX-E4a, lambda.** Best observed value 0.01 gave 0.308 accuracy (+0.0 percentage points versus the original setting) and 0.493 forgetting. Median gradient ratios across the tested settings ranged from 0.16% to 453.35%.
- **AUX-E4a, temperature.** Best observed value 0.01 gave 0.455 accuracy (+14.7 percentage points versus the original setting) and 0.345 forgetting. Median gradient ratios across the tested settings ranged from 0.16% to 547.01%.

At τ=0.01, final accuracy was 0.455 with cumulative usage and 0.105 with batch-wise usage. The cumulative run improved final forgetting by 0.148 versus its default, while its own-task accuracy at the end of task 1 fell from 0.983 to 0.184. The cold batch-wise run's mean accuracy on each task at the end of learning it was 0.111. Its small forgetting value coincided with weak task acquisition.


The best observed auxiliary setting reached 0.455 accuracy versus 0.328 for fixed Top-K and 0.737 for GABA. These values describe one class ordering and one seed. The same validation data were used to compare settings, so the best observed result is exploratory.

## Figures

- [Validation accuracy throughout training](runs/aux_loss_sensitivity/plots/validation_accuracy.png)
- [Final validation accuracy versus lambda](runs/aux_loss_sensitivity/plots/accuracy_vs_lambda.png)
- [Final validation accuracy versus temperature](runs/aux_loss_sensitivity/plots/accuracy_vs_temperature.png)
- [Mean forgetting versus lambda and temperature](runs/aux_loss_sensitivity/plots/forgetting_sensitivity.png)
- [Final checkpoint weighted overlap matrices](runs/aux_loss_sensitivity/plots/checkpoint_weighted_overlap.png)

## Exact execution commands

Run the complete study from the checkout root with:

```sh
.aux-venv/bin/python -m aux_loss.sensitivity --workers 6
```

The individual commands and their saved run directories follow.

- [AUX-E1](runs/aux_loss/nopre/AUX-E1/k1/ordinal/seed0/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E1 --stage nopre --k 1 --split ordinal --seed 0 --output runs/aux_loss/nopre/AUX-E1/k1/ordinal/seed0`
- [AUX-E2](runs/aux_loss/nopre/AUX-E2/k1/ordinal/seed0/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E2 --stage nopre --k 1 --split ordinal --seed 0 --output runs/aux_loss/nopre/AUX-E2/k1/ordinal/seed0`
- [AUX-E3 · λ=0.01 · τ=1](runs/aux_loss/nopre/AUX-E3/k1/ordinal/seed0/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E3 --stage nopre --k 1 --split ordinal --seed 0 --output runs/aux_loss/nopre/AUX-E3/k1/ordinal/seed0`
- [AUX-E3 · λ=0.1 · τ=1](runs/aux_loss_sensitivity/AUX-E3/lambda_0.1_tau_1/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E3 --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.1 --temperature 1.0 --output runs/aux_loss_sensitivity/AUX-E3/lambda_0.1_tau_1`
- [AUX-E3 · λ=0.5 · τ=1](runs/aux_loss_sensitivity/AUX-E3/lambda_0.5_tau_1/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E3 --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.5 --temperature 1.0 --output runs/aux_loss_sensitivity/AUX-E3/lambda_0.5_tau_1`
- [AUX-E3 · λ=1 · τ=1](runs/aux_loss_sensitivity/AUX-E3/lambda_1_tau_1/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E3 --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 1.0 --temperature 1.0 --output runs/aux_loss_sensitivity/AUX-E3/lambda_1_tau_1`
- [AUX-E3 · λ=2 · τ=1](runs/aux_loss_sensitivity/AUX-E3/lambda_2_tau_1/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E3 --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 2.0 --temperature 1.0 --output runs/aux_loss_sensitivity/AUX-E3/lambda_2_tau_1`
- [AUX-E3 · λ=0.01 · τ=0.5](runs/aux_loss_sensitivity/AUX-E3/lambda_0.01_tau_0.5/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E3 --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.01 --temperature 0.5 --output runs/aux_loss_sensitivity/AUX-E3/lambda_0.01_tau_0.5`
- [AUX-E3 · λ=0.01 · τ=0.1](runs/aux_loss_sensitivity/AUX-E3/lambda_0.01_tau_0.1/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E3 --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.01 --temperature 0.1 --output runs/aux_loss_sensitivity/AUX-E3/lambda_0.01_tau_0.1`
- [AUX-E3 · λ=0.01 · τ=0.05](runs/aux_loss_sensitivity/AUX-E3/lambda_0.01_tau_0.05/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E3 --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.01 --temperature 0.05 --output runs/aux_loss_sensitivity/AUX-E3/lambda_0.01_tau_0.05`
- [AUX-E3 · λ=0.01 · τ=0.01](runs/aux_loss_sensitivity/AUX-E3/lambda_0.01_tau_0.01/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E3 --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.01 --temperature 0.01 --output runs/aux_loss_sensitivity/AUX-E3/lambda_0.01_tau_0.01`
- [AUX-E4a · λ=0.01 · τ=1](runs/aux_loss/nopre/AUX-E4a/k1/ordinal/seed0/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E4a --stage nopre --k 1 --split ordinal --seed 0 --output runs/aux_loss/nopre/AUX-E4a/k1/ordinal/seed0`
- [AUX-E4a · λ=0.1 · τ=1](runs/aux_loss_sensitivity/AUX-E4a/lambda_0.1_tau_1/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E4a --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.1 --temperature 1.0 --output runs/aux_loss_sensitivity/AUX-E4a/lambda_0.1_tau_1`
- [AUX-E4a · λ=0.5 · τ=1](runs/aux_loss_sensitivity/AUX-E4a/lambda_0.5_tau_1/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E4a --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.5 --temperature 1.0 --output runs/aux_loss_sensitivity/AUX-E4a/lambda_0.5_tau_1`
- [AUX-E4a · λ=1 · τ=1](runs/aux_loss_sensitivity/AUX-E4a/lambda_1_tau_1/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E4a --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 1.0 --temperature 1.0 --output runs/aux_loss_sensitivity/AUX-E4a/lambda_1_tau_1`
- [AUX-E4a · λ=2 · τ=1](runs/aux_loss_sensitivity/AUX-E4a/lambda_2_tau_1/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E4a --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 2.0 --temperature 1.0 --output runs/aux_loss_sensitivity/AUX-E4a/lambda_2_tau_1`
- [AUX-E4a · λ=0.01 · τ=0.5](runs/aux_loss_sensitivity/AUX-E4a/lambda_0.01_tau_0.5/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E4a --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.01 --temperature 0.5 --output runs/aux_loss_sensitivity/AUX-E4a/lambda_0.01_tau_0.5`
- [AUX-E4a · λ=0.01 · τ=0.1](runs/aux_loss_sensitivity/AUX-E4a/lambda_0.01_tau_0.1/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E4a --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.01 --temperature 0.1 --output runs/aux_loss_sensitivity/AUX-E4a/lambda_0.01_tau_0.1`
- [AUX-E4a · λ=0.01 · τ=0.05](runs/aux_loss_sensitivity/AUX-E4a/lambda_0.01_tau_0.05/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E4a --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.01 --temperature 0.05 --output runs/aux_loss_sensitivity/AUX-E4a/lambda_0.01_tau_0.05`
- [AUX-E4a · λ=0.01 · τ=0.01](runs/aux_loss_sensitivity/AUX-E4a/lambda_0.01_tau_0.01/config.json)
  `/Users/gursp/Desktop/SDMContinualLearner/.aux-venv/bin/python -m aux_loss.run AUX-E4a --k 1 --split ordinal --seed 0 --stage nopre --epochs 200 --tasks 5 --lightweight --coefficient 0.01 --temperature 0.01 --output runs/aux_loss_sensitivity/AUX-E4a/lambda_0.01_tau_0.01`
