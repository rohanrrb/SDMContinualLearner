# Insights: better notions of sparsity for continual learning (2026-12-07)

Based on the overnight runs (`results.md`, `analysis/e3_diagnostics.md`) and on reading the SDMLP paper
(Bricken et al., ICLR 2023), Kanerva's SDM (1993), "Attention approximates SDM" (Bricken & Pehlevan,
2021), "Emergence of sparse representations from noise" (Bricken et al., ICML 2023) and FlyModel
(Shen, Dasgupta & Navlakha, 2021). All results: 1k neurons, Split CIFAR-10, seed 0, mean over 5
splits. No-pretrain row, s = 500k.

## The numbers behind the claims

| No-pretrain | k=10 | k=1 |
|---|---|---|
| SDMLP | 0.545 | 0.706 |
| SDMLP, paper's s = 5M (switch much later) | 0.294 | 0.560 |
| + maturation threshold (used neurons get harder to activate) | 0.584 (5/5 splits better) | 0.708 |
| + neurogenesis (neurons added in cohorts over training) | **0.594** (5/5 better) | not run |
| + homeostatic threshold (equalize each neuron's firing rate) | 0.421 (0/5 better) | not run |
| + fly-style output learning (only the target class is updated) | 0.497 (1/5 better) | not run |
| read with 10 × k after training (no retraining) | 0.578 | 0.730 |
| maturation, read with 10 × k | 0.617 | **0.748** |

For reference, Pretrain k=10 = 0.621 and Pretrain k=1 = 0.698 (paper 0.70). No-pretrain k=1 at s = 500k (0.706) beats it, and is at the
paper's *pre-trained* k=1 number (0.70, Table 5).

## 1. When sparsity starts matters more than how sparse it is

Changing only the switch point s moves No-pretrain accuracy by 0.15–0.25: more than any method we
tried and more than k. The paper attributes poor no-pretrain 1k results to "lack[ing] sufficient
capacity" (App. E.2). Our data says the cause is the dense phase:

- While the network is dense, every neuron is pulled toward the first task. After task 1, 76–90%
  of neurons sit nearest one of task 1's two classes (chance 20%). With pre-training it is 20%.
- The longer the dense phase, the worse the collapse (0.84 → 0.94 at s = 5M) and the worse
  accuracy. The paper says s = 5M switches at epoch ~50; in our 1k runs the network is not
  effectively sparse until ~1,350 (k=10) or ~2,300 epochs (k=1).

**Notion: placement sparsity.** The GABA switch serves to place neurons on the data manifold
before they become selective (paper §3, App. B.2). A global, count-based switch does this badly
in continual learning: it places everything on the data available at the time, i.e. task 1.
Sparsity should start early, and neurons should be placed when the data they will code for
arrives.

## 2. Add neurons over time instead of waking them all at once

Neurogenesis is the best method (+0.049, 5/5 splits). It starts with 400 neurons and adds 50
every 700 epochs. It is the only method that undoes the collapse (neurons nearest task 1:
0.90 → 0.51), and it keeps old-class coverage at the pre-trained level (0.70 vs 0.64 for SDMLP).

**Neuro motivation.** This is closer to the biology that inspired the GABA switch than the
switch itself. The switch comes from Gozel & Gerstner's model of *adult neurogenesis*, where
new dentate-gyrus neurons are born throughout life, pass through a GABA-excited stage, and are
then recruited for what is new. SDMLP gives every neuron its immature stage at once, at
the start of training. Neurogenesis spreads the immature stage over time.

**Notion: cohort sparsity.** Sparsity in time as well as in activity: at each point in training
only some neurons exist or are plastic, and each cohort codes for the data present while it
was young.

## 3. Unused neurons are a reserve, not waste

The homeostatic threshold equalizes how often each neuron fires (lifetime sparsity in the
noise paper's sense). It cut idle neurons from 29 to 1 and was the worst method (0.421, worse on
all splits). k=1 leaves 135 neurons idle and is the best setting. The noise paper calls
dead-neuron sparsity "misleading", the equivalent of a smaller dense network. That holds for
one task. In continual learning, neurons not used by old tasks are what new tasks can use
without overwriting.

**Notion: the target is low overlap between tasks, not uniform firing.** Lifetime and
population sparsity are both per-input or per-neuron statistics. What predicts forgetting here is
overlap between the sets of neurons each task uses, and how well each old class stays covered.
Old-class coverage is lowest in the two worst runs (homeostatic 0.50, s = 5M 0.54) and highest
for neurogenesis (0.70). It is not a strict ranking: fly-style output has the highest coverage
(0.75) but fails in the readout (§6), and maturation helps without raising coverage (§4).

## 4. Experienced neurons should be harder to recruit

The maturation threshold (+0.039 at k=10, 5/5 splits) raises a neuron's threshold the more it
has been used after its switch. It does not keep old neurons close to old inputs: coverage is
lower than SDMLP's. Instead it keeps them from firing for new inputs, so new tasks are routed
to less-used neurons and the old neurons' readout survives. At k=1 it changes nothing
(+0.002): with one winner per input there is little shared use left to prevent.

**Neuro motivation.** Young neurons have lower thresholds than mature ones (adult-born granule
cells are hyperexcitable for a few weeks), and synapses that have taken part in memories are
consolidated. A per-neuron threshold set by its own history is a local, biologically plausible
version of what EWC and SI do with weights.

## 5. Write sparsely, read less sparsely

Reading a trained network with more winners than it was trained with improves accuracy in 10 of
11 configurations: +0.02–0.04 for the good models, +0.125 for the collapsed s = 5M one. Maturation
k=1 read at k=10 gives 0.748, the best No-pretrain number of the night.

This is what Kanerva predicts. The optimal activation probability (2MT)^(-1/3) holds for
exact retrieval addresses; with noisy addresses "p should be somewhat larger". A test image is a
noisy version of the training images of its class, so reading should activate more locations
than writing did. It also matches attention-as-SDM: a softmax read touches many locations.

**Notion: separate write sparsity and read sparsity.** Keep plasticity very sparse (k=1 is best
for writing); let retrieval be broader. Caveat: the 10× rule was picked after seeing a sweep on
test data. It needs to be chosen on held-out training data before it counts as a method.

## 6. Output-layer learning needs a bounded, decaying rule

Fly-style output learning (only the target class's weights change) protected old tasks (task 1
stays ~0.88) but learned the newest task only to 0.39–0.57. The original FlyModel keeps its
output weights in [0, 1] with a small decay term (α). We kept SGD with softmax, where old
classes' weights grow unbounded and new classes cannot overtake them. A faithful version needs
the bound and the decay. The read-k result (§5) also points at the readout: when more neurons are
read, the readout recovers old classes that the top-k units alone had lost.

## What to try next (each on the evaluation grid)

1. **Neurogenesis + maturation, k=1.** The two methods that helped act on different neurons
   (newborn vs experienced) and should combine. k=1 is the strongest base.
2. **Novelty-gated neurogenesis.** Birth a neuron when an input's best match is below a
   threshold, instead of on a fixed schedule (the DSDM idea). This needs no task boundaries and
   matches "place neurons when their data arrives".
3. **k_read > k_write as a method.** Choose k_read on held-out training data.
4. **Activation-amount switch** (paper App. B.2's own suggestion). Counters that count only
   post-inhibition activity leave 6–26% of neurons partially switched forever.
5. **Faithful FlyModel output rule** (bounded weights + decay) on top of SDMLP's first layer.

## Caveats

- One seed. Splits are paired: maturation and neurogenesis beat SDMLP on all 5 splits and
  homeostasis lost on all 5, but fly-style output was mixed (1/5 better). Differences under
  ~0.03 should not be trusted.
- E4 hyperparameters (maturation β, U; homeostatic η, clip; neurogenesis 400 + 50 / 700 epochs)
  were set before running and not tuned. Homeostasis in particular might work with a much
  smaller rate; the result says equal usage is harmful at this strength, not at every strength.
- Everything is No-pretrain at s = 500k. Whether s = 500k or the paper's 5M should be the grid's
  setting is still open.
