"""Generates data/splits/ConvMixerEmbeddings/CIFAR10_schedulelen_cycle/split_{train,test}_{0..19}.pt:
a 20-slot, 2-classes-per-task split built from the already-cached CIFAR10 ConvMixer embeddings
(data/ConvMixerEmbeddings/CIFAR10/all_data_{train,test}.pt -- no new data needed).

Purpose: test whether a single fixed hyperparameter (SDMLP's GABA s, NGA's commitment_c0, both
at their shared default 500,000) stays calibrated as the number of tasks grows from 5 to 20,
holding per-task length fixed (1000 epochs/task). Each task has 2 classes, matching every other
experiment in this fork (nga4c_nobreadth_k10 etc.) -- a single-class task was tried first and
rejected: with only one label per batch, cross-entropy degenerates to "push this class up, push
every other down" with no within-task discrimination at all, unlike the standard 2-class task
where both classes are present in every batch and must actually be told apart.

CIFAR10 only has 10 classes -> C(10,2)=45 possible unordered pairs, so 20 tasks needs only 20 of
them: slots 0-4 are the exact standard split (classes {0,1},{2,3},...,{8,9}, matching every other
experiment's convention), slots 5-19 are 15 further pairs (fixed seed), chosen so NO pair repeats
across all 20 slots -- every task is a genuinely distinct 2-class discrimination problem, no exact
task is ever retrained. Individual classes still necessarily recur across different pairs (10
classes, 20 slots) -- that part of the schedule-length-vs-content-novelty confound discussed
earlier remains, but the within-task discrimination structure itself is never degenerate.

The 4 task-count configs (n_tasks=5/10/15/20) are literal PREFIXES of this one 20-slot sequence,
so e.g. task 0 is identical data across every n_tasks setting -- a clean nested design.

  .venv/bin/python scripts/make_schedulelen_splits.py
"""
import itertools
import os
import random

import torch

SRC_DIR = "data/ConvMixerEmbeddings/CIFAR10"
OUT_DIR = "data/splits/ConvMixerEmbeddings/CIFAR10_schedulelen_cycle"

standard_pairs = [(2 * i, 2 * i + 1) for i in range(5)]  # (0,1),(2,3),(4,5),(6,7),(8,9)
all_pairs = list(itertools.combinations(range(10), 2))  # 45 unordered pairs
remaining_pairs = [p for p in all_pairs if p not in standard_pairs]

random.seed(2026)
random.shuffle(remaining_pairs)
extra_pairs = remaining_pairs[:15]

task_order = standard_pairs + extra_pairs
assert len(task_order) == 20 and len(set(task_order)) == 20, "pair collision in task_order"
print("20-slot task order (class pair per slot):", task_order)

from collections import Counter
coverage = Counter(c for pair in task_order for c in pair)
print("per-class slot coverage:", dict(sorted(coverage.items())))

os.makedirs(OUT_DIR, exist_ok=True)

for split_name in ["train", "test"]:
    data, labels = torch.load(f"{SRC_DIR}/all_data_{split_name}.pt")
    for slot, (l1, l2) in enumerate(task_order):
        mask = (labels == l1) | (labels == l2)
        matched_data, matched_labels = data[mask], labels[mask]
        print(f"slot {slot:2d} (classes {l1},{l2}) {split_name}: {matched_data.shape[0]} examples")
        torch.save((matched_data, matched_labels), f"{OUT_DIR}/split_{split_name}_{slot}.pt")

print(f"wrote 40 files to {OUT_DIR}")
