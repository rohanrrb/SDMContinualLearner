"""Builds a tuning-only variant of every existing split (ordinal + 4 random seeds) by carving a
deterministic held-out set out of each task's TRAINING images -- this script never opens any
split_test_*.pt file, so the real CIFAR10 test set cannot leak into the tuning proxy by
construction. Mirrors the collaborator fork's E6 convention: 500 held-out images per class per
task (-> 1,000 held-out / 9,000 remaining-train per task, out of 5,000/class), seed 2026.

Writes, per split S in {CIFAR10, CIFAR10_RandSeed_{3,15,27,97}}:
  data/splits/ConvMixerEmbeddings/<S>_tune/split_{train,test}_{0..4}.pt
      -- use via run_logged.py --split_subdir <S>_tune
         (its "test" files are held-out TRAINING images, not the real test set)
  data/ConvMixerEmbeddings/<S>_tune/all_data_tune.pt
      -- the 5 tasks' held-out pools concatenated (every class once, 500/class) --
         use via run_logged.py --all_test_path data/ConvMixerEmbeddings/<S>_tune/all_data_tune.pt
         to keep the diagnostic probe set test-free too.

  .venv/bin/python scripts/make_tune_splits.py
"""
import os

import torch

SPLITS = ["CIFAR10", "CIFAR10_RandSeed_3", "CIFAR10_RandSeed_15", "CIFAR10_RandSeed_27", "CIFAR10_RandSeed_97"]
HOLDOUT_PER_CLASS = 500
SEED = 2026
SPLIT_ROOT = "data/splits/ConvMixerEmbeddings"
PROBE_ROOT = "data/ConvMixerEmbeddings"

for split in SPLITS:
    src = os.path.join(SPLIT_ROOT, split)
    dst = os.path.join(SPLIT_ROOT, f"{split}_tune")
    os.makedirs(dst, exist_ok=True)
    g = torch.Generator().manual_seed(SEED)
    held_x_all, held_y_all = [], []
    for t in range(5):
        d, l = torch.load(os.path.join(src, f"split_train_{t}.pt"))
        held_idx, keep_idx = [], []
        for c in sorted(l.unique().tolist()):
            idx = (l == c).nonzero(as_tuple=True)[0]
            perm = idx[torch.randperm(idx.numel(), generator=g)]
            held_idx.append(perm[:HOLDOUT_PER_CLASS])
            keep_idx.append(perm[HOLDOUT_PER_CLASS:])
        held_idx = torch.cat(held_idx)
        keep_idx = torch.cat(keep_idx)
        torch.save((d[keep_idx], l[keep_idx]), os.path.join(dst, f"split_train_{t}.pt"))
        torch.save((d[held_idx], l[held_idx]), os.path.join(dst, f"split_test_{t}.pt"))
        held_x_all.append(d[held_idx])
        held_y_all.append(l[held_idx])

    probe_dst = os.path.join(PROBE_ROOT, f"{split}_tune")
    os.makedirs(probe_dst, exist_ok=True)
    torch.save((torch.cat(held_x_all), torch.cat(held_y_all)), os.path.join(probe_dst, "all_data_tune.pt"))
    print(f"{split}: wrote {dst} (5 tasks, {HOLDOUT_PER_CLASS}/class held out) "
          f"and {probe_dst}/all_data_tune.pt ({sum(x.shape[0] for x in held_x_all)} total)")
