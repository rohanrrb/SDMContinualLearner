"""Tuning splits: hold out 500 training images per class (fixed seed) from each task's training set.

  .venv/bin/python -I scripts/make_tune_splits.py

For each source ordering (ordinal = CIFAR10, seed 15 = CIFAR10_RandSeed_15) writes
data/splits/ConvMixerEmbeddings/<src>_tune/split_train_{t}.pt  (9,000 images: training)
data/splits/ConvMixerEmbeddings/<src>_tune/split_test_{t}.pt   (1,000 held-out training images: tuning score)
The real CIFAR-10 test set is never read. Run with --split_subdir <src>_tune.
"""
import os
import torch

ROOT = "data/splits/ConvMixerEmbeddings"
for src in ["CIFAR10", "CIFAR10_RandSeed_15"]:
    out = f"{ROOT}/{src}_tune"
    os.makedirs(out, exist_ok=True)
    g = torch.Generator().manual_seed(2026)
    for t in range(5):
        x, y = torch.load(f"{ROOT}/{src}/split_train_{t}.pt")
        hold = torch.zeros(len(y), dtype=torch.bool)
        for c in sorted(y.unique().tolist()):
            idx = (y == c).nonzero().flatten()
            hold[idx[torch.randperm(len(idx), generator=g)[:500]]] = True
        torch.save((x[~hold].clone(), y[~hold].clone()), f"{out}/split_train_{t}.pt")
        torch.save((x[hold].clone(), y[hold].clone()), f"{out}/split_test_{t}.pt")
        print(src, t, sorted(y.unique().tolist()), int((~hold).sum()), int(hold.sum()))
