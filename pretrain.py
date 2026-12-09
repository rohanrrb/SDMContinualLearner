"""
Pretrain SDMLP on ImageNet32 ConvMixer embeddings, as in
exp_commands/pretrain_on_ImgNet32_embeddings.py (entry test_name="SDM": 1K neurons, k=10,
GABA_SWITCH_ACT_BIN, SGDM lr=0.03, batch 128, 300 epochs, s=500,000).

Saves a Lightning-format checkpoint (includes hyper_parameters and the GABA
neuron_activation_counters via BaseModel.on_save_checkpoint) that
run_logged.py --load_path consumes, exactly like the repo's load_path flow.

  .venv/bin/python pretrain.py --seed 0 --out pretrained/SDM_1K_k10_ImageNet32_s0.ckpt
"""
import argparse
import json
import os
import time

import pytorch_lightning as pl
import torch

from py_scripts.combine_params import get_params_net_dataloader
from py_scripts.dataset_params import DataSet
from py_scripts.model_params import ModelStyles

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--nneurons", type=int, default=1000)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--out", required=True)
ap.add_argument("--limit_batches", type=float, default=1.0, help="for quick pipeline tests only")
ap.add_argument("--save_every", type=int, default=10, help="also keep a rolling checkpoint every n epochs")
ap.add_argument("--data_subdir", default=None,
                help="use data/ConvMixerEmbeddings/<subdir>/ instead of ImageNet32/ (held-out-class experiments)")
args = ap.parse_args()

if args.data_subdir:
    # assign_dataset_params reads this module-level dict at call time
    import py_scripts.dataset_params as _dp
    _dp.cached_convmixer_imagenet32_imagenet32_wtransforms_settings["dataset_path_suffix"] = \
        f"ConvMixerEmbeddings/{args.data_subdir}/all_data_"

extras = dict(
    num_workers=0,
    epochs_to_train_for=args.epochs,
    num_binary_activations_for_gaba_switch=500000,
    classification=True,
    adversarial_attacks=False,
    epochs_per_dataset=500,
    validation_neuron_logger=True,
    log_metrics=True,
    log_receptive_fields=False,
    k_approach="GABA_SWITCH_ACT_BIN",
    nneurons=[args.nneurons],
    k_min=args.k,
)

pl.seed_everything(args.seed, workers=True)
params, model, dm = get_params_net_dataloader(ModelStyles.SDM, DataSet.Cached_ConvMixer_ImageNet32, verbose=False, **extras)
params.logger = None
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)


class Progress(pl.Callback):
    def __init__(self):
        self.t0 = time.perf_counter()

    def on_validation_epoch_end(self, trainer, m):
        pass

    def on_train_epoch_end(self, trainer, m, *a):
        ep = trainer.current_epoch
        gr = torch.clamp(-1 + 2 / m.sdm_module.top_k.linear_coef_threshold * m.sdm_module.top_k.neuron_activation_counters, -1, 1)
        print(json.dumps(dict(epoch=ep, elapsed_s=round(time.perf_counter() - self.t0, 1),
                              # callbacks run before BaseModel.on_train_epoch_end normalizes these sums
                              train_loss=float(m.train_loggers["train/loss"]) / len(trainer.datamodule.train_data),
                              train_acc=float(m.train_loggers["train/accuracy"]) / len(trainer.datamodule.train_data),
                              frac_gaba_switched=float((gr >= 1).float().mean()))), flush=True)
        if (ep + 1) % args.save_every == 0:
            trainer.save_checkpoint(args.out + ".partial")


trainer = pl.Trainer(
    logger=False, max_epochs=params.epochs_to_train_for, check_val_every_n_epoch=1,
    num_sanity_val_steps=0, enable_progress_bar=False,
    gpus=[0] if torch.cuda.is_available() else None, callbacks=[Progress()],
    checkpoint_callback=False, deterministic=True,
    limit_train_batches=args.limit_batches, limit_val_batches=args.limit_batches,
)
trainer.fit(model, dm)
trainer.save_checkpoint(args.out)
print("SAVED", args.out, flush=True)
