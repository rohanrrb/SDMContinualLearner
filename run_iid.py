"""
E3 capacity control: train the same from-scratch SDMLP as the no-pretrain CL runs (run_logged.py
without --load_path), but jointly on all 10 CIFAR-10 classes (ConvMixer embeddings, no task split).
Default step budget matches CL: 2,000 epochs x 50k samples = 5 tasks x 2,000 epochs x 10k samples.

Writes runs/<run_id>/iid_metrics.jsonl, one line per epoch:
  val_acc, train_acc, frac_gaba_switched, dead_train (neurons with zero wins during the epoch's
  training batches), dead_test (zero wins on the test set), n_active_mean (train),
plus state dicts at the GABA switch (first epoch with max active per train input <= k) and at the end.

  OMP_NUM_THREADS=1 .venv/bin/python run_iid.py --k 10 --run_id e3_iid_k10_s0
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
ap.add_argument("--epochs", type=int, default=2000)
ap.add_argument("--nneurons", type=int, default=1000)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--gaba_T", type=int, default=5_000_000)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--run_id", required=True)
ap.add_argument("--no_val", action="store_true",
                help="no validation pass (it runs the test set through the training forward, which increments the GABA counters); accuracy comes from a read-only evaluation instead (--eval_every)")
ap.add_argument("--eval_every", type=int, default=50, help="with --no_val: read-only test evaluation every N epochs")
args = ap.parse_args()

extras = dict(
    num_workers=0,
    epochs_to_train_for=args.epochs,
    epochs_per_dataset=args.epochs,
    classification=True,
    adversarial_attacks=False,
    validation_neuron_logger=True,
    log_metrics=True,
    log_receptive_fields=False,
    opt="SGD",
    lr=args.lr,
    nneurons=[args.nneurons],
    k_min=args.k,
    k_approach="GABA_SWITCH_ACT_BIN",
    num_binary_activations_for_gaba_switch=args.gaba_T,
    alex_net_freeze_layer_swap=False,
)
pl.seed_everything(args.seed, workers=True)
params, model, dm = get_params_net_dataloader(ModelStyles.SDM, DataSet.Cached_ConvMixer_CIFAR10, verbose=False, **extras)
params.logger = None
run_dir = os.path.join("runs", args.run_id)
os.makedirs(run_dir, exist_ok=True)
json.dump(dict(vars(args), dataset="Cached_ConvMixer_CIFAR10 (all 10 classes, joint)",
               k_approach="GABA_SWITCH_ACT_BIN", opt="SGD", batch_size=params.batch_size,
               gradient_clip=getattr(params, "gradient_clip", None), torch=torch.__version__, pl=pl.__version__),
          open(os.path.join(run_dir, "config.json"), "w"), indent=1)


from sdm_logging.callback import readonly_forward  # noqa: E402  (read-only: does not touch the GABA counters)
TEST_X, TEST_Y = torch.load("data/ConvMixerEmbeddings/CIFAR10/all_data_test.pt")
TEST_X, TEST_Y = TEST_X.float(), torch.as_tensor(TEST_Y).long()


class IIDLog(pl.Callback):
    def __init__(self):
        self.t0 = time.perf_counter()
        self.f = open(os.path.join(run_dir, "iid_metrics.jsonl"), "w")
        self.switched = None
        self.max_active = 0
        self.active_sum = 0.0
        self.n_seen = 0

    def on_train_epoch_start(self, trainer, m):
        self.c0 = m.sdm_module.top_k.neuron_activation_counters.clone()
        self.max_active, self.active_sum, self.n_seen = 0, 0.0, 0

    def on_train_batch_end(self, trainer, m, outputs, batch, batch_idx, *a):
        # the counter increment of this batch = per-neuron wins; per-input actives need the forward, so
        # recompute cheaply from the counters is impossible -> track via the counters' batch delta sum
        c = m.sdm_module.top_k.neuron_activation_counters
        if not hasattr(self, "_prev"):
            self._prev = self.c0
        if batch_idx == 0:
            self._prev = self.c0
        d = float((c - self._prev).sum())
        self._prev = c.clone()
        n = len(batch[0])
        self.active_sum += d
        self.n_seen += n

    def on_train_epoch_end(self, trainer, m, *a):
        ep = trainer.current_epoch
        if not args.no_val or not (ep == 0 or (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs):
            return
        with torch.no_grad():
            _, post, logits = readonly_forward(m, TEST_X)
        tk = m.sdm_module.top_k
        gr = torch.clamp(-1 + 2 / tk.linear_coef_threshold * tk.neuron_activation_counters, -1, 1)
        n_act = (post > 0).sum(1).float()
        rec = dict(type="eval", epoch=ep, elapsed_s=round(time.perf_counter() - self.t0, 1),
                   test_acc=float((logits.argmax(1) == TEST_Y).float().mean()),
                   frac_gaba_switched=float((gr >= 1).float().mean()), gaba_response_mean=float(gr.mean()),
                   dead_test=int(((post > 0).sum(0) == 0).sum()), n_active_mean_test=float(n_act.mean()),
                   n_active_max_test=int(n_act.max()))
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()

    def on_validation_epoch_start(self, trainer, m):
        if trainer.sanity_checking:
            return
        self.c_train = m.sdm_module.top_k.neuron_activation_counters.clone()

    def on_validation_epoch_end(self, trainer, m):
        if trainer.sanity_checking:
            return
        ep = trainer.current_epoch
        tk = m.sdm_module.top_k
        gr = torch.clamp(-1 + 2 / tk.linear_coef_threshold * tk.neuron_activation_counters, -1, 1)
        wins_train = (self.c_train - self.c0)[0]
        post = m.post_activation_storage  # test-set post-activations (callbacks run before the module hook)
        wins_test = (post > 0).sum(0)
        n_active_test = (post > 0).sum(1).float()
        va = m.val_loggers["val/accuracy"]
        rec = dict(epoch=ep, elapsed_s=round(time.perf_counter() - self.t0, 1),
                   val_acc=float(va[0] / va[1]),
                   train_acc=float(m.train_loggers["train/accuracy"]) / len(trainer.datamodule.train_data),
                   frac_gaba_switched=float((gr >= 1).float().mean()),
                   gaba_response_mean=float(gr.mean()),
                   dead_train=int((wins_train == 0).sum()),
                   dead_test=int((wins_test == 0).sum()),
                   n_active_mean_train=self.active_sum / max(self.n_seen, 1),
                   n_active_mean_test=float(n_active_test.mean()),
                   n_active_max_test=int(n_active_test.max()))
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()
        if self.switched is None and rec["n_active_max_test"] <= args.k and rec["frac_gaba_switched"] > 0:
            self.switched = ep
            torch.save(m.state_dict(), os.path.join(run_dir, "state_gaba_switch.pt"))
            self.f.write(json.dumps(dict(type="milestone", name="gaba_switch", epoch=ep)) + "\n")
        if (ep + 1) % 250 == 0:
            torch.save(m.state_dict(), os.path.join(run_dir, f"state_ep{ep + 1}.pt"))


trainer = pl.Trainer(logger=False, max_epochs=args.epochs, check_val_every_n_epoch=1, num_sanity_val_steps=0,
                     limit_val_batches=0 if args.no_val else 1.0,
                     enable_progress_bar=False, gpus=None, callbacks=[IIDLog()], checkpoint_callback=False,
                     deterministic=True)
t0 = time.perf_counter()
trainer.fit(model, dm)
torch.save(model.state_dict(), os.path.join(run_dir, "state_final.pt"))
torch.save(model.sdm_module.top_k.neuron_activation_counters.clone(), os.path.join(run_dir, "counters_final.pt"))
print(f"WALL {time.perf_counter() - t0:.1f}s", flush=True)
