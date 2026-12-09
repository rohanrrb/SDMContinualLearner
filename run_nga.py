"""Novelty-Gated Assemblies (NGA): drop-in replacement for SDMLP's top-k/GABA-switch, evaluated on
the same Split-CIFAR10 harness as everything else in EXPERIMENTS.md. See EXPERIMENTS.md's NGA
section for the algorithm, module list and the full preset table (NGA/config.py:PRESETS).

Mirrors run_variant.py's pattern: split our own args out of sys.argv, monkeypatch the upstream
model via NGA.layer.install(cfg), then hand the rest of argv to run_logged.py unchanged.

  .venv/bin/python run_nga.py --preset NGA-4 --seed 0 --k 10 --gaba_T 500000 --run_id nga4_full_k10
  .venv/bin/python run_nga.py --preset custom --nga_recruitment_lambda 1.0 --seed 0 --k 10 \
      --gaba_T 500000 --run_id nga_custom_test
"""
import argparse
import dataclasses
import json
import os
import runpy
import sys

import torch

from NGA.config import PRESETS, add_nga_args, build_config, overrides_from_args

ap = argparse.ArgumentParser()
ap.add_argument("--preset", default="NGA-4", choices=list(PRESETS.keys()) + ["custom"])
ap.add_argument("--calibrate_breadth_max_to_k", type=int, default=None,
                help="read-only bisection on validation data to set breadth_max so the average "
                     "active-neuron count matches this k, before training starts (optional; the "
                     "committed experiment queue uses fixed breadth_max instead for determinism)")
add_nga_args(ap)
nga_args, rest = ap.parse_known_args()

cfg = build_config(nga_args.preset, overrides_from_args(nga_args))
# keep k_fixed/breadth_min in sync with run_logged.py's --k if the user didn't override them
if "--k" in rest:
    k = int(rest[rest.index("--k") + 1])
    if nga_args.nga_k_fixed is None:
        cfg.k_fixed = k
    if nga_args.nga_breadth_min is None:
        cfg.breadth_min = k
cfg.validate()

import NGA.layer  # noqa: E402
NGA.layer.install(cfg)

# run_logged.py does `from sdm_logging import SDMPlasticityLogger`; since that import is resolved
# against the already-imported sdm_logging package object (runpy re-executes run_logged.py but
# sdm_logging stays cached in sys.modules), patching the package-level name here redirects it to
# our subclass, the same trick run_variant.py uses for sdm_logging.callback.readonly_forward.
import sdm_logging  # noqa: E402
from sdm_logging.nga_callback import NGAPlasticityLogger  # noqa: E402
sdm_logging.SDMPlasticityLogger = NGAPlasticityLogger

if nga_args.calibrate_breadth_max_to_k is not None:
    import models.Base_Model as bm  # noqa: E402
    from NGA.calibrate import calibrate_param  # noqa: E402

    orig_on_train_start = bm.BaseModel.on_train_start
    target_k = nga_args.calibrate_breadth_max_to_k

    def on_train_start(self):
        orig_on_train_start(self)
        try:
            loaders = self.trainer.datamodule.val_dataloader()
            loader = loaders[-1] if isinstance(loaders, list) else loaders
            xs, n = [], 0
            for x, _ in loader:
                xs.append(x)
                n += x.shape[0]
                if n >= 512:
                    break
            val_x = torch.cat(xs, dim=0).flatten(start_dim=1).to(self.device)
            final, achieved = calibrate_param(self, val_x, target_k, cfg, field_name="breadth_max",
                                               lo=cfg.breadth_min, hi=min(500, self.sdm_module.nneurons))
            print(f"NGA calibration: breadth_max -> {final} (avg_active={achieved:.2f}, "
                  f"target={target_k})", flush=True)
        except Exception as e:  # calibration is best-effort; never block a real training run on it
            print(f"NGA calibration skipped (using configured breadth_max={cfg.breadth_max}): {e}", flush=True)
    bm.BaseModel.on_train_start = on_train_start

run_id = rest[rest.index("--run_id") + 1] if "--run_id" in rest else None
if run_id:
    os.makedirs(os.path.join("runs", run_id), exist_ok=True)
    json.dump(dict(preset=nga_args.preset, config=dataclasses.asdict(cfg), argv=sys.argv),
              open(os.path.join("runs", run_id, "nga_config.json"), "w"), indent=2)
print("NGA preset", nga_args.preset, dataclasses.asdict(cfg), flush=True)

sys.argv = [sys.argv[0]] + rest
runpy.run_path("run_logged.py", run_name="__main__")
