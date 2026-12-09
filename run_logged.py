"""
Run one SDMLP Split-CIFAR10 (ConvMixer embeddings) continual-learning job with the
repo's own Lightning training loop, plus the plasticity logging in sdm_logging/.

Defaults = settings_for_all from exp_commands/cont_learn_on_SplitCIFAR10_embeddings_no_pretrain.py
applied to the default 1K-neuron, k=10 SDM (ModelStyles.SDM), i.e. the LOGGING_SPEC baseline.

  .venv/bin/python run_logged.py --seed 0
  .venv/bin/python run_logged.py --seed 0 --epochs_per_task 3 --no_log   # A/B check
"""
import argparse
import json
import os
import subprocess
import time

import pytorch_lightning as pl
import torch

from py_scripts.combine_params import get_params_net_dataloader
from py_scripts.dataset_params import DataSet
from py_scripts.model_params import ModelStyles

UPSTREAM = "https://github.com/TrentBrick/SDMContinualLearner"
UPSTREAM_SHA = "948cac164af7ad02c8757d4f9f79a2f565eb6080"  # master at download time (tarball, no .git)

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--split_seed", type=int, default=None, help="None = ordinal split; 3/15/27/97 = repo random splits")
ap.add_argument("--nneurons", type=int, default=1000)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--epochs_per_task", type=int, default=2000)
ap.add_argument("--n_tasks", type=int, default=5, help="stop after this many tasks (<=5); for cheap tuning-proxy runs (E6-style)")
ap.add_argument("--n_data_splits", type=int, default=None,
                help="override how many split_{train,test}_i.pt files the data module builds (default: 5, "
                     "matching the standard 2-class/task CIFAR10 split); use with --split_subdir pointing at a "
                     "directory that actually has this many split files (e.g. a >5-task schedule-length sweep)")
ap.add_argument("--all_test_path", default=None,
                help="override the probe-set source file (default: the real CIFAR10 test set); "
                     "point this at a held-out-training-images pool for test-free tuning runs")
ap.add_argument("--gaba_T", type=int, default=None,
                help="GABA switch threshold s; default 5,000,000 from scratch (no-pretrain config), "
                     "or the pretrained checkpoint's value (500,000) with --load_path")
ap.add_argument("--load_path", default=None, help="pretrained SDMLP checkpoint (main-result setup)")
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--opt", default="SGD")
ap.add_argument("--run_id", default=None)
ap.add_argument("--no_log", action="store_true", help="train without the logging callback (for A/B checks)")
ap.add_argument("--save_final_weights", default=None)
ap.add_argument("--split_subdir", default=None,
                help="custom task order: folder under data/splits/ConvMixerEmbeddings/ with split_{train,test}_{0-4}.pt (e.g. CIFAR10_VehLast)")
ap.add_argument("--no_val", action="store_true",
                help="skip PL's validation pass entirely (limit_val_batches=0); fixes a leak where "
                     "validation-set images silently increment the GABA-switch counter during "
                     "training (models/TopK_Act.py's counter increment has no train/eval guard) -- "
                     "this changes training dynamics, not just reporting, so runs with and without "
                     "this flag are not comparable")
ap.add_argument("--eval_every", type=int, default=None,
                help="in addition to task-boundary accuracy, run a read-only accuracy check every "
                     "N epochs within each task (logged as a periodic_eval record)")
ap.add_argument("--no_step_log", action="store_true",
                help="skip writing per-training-step rows to metrics.jsonl (I/O only; the sanity-check "
                     "assertions computed from those same per-step stats still run)")
args = ap.parse_args()

dataset = DataSet.SPLIT_Cached_ConvMixer_CIFAR10 if args.split_seed is None else \
    DataSet[f"SPLIT_Cached_ConvMixer_CIFAR10_RandSeed_{args.split_seed}"]

if args.split_subdir is not None:
    assert args.split_seed is None, "--split_subdir replaces --split_seed"
    import py_scripts.dataset_params as _dp
    _dp.cached_convmixer_imagenet32_cifar10_wtransforms_settings["split_path"] = f"ConvMixerEmbeddings/{args.split_subdir}/split_"

if args.n_data_splits is not None:
    import py_scripts.dataset_params as _dp
    _dp.cached_convmixer_cifar10_general_settings["num_data_splits"] = args.n_data_splits

extras = dict(
    num_workers=0,
    epochs_to_train_for=args.n_tasks * args.epochs_per_task,
    epochs_per_dataset=args.epochs_per_task,
    classification=True,
    adversarial_attacks=False,
    validation_neuron_logger=True,
    log_metrics=True,
    log_receptive_fields=False,
    opt=args.opt,
    lr=args.lr,
    nneurons=[args.nneurons],
    k_min=args.k,
    k_approach="GABA_SWITCH_ACT_BIN",
    alex_net_freeze_layer_swap=False,  # read by BaseModel.reload_neuron_activation_counters, never defined upstream
)
if args.gaba_T is not None:
    extras["num_binary_activations_for_gaba_switch"] = args.gaba_T
elif args.load_path is None:
    extras["num_binary_activations_for_gaba_switch"] = 5_000_000

pl.seed_everything(args.seed, workers=True)
model_params, model, data_module = get_params_net_dataloader(ModelStyles.SDM, dataset, load_from_checkpoint=args.load_path,
                                                                verbose=False, **extras)
model_params.logger = None  # W&B not configured -> local files only

callbacks = []
if not args.no_log:
    from sdm_logging import SDMPlasticityLogger
    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S") + f"_sdm{args.nneurons}_k{args.k}_s{args.seed}"
    run_dir = os.path.join("runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    # dirty flag: compare against the pristine upstream tarball if present
    pristine = os.environ.get("SDM_PRISTINE_DIR")
    dirty, diff_files = None, None
    if pristine and os.path.isdir(pristine):
        out = subprocess.run(["diff", "-rq", "-x", ".venv", "-x", "data", "-x", "runs", "-x", "__pycache__",
                              "-x", "lightning_logs", "-x", "*.log", pristine, "."], capture_output=True, text=True).stdout
        diff_files = [l for l in out.splitlines() if l.strip()]
        dirty = len(diff_files) > 0
    split_dir = "data/splits/" + model_params.split_path.rsplit("/", 1)[0]
    cfg_extra = dict(
        run_id=run_id,
        git=dict(repo=UPSTREAM, commit=UPSTREAM_SHA, dirty=dirty, diff_vs_upstream=diff_files,
                 note="code obtained as GitHub tarball (sandbox blocked git clone); dirty = local additions"),
        command=" ".join(["python"] + os.sys.argv),
        dataset=dataset.name,
        encoder_checkpoint="N/A - frozen ConvMixer (ImageNet32-trained); precomputed embeddings shipped in repo "
                           "ConvMixerEmbeddings/CIFAR10",
        sdmlp_pretrained_checkpoint=args.load_path,
        sdmlp_pretrained_checkpoint_sha256=(__import__("sdm_logging.callback", fromlist=["x"]).sha256_file(args.load_path)
                                            if args.load_path else None),
        torch_version=torch.__version__, pl_version=pl.__version__,
    )
    logger_cb = SDMPlasticityLogger(run_dir, model_params, cfg_extra, args.seed, split_dir,
                                    args.all_test_path or "data/ConvMixerEmbeddings/CIFAR10/all_data_test.pt",
                                    pretrained=args.load_path is not None,
                                    eval_every=args.eval_every, no_step_log=args.no_step_log)
    callbacks.append(logger_cb)
    print("RUN DIR:", run_dir, flush=True)

trainer = pl.Trainer(
    logger=False,
    max_epochs=model_params.epochs_to_train_for,
    check_val_every_n_epoch=1,
    num_sanity_val_steps=0,
    enable_progress_bar=False,
    gpus=[0] if torch.cuda.is_available() else None,  # matches test_runner.py's own convention
    callbacks=callbacks,
    checkpoint_callback=False,
    reload_dataloaders_every_n_epochs=model_params.epochs_per_dataset,
    deterministic=True,
    limit_val_batches=0 if args.no_val else 1.0,
)
t0 = time.perf_counter()
trainer.fit(model, data_module)
print(f"WALL {time.perf_counter() - t0:.1f}s", flush=True)
if args.save_final_weights:
    torch.save(model.state_dict(), args.save_final_weights)
