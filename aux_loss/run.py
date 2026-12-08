"""Train one AUX experiment using the repository's SDM and weight constraints."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import Evaluation, atomic_arrays, atomic_json, atomic_torch, overlaps, utilization_stats
from .model import (
    BATCH, BETA, COEFFICIENT, METHODS, TEMPERATURE, THRESHOLD, WIDTH,
    build_model, gradient_diagnostics, transfer_pretraining,
)

SPLITS = ("ordinal", "3", "15", "27", "97")
CIFAR = Path("ConvMixerEmbeddings/CIFAR10")
IMAGENET = Path("data/ConvMixerEmbeddings/ImageNet32")


def task_pairs(split):
    order = np.arange(10) if split == "ordinal" else np.random.RandomState(int(split)).choice(10, 10, replace=False)
    return order.reshape(5, 2).tolist()


def dataset(path):
    features, labels = torch.load(path, map_location="cpu", weights_only=True)
    features = features.flatten(1)
    if features.dtype == torch.uint8:
        features = features.float() / 255
    return features.float(), labels.long().reshape(-1)


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def weight_hash(weight):
    return hashlib.sha256(weight.detach().cpu().numpy().tobytes()).hexdigest()


def write_record(path, summary, counts=None):
    if counts is not None:
        # Schema: two rows of WIDTH uint32 little-endian entries, actual then selected.
        packed = np.asarray(counts, dtype="<u4").tobytes()
        summary = dict(summary, counts_u32_zlib_base64=base64.b64encode(zlib.compress(packed)).decode())
    with path.open("a") as stream:
        stream.write(json.dumps(summary, allow_nan=False) + "\n")


def counters(module):
    return module.neuron_activation_counters.flatten()


def snapshot(directory, event, model, evaluator, task, epoch, step, count_state, previous, runtime):
    with torch.no_grad():
        metrics, arrays = evaluator.measure(model, task, detailed=True)
        module = model.sdm_module
        train_counts, train_members, examples = count_state
        addresses = module.fc1.weight.detach().cpu().numpy()
        outputs = module.purkinje_layer.weight.detach().cpu().numpy()
        previous_counts = train_counts[:task].sum(0)
        current = train_counts[task]
        previous_examples = int(examples[:task].sum())
        historical = train_counts.sum(0)
        total_examples = int(examples.sum())
        dormant = previous_counts == 0
        underused = (previous_counts > 0) & (
            previous_counts < 0.01 * model.params.k_min / WIDTH * previous_examples
        )
        dominant_task = train_counts[:task].argmax(0) if task else np.full(WIDTH, -1)
        dominant_task[previous_counts == 0] = -1
        dominant_share = (train_counts[:task].max(0) / np.maximum(previous_counts, 1)
                          if task else np.zeros(WIDTH))
        prior_used_fraction = float(current[~dormant].sum() / current.sum()) if task and current.sum() else None
        jaccard, weighted = overlaps(train_counts)
        metrics.update(
            event=event, task=task, epoch=epoch, step=step, runtime_seconds=runtime,
            training_lifetime=utilization_stats(historical, total_examples, model.params.k_min),
            training_task=utilization_stats(current, int(examples[task]), model.params.k_min),
            previously_unused_recruited=int((dormant & (current > 0)).sum()) if task else None,
            previously_underused_recruited=int((underused & (current > 0)).sum()) if task else None,
            previously_dormant_recruited=int(((train_counts[task - 1] == 0) & ~dormant & (current > 0)).sum())
            if task else None,
            previously_used_activation_fraction=prior_used_fraction,
            previously_unused_activation_fraction=1-prior_used_fraction if prior_used_fraction is not None else None,
        )
        arrays.update(train_counts=train_counts, train_members=train_members, train_examples=examples,
                      train_jaccard=jaccard, train_weighted_overlap=weighted,
                      dominant_previous_task=dominant_task, dominant_previous_task_share=dominant_share,
                      historical_counts=module.top_k.historical_counts.cpu().numpy(), ema=module.top_k.ema.cpu().numpy())
        if module.top_k.method.gaba:
            arrays.update(gaba_counters=counters(module.top_k).cpu().numpy(),
                          gaba_coefficients=module.top_k.coefficients().flatten().cpu().numpy())
        if previous is not None:
            prior_addresses, prior_outputs = previous
            address_drift = np.linalg.norm(addresses - prior_addresses, axis=1)
            output_drift = np.linalg.norm(outputs - prior_outputs, axis=0)
            positive = previous_counts[~dormant]
            high = (~dormant) & (previous_counts >= np.quantile(positive, 0.9)) if len(positive) else ~dormant
            groups = dict(previously_high=high, previously_underused=underused, previously_inactive=dormant,
                          earlier_specialists=(dominant_task >= 0) & (dominant_share > 0.5))
            metrics["drift_groups"] = {
                name: dict(n=int(mask.sum()), address=float(address_drift[mask].mean()) if mask.any() else None,
                           output=float(output_drift[mask].mean()) if mask.any() else None)
                for name, mask in groups.items()
            } if task else {}
            arrays.update(address_drift=address_drift, output_drift_per_neuron=output_drift,
                          output_drift_per_class=np.linalg.norm(outputs - prior_outputs, axis=1),
                          previously_high=high, previously_underused=underused, previously_inactive=dormant)
        atomic_arrays(directory / f"{event}.npz", **arrays)
        atomic_json(directory / f"{event}.json", metrics)
        return addresses.copy(), outputs.copy()


def count_members(module, destination):
    members = module.members.reshape(-1)
    destination.scatter_add_(0, members, torch.ones_like(members, dtype=destination.dtype))


def train_epoch(model, optimizer, features, labels, epoch, batches, updates, count_samples, after_update,
                maturation, max_batches, collect_counts=True):
    module = model.sdm_module
    layer = module.top_k
    device = features.device
    losses = torch.zeros(5, device=device)
    counts = torch.zeros(WIDTH, dtype=torch.int32, device=device) if collect_counts else None
    memberships = torch.zeros_like(counts) if collect_counts else None
    total = 0
    model.train()
    for batch, indices in enumerate(batches):
        if max_batches and batch >= max_batches:
            break
        x, y = features[indices], labels[indices]
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        classification = model.compute_loss(logits, y)
        auxiliary, coefficient = layer.auxiliary(updates)
        loss = classification if auxiliary is None or coefficient == 0 else classification + coefficient * auxiliary
        if batch == 0 and count_samples:
            diagnostic = gradient_diagnostics(classification, auxiliary, coefficient, module.fc1.weight, layer.post)
            if diagnostic is not None:
                diagnostic.update(epoch=epoch, optimizer_step=updates, coefficient=coefficient)
                count_samples(diagnostic)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), model.params.gradient_clip)
        optimizer.step()
        model.check_enforce_pos_and_l2_norm_weights()
        layer.steps.add_(1)
        updates += 1
        with torch.no_grad():
            if collect_counts:
                counts.add_((layer.post > 0).sum(dim=0, dtype=torch.int32))
                count_members(layer, memberships)
            value = auxiliary.detach() if auxiliary is not None else losses.new_zeros(())
            losses.add_(torch.stack((classification.detach(), value, value * coefficient, loss.detach(),
                                     (logits.detach().argmax(1) == y).float().mean())), alpha=len(y))
            if maturation is not None:
                for threshold, seen in maturation:
                    seen.masked_fill_((seen == 0) & (counters(layer) > threshold), updates)
        total += len(y)
        layer.raw = None
        if batch == 0 and after_update is not None:
            after_update(updates, counts.cpu().numpy(), memberships.cpu().numpy(), len(y))
    averages = (losses / total).cpu().tolist()
    counts = counts.cpu().numpy() if collect_counts else None
    memberships = memberships.cpu().numpy() if collect_counts else None
    return updates, total, counts, memberships, dict(zip(
        ("classification_loss", "auxiliary_loss", "weighted_auxiliary_loss", "total_loss", "training_accuracy"),
        averages,
    ))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=METHODS)
    parser.add_argument("--k", type=int, required=True, choices=(1, 10))
    parser.add_argument("--split", choices=SPLITS, default="ordinal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", choices=("nopre", "pretrain", "pretrained"), default="nopre")
    parser.add_argument("--epochs", type=int, help="epochs per task, or ImageNet32 epochs in pretraining")
    parser.add_argument("--tasks", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--max-batches", type=int, default=0, help="smoke test only")
    parser.add_argument("--anneal-steps", type=int, default=0)
    parser.add_argument("--coefficient", type=float, default=COEFFICIENT)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--lightweight", action="store_true",
                        help="skip training utilization and snapshot diagnostics; retain final overlap")
    parser.add_argument("--imagenet", type=Path, default=IMAGENET)
    parser.add_argument("--load-pretrain", type=Path)
    parser.add_argument("--resume", type=Path, help="resume an AUX checkpoint in a fresh output directory")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.epochs = args.epochs if args.epochs is not None else (300 if args.stage == "pretrain" else 200)
    method = METHODS[args.experiment]
    if method.annealed != (args.anneal_steps > 0):
        parser.error("annealed methods require a positive --anneal-steps; omit for other methods")
    if args.stage == "pretrained" and not (args.load_pretrain or args.resume):
        parser.error("pretrained CL requires --load-pretrain")
    if not math.isfinite(args.coefficient) or args.coefficient < 0:
        parser.error("coefficient must be finite and nonnegative")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("temperature must be finite and positive")
    if args.lightweight and args.stage == "pretrain":
        parser.error("--lightweight is for continual-learning runs")
    if args.epochs < 1 or args.max_batches < 0:
        parser.error("epochs must be positive and max-batches nonnegative")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    pretrain = args.stage == "pretrain"
    method = METHODS[args.experiment]
    order = task_pairs(args.split)
    data_dir = args.imagenet if pretrain else CIFAR
    train_path = data_dir / "all_data_train.pt"
    test_path = data_dir / "all_data_test.pt"
    features, labels = dataset(train_path)
    if pretrain:
        task_data = [(features.to(device), labels.to(device))]
        test_features, test_labels = dataset(test_path)
    else:
        task_data = []
        for classes in order[:args.tasks]:
            mask = (labels == classes[0]) | (labels == classes[1])
            task_data.append((features[mask].to(device), labels[mask].to(device)))
        test_features, test_labels = dataset(test_path)
    del features, labels
    evaluator = None if pretrain else Evaluation(F.normalize(F.relu(test_features)).to(device),
                                                 test_labels.to(device), order, args.k, lightweight=args.lightweight)
    model = build_model(method, args.k, device, pretrain, args.anneal_steps,
                        coefficient=args.coefficient, temperature=args.temperature)
    if args.load_pretrain:
        transfer_pretraining(model, torch.load(args.load_pretrain, weights_only=False, map_location="cpu"),
                             args.experiment, args.k, args.anneal_steps)
    model.check_enforce_pos_and_l2_norm_weights()
    optimizer = model.configure_optimizers()
    layer = model.sdm_module.top_k
    config = dict(
        experiment=args.experiment, stage=args.stage, k=args.k, split=args.split, seed=args.seed,
        epochs_per_task=args.epochs, tasks=args.tasks if not pretrain else 1, batch_size=BATCH,
        max_batches=args.max_batches, device=str(device), torch_version=str(torch.__version__),
        width=WIDTH, threshold=THRESHOLD if method.gaba else None, coefficient=args.coefficient if method.frequency else 0,
        temperature=args.temperature if method.frequency else None, lightweight=args.lightweight, beta=BETA if method.frequency == "ema" else None,
        anneal_steps=args.anneal_steps, optimizer=model.params.opt, lr=model.params.lr,
        momentum=0.9 if pretrain else 0, gradient_clip=model.params.gradient_clip,
        split_classes=order, training_data_sha256=digest(train_path), test_data_sha256=digest(test_path),
        initial_addresses_sha256=weight_hash(model.sdm_module.fc1.weight),
        initial_output_sha256=weight_hash(model.sdm_module.purkinje_layer.weight),
        command=[sys.executable, "-m", "aux_loss.run", *sys.argv[1:]],
    )
    count_state = (np.zeros((5, WIDTH), dtype=np.int64), np.zeros((5, WIDTH), dtype=np.int64),
                   np.zeros(5, dtype=np.int64))
    updates = int(layer.steps)
    milestones = {}
    first_epoch = 0
    previous_runtime = 0.0
    maturation = None
    if method.gaba:
        # Store strict onset of inhibition (>s/2) and full maturation (>=s).
        maturation = [(n, torch.zeros_like(layer.historical_counts)) for n in (THRESHOLD / 2, THRESHOLD - 1)]
        if args.load_pretrain:
            for threshold, steps in maturation:
                steps.copy_(torch.where(counters(layer) > threshold, -1, 0))
    if args.resume:
        checkpoint = torch.load(args.resume, weights_only=False, map_location="cpu")
        keys = ("experiment", "stage", "k", "split", "seed", "epochs_per_task", "tasks", "anneal_steps",
                "max_batches", "training_data_sha256", "test_data_sha256", "coefficient", "temperature")
        if any(checkpoint["config"][key] != config[key] for key in keys):
            raise ValueError("Resume configuration differs from checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        updates = int(layer.steps)
        first_epoch = checkpoint["next_epoch"]
        count_state = checkpoint["count_state"]
        milestones = checkpoint["milestones"]
        previous_runtime = checkpoint["runtime_seconds"]
        if evaluator is not None:
            evaluator.best = checkpoint["best"]
        if maturation is not None:
            for (_, target), loaded in zip(maturation, checkpoint["maturation"]):
                target.copy_(loaded)
        for key in ("initial_addresses_sha256", "initial_output_sha256"):
            config[key] = checkpoint["config"][key]
    if args.load_pretrain:
        config["pretrain_checkpoint_sha256"] = digest(args.load_pretrain)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "config.json", config)
    (args.output / "snapshots").mkdir()
    (args.output / "checkpoints").mkdir()
    start_time = time.perf_counter()
    elapsed = lambda: previous_runtime + time.perf_counter() - start_time
    journal = args.output / "epochs.jsonl"
    if args.resume:
        source = args.resume.parent.parent / "epochs.jsonl"
        if source.exists():
            for line in source.read_text().splitlines()[:first_epoch]:
                write_record(journal, json.loads(line))

    def save_checkpoint(name, next_epoch):
        atomic_torch(args.output / "checkpoints" / f"{name}.pt", dict(
            config=config, model=model.state_dict(), optimizer=optimizer.state_dict(), count_state=count_state,
            next_epoch=next_epoch, milestones=milestones, runtime_seconds=elapsed(),
            best=evaluator.best if evaluator is not None else None,
            maturation=[steps.cpu() for _, steps in maturation] if maturation is not None else None,
        ))

    stage_start_step = updates
    if args.resume:
        stage_start_step = checkpoint["config"].get("stage_start_step", 0)
    config["stage_start_step"] = stage_start_step
    atomic_json(args.output / "config.json", config)
    if not args.lightweight:
        save_checkpoint("initial", first_epoch)
    previous = None
    train_counts, train_members, examples = count_state
    tasks = 1 if pretrain else args.tasks
    # Use a separate, epoch-addressable training shuffle stream. Identical seed
    # and epoch give identical batches across arms and across task-boundary resume.
    rng = torch.Generator(device="cpu")
    for task, (x, y) in enumerate(task_data):
        if (task + 1) * args.epochs <= first_epoch:
            continue
        for epoch in range(max(task * args.epochs, first_epoch), (task + 1) * args.epochs):
            in_task = epoch - task * args.epochs
            run_snapshot = None
            if evaluator is not None and not args.lightweight:
                def run_snapshot(name, step, completed_epoch, prior=previous):
                    return snapshot(args.output / "snapshots", name, model, evaluator, task, completed_epoch,
                                    step, count_state, prior, elapsed())
                if in_task == 0:
                    previous = run_snapshot(f"task_{task}_before", updates, epoch)
                    # Use the pre-transition weights for drift throughout this task.
                    def run_snapshot(name, step, completed_epoch, prior=previous):
                        return snapshot(args.output / "snapshots", name, model, evaluator, task, completed_epoch,
                                        step, count_state, prior, elapsed())

            def after_first_update(step, counts, selected, size):
                train_counts[task] += counts
                train_members[task] += selected
                examples[task] += size
                run_snapshot(f"task_{task}_first_update", step, epoch)
                train_counts[task] -= counts
                train_members[task] -= selected
                examples[task] -= size

            rng.manual_seed(args.seed + epoch)
            indices = torch.randperm(len(y), generator=rng).to(x.device).split(BATCH)
            sample_grad = in_task in (0, 1) or (in_task + 1) % 25 == 0
            diagnostics = (lambda row: write_record(args.output / "gradients.jsonl", dict(row, task=task))
                           if sample_grad else None)
            updates, size, actual, selected, record = train_epoch(
                model, optimizer, x, y, epoch, indices, updates, diagnostics if sample_grad else None,
                after_first_update if run_snapshot is not None and in_task == 0 else None,
                maturation, args.max_batches, collect_counts=not args.lightweight,
            )
            record.update(epoch=epoch+1, task=task, task_epoch=in_task+1, optimizer_steps=updates,
                          runtime_seconds=elapsed())
            if not args.lightweight:
                train_counts[task] += actual
                train_members[task] += selected
                examples[task] += size
                record.update(training_epoch=utilization_stats(actual, size, args.k),
                              training_cumulative=utilization_stats(train_counts.sum(0), int(examples.sum()), args.k),
                              training_task=utilization_stats(train_counts[task], int(examples[task]), args.k))
            if evaluator is not None:
                evaluation, _ = evaluator.measure(model, task, update_best=True, measure_activity=not args.lightweight)
                record.update(evaluation)
            elif pretrain:
                with torch.no_grad():
                    correct = total_test = 0
                    for xs, ys in zip(test_features.split(1024), test_labels.split(1024)):
                        post, _ = layer.select(model.sdm_module.fc1(F.normalize(F.relu(xs.to(device)))))
                        correct += int((model.sdm_module.purkinje_layer(post).argmax(1) == ys.to(device)).sum())
                        total_test += len(ys)
                    record["validation_accuracy"] = correct / total_test
            if method.gaba:
                response = layer.coefficients().flatten().detach().cpu().numpy()
                record["gaba"] = dict(
                    excitatory=float((response < 0).mean()), neutral=float((response == 0).mean()),
                    inhibitory=float((response > 0).mean()), matured=float((response == 1).mean()),
                    coefficient_quantiles=np.quantile(response, [0, .1, .25, .5, .75, .9, 1]).tolist(),
                )
                conditions = {
                    "effective_topk": not args.lightweight and actual.sum() / size <= 2 * args.k,
                    "half_inhibitory": record["gaba"]["inhibitory"] >= .5,
                    "half_matured": record["gaba"]["matured"] >= .5,
                    "95pct_matured": record["gaba"]["matured"] >= .95,
                    "fully_matured": record["gaba"]["matured"] == 1,
                }
                for name, condition in conditions.items():
                    if condition and name not in milestones:
                        milestones[name] = dict(epoch=epoch+1, optimizer_step=updates)
            write_record(journal, record, None if args.lightweight else (actual, selected))
            if run_snapshot is not None and in_task == 0:
                run_snapshot(f"task_{task}_first_epoch", updates, epoch+1)
            if pretrain and (epoch + 1) % 10 == 0:
                save_checkpoint("rolling", epoch + 1)
            if (epoch + 1) % 25 == 0 or epoch == first_epoch:
                print(f"epoch {epoch+1} step {updates} accuracy {record['validation_accuracy']:.4f}", flush=True)
        if evaluator is not None and not args.lightweight:
            run_snapshot(f"task_{task}_end", updates, (task + 1) * args.epochs)
            save_checkpoint(f"task_{task}", (task + 1) * args.epochs)
    if args.lightweight:
        summary, arrays = evaluator.measure(model, tasks - 1, overlap_only=True, measure_activity=False)
        atomic_json(args.output / "snapshots/final.json", summary)
        atomic_arrays(args.output / "snapshots/final.npz", **arrays)
    elif evaluator is not None:
        run_snapshot("final", updates, tasks * args.epochs)
    if maturation is not None:
        arrays = [steps.detach().cpu().numpy() for _, steps in maturation]
        atomic_arrays(args.output / "maturation.npz", inhibitory_step=arrays[0], fully_matured_step=arrays[1])
    save_checkpoint("final", tasks * args.epochs)
    atomic_json(args.output / "complete.json", dict(
        optimizer_steps=updates, stage_optimizer_steps=updates-stage_start_step,
        milestones=milestones, runtime_seconds=elapsed(),
    ))
    print(f"Completed {args.output} in {elapsed():.1f}s", flush=True)


if __name__ == "__main__":
    main()
