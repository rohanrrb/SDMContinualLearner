"""Run the 5-split AUX grid, measuring GABA before choosing annealing durations."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from .model import METHODS
from .run import SPLITS

ROOT = Path("runs/aux_loss")


def directory(root, method, stage, k, split):
    return root / stage / method / f"k{k}" / split / "seed0"


def job(root, method, stage, k, split, steps=0, checkpoint=None, imagenet=None):
    output = directory(root, method, stage, k, split)
    if (output / "complete.json").is_file():
        print(f"Already complete: {output}", flush=True)
        return output
    if output.exists():
        raise RuntimeError(f"Partial run at {output}; preserve it and resume from its checkpoint in a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "aux_loss.run", method, "--stage", stage, "--k", str(k),
               "--split", split, "--seed", "0", "--output", str(output)]
    if steps:
        command.extend(("--anneal-steps", str(steps)))
    if checkpoint:
        command.extend(("--load-pretrain", str(checkpoint)))
    if imagenet:
        command.extend(("--imagenet", str(imagenet)))
    log = output.parent / "seed0.log"
    print("Starting", output, flush=True)
    with log.open("a") as stream:
        stream.write(" ".join(command) + "\n")
        stream.flush()
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    os.replace(log, output / "execution.log")
    print("Finished", output, flush=True)
    return output


def schedule_duration(root, baseline_stage, k):
    splits = ("ordinal",) if baseline_stage == "pretrain" else SPLITS
    observations = []
    right_censored = []
    for split in splits:
        result = directory(root, "AUX-E1", baseline_stage, k, split) / "complete.json"
        summary = json.loads(result.read_text())
        observed = summary["milestones"].get("effective_topk")
        if observed is None:
            right_censored.append(split)
        observations.append(observed["optimizer_step"] if observed else summary["optimizer_steps"])
    return dict(
        optimizer_steps=int(statistics.median(observations)), split_steps=observations,
        right_censored_splits=right_censored,
        rule="Median first training epoch with mean actual active neurons ≤ 2k; missing milestone capped at run end",
    )


def run_queue(pool, jobs):
    failures = []
    for future in as_completed(jobs):
        try:
            future.result()
        except Exception as exc:
            failures.append(str(exc))
            print(exc, flush=True)
    if failures:
        raise RuntimeError("\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pretrained", action="store_true", help="also run the ImageNet32-pretrained arms")
    parser.add_argument("--imagenet", type=Path, default=Path("data/ConvMixerEmbeddings/ImageNet32"))
    args = parser.parse_args()
    if args.pretrained and any(not (args.imagenet / f"all_data_{kind}.pt").is_file() for kind in ("train", "test")):
        parser.error("Both ImageNet32 embedding tensors must be available for method-matched pretraining")
    args.root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        run_queue(pool, [
            pool.submit(job, args.root, method, "nopre", k, split)
            for method, spec in METHODS.items() if not spec.annealed
            for k in (1, 10) for split in SPLITS
        ])
        durations = {k: schedule_duration(args.root, "nopre", k) for k in (1, 10)}
        save_durations(args.root, "nopre", durations)
        run_queue(pool, [
            pool.submit(job, args.root, method, "nopre", k, split, durations[k]["optimizer_steps"])
            for method, spec in METHODS.items() if spec.annealed for k in (1, 10) for split in SPLITS
        ])
        if args.pretrained:
            run_queue(pool, [
                pool.submit(job, args.root, "AUX-E1", "pretrain", k, "ordinal", imagenet=args.imagenet)
                for k in (1, 10)
            ])
            pre_duration = {k: schedule_duration(args.root, "pretrain", k) for k in (1, 10)}
            save_durations(args.root, "pretrain", pre_duration)
            run_queue(pool, [
                pool.submit(job, args.root, method, "pretrain", k, "ordinal",
                            pre_duration[k]["optimizer_steps"] if spec.annealed else 0, imagenet=args.imagenet)
                for method, spec in METHODS.items() for k in (1, 10)
            ])
            run_queue(pool, [
                pool.submit(job, args.root, method, "pretrained", k, split,
                            pre_duration[k]["optimizer_steps"] if spec.annealed else 0,
                            directory(args.root, method, "pretrain", k, "ordinal") / "checkpoints" / "final.pt")
                for method, spec in METHODS.items() for k in (1, 10) for split in SPLITS
            ])


def save_durations(root, stage, values):
    from .metrics import atomic_json
    atomic_json(root / f"annealing_{stage}.json", values)


if __name__ == "__main__":
    main()
