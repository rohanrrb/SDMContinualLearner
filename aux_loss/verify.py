"""Verify complete study artifacts against their run configurations."""
import argparse
import base64
import json
from pathlib import Path
import zlib

import numpy as np


def verify(path):
    config = json.loads((path / "config.json").read_text())
    completed = json.loads((path / "complete.json").read_text())
    epochs = config["epochs_per_task"]
    tasks = config["tasks"]
    assert epochs == 200 and tasks == 5 and config["max_batches"] == 0
    assert completed["stage_optimizer_steps"] == 79_000
    accumulated = np.zeros((5, 2, config["width"]), dtype=np.int64)
    k = config["k"]
    stream_examples = 0
    with (path / "epochs.jsonl").open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            task = index // epochs
            assert row["epoch"] == index + 1 and row["task"] == task
            assert row["optimizer_steps"] == config["stage_start_step"] + (index + 1) * 79
            raw = zlib.decompress(base64.b64decode(row["counts_u32_zlib_base64"]))
            counts = np.frombuffer(raw, dtype="<u4").reshape(2, config["width"])
            assert int(counts[1].sum()) == k * 10_000
            assert row["training_epoch"]["examples"] == 10_000
            np.testing.assert_allclose(row["training_epoch"]["population_active_fraction"], counts[0].sum() / 10_000_000)
            if config["threshold"] is None:
                assert np.all(counts[0] <= counts[1])
            accumulated[task] += counts
            stream_examples += 10_000
    assert stream_examples == 10_000_000
    with np.load(path / "snapshots/final.npz") as result:
        np.testing.assert_array_equal(result["train_counts"], accumulated[:, 0])
        np.testing.assert_array_equal(result["train_members"], accumulated[:, 1])
        assert all(int(v) == 2_000_000 for v in result["train_examples"])
        for key in ("eval_jaccard", "eval_weighted_overlap", "train_jaccard", "train_weighted_overlap"):
            matrix = result[key]
            assert matrix.shape == (5, 5)
            np.testing.assert_allclose(matrix, matrix.T)
            assert matrix.min() >= 0 and matrix.max() <= 1 + 1e-12
    for task in range(5):
        for event in ("before", "first_update", "first_epoch", "end"):
            assert (path / "snapshots" / f"task_{task}_{event}.npz").is_file()
        assert (path / "checkpoints" / f"task_{task}.pt").is_file()
    assert (path / "checkpoints/final.pt").is_file()
    if config["threshold"]:
        with np.load(path / "maturation.npz") as maturity:
            assert np.all(maturity["inhibitory_step"] <= completed["optimizer_steps"])
            assert np.all(maturity["fully_matured_step"] <= completed["optimizer_steps"])
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/aux_loss"))
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()
    configs = [verify(result.parent) for result in args.root.glob("nopre/*/*/*/seed0/complete.json")]
    if args.expected is not None:
        assert len(configs) == args.expected
    assert len({config["initial_addresses_sha256"] for config in configs}) <= 1
    assert len({config["initial_output_sha256"] for config in configs}) <= 1
    print(f"Verified counts, checkpoints, snapshots, overlap matrices and initial weights for {len(configs)} completed no-pretraining runs.")


if __name__ == "__main__":
    main()
