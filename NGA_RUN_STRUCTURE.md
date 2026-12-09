# NGA run structure: a handoff doc

How the NGA experiment queues are actually run on Perlmutter, and how to reuse the same
machinery for a different method (SDMLP itself, or a new `run_variant.py`-style wrapper).

This is a mechanics doc, not a results doc. For the algorithm, presets, and results see
`EXPERIMENTS.md`'s NGA section and `results.md`; for the logging format see
`docs/LOGGING_SPEC.md`. For AGENTS.md fork conventions (what counts as "the fork's own files",
the evaluation grid, etc.), read `AGENTS.md` first.

## The four layers

Every experiment in this fork, NGA or not, is built from the same four layers, each a thin
wrapper around the one below it:

```
queue file (scripts/*.txt)        <-- WHAT to run: one line per (run_id, command)
      |
launcher script (scripts/*_launch_*.sh)   <-- HOW MANY GPUs, salloc wrapper, calls srun
      |
worker script (scripts/*_mpi_worker*.sh)  <-- WHICH line this SLURM task picks up, how it's invoked
      |
one Python entry point (run_nga.py / run_logged.py / run_variant.py / run_iid.py / pretrain.py)
      |
sdm_logging/*_callback.py writes runs/<run_id>/
```

### 1. Queue file: `scripts/<name>_queue.txt`

Plain text, one experiment per line, `#`-comments and blank lines allowed:

```
<run_id>  <entry_point.py> <args...>
```

e.g. from `scripts/c0k_sweep_queue.txt`:
```
c0sweep_c0250k_k1   run_nga.py --preset NGA-4-no_breadth --nga_commitment_c0 250000 --seed 0 --k 1 --gaba_T 500000
```

The first token is reused as `--run_id` (so `runs/<run_id>/` is predictable from the queue file
alone); everything after the entry-point filename is forwarded verbatim to that script's own
argparse. The queue file is agnostic to *which* entry point each line uses — see
`scripts/schedulelen_queue.txt` for a queue that mixes `run_logged.py` (plain SDMLP) and
`run_nga.py --preset ...` (NGA) lines side by side, which is exactly the pattern to copy for a
new method.

### 2/3. Launcher + worker scripts

Two matched pairs exist, both generic over `NGA_QUEUE_FILE` (env var, defaults to a fixed
filename if unset — always pass the queue file explicitly):

| Pattern | Launcher | Worker | GPU allocation |
|---|---|---|---|
| One queue line = one isolated GPU | `scripts/stageC_launch_ordinal.sh <queue.txt>` | `scripts/stageC_mpi_worker_ordinal.sh` | `srun --ntasks=<N lines> --gpus-per-task=1 worker.sh`; `SLURM_PROCID` selects line `PROCID+1` |
| One queue line = one GPU, running 4 random-seed splits (`--split_seed 3/15/27/97`) in parallel on that one GPU | `scripts/stageC_launch_rest.sh <queue.txt>` | `scripts/stageC_mpi_worker_rest.sh` | same `srun` shape; worker backgrounds 4 sub-processes on its one assigned GPU and waits on all 4 |

Both launchers just `cd` to the repo root, set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, count
non-comment, non-blank lines in the queue file (`N`), and run
`srun --ntasks="$N" --gpus-per-task=1 ./scripts/<worker>.sh`. They do **not** call `salloc`
themselves — that's the caller's job (see below). This is why they're reusable for any queue:
nothing in the launcher/worker pair is NGA-specific, only the *contents* of the queue file are.

The worker scripts resolve the python binary from `$NGA_PYTHON` (default
`/global/homes/t/tbalasoo/.conda/envs/SDMContLearn/bin/python`; older per-script docstrings say
`.venv/bin/python` — both work, pick whichever env has the repo's deps installed), pick their
one line with `sed -n "$((SLURM_PROCID+1))p"`, `set --` to split it into argv, and run
`"$PYTHON" "$@" --run_id "$P" > runs/$P.log 2>&1`, finishing with a `grep -q '^WALL'` check on
that log to report success/failure (every entry point prints `WALL <seconds>s` right before
exit — see below — so this check works unchanged for any entry point).

Older one-off variants of this pair exist for earlier stages (`e5_mpi_worker*.sh`,
`e7_mpi_worker.sh`) with the same shape but less generic (hardcoded queue filenames, 4- or
5-way GPU sharing instead of a clean ordinal/rest split) — prefer copying `stageC_launch_ordinal.sh`
+ `stageC_mpi_worker_ordinal.sh` for anything new; rename the copies rather than overloading
`stageC`'s own name if the new queue isn't actually part of Stage C.

### 4. Launching the allocation

Perlmutter GPU account is `m5242_g`, interactive QOS. Launch as a single non-interactive
command (not an interactive `salloc` shell) so it can run in the background and exit cleanly
when the queue finishes:

```bash
salloc --nodes <ceil(N_lines/4)> --time <estimate> -C gpu -A m5242_g -q interactive \
       --ntasks-per-node=4 --gpus-per-node=4 \
       <absolute path to>/scripts/stageC_launch_ordinal.sh scripts/<name>_queue.txt \
       > runs/<name>_launch.log 2>&1
```

Two gotchas, both hit while building this:
- **Use the launcher script's absolute path**, not `./scripts/...`. `salloc <cmd>` execs `<cmd>`
  directly (no shell, no cwd inheritance the way a `&&`-chained `cd` might imply) and will fail
  with `_fork_command: Unable to find command` on a relative path. The launcher script itself
  `cd`s to the repo root internally, so the *queue file* argument can stay relative.
- **Nodes = ceil(number of queue lines / 4)**, since each node here is configured for 4 GPUs/4
  tasks. It's fine to over-allocate (e.g. 2 nodes for a 5-line queue, wasting 3 slots) — `srun
  --ntasks=N` only uses as many as the queue needs.
- Each task on a shared node sees `CUDA_VISIBLE_DEVICES=0` — that's expected, not a bug: Slurm
  remaps each task's cgroup so its one assigned physical GPU always appears as device 0 from
  inside that task.

Isolated-GPU wall time for the real schedule (5 tasks x 2000 epochs/task) is ~65-70 min per run;
size `--time` accordingly (the smoke/tune-proxy configs elsewhere in this fork are much shorter).

## What a run directory looks like afterward

Every entry point ends in the same `sdm_logging.SDMPlasticityLogger` (or a subclass, for NGA)
writing `runs/<run_id>/` with this fixed set of files (see `docs/LOGGING_SPEC.md` for exact
semantics): `config.json`, `metrics.jsonl`, `acc_matrix.npy`, `wins.npy`/`wins_all.npy`,
`probe_topk_task{t}.npy`, `class_overlap_task{t}.npy`, `weight_drift.csv`, `checkpoints/`,
`probe_indices.json`. NGA runs additionally get `nga_config.json` (the resolved `NGAConfig` +
exact argv) and `commitment_task{t}.npy`. This means **any downstream analysis script written
against one method's run directory works unchanged against any other method's**, because the
file set and schema don't depend on which entry point produced them — only `nga_config.json`'s
presence/absence tells you whether a given `runs/<id>/` came from `run_nga.py` or not.

## Reusing this for SDMLP (or any other method)

This machinery was never NGA-specific — `run_nga.py` is a monkeypatch wrapper *around*
`run_logged.py` (see its docstring: "hand the rest of argv to run_logged.py unchanged"), so a
plain-SDMLP run is just a queue line that skips the wrapper:

```
sdmlp_baseline_k10  run_logged.py --seed 0 --k 10 --gaba_T 500000
```

`scripts/schedulelen_queue.txt` already does exactly this, mixing SDMLP and NGA lines in one
queue file launched through the exact same `stageC_launch_ordinal.sh`/worker pair — no new
infra was needed, only new queue lines. This is also notable because, as of this fork's current
run inventory, **every completed run with full logging has gone through `run_nga.py`** (even
NGA presets with `gaba_mode=off` and no real NGA behavior) — there is currently no plain-SDMLP
run with full logging to serve as an apples-to-apples sparsity/forgetting baseline. The
schedule-length queue's SDMLP lines are the first ones that will produce that baseline once run.

The same pattern generalizes to any future method:

1. **If the method is a monkeypatch over `Top_K.forward`/`readonly_forward`** (as NGA and
   `run_variant.py`'s maturation/homeostatic/flyout/neurogenesis variants are): write a new
   `run_<method>.py` that (a) parses its own `--<method>_*` args out of `sys.argv`, (b) installs
   the patch(es) on the relevant upstream classes/functions, (c) optionally swaps in a
   `sdm_logging.SDMPlasticityLogger` subclass if the method needs extra per-step/per-task fields
   (mirror `sdm_logging/nga_callback.py:NGAPlasticityLogger`), (d) writes its own
   `<method>_config.json` under `runs/<run_id>/` for provenance, then (e) does
   `sys.argv = [sys.argv[0]] + rest; runpy.run_path("run_logged.py", run_name="__main__")`.
   `run_variant.py` and `run_nga.py` are both < 90 lines and are the two templates to copy.
2. **If the method needs no patch at all** (e.g. a pure hyperparameter sweep of something
   `run_logged.py` already exposes, like the SDMLP lines above, or a new CLI flag added to
   `run_logged.py` itself — see its `--n_data_splits`/`--split_subdir` flags): just add queue
   lines calling `run_logged.py` directly.
3. Either way, add lines to a queue file, point a launcher at it, `salloc` the right number of
   nodes, and every existing analysis path (this session's forgetting/lifetime-sparsity/accuracy
   computations, `sdm_logging/summarize.py`, `scripts/make_results.py`) works against the
   resulting `runs/<run_id>/` with zero changes, because the run-directory schema is the same
   regardless of entry point.

## Known rough edges

- Queue files, launchers, and workers all assume one queue line fits on one GPU for the full
  real schedule. A method with a much heavier per-run cost would need its own `--time`/node-count
  math, not a structural change.
- `NGA_QUEUE_FILE`/`NGA_PYTHON` are the only env vars the launcher/worker pair reads; they're
  named `NGA_*` for historical reasons (written for NGA first) but are not NGA-specific — reusing
  them for an SDMLP-only queue (as `schedulelen_queue.txt` does) is intentional, not a hack.
- `stageC_launch_rest.sh`'s 4-splits-per-GPU sharing is a throughput/cost tradeoff (4x slower
  per split, 4x fewer GPUs) — use the plain `_ordinal` pair unless specifically running the
  5-random-split robustness check that motivated it.
