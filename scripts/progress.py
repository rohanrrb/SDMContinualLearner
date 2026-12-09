"""Progress bar for a job file: python scripts/progress.py [scripts/ks_jobs_A.txt]
Per-run progress comes from epoch records in metrics.jsonl (CL runs, 10,000 epochs) or eval records in
iid_metrics.jsonl (joint runs, 2,000 epochs). The logger writes in 1 MB chunks, so running runs lag a little."""
import json, os, sys, time

Q = sys.argv[1] if len(sys.argv) > 1 else "scripts/ks_jobs_A.txt"
ids = [l.split()[0] for l in open(Q) if l.strip() and not l.startswith("#")]
done = {l.split()[2] for l in open(f"runs/queue_{os.path.basename(Q)[8:-4]}.out") if " done " in l} \
    if os.path.exists(f"runs/queue_{os.path.basename(Q)[8:-4]}.out") else set()


def frac(i):
    if i in done:
        return 1.0
    if "_iid_" in i:
        f = f"runs/{i}/iid_metrics.jsonl"
        if not os.path.exists(f):
            return 0.0
        last = [l for l in open(f) if '"eval"' in l]
        return (json.loads(last[-1])["epoch"] + 1) / 2000 if last else 0.0
    f = f"runs/{i}/metrics.jsonl"
    if not os.path.exists(f):
        return 0.0
    return min(sum(1 for l in open(f) if '"type": "epoch"' in l) / 10000, 0.999)


fr = [frac(i) for i in ids]
running = sum(1 for x in fr if 0 < x < 1)
tot = sum(fr) / len(ids)
W = 40
bar = "█" * int(tot * W) + "░" * (W - int(tot * W))
starts = [os.path.getmtime(f"runs/{i}/config.json") for i in ids if os.path.exists(f"runs/{i}/config.json")]
eta = ""
if starts and tot > 0.02:
    el = time.time() - min(starts)
    eta = f"  elapsed {el/3600:.1f} h, ~{el*(1-tot)/tot/3600:.1f} h left"
print(f"{os.path.basename(Q)}  {bar} {100*tot:5.1f}%  {len(done)}/{len(ids)} done, {running} running{eta}")
