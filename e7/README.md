# E7: final results sweep (start here)

Everything for running the final-results sweep on a second machine and adding a method to it.

| File | For |
|---|---|
| [`GUIDE.md`](GUIDE.md) | You: the evaluation (including what ρ is), setup, running file B, adding your method, what to send back |
| [`AGENT_PROMPT.md`](AGENT_PROMPT.md) | Your coding agent: paste it in; it verifies this machine and your method match the shared evaluation and reports back |

Quick start:
```bash
git clone -b plasticity-experiments https://github.com/rohanrrb/SDMContinualLearner.git && cd SDMContinualLearner
curl -L -o e7_data.tar.gz https://github.com/rohanrrb/SDMContinualLearner/releases/download/e7-data/e7_data.tar.gz   # data is not in git (GitHub release e7-data, 417 MB)
tar -xzf e7_data.tar.gz
uv venv -p 3.9 .venv && uv pip install --python .venv/bin/python -r requirements.lock.txt
.venv/bin/python scripts/env_lock.py        # expect: env lock OK, lock sha256 e21d643a57b54560
.venv/bin/python scripts/golden_check.py    # expect: PASS (exact)
```

The tools it refers to live in the usual places: `scripts/env_lock.py` (environment / code / data lock),
`scripts/golden_check.py` (cross-machine reproducibility), `scripts/make_ks_jobs.py` and
`scripts/ks_jobs_{A,B}.txt` (job files), `analysis/e7_results.py` (scoring). Protocol and pre-registered
metrics: `EXPERIMENTS.md`, section "Final results: k × ρ sweep (E7)".
