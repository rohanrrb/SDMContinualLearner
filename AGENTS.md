# Notes for coding agents

Read `EXPERIMENTS.md` first. It lists every experiment in this fork (commands, settings, results,
run ids), every file the fork adds, and the run-directory format.

- Upstream code (everything not listed in `EXPERIMENTS.md` under "What this fork adds") is
  unmodified from TrentBrick/SDMContinualLearner @ 948cac16. Keep it that way: put new behaviour
  in the fork's own files.
- Evaluate every new method on the four-setting grid in `EXPERIMENTS.md` ("Evaluation grid":
  Pretrain / No-pretrain × k=10 / k=1, fixed settings, 5 splits) and add a row to its results
  table. Change only the method.
- Logging must not change training (`docs/LOGGING_SPEC.md`, hard rules). Task boundaries are for
  evaluation and logging only.
- Short-schedule runs (E2: 50 pre-training epochs, 200 CL epochs per task) are comparable only
  with each other, not with E1 or the paper.
