# Project memory

## Commit eval data after every finished run

GPU runs go through the local `gpuq` queue, and their outputs live only on the GPU box
(`/data/gpuq-runs/rrenaud/<experiment>/<run-id>/`). Cloud sessions can't read that, so every new run's eval data must be
committed to git as soon as the run finishes (success or failure). Don't let results build up uncommitted.

For each run that finishes:
1. Copy into `runs/<experiment>/<run-id>/`:
   - `prereg_eval/*.json`: per-checkpoint metrics, always (small);
   - the train records / metrics log and the exact command, args or config (CID, arm, seed, lr, W, scorer, LR_MULT);
   - `prereg_eval/*.jsonl.gz` completions only if the run's total is under ~5 MB; otherwise list their paths in a
     `MISSING.txt` in that same `runs/<experiment>/<run-id>/` folder.
   - Never copy adapters, checkpoints, caches or anything with secrets.
2. Append one line to `runs/INDEX.md`: date, experiment, run-id, what it was (e.g. "bits4 exact MSB-first s202"),
   status (ok / failed / preempted), and the headline late-window dev Brier / AUROC if it was scored.
3. Commit (`runs: <experiment> <run-id> <one-line result>`) and push the current branch.

A failed or preempted run still gets its partial eval files and an INDEX line, so that what happened is on record.
