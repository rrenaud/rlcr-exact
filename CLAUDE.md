# Project memory

## Run data is exported to `runs/` automatically

GPU runs go through the local `gpuq` queue, and their outputs live only on the GPU box
(Prune: `/data/gpuq-runs/rrenaud/<experiment>/<run-id>/`; Beast: `~/gpuq-runs/<experiment>/<run-id>/`). Cloud sessions can't read that, so every finished run (completed,
failed, cancelled after starting, or preempted) is exported to `runs/<experiment>/<run-id>/` on `main` automatically:
the `rlcr-runs-sync.timer` systemd user unit runs `scripts/runs_sync.sh` every 15 minutes, which runs
`scripts/export_runs.py` in a dedicated worktree (`~/rlcr-runs-sync`), commits only `runs/`, and pushes to
`origin/main`. Runs from any rlcr worktree are covered (scope: gpuq cwd under `~/rlcr-*`). Both Prune and Beast run the timer and push
to the same `runs/`; `catalog.csv` has a `host` column and is rebuilt from every exported folder, and INDEX.md lines of
non-Prune runs start with `[host]`.

- Don't hand-copy run files or hand-edit `runs/` anymore. To export a run that just finished without waiting, run
  `scripts/runs_sync.sh`. If the timer isn't installed (`systemctl --user list-timers`), run
  `scripts/install_runs_sync.sh`.
- `main` moves under you when runs finish: `git pull --rebase` before pushing.
- To change what's exported, edit `export_runs.py` and bump `EXPORTER_VERSION` (every run gets re-exported).

What a run folder holds:
- Tier 1: `manifest.json` (command, description, git rev, timestamps), `outcome.json`, `telemetry/summary.json`,
  log tails, small json (e.g. `prereg_eval/*.json` per-checkpoint metrics, configs), and every jsonl record file
  without completion text (train records, q records, scored rows), gzipped when large.
- Tier 2: `<name>.slim.jsonl.gz` for each completion file: the same rows with prompts, token ids and logprobs
  dropped and each completion replaced by its parsed last `<answer>` (`answers`) and `<confidence>` (`confs`).
  This is the per-question table for paired tests, bootstrap CIs, ensembles and the like.
- Tier 3: the raw completion files, when they total under ~5 MB for the run; otherwise their paths are in
  `MISSING.txt` (which also lists checkpoints, caches and binaries left on the box).
- `EXPORT.json`: what was exported. Never exported: adapters, checkpoints, optimizer state, top-K caches,
  per-second GPU telemetry. Text passes through a secret redactor.

Indexes: `runs/catalog.csv` (one row per run, machine-readable: status, git rev, description, command, last dev
checkpoint Brier/AUROC/acc, train args JSON) is regenerated on every export. `runs/INDEX.md` gets one auto-appended
line per run. Annotate a line by hand when the description doesn't say what the run was (e.g. "bits4 exact
MSB-first s202") or to note why it failed. The auto line's metric is the last dev checkpoint, not the
late-window mean.

## Viewpoint: KQuity through an RLCR lens (use sometimes, when the user is thinking about KQ)

KQuity (`rrenaud/KQuity`, Killer Queen win-probability) is a *state evaluator*: calibrated P(gold wins) from 52 on-screen
features. The RLCR lens asks for the other half, the *answer*: what is in the players' heads (plan, priority, intended
win condition), stated as a discrete choice plus a confidence and scored by a proper rule against what happens later.
- Policy over state eval: targets are "what will this team try next / which macro wins from here", not just P(win).
- Latent intent is not on screen, but its consequences are. Make synthetic targets an LLM can state and the event
  stream can verify (win condition type, next gate/queen kill/snail move within N s, berries in the next 30 s), or
  label plans in hindsight from the future and train a forward model to predict them from the present.
- Carry over RLCR lessons: use a small fixed vocabulary of plans so the distribution can be scored exactly; avoid
  targets the prompt already gives away (the math "tag copies analysis" dead end: an LLM that sees the win-prob number
  just copies it); let the win-prob model act as critic (a plan's value = change in P(win)); allow IDK (quiz show).
- Interacting beats reading: logged games give one action per state and no counterfactuals. Cheapest interactive form
  is a pause-predict-reveal forecasting game on real replays (Brier reward); next is a text macro-strategy game whose
  state is KQuity's features and whose dynamics are fit to the data.
