# Run index (one line per finished gpuq run; see CLAUDE.md)

| date | experiment | run-id | what | status | dev Brier / AUROC |
|---|---|---|---|---|---|
| 2026-12-06 | rlcr-digit-head-A | run-20261206T180822Z-8030eeaf4f | smoke A2 exact hd0.01 @70ba656 | failed (Adam param-group list shadowed data `groups`; fixed bf82b5c) | — |
| 2026-12-06 | rlcr-digit-head-A | run-20261206T181000Z-e53ff746fd | smoke A2 exact hd0.01 @bf82b5c, 4 steps | ok | step4 0.415 / 0.559 (smoke, not meaningful) |
