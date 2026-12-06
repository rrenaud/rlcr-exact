#!/bin/bash
# Export finished gpuq runs into runs/ (scripts/export_runs.py) and push them to origin/main.
#
# Runs from a dedicated detached worktree so it never touches anyone's working tree or index: each call resets the
# worktree to origin/main, exports runs not yet in runs/ (EXPORT.json markers make it idempotent), commits only
# runs/, and pushes HEAD:main. A failed push is simply redone from fresh origin/main on the next call.
# Run by the rlcr-runs-sync.timer systemd user unit (scripts/systemd/, install with scripts/install_runs_sync.sh);
# run it by hand to export a run that just finished without waiting for the timer.
set -euo pipefail
REPO=${RUNS_SYNC_REPO:-/home/rrenaud/rlcr-exact}
WT=${RUNS_SYNC_WORKTREE:-/home/rrenaud/rlcr-runs-sync}
BRANCH=${RUNS_SYNC_BRANCH:-main}
PY=/usr/bin/python3

exec 9>"${XDG_RUNTIME_DIR:-/tmp}/rlcr-runs-sync.lock"
flock -n 9 || { echo "runs_sync: another sync is running"; exit 0; }

git -C "$REPO" fetch -q origin "$BRANCH"
if ! git -C "$WT" rev-parse --git-dir >/dev/null 2>&1; then
  git -C "$REPO" worktree prune
  git -C "$REPO" worktree add -q --detach "$WT" "origin/$BRANCH"
fi
cd "$WT"
git fetch -q origin "$BRANCH"
git reset -q --hard "origin/$BRANCH"
git clean -fdq -- runs

summary=$(mktemp)
trap 'rm -f "$summary"' EXIT
# shellcheck disable=SC2086  # RUNS_SYNC_EXPORT_ARGS is a word list, e.g. "--experiment X --limit 2" for smokes
nice -n 10 "$PY" scripts/export_runs.py --root "$WT" --summary "$summary" ${RUNS_SYNC_EXPORT_ARGS:-}

git add -A runs
if git diff --cached --quiet; then
  echo "runs_sync: nothing new"
  exit 0
fi
msg=$("$PY" - "$summary" <<'EOF'
import json, sys, collections
new = json.load(open(sys.argv[1]))
def res(r):
    if r.get("dev_step") is None:
        return r["status"]
    return f"{r['status']}, dev step{r['dev_step']} Brier {r['dev_brier']:.3f} AUROC {r['dev_auroc']:.3f}"
if len(new) == 1:
    r = new[0]
    print(f"runs: {r['experiment']} {r['run_id']} {res(r)}")
else:
    c = collections.Counter(r["experiment"] for r in new)
    head = ", ".join(f"{e} x{n}" for e, n in c.most_common(4)) + (", ..." if len(c) > 4 else "")
    print(f"runs: export {len(new)} runs ({head})" if new else "runs: refresh catalog")
    print()
    for r in new:
        print(f"- {r['experiment']} {r['run_id']}: {(r['description'] or '')[:80]} [{res(r)}]")
print()
print("Automatic export by scripts/runs_sync.sh")
EOF
)
git commit -q -m "$msg"
for attempt in 1 2 3; do
  if git push -q origin "HEAD:$BRANCH"; then
    echo "runs_sync: pushed $(git log -1 --format='%h %s')"
    exit 0
  fi
  sleep $((attempt * 5))
  git fetch -q origin "$BRANCH"
  git rebase -q "origin/$BRANCH" || { git rebase --abort; break; }
done
echo "runs_sync: push failed; the next call redoes the export from origin/$BRANCH" >&2
exit 1
