#!/bin/bash
# Install and start the systemd user timer that runs scripts/runs_sync.sh every 15 minutes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p ~/.config/systemd/user
for u in rlcr-runs-sync.service rlcr-runs-sync.timer; do
  ln -sf "$here/systemd/$u" ~/.config/systemd/user/$u
done
systemctl --user daemon-reload
systemctl --user enable --now rlcr-runs-sync.timer
systemctl --user list-timers rlcr-runs-sync.timer --no-pager
