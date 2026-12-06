"""Var_q[R] against dev Brier for one replicated prereg config (default: Stage B, B0, sampled: the original seed
and its replicate seeds B0r1..B0r4).

Var_q[R] is the training log's snr_noise_var: the mean over rollouts of the variance a sampled confidence adds to the
reward, logged every 10 steps by train_frozen.py. At each checkpoint step s it is averaged over the train records in
(s - window, s]. Dev Brier is prereg_eval's dev_step<s>.json.

usage: plot_varq_brier.py [--root runs] [--stage B] [--cid B0] [--arm sampled] [--out varq_brier.png]
"""
import argparse
import glob
import gzip
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="runs", help="runs/ (the export on main) or /data/gpuq-runs/rrenaud on the box")
ap.add_argument("--stage", default="B")
ap.add_argument("--cid", default="B0")
ap.add_argument("--arm", default="sampled")
ap.add_argument("--window", type=int, default=50, help="steps of train records averaged before each checkpoint")
ap.add_argument("--key", default="snr_noise_var", help="train-record field to plot (snr_noise_var = mean Var_q[R])")
ap.add_argument("--linear", action="store_true", help="linear Var_q axis (default log: it collapses ~50x by step 100)")
ap.add_argument("--out", default="varq_brier.png")
args = ap.parse_args()

runs = []
for d in sorted(glob.glob(os.path.join(args.root, f"rlcr-prereg-{args.stage}", "run-*"))):
    try:
        desc = json.load(open(os.path.join(d, "manifest.json")))["description"]
    except (OSError, KeyError, ValueError):
        continue
    hit = re.match(rf"prereg@\S+ ({re.escape(args.cid)}(?:r\d+)?) {args.arm}(?: \[.*\])?$", desc)
    if not hit:
        continue
    train = {}
    for f in glob.glob(os.path.join(d, "train_*.jsonl")) + glob.glob(os.path.join(d, "train_*.jsonl.gz")):
        for line in (gzip.open if f.endswith(".gz") else open)(f, "rt"):
            e = json.loads(line)
            if e.get("event") == "train" and args.key in e:
                train[e["step"]] = e[args.key]  # the last record wins (a step redone after a resume)
    dev = {}
    for f in glob.glob(os.path.join(d, "prereg_eval", "dev_step*.json")):
        dev[int(re.search(r"dev_step(\d+)\.json$", f)[1])] = json.load(open(f))["brier"]
    pts = []
    for s in sorted(dev):
        v = [x for t, x in train.items() if s - args.window < t <= s]
        if v:
            pts.append((s, float(np.mean(v)), dev[s]))
    runs.append(dict(name=hit[1], run=os.path.basename(d), pts=pts))
    print(f"{hit[1]:6s} {os.path.basename(d)}  {len(train)} train records, {len(dev)} dev evals, {len(pts)} points")

if not runs:
    raise SystemExit(f"no runs matching '{args.cid}[rN] {args.arm}' under {args.root}/rlcr-prereg-{args.stage}")
runs.sort(key=lambda r: r["name"])

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for r in runs:
    if not r["pts"]:
        continue
    s, v, b = map(np.array, zip(*r["pts"]))
    label = f"{r['name']} ({r['run'][-10:]})"
    ln, = axes[0].plot(v, b, "-", alpha=0.5)
    sc = axes[0].scatter(v, b, c=s, cmap="viridis", s=30, zorder=3)
    axes[0].annotate(f"{s[-1]}", (v[-1], b[-1]), fontsize=7, color=ln.get_color())
    ln.set_label(label)
    axes[1].plot(s, v, "o-", color=ln.get_color(), ms=3, label=label)
    axes[2].plot(s, b, "o-", color=ln.get_color(), ms=3, label=label)
fig.colorbar(sc, ax=axes[0], label="step")
axes[0].set(xlabel=f"Var_q[R] ({args.key}, mean of the {args.window} steps before)", ylabel="dev Brier",
            title=f"Stage {args.stage} {args.cid} {args.arm}: Var_q[R] vs dev Brier")
axes[1].set(xlabel="step", ylabel="Var_q[R]", title="Var_q[R] by step")
axes[2].set(xlabel="step", ylabel="dev Brier", title="dev Brier by step")
if not args.linear:
    axes[0].set_xscale("log"); axes[1].set_yscale("log")
for a in axes:
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print("wrote", args.out)
