"""Continue a finished run elsewhere (e.g. Prune -> Beast) from one of its saved stepN checkpoints, with the run's own
logged arguments, to check the training curve carries on. The args come from the run's exported train jsonl
(the "data" event); data paths are remapped under $RLCR_DATA; the run continues at step N+1 with the same question
order (train_frozen.py --start-step). Compare with compare_continuation.py.

usage: continue_run.py EXPORTED_RUN_DIR CKPT_STEPDIR START_STEP END_STEP [--save-steps a,b] [--dry-run]
  EXPORTED_RUN_DIR  runs/<experiment>/<run-id> (holds train_*.jsonl[.gz])
  CKPT_STEPDIR      that run's checkpoints/<name>/step<START_STEP> (adapter + optimizer.pt), copied here
Runs train_frozen.py with $PY (default: this interpreter), output in $GPUQ_RUN_DIR.
"""
import argparse, glob, gzip, json, os, re, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("run_dir"); ap.add_argument("ckpt"); ap.add_argument("start", type=int); ap.add_argument("end", type=int)
ap.add_argument("--save-steps", default=None)
ap.add_argument("--dry-run", action="store_true")
a, extra = ap.parse_known_args()
here = os.path.dirname(os.path.abspath(__file__))
f = [p for p in glob.glob(os.path.join(a.run_dir, "train_*.jsonl*")) if not p.endswith(".slim.jsonl.gz")][0]
opener = gzip.open if f.endswith(".gz") else open
args = next(r for r in map(json.loads, opener(f, "rt")) if r.get("event") == "data")["args"]
src = open(os.path.join(here, "train_frozen.py")).read()
flags = set(re.findall(r'add_argument\("(--[a-z0-9-]+)"', src))
store_true = set(re.findall(r'add_argument\("(--[a-z0-9-]+)",\s*action="store_true"', src))
data = os.environ.get("RLCR_DATA", "/data/gpuq-runs/rrenaud")
over = dict(out=os.environ.get("GPUQ_RUN_DIR", "."), init_adapter=a.ckpt, start_step=a.start, steps=a.end, resume_every=0, eval_every=100000, skip_initial_eval=True,
            save_steps=a.save_steps if a.save_steps is not None else str(a.end), save_every=0)
cmd = [os.environ.get("PY", sys.executable), os.path.join(here, "train_frozen.py")]
for k, v in {**args, **over}.items():
    flag = "--" + k.replace("_", "-")
    if flag not in flags:
        print(f"skip {k}={v!r}: no such flag in this train_frozen.py", file=sys.stderr); continue
    if flag in store_true:
        cmd += [flag] if v else []
    elif v is None:
        continue
    else:
        cmd += [flag, str(v).replace("/data/gpuq-runs/rrenaud", data)]
cmd += extra
print(" ".join(cmd), flush=True)
if not a.dry_run:
    sys.exit(subprocess.call(cmd))
