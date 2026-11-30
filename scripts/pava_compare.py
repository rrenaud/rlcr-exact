import sys, glob, json, os, re
import numpy as np
sys.path.insert(0, os.path.expanduser("~/rlcr-iso-data/scripts"))
from isotonic_analysis import load_completions, iso_fit, iso_apply, auroc
R = "/data/gpuq-runs/rrenaud"
pairs = [("A0 exact", "rlcr-online-pava/run-20261128T150000Z-1e2209ada1", "rlcr-prereg-A/run-20261103T222843Z-200eb082f1"),
         ("A0 sampled", "rlcr-online-pava/run-20261128T150000Z-148a51604a", "rlcr-prereg-A/run-20261103T222843Z-7cacfb9fe6"),
         ("B2 exact", "rlcr-online-pava/run-20261128T150000Z-3100078087", "rlcr-prereg-B/run-20261103T222845Z-924698fd06"),
         ("B2 sampled", "rlcr-online-pava/run-20261128T150000Z-6c52551be3", "rlcr-prereg-B/run-20261103T222845Z-dbf0c5a301")]
def crossfit(c, y, seed=0):
    rng = np.random.default_rng(seed); out = np.zeros_like(c)
    idx = rng.permutation(len(c)); f = np.array_split(idx, 5)
    for k in range(5):
        tr = np.concatenate([f[j] for j in range(5) if j != k])
        out[f[k]] = iso_apply(iso_fit(c[tr], y[tr]), c[f[k]])
    return out
def stats(run, step, pava=False):
    p = f"{R}/{run}/prereg_eval/dev_step{step}.jsonl.gz"
    if not os.path.exists(p): return None
    d = load_completions(p); ids = sorted(d)
    y = np.array([d[i][0] for i in ids]); c = np.array([d[i][1] for i in ids])
    o = dict(acc=y.mean(), conf=c.mean(), brier=((c-y)**2).mean(), auroc=auroc(c, y),
             iso=((crossfit(c, y)-y)**2).mean(), sd=c.std())
    if pava:
        pj = glob.glob(f"{R}/{run}/checkpoints/*/step{step}/pava.json")
        if pj:
            j = json.load(open(pj[0])); t = np.interp(c, j["bins"], j["pava_table"])
            o["online"] = ((t-y)**2).mean(); o["gap"] = j["pava_gap"]
    return o
f = lambda x: "  -  " if x is None else f"{x:.3f}"
for name, run, base in pairs:
    print(f"\n## {name}   (pava | baseline)")
    print("step | acc        | mean conf  | sd conf    | Brier raw  | Brier iso(5-fold) | AUROC      | Brier thru online map | map gap")
    steps = sorted(int(re.search(r"step(\d+)", p).group(1)) for p in glob.glob(f"{R}/{run}/prereg_eval/dev_step*.json"))
    for s in steps:
        a, b = stats(run, s, True), stats(base, s)
        if b is None: b = {}
        g = lambda k: f"{f(a.get(k))} {f(b.get(k))}"
        print(f"{s:4d} | {g('acc')} | {g('conf')} | {g('sd')} | {g('brier')} | {g('iso')}       | {g('auroc')} | {f(a.get('online'))} | {f(a.get('gap'))}")
