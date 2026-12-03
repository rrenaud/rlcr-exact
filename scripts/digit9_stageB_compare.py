import gzip, json, re, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.isotonic import IsotonicRegression
D = "/data/gpuq-runs/rrenaud"
RUNS = {"d9 exact": f"{D}/digit9-prereg-B/run-20261201T051134Z-f4ce4fc0e4", "r11 exact": f"{D}/rlcr-prereg-B/run-20261103T222845Z-924698fd06",
        "d9 sampled": f"{D}/digit9-prereg-B/run-20261201T051134Z-517ab6a63f", "r11 sampled": f"{D}/rlcr-prereg-B/run-20261103T222845Z-c337eaf8f4"}
import os
# lr probes (B2 exact s202, digit9-stop); included once their prereg_eval reaches step 600
for _n, _r in [("d9 exact 2xlr", "run-20261202T024229Z-47ca686e45"), ("d9 exact 4xlr", "run-20261202T024229Z-ae740d1928")]:
    if os.path.exists(f"{D}/digit9-prereg-B/{_r}/prereg_eval/dev_step600.jsonl.gz"): RUNS[_n] = f"{D}/digit9-prereg-B/{_r}"
def conf(t):
    f = re.findall(r"<confidence>(.*?)</confidence>", t, re.S)
    try: c = float(f[-1].strip())
    except Exception: return 0.0
    return c if 0 <= c <= 1 else 0.0
def load(run, step):
    rows = {}
    for l in gzip.open(f"{run}/prereg_eval/dev_step{step}.jsonl.gz", "rt"):
        r = json.loads(l); rows[r["id"]] = (conf(r["outputs"][0]), r["correct"][0], r["format_ok"][0])
    return rows
def decomp(c, y):
    yb = y.mean(); res = rel = 0
    for v in np.unique(c):
        m = c == v; res += m.mean() * (y[m].mean() - yb) ** 2; rel += m.mean() * (v - y[m].mean()) ** 2
    return res, rel
def iso_cv(c, y, k=5, seed=0):
    idx = np.random.RandomState(seed).permutation(len(c)); out = np.empty(len(c))
    for f in range(k):
        te = idx[f::k]; tr = np.setdiff1d(idx, te)
        out[te] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(c[tr], y[tr]).predict(c[te])
    return np.mean((out - y) ** 2)
steps = list(range(50, 601, 50)); late = [400, 450, 500, 550, 600]
data = {n: {s: load(r, s) for s in steps} for n, r in RUNS.items()}
ids = sorted(set.intersection(*[set(data[n][600]) for n in RUNS]))
def arr(n, s): return np.array([data[n][s][i][0] for i in ids]), np.array([data[n][s][i][1] for i in ids]), np.array([data[n][s][i][2] for i in ids])
print("questions", len(ids))
print("step  " + "  ".join(f"{n:>24}" for n in RUNS)); print("      " + "  ".join(f"{'brier  auroc  acc   fmt':>24}" for n in RUNS))
summ = {n: [] for n in RUNS}
for s in steps:
    line = f"{s:4d}  "
    for n in RUNS:
        c, y, fo = arr(n, s); b = np.mean((c - y) ** 2); a = roc_auc_score(y, c); res, rel = decomp(c, y); iso = iso_cv(c, y)
        summ[n].append(dict(step=s, brier=b, auroc=a, acc=y.mean(), fmt=fo.mean(), res=res, rel=rel, iso=iso, lv=len(np.unique(c))))
        line += f"{b:.3f} {a:.3f} {y.mean():.3f} {fo.mean():.3f}  "
    print(line)
print("\nlate window (steps 400-600) means:")
for n in RUNS:
    L = [d for d in summ[n] if d["step"] in late]
    print(f"{n:12s} " + " ".join(f"{k} {np.mean([d[k] for d in L]):.4f}" for k in ["brier", "auroc", "res", "rel", "iso", "acc", "fmt", "lv"]))
# paired by question, late-window mean squared error, bootstrap over questions
def se_late(n):
    return np.mean([(arr(n, s)[0] - arr(n, s)[1]) ** 2 for s in late], 0)
B = 4000; rng = np.random.RandomState(1)
def boot(diff):
    bs = [diff[rng.randint(0, len(diff), len(diff))].mean() for _ in range(B)]
    return f"{diff.mean():+.4f} [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]"
print("\npaired per-question late-window Brier diffs (95% bootstrap over questions; seed noise NOT included):")
for a, b in [*[(n, m) for n in RUNS if "xlr" in n for m in ("r11 exact", "d9 exact")], ("d9 exact", "r11 exact"), ("d9 sampled", "r11 sampled"), ("d9 exact", "d9 sampled"), ("r11 exact", "r11 sampled")]:
    print(f"  {a} - {b}: {boot(se_late(a) - se_late(b))}")
dd = (se_late("d9 exact") - se_late("d9 sampled")) - (se_late("r11 exact") - se_late("r11 sampled"))
print(f"  (exact-sampled gap) d9 - r11: {boot(dd)}")
json.dump(summ, open("docs/digit9_stageB.json", "w"))
