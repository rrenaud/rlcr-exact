"""Time-matched exact vs sampled comparison on the same dev spots (tk_poker_eval.py outputs, k completions per spot).

Oracle target y = P(stated answer right) = p_win for "yes", 1 - p_win for "no". Implied P(win) = c for "yes", 1 - c for
"no" (answer-independent skill measure). Reports per arm: finished rate, Brier vs oracle on finished completions and the
constant on the same completions, Spearman of implied P(win) vs p_win; on spots both arms finished: paired per-spot Brier
difference with a bootstrap CI; full coverage: an unfinished completion counts as "yes" at 0.5.
usage: tm_compare.py A.jsonl.gz B.jsonl.gz
"""
import gzip, json, sys, collections
import numpy as np
from scipy.stats import spearmanr


def load(path):
    R = [json.loads(l) for l in gzip.open(path, "rt")]
    for r in R:
        ok = r["format_ok"] and r["answer"] in ("yes", "no")
        r["ok"] = ok
        p = r["p_win"]
        if ok:
            c = r["conf_text"]; yes = r["answer"] == "yes"
            r["y"] = p if yes else 1 - p; r["c"] = c; r["imp"] = c if yes else 1 - c
        r["sq_full"] = (r["c"] - r["y"]) ** 2 if ok else (0.5 - p) ** 2
    return R


def summary(R, name):
    ok = [r for r in R if r["ok"]]
    c = np.array([r["c"] for r in ok]); y = np.array([r["y"] for r in ok])
    out = dict(arm=name, completions=len(R), finished=len(ok) / len(R), says_no=np.mean([r["answer"] == "no" for r in ok]),
               mean_tokens=np.mean([r["tokens"] for r in R]), brier=np.mean((c - y) ** 2), const=np.var(y),
               spearman_imp_pwin=spearmanr([r["imp"] for r in ok], [r["p_win"] for r in ok])[0],
               spearman_c_y=spearmanr(c, y)[0], brier_full=np.mean([r["sq_full"] for r in R]))
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def per_spot(R, key):
    d = collections.defaultdict(list)
    for r in R:
        if key == "sq_full" or r["ok"]:
            d[r["id"]].append((r["c"] - r["y"]) ** 2 if key == "sq" else r["sq_full"])
    return {k: np.mean(v) for k, v in d.items()}


A, B = load(sys.argv[1]), load(sys.argv[2])
na, nb = sys.argv[1].split("/")[-1].split(".")[0], sys.argv[2].split("/")[-1].split(".")[0]
for R, n in [(A, na), (B, nb)]:
    print(json.dumps(summary(R, n)))
rng = np.random.default_rng(0)
for key in ["sq", "sq_full"]:
    a, b = per_spot(A, key), per_spot(B, key)
    ids = sorted(set(a) & set(b)); d = np.array([a[i] - b[i] for i in ids])
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    print(json.dumps(dict(metric="spots both finished" if key == "sq" else "full coverage (unfinished = yes @0.5)",
                          spots=len(ids), **{f"brier_{na}": round(float(np.mean([a[i] for i in ids])), 4),
                                             f"brier_{nb}": round(float(np.mean([b[i] for i in ids])), 4)},
                          diff=round(float(d.mean()), 4), ci95=[round(float(x), 4) for x in np.percentile(boots, [2.5, 97.5])])))
