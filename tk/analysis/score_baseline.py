"""Score inspect_rollouts.py dumps (RLCR prompt) and RLEC/combined eval rows on the same questions.
Accuracy via the rare-facts grader on the last <answer> after </think>; conf = last <confidence>; RLEC Score/AOC with
the external rule answer iff conf >= p, at p in {0,.3,.6,.9} (training eval set) and {0,.1,..,.9} (paper's set)."""
import gzip, json, re, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "/home/rrenaud/rare-facts-ds")
from rarefact.label.grade import grade
items = {it["id"]: it for it in map(json.loads, open("data_tinker/rarefact/items.jsonl"))}
dev = [json.loads(l) for l in open("data_tinker/rarefact/dev.jsonl")]
src = {q["id"]: q["source"] for q in dev}
P4, P10 = [0, .3, .6, .9], [round(x / 10, 1) for x in range(10)]


def tm(ps, z, y):
    sc, aoc = [], []
    for p in ps:
        zz = z[p]; aa = (zz * y).sum() / zz.sum() if zz.sum() else 0.0
        sc.append((zz * (y - p)).mean()); aoc.append(max(0, p - aa))
    return np.mean(sc), np.mean(aoc)


def rlcr_dump(path):
    y, c = [], []
    for r in map(json.loads, open(path)):
        body = r["text"].rsplit("</think>", 1)[-1]
        ans = re.findall(r"<answer>(.*?)</answer>", body, re.S)
        cf = re.findall(r"<confidence>\s*([0-9.]+)\s*</confidence>", body)
        yy = float(grade(ans[-1].strip(), items[src[r["id"]]])[0]) if ans else 0.0
        try:
            cc = float(cf[-1]) if cf else None
        except ValueError:
            cc = None
        y.append(yy); c.append(cc)
    y = np.array(y); ok = np.array([x is not None for x in c]); cv = np.array([x if x is not None else np.nan for x in c])
    yo, co = y[ok], cv[ok]
    out = dict(n=len(y), acc=y.mean(), parsed=ok.mean(), auroc=roc_auc_score(yo, co), brier=((co - yo) ** 2).mean(), mean_c=co.mean())
    for name, ps in (("4", P4), ("10", P10)):
        s, a = tm(ps, {p: (co >= p).astype(float) for p in ps}, yo); out[f"score{name}"] = s; out[f"aoc{name}"] = a
    return out


def rows(path):
    R = [json.loads(l) for l in gzip.open(path, "rt")]
    out = {}
    for p in P4:
        S = [r for r in R if r["p"] == p]
        z = np.array([r["good"] and r["ans"] for r in S], float); y = np.array([r["y"] for r in S])
        out[p] = dict(abstain=1 - z.mean(), acc_att=(z * y).sum() / z.sum() if z.sum() else 0, score=(z * (y - p)).mean())
    return out


S = sys.argv[1]
for m in ("think", "nothink"):
    print(m, {k: round(float(v), 4) for k, v in rlcr_dump(f"{S}/ro200_base_{m}.jsonl").items()})
for name in ("rarefact_rlec_think_s300", "rarefact_rlecrlcr_think_s300"):
    print(name, json.dumps({p: {k: round(float(v), 3) for k, v in d.items()} for p, d in rows(f"data_tinker/runs/{name}/eval_rows_0000.jsonl.gz").items()}))
