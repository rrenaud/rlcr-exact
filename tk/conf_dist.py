"""Confidence distributions from tk/dump_dev.py dumps: stated-value histogram (on / off the rlcr11 list), Brier raw vs
after isotonic recalibration (5-fold cross-fitted, so the gap is calibration loss, not overfit), reliability bins, and
the per-position logprob of each row's top candidate's 9 tokens (where a candidate's mass actually sits).

usage: conf_dist.py DUMP.jsonl [...] [--json OUT.json]
"""
import argparse, collections, json, os
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

POS = ["first", ".", "digit", "<", "/", "confidence", ">", "end_message", "end_sampling"]


def iso_cv(c, y, k=5):
    out = np.empty_like(c)
    for tr, te in KFold(min(k, len(c)), shuffle=True, random_state=0).split(c):
        out[te] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(c[tr], y[tr]).predict(c[te])
    return out


def cv(fit_pred, x, y, k=5):
    out = np.empty(len(x))
    for tr, te in KFold(min(k, len(x)), shuffle=True, random_state=0).split(x):
        out[te] = fit_pred(x[tr], y[tr], x[te])
    return out


def systems(g):
    """Brier / AUROC of confidence readouts and their cross-fitted recalibrations, on rows with a stated value and q.
    'exact readout' = E_q[c] over the 11 listed candidates, renormalized (the quantity the exact objective trains)."""
    from sklearn.linear_model import LogisticRegression
    g = [r for r in g if r["cand_lp"]]
    c, y = np.array([r["conf"] for r in g]), np.array([r["y"] for r in g])
    lq = np.array([[sum(x) for x in r["cand_lp"]] for r in g]); w = np.exp(lq - lq.max(1, keepdims=True))
    e = (w * np.array([i / 10 for i in range(11)])).sum(1) / w.sum(1)
    iso = lambda xt, yt, xs: IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(xt, yt).predict(xs)
    lg = lambda v: np.log(np.clip(v, 1e-3, 1 - 1e-3) / (1 - np.clip(v, 1e-3, 1 - 1e-3)))[:, None]
    platt = lambda xt, yt, xs: LogisticRegression(C=1e6).fit(lg(xt), yt).predict_proba(lg(xs))[:, 1]
    def binning(xt, yt, xs, nb=10):
        b = lambda v: np.minimum((v * nb).astype(int), nb - 1)
        m = np.array([yt[b(xt) == j].mean() if (b(xt) == j).any() else yt.mean() for j in range(nb)])
        return m[b(xs)]
    const = lambda xt, yt, xs: np.full(len(xs), yt.mean())
    out = {}
    for name, pred in [("constant (base rate)", cv(const, c, y)), ("stated, raw", c), ("stated + Platt", cv(platt, c, y)),
                       ("stated + 10-bin", cv(binning, c, y)), ("stated + isotonic", cv(iso, c, y)),
                       ("exact readout, raw", e), ("exact readout + isotonic", cv(iso, e, y))]:
        out[name] = dict(brier=float(np.mean((pred - y) ** 2)),
                         auroc=float(roc_auc_score(y, pred)) if 0 < y.mean() < 1 and pred.std() > 0 else 0.5)
    return dict(n=len(g), systems=out)


def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    g = [r for r in rows if r["conf"] is not None]
    c, y = np.array([r["conf"] for r in g]), np.array([r["y"] for r in g])
    ci = iso_cv(c, y)
    fit = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(c, y)
    vals = collections.Counter(r["conf_text"].strip() for r in g)
    bins = []
    for lo in np.arange(0, 1, 0.1):
        m = (c >= lo) & ((c < lo + 0.1) if lo < 0.89 else (c <= 1))
        if m.sum():
            bins.append(dict(lo=round(lo, 1), n=int(m.sum()), conf=float(c[m].mean()), acc=float(y[m].mean())))
    # per-position mean logprob of each row's most likely candidate, and the tail (positions 3..8) mass
    lp = [np.array(r["cand_lp"][int(np.argmax([sum(x) for x in r["cand_lp"]]))]) for r in rows if r["cand_lp"]]
    lp = np.array(lp)
    listed = [float(np.exp([sum(x) for x in r["cand_lp"]]).sum()) for r in rows if r["cand_lp"]]
    return dict(name=os.path.basename(path).removesuffix(".jsonl"), n=len(rows), parsed=len(g),
                acc=float(np.mean([r["y"] for r in rows])), onlist=float(np.mean([r["onlist"] is not None for r in rows])),
                mean_conf=float(c.mean()), brier=float(np.mean((c - y) ** 2)), brier_iso_cv=float(np.mean((ci - y) ** 2)),
                auroc=float(roc_auc_score(y, c)) if 0 < y.mean() < 1 else float('nan'), n_values=len(vals), values=dict(vals.most_common()),
                iso_curve=dict(x=[float(v) for v in fit.X_thresholds_], y=[float(v) for v in fit.y_thresholds_]),
                bins=bins, pos_mean_lp=dict(zip(POS, lp.mean(0).round(4).tolist())),
                tail_mass_mean=float(np.exp(lp[:, 3:].sum(1)).mean()), listed_mass_mean=float(np.mean(listed)),
                ladder=systems(g))


ap = argparse.ArgumentParser(); ap.add_argument("dumps", nargs="+"); ap.add_argument("--json")
a = ap.parse_args()
S = [summarize(p) for p in a.dumps]
for s in S:
    print(f"\n== {s['name']}: n {s['n']}, parsed {s['parsed']}, acc {s['acc']:.3f}, on-list {s['onlist']:.3f}, "
          f"mean conf {s['mean_conf']:.3f}")
    print(f"   Brier raw {s['brier']:.4f}  isotonic (5-fold) {s['brier_iso_cv']:.4f}  AUROC {s['auroc']:.3f}  "
          f"distinct values {s['n_values']}")
    print("   values:", ", ".join(f"{k}:{v}" for k, v in list(s["values"].items())[:14]))
    print("   reliability:", "  ".join(f"[{b['lo']:.1f}) n{b['n']} c{b['conf']:.2f} a{b['acc']:.2f}" for b in s["bins"]))
    print("   top-candidate mean logprob by position:", s["pos_mean_lp"])
    for k, v in s["ladder"]["systems"].items():
        print(f"   {k:26s} Brier {v['brier']:.4f}  AUROC {v['auroc']:.3f}")
    print(f"   tail mass (positions 4-9) {s['tail_mass_mean']:.4f}, listed mass {s['listed_mass_mean']:.3f}")
if a.json:
    json.dump(S, open(a.json, "w"), indent=1)
