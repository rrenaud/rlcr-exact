"""Summarise digit_probe.py outputs: format, where the read position's mass goes, and calibration of the digit q.

Per file: exact-match accuracy; how the written confidence looks (one digit, a 0.x / 1.0 float, other) and whether
the completion stops right after </confidence>; at the read position, the mean mass on the digit tokens and the
most common read tokens; Brier and AUROC of E_q[d/9] (q renormalised over digits) and of the written confidence
(d/9 for one digit, the float for 0.x). Rollouts with no <confidence> count as format failures and drop out of
the calibration metrics.

usage: digit_probe_summary.py PROBE.jsonl [...]
"""
import collections, json, math, os, re, sys

import numpy as np
from sklearn.metrics import roc_auc_score

V = np.arange(10) / 9


def written(s):
    if s is None:
        return "none", None
    if re.fullmatch(r"\d", s):
        return "digit", int(s) / 9
    try:
        x = float(s)
    except ValueError:
        return "other", None
    return ("float", x) if 0 <= x <= 1 else ("other", None)


def calib(c, y):
    c, y = np.asarray(c), np.asarray(y)
    if len(c) == 0:
        return "n/a"
    auc = roc_auc_score(y, c) if 0 < y.mean() < 1 else float("nan")
    return f"Brier {np.mean((c - y) ** 2):.3f}  AUROC {auc:.3f}  mean {c.mean():.3f} (right {c[y == 1].mean():.3f} / wrong {c[y == 0].mean():.3f})  n {len(c)}"


for path in sys.argv[1:]:
    recs = [json.loads(l) for l in open(path)]
    y = np.array([r["y"] for r in recs])
    kinds = collections.Counter(written(r["stated"])[0] for r in recs)
    clean = np.mean([r["tail"] is not None and r["tail"].strip() == "" for r in recs])
    read = [r for r in recs if "top" in r]
    mass = np.array([sum(math.exp(v) for v in r["digit_logp"].values()) for r in read])
    first = collections.Counter(r["read_token"] for r in read)
    topmass = collections.defaultdict(float)
    for r in read:
        for t, v in r["top"].items():
            topmass[t] += math.exp(v) / len(read)
    eq, yq, ent = [], [], []
    for r in read:
        lp = np.full(10, -np.inf)
        for d, v in r["digit_logp"].items():
            lp[int(d)] = v
        if np.isfinite(lp).any():
            q = np.exp(lp - lp.max()); q /= q.sum()
            eq.append(float(q @ V)); yq.append(r["y"])
            ent.append(float(-(q[q > 0] * np.log(q[q > 0])).sum()))
    ws = [(written(r["stated"])[1], r["y"]) for r in recs if written(r["stated"])[1] is not None]
    print(f"== {os.path.basename(path)}: {len(recs)} rollouts, EM accuracy {y.mean():.3f}, truncated {np.mean([r['truncated'] for r in recs]):.3f}")
    print(f"   written confidence: " + ", ".join(f"{k} {v / len(recs):.3f}" for k, v in kinds.most_common())
          + f"; stops right after </confidence> {clean:.3f}")
    print(f"   read position found {len(read) / len(recs):.3f}; digit mass mean {mass.mean():.3f}, median {np.median(mass):.3f}, "
          f"<0.5 on {np.mean(mass < 0.5):.3f}")
    print(f"   sampled read token: " + ", ".join(f"{t!r} {c / len(read):.3f}" for t, c in first.most_common(6)))
    print(f"   mean prob at read:  " + ", ".join(f"{t!r} {p:.3f}" for t, p in sorted(topmass.items(), key=lambda x: -x[1])[:8]))
    print(f"   E_q[d/9] (renormalised over digits): {calib(eq, yq)}  entropy {np.mean(ent):.2f} nats")
    print(f"   written confidence:                  {calib(*zip(*ws)) if ws else 'n/a'}")
