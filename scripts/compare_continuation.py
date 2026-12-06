"""Compare a continuation (continue_run.py) with the original run.

Per step: rows of the q records joined on (step, qid, j): max |p - p_orig| over levels, |E[conf] - E_orig| (levels
0, 0.1, .., 1), |r - r_orig|. Step START+1 is scored by the same adapter on both machines (the checkpoint), so it
measures hardware/kernel/library noise alone; later steps add trajectory drift. Then the logged train windows
(every 10 steps) side by side, with the band of REFERENCE runs (e.g. replicates) when given.

usage: compare_continuation.py ORIG_EXPORTED_RUN_DIR CONT_RUN_DIR [--ref RUN_DIR ...] [--fields a,b,..]
"""
import argparse, glob, gzip, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("orig"); ap.add_argument("cont")
ap.add_argument("--ref", nargs="*", default=[])
ap.add_argument("--fields", default="expected_reward,mass,answer_kl,support_floor,fresh_expected_brier,fresh_auroc,fresh_expected_mean,pg_reward")
a = ap.parse_args()


def load(d, prefix):
    out = []
    for f in glob.glob(os.path.join(d, prefix + "_*.jsonl*")):
        if f.endswith(".slim.jsonl.gz"):
            continue
        out += [json.loads(l) for l in (gzip.open if f.endswith(".gz") else open)(f, "rt")]
    return out


qo, qc = load(a.orig, "q"), load(a.cont, "q")
steps = sorted({r["step"] for r in qc})
key = lambda r: (r["step"], r["qid"], r["j"])
orig = {key(r): r for r in qo if r["step"] in set(steps)}
lv = np.linspace(0, 1, 11)
print(f"q rows: cont {len(qc)} over steps {steps[0]}..{steps[-1]}; matched in orig {sum(key(r) in orig for r in qc)}")
print("step  rows  max|dp|  mean|dE|  max|dE|  mean|dr|  same_qids")
for s in steps:
    rc = [r for r in qc if r["step"] == s]
    pairs = [(r, orig[key(r)]) for r in rc if key(r) in orig]
    same = {r["qid"] for r in rc} == {r["qid"] for r in qo if r["step"] == s}
    if not pairs:
        print(f"{s:5d} {len(rc):4d}  (no matching rows)  same_qids={same}"); continue
    dp = max(np.abs(np.array(c["p"]) - np.array(o["p"])).max() for c, o in pairs)
    dE = [abs(np.dot(c["p"], lv) / max(sum(c["p"]), 1e-9) - np.dot(o["p"], lv) / max(sum(o["p"]), 1e-9)) for c, o in pairs]
    dr = [abs(c["r"] - o["r"]) for c, o in pairs]
    if s <= steps[0] + 4 or s % 10 == 0 or s == steps[-1]:
        print(f"{s:5d} {len(rc):4d}  {dp:.4f}   {np.mean(dE):.4f}    {max(dE):.4f}   {np.mean(dr):.4f}    {same}")

fields = a.fields.split(",")
tr = lambda d: {r["step"]: r for r in load(d, "train") if r.get("event") == "train"}
to, tc, refs = tr(a.orig), tr(a.cont), [tr(d) for d in a.ref]
print("\ntrain windows (cont | orig | ref min..max)")
for s in sorted(tc):
    cells = []
    for f in fields:
        if f not in tc[s]:
            continue
        rv = [r[s][f] for r in refs if s in r and f in r[s]]
        band = f" [{min(rv):.3f}..{max(rv):.3f}]" if rv else ""
        cells.append(f"{f}={tc[s][f]:.3f}|{to.get(s, {}).get(f, float('nan')):.3f}{band}")
    print(s, "  ".join(cells))
