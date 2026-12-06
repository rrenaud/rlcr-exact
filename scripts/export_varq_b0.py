"""Per-checkpoint confidence-noise metrics for prereg Stage B config B0 (both arms, all seeds), from the runs/ export.

For each checkpoint s (every 50 steps), over the training rollouts of steps (s - 50, s] (tail faults skipped):
  var_q          mean logged Var_q[R] (snr_noise_var in the train records; unlisted mass counted as reward 0)
  var_r_listed   mean Var_{c~q'}[R(c, y)], q' = q renormalised over the 11 listed levels (no format term)
  var_c          mean Var_{c~q'}[c]: the predictive variance of the confidence itself
  unlisted       mean probability mass off the 11 levels
  reward         mean expected reward E_q[R] as logged (r in the q records)
  dev_brier      prereg dev Brier at s
R(c, y) = 0.5 (2 + y - (y - c)^2), the RLCR reward (src/rlcr_exact/confidence.py).

usage: export_varq_b0.py [--root runs] [--out varq_b0.json]
"""
import argparse, glob, gzip, json, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="runs")
ap.add_argument("--cid", default="B0")
ap.add_argument("--out", default="varq_b0.json")
args = ap.parse_args()
C = np.linspace(0, 1, 11)
rows = []
for d in sorted(glob.glob(f"{args.root}/rlcr-prereg-B/run-*")):
    desc = json.load(open(f"{d}/manifest.json"))["description"]
    m = re.match(rf"prereg@\S+ ({re.escape(args.cid)}(?:r\d+)?) (exact|sampled)(?: \[.*\])?$", desc)
    if not m:
        continue
    tr = {}
    for f in glob.glob(f"{d}/train_*.jsonl.gz"):
        for line in gzip.open(f, "rt"):
            e = json.loads(line)
            if e.get("event") == "train" and "snr_noise_var" in e:
                tr[e["step"]] = e["snr_noise_var"]
    acc = {}  # checkpoint -> sums
    for f in glob.glob(f"{d}/q_*.jsonl.gz"):
        for line in gzip.open(f, "rt"):
            e = json.loads(line)
            if e.get("tail_fault"):
                continue
            s = -(-e["step"] // 50) * 50  # the checkpoint this step leads up to
            p = np.array(e["p"]); mass = p.sum()
            if mass <= 0:
                continue
            pn, y = p / mass, e["y"]
            R = 0.5 * (2 + y - (y - C) ** 2)
            a = acc.setdefault(s, np.zeros(5))
            a += [1, (pn * R ** 2).sum() - (pn * R).sum() ** 2, (pn * C ** 2).sum() - (pn * C).sum() ** 2, 1 - mass, e["r"]]
    for f in sorted(glob.glob(f"{d}/prereg_eval/dev_step*.json")):
        s = int(re.search(r"dev_step(\d+)\.json$", f)[1])
        v = [x for t, x in tr.items() if s - 50 < t <= s]
        n, vr, vc, un, rw = acc.get(s, np.full(5, np.nan))
        rows.append(dict(arm=m[2], seed=m[1], run=d.rsplit("-", 1)[-1], step=s, rollouts=int(n),
                         var_q=round(float(np.mean(v)), 7), var_r_listed=float(f"{vr / n:.4g}"), var_c=float(f"{vc / n:.4g}"),
                         unlisted=float(f"{un / n:.4g}"), reward=round(float(rw / n), 5),
                         dev_brier=round(json.load(open(f))["brier"], 5)))
rows.sort(key=lambda r: (r["arm"], r["seed"], r["step"]))
meta = [{"label": "export_varq_b0.py", "value": open(__file__).read(), "type": "code", "lang": "python"},
        {"label": "Input", "value": f"{args.root}/rlcr-prereg-B/*/ (train_*.jsonl.gz, q_*.jsonl.gz, prereg_eval/dev_step*.json), rrenaud/rlcr-exact main"}]
json.dump({"rows": rows, "meta": meta}, open(args.out, "w"))
print(len(rows), "rows ->", args.out)
