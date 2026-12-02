"""Rebuild the `const D = {...}` block of index.html from the prereg Stage B eval dumps.

usage: python tools/build_report_data.py [--root /data/gpuq-runs/rrenaud] [--check]
Runs: every rlcr-prereg-B run whose dev evals reach step 600 (originals + replicates). Seed label = the replicate
suffix of the config id (B0r1 -> r1; originals -> s0). `best` = lowest dev Brier among eligible checkpoints
(EM and format no more than 0.02 below the RLVR start, as in prereg_analysis.py select). `test` = test Brier where
that checkpoint was test-scored. `late` = mean dev Brier over steps 400-600 (2026-11-27 amendment).
"""
import argparse, glob, json, os, re

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="/data/gpuq-runs/rrenaud"); ap.add_argument("--check", action="store_true")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__)); page = os.path.join(here, "..", "index.html")
html = open(page).read(); m = re.search(r"const D = (\{.*?\});\n", html, re.S); old = json.loads(m.group(1))
BASE_EM, BASE_FMT, NOISE = 0.534, 0.804, 0.02  # docs/prereg/selections.json base_dev
runs = []
for d in sorted(glob.glob(f"{a.root}/rlcr-prereg-B/run-*")):
    ev = lambda sp, s: (json.load(open(f)) if os.path.exists(f := f"{d}/prereg_eval/{sp}_step{s}.json") else None)
    steps = sorted(int(x) for x in re.findall(r"dev_step(\d+)\.json\b", " ".join(os.listdir(f"{d}/prereg_eval"))) ) if os.path.isdir(f"{d}/prereg_eval") else []
    if not steps or steps[-1] != 600: continue
    desc = json.load(open(f"{d}/manifest.json"))["description"].split()
    cid, arm = desc[1], desc[2]; base, seed = cid[:2], (cid[2:] or "s0")
    pts = []
    for s in steps:
        e, t = ev("dev", s), ev("test", s)
        pts.append(dict(step=s, brier=round(e["brier"], 4), auroc=round(e["auroc"], 3), em=round(e["em"], 3),
                        ok=e["em"] >= BASE_EM - NOISE and e["format_ok"] >= BASE_FMT - NOISE, test=round(t["brier"], 4) if t else None))
    ok = [p for p in pts if p["ok"]] or pts
    late = [p["brier"] for p in pts if p["step"] >= 400]
    runs.append(dict(cid=base, arm=arm, seed=seed, run=os.path.basename(d), best=min(ok, key=lambda p: p["brier"])["step"],
                     late=round(sum(late) / len(late), 4), pts=pts))
runs.sort(key=lambda r: (r["cid"], r["arm"], r["seed"]))
if a.check:  # runs already published must reproduce exactly
    for o in old["runs"]:
        n = next(r for r in runs if r["cid"] == o["cid"] and r["arm"] == o["arm"] and r["seed"] == o["seed"])
        assert o["best"] == n["best"] and o["pts"] == n["pts"], (o["cid"], o["arm"])
    print("check ok: originals reproduce the published data")
new = dict(old, runs=runs)
open(page, "w").write(html[:m.start(1)] + json.dumps(new) + html[m.end(1):])
for r in runs: print(r["cid"], r["arm"], r["seed"], r["run"], "best", r["best"], "late", r["late"])
