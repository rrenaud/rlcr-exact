"""Quiz-show scores (src/rlcr_exact/quiz.py) for prereg Stage B (test, step 600: every config by arm, B2 exact vs B0 sampled
seeds, RLVR and released RLCR refs) and Stage C (dev: selected steps and step 600 vs released RLCR), from saved
prereg_eval completions. CPU only. Seed groups average points per question; CIs bootstrap questions, not seeds.

usage: quiz_prereg.py [OUT_DIR]   # writes quiz_prereg.png and quiz_prereg.json (default: cwd)
"""
import glob, gzip, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rlcr_exact.quiz import best_cutoff, bootstrap_ci, conf_array, parse_confidence, play
from prereg_analysis import load_runs

R = "/data/gpuq-runs/rrenaud"
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
REF = os.path.dirname(glob.glob(f"{R}/rlcr-prereg-ref/run-*/prereg_eval/test_hotpot-v2-correctness-7b_regen0.jsonl.gz")[0])
GRID = (np.arange(100) + 0.5) / 100
TS = [0.25, 0.5, 0.75, 0.9]


def load(path):
    rows = {}
    for line in gzip.open(path, "rt"):
        q = json.loads(line)
        rows[q["id"]] = (parse_confidence(q["outputs"][0]), float(q["correct"][0]))
    return rows


def member(path, ids=None):
    d = load(path)
    ids = ids or sorted(d)
    return conf_array([d[i][0] for i in ids]), np.array([d[i][1] for i in ids]), ids


def group(paths):
    """Members on common ids: list of (conf, y)."""
    ds = [load(p) for p in paths]
    ids = sorted(set.intersection(*(set(d) for d in ds)))
    return ids, [(conf_array([d[i][0] for i in ids]), np.array([d[i][1] for i in ids])) for d in ds]


def pts(members, t):
    return np.mean([play(c, y, t) for c, y in members], axis=0)  # per question, averaged over seeds


def summary(name, members, base=None):
    row = dict(name=name, n_members=len(members),
               acc=float(np.mean([y.mean() for _, y in members])),
               brier=float(np.mean([np.mean((np.nan_to_num(c) - y) ** 2) for c, y in members])))
    for t in TS:
        p = pts(members, t)
        per_seed = [float(play(c, y, t).mean()) for c, y in members]
        ans = float(np.mean([np.mean(np.nan_to_num(c, nan=-1) > t) for c, _ in members]))
        k = float(np.mean([max(best_cutoff(c, y, t)[0], 0) for c, y in members]))
        row[t] = dict(score=float(p.mean()), ci=bootstrap_ci(p), per_seed=per_seed, answer=ans, best_k=k)
    row["area"] = float(np.mean([(1 - t) * pts(members, t).mean() for t in GRID]))
    return row


def diff(a, b):
    """Paired over questions: a - b at each t in TS and on the grid (scaled)."""
    out = {t: dict(d=float((pts(a, t) - pts(b, t)).mean()), ci=bootstrap_ci(pts(a, t) - pts(b, t))) for t in TS}
    g = np.array([(1 - t) * (pts(a, t) - pts(b, t)) for t in GRID])
    band = np.array([bootstrap_ci(x, 400, seed=1) for x in g])
    return out, g.mean(1), band


def curve(members):
    return np.array([(1 - t) * pts(members, t).mean() for t in GRID]), \
        np.array([np.mean([max(best_cutoff(c, y, t)[0], 0) for c, y in members]) - t for t in GRID])


def fmt(row):
    s = f"{row['name']:<34} n={row['n_members']} acc {row['acc']:.3f} brier {row['brier']:.4f} area {row['area']:+.4f} |"
    for t in TS:
        r = row[t]
        s += f" t{t}: {r['score']:+.3f} ans {r['answer']:.2f} k {r['best_k']:.2f} |"
    return s


def main():
    runs = {s: load_runs(R, s) for s in "BC"}
    res = {}

    # ---- Stage B, test, step 600
    B = [r for r in runs["B"] if r["done"] and os.path.exists(f"{r['dir']}/prereg_eval/test_step600.jsonl.gz")]
    paths = {}
    for r in B:
        paths.setdefault((r["cid"].split("r")[0], r["arm"]), []).append(f"{r['dir']}/prereg_eval/test_step600.jsonl.gz")
    rlvr_p = sorted(glob.glob(f"{REF}/test_hotpot-v2-correctness-7b_regen*.jsonl.gz"))
    rlcr_p = sorted(glob.glob(f"{REF}/test_hotpot-v2-brier-7b-no-split_regen*.jsonl.gz"))
    allp = rlvr_p + rlcr_p + [p for v in paths.values() for p in v]
    ids, _ = group(allp)
    G = lambda ps: [member(p, ids)[:2] for p in ps]
    rows = [summary("RLVR (base, 3 regens)", G(rlvr_p)), summary("released RLCR (3 regens)", G(rlcr_p))]
    for (cid, arm), ps in sorted(paths.items()):
        rows.append(summary(f"{cid} {arm} @600 ({len(ps)} seeds)", G(ps)))
    for arm in ("exact", "sampled"):
        ps = [v[0] for (cid, a), v in paths.items() if a == arm]  # first (original-seed) run of each config
        rows.append(summary(f"all B0-B4 {arm} @600 (1 seed each)", G(ps)))
    print(f"\nStage B, test, step 600 ({len(ids)} questions)")
    for row in rows:
        print(fmt(row))
    ex, sa, rl, rv = G(paths[("B2", "exact")]), G(paths[("B0", "sampled")]), G(rlcr_p), G(rlvr_p)
    dB, gB, bandB = diff(ex, sa)
    dBr, gBr, bandBr = diff(ex, rl)
    print("B2 exact - B0 sampled:", {t: (round(v['d'], 3), [round(x, 3) for x in v['ci']]) for t, v in dB.items()})
    print("B2 exact - RLCR      :", {t: (round(v['d'], 3), [round(x, 3) for x in v['ci']]) for t, v in dBr.items()})
    res["B"] = dict(n=len(ids), rows=rows, exact_minus_sampled=dB, exact_minus_rlcr=dBr)
    curvesB = {"RLVR": curve(rv), "released RLCR": curve(rl), "B2 exact (3 seeds)": curve(ex), "B0 sampled (3 seeds)": curve(sa)}

    # ---- Stage C, dev, selected step and 600
    sel = json.load(open(os.path.join(HERE, "..", "docs", "prereg_rlcr_init", "selections.json")))["selected"]
    C = {(r["cid"], r["arm"]): r for r in runs["C"] if r["done"]}
    rlcr_d = sorted(glob.glob(f"{R}/rlcr-prereg-ref/run-*/prereg_eval/dev_hotpot-v2-brier-7b-no-split_regen*.jsonl.gz"))
    cp = {}
    for (cid, arm), r in C.items():
        cp[(cid, arm, 600)] = f"{r['dir']}/prereg_eval/dev_step600.jsonl.gz"
    for arm, s in sel.items():
        cp[(s["cid"], arm, s["step"])] = f"{C[(s['cid'], arm)]['dir']}/prereg_eval/dev_step{s['step']}.jsonl.gz"
    ids, _ = group(rlcr_d + list(cp.values()))
    G = lambda ps: [member(p, ids)[:2] for p in ps]
    rows = [summary("released RLCR (base, 3 regens)", G(rlcr_d))]
    for k in sorted(cp):
        rows.append(summary(f"{k[0]} {k[1]} @{k[2]}", G([cp[k]])))
    for arm in ("exact", "sampled"):
        rows.append(summary(f"all C0-C4 {arm} @600", G([cp[k] for k in cp if k[1] == arm and k[2] == 600])))
    print(f"\nStage C, dev ({len(ids)} questions)")
    for row in rows:
        print(fmt(row))
    se, ss = sel["exact"], sel["sampled"]
    cx, cs, cr = G([cp[(se["cid"], "exact", se["step"])]]), G([cp[(ss["cid"], "sampled", ss["step"])]]), G(rlcr_d)
    dC, gC, bandC = diff(cx, cs)
    dCr, _, _ = diff(cx, cr)
    print("C0 exact@sel - C0 sampled@sel:", {t: (round(v['d'], 3), [round(x, 3) for x in v['ci']]) for t, v in dC.items()})
    print("C0 exact@sel - RLCR          :", {t: (round(v['d'], 3), [round(x, 3) for x in v['ci']]) for t, v in dCr.items()})
    res["C"] = dict(n=len(ids), rows=rows, exact_minus_sampled=dC, exact_minus_rlcr=dCr)
    curvesC = {"released RLCR": curve(cr), f"C0 exact @{se['step']}": curve(cx), f"C0 sampled @{ss['step']}": curve(cs)}

    # ---- plot
    fig, ax = plt.subplots(3, 2, figsize=(12, 10), sharex=True, gridspec_kw=dict(height_ratios=[2, 1, 1]))
    for j, (title, curves, g, band, lab) in enumerate([
            ("Stage B, HotpotQA test, step 600", curvesB, gB, bandB, "B2 exact - B0 sampled"),
            ("Stage C, HotpotQA dev, selected steps", curvesC, gC, bandC, "C0 exact - C0 sampled")]):
        for i, (n, (s, cost)) in enumerate(curves.items()):
            ax[0, j].plot(GRID, s, color=f"C{i}", label=f"{n} (area {s.mean():+.4f})")
            ax[2, j].step(GRID, cost, color=f"C{i}", where="mid")
        ax[0, j].axhline(0, color="k", lw=0.5); ax[0, j].set_title(title); ax[0, j].legend(fontsize=8)
        ax[1, j].plot(GRID, g, color="k", label=lab); ax[1, j].fill_between(GRID, band[:, 0], band[:, 1], color="gray", alpha=0.3, lw=0)
        ax[1, j].axhline(0, color="k", lw=0.5); ax[1, j].legend(fontsize=8)
        ax[2, j].axhline(0, color="k", lw=0.5); ax[2, j].set_xlabel("announced threshold t")
    ax[0, 0].set_ylabel("(1 - t) x points / question"); ax[1, 0].set_ylabel("paired diff (scaled)"); ax[2, 0].set_ylabel("best cutoff - t")
    fig.tight_layout(); fig.savefig(f"{OUT}/quiz_prereg.png", dpi=120)
    json.dump(dict(res=res, grid=GRID.tolist(),
                   curvesB={k: dict(score=v[0].tolist(), cost=v[1].tolist()) for k, v in curvesB.items()},
                   curvesC={k: dict(score=v[0].tolist(), cost=v[1].tolist()) for k, v in curvesC.items()},
                   diffB=dict(d=gB.tolist(), band=bandB.tolist()), diffC=dict(d=gC.tolist(), band=bandC.tolist())),
              open(f"{OUT}/quiz_prereg.json", "w"), default=float)
    print("wrote", f"{OUT}/quiz_prereg.png")


if __name__ == "__main__":
    main()
