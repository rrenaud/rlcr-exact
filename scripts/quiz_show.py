"""Play the announced-IDK-penalty quiz show (src/rlcr_exact/quiz.py) from saved completions, on CPU.

Each input is a .jsonl or .jsonl.gz with one question per line: {"id", "outputs": [text, ...], "correct": [0/1, ...]}
(prereg_eval.py's completion files as they are). The first output / label is used. Only ids common to every file are
scored, so files are paired; with two or more files every file after the first is also reported as a paired
difference from the first (put the base model first).

Per file and t: mean points with a 95% bootstrap interval, answer rate, error rate among answers, the never-IDK
baseline, and the cutoff that would have scored best in hindsight.

--sweep PNG draws (1) the scaled score (1 - t) x points at every t, with a bootstrap band and a dashed never-IDK line
(the area under it is (accuracy - Brier) / 2, missing confidence counted as 0), and (2) the calibration cost:
hindsight-best cutoff minus t (near zero for a calibrated model).

usage:
  quiz_show.py RUN/prereg_eval/test_*.jsonl.gz --t 0.5,0.75,0.9
  quiz_show.py base.jsonl.gz trained.jsonl.gz --sweep murphy.png --json quiz.json
"""
import argparse, gzip, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from rlcr_exact.quiz import always_answer, best_cutoff, bootstrap_ci, conf_array, parse_confidence, play


def load(path):
    rows = {}
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                rows[q["id"]] = (parse_confidence(q["outputs"][0]), float(q["correct"][0]))
    return rows


def label(path, parent=False):
    b = os.path.basename(path)
    for ext in (".gz", ".jsonl"):
        b = b.removesuffix(ext)
    if not parent:
        return b
    return os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(path)))) + "/" + b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--t", default="0.5,0.75,0.9", help="comma-separated thresholds for the table")
    ap.add_argument("--sweep", help="write the score-vs-t plot here (PNG)")
    ap.add_argument("--json", help="write every number in the table (and the sweep, if drawn) here")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    ts = [float(x) for x in args.t.split(",") if x]

    data = [load(p) for p in args.files]
    ids = sorted(set.intersection(*(set(d) for d in data)))
    assert ids, "no question id is common to every file"
    for p, d in zip(args.files, data):
        if len(d) != len(ids):
            print(f"note: {p}: scoring {len(ids)} of its {len(d)} questions (common ids)", file=sys.stderr)
    names = [label(p) for p in args.files]
    if len(set(names)) < len(names):
        names = [label(p, parent=True) for p in args.files]
    if len(set(names)) < len(names):
        names = args.files
    C = [conf_array([d[i][0] for i in ids]) for d in data]
    Y = [np.array([d[i][1] for i in ids]) for d in data]

    out = dict(n=len(ids), files=dict(zip(names, args.files)), table=[])
    w = max(len(n) for n in names)
    print(f"{len(ids)} questions")
    for n, c, y in zip(names, C, Y):
        cz = np.nan_to_num(c, nan=0.0)
        print(f"{n:<{w}}  acc {y.mean():.3f}  parsed {np.mean(~np.isnan(c)):.3f}  brier {np.mean((cz - y) ** 2):.4f}")
    for t in ts:
        print(f"\nt = {t}  (wrong answer costs {t / (1 - t):.3g})")
        print(f"{'':<{w}}  {'score':>7} {'95% CI':>17}  {'answer':>6} {'err|ans':>7}  {'never-IDK':>9}  {'best k':>6} {'best':>7}"
              + ("  " + f"{'vs first':>8} {'95% CI':>17}" if len(names) > 1 else ""))
        base = None
        for n, c, y in zip(names, C, Y):
            pts = play(c, y, t)
            lo, hi = bootstrap_ci(pts, args.boot)
            with np.errstate(invalid="ignore"):
                ans = c > t
            err = float(1 - y[ans].mean()) if ans.any() else float("nan")
            k, best = best_cutoff(c, y, t)
            row = dict(file=n, t=t, score=float(pts.mean()), ci=[lo, hi], answer_rate=float(ans.mean()),
                       err_given_answer=err, never_idk=float(always_answer(y, t).mean()), best_cutoff=k, best_score=best)
            line = (f"{n:<{w}}  {pts.mean():+7.3f} [{lo:+7.3f},{hi:+7.3f}]  {ans.mean():6.3f} {err:7.3f}  "
                    f"{row['never_idk']:+9.3f}  {k:6.2f} {best:+7.3f}")
            if base is None:
                base = pts
            elif len(names) > 1:
                dlo, dhi = bootstrap_ci(pts - base, args.boot)
                row |= dict(diff=float((pts - base).mean()), diff_ci=[dlo, dhi])
                line += f"  {row['diff']:+8.3f} [{dlo:+7.3f},{dhi:+7.3f}]"
            out["table"].append(row)
            print(line)

    if args.sweep:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        grid = (np.arange(100) + 0.5) / 100  # midpoints: the mean over the grid is the area under the curve
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
        out["sweep"] = {}
        for i, (n, c, y) in enumerate(zip(names, C, Y)):
            col = f"C{i}"
            s = np.array([(1 - t) * play(c, y, t).mean() for t in grid])
            band = np.array([bootstrap_ci((1 - t) * play(c, y, t), 400, seed=1) for t in grid])
            never = np.array([(1 - t) * always_answer(y, t).mean() for t in grid])
            cost = np.array([max(best_cutoff(c, y, t)[0], 0.0) - t for t in grid])  # -1 (answer all) plots as 0
            cz = np.nan_to_num(c, nan=0.0)
            area = float(s.mean())
            a1.plot(grid, s, color=col, label=f"{n}  (area {area:.3f}; (acc-brier)/2 {(y.mean() - np.mean((cz - y) ** 2)) / 2:.3f})")
            a1.fill_between(grid, band[:, 0], band[:, 1], color=col, alpha=0.2, lw=0)
            a1.plot(grid, never, color=col, ls="--", lw=1)
            a2.step(grid, cost, color=col, where="mid")
            out["sweep"][n] = dict(t=grid.tolist(), scaled_score=s.tolist(), band=band.tolist(),
                                   never_idk=never.tolist(), calibration_cost=cost.tolist(), area=area)
        a1.axhline(0, color="k", lw=0.5)
        a1.set_ylabel("(1 - t) x points per question")
        a1.set_title("Quiz show with an announced IDK penalty (dashed: never IDK)")
        a1.legend(fontsize=7)
        a2.axhline(0, color="k", lw=0.5)
        a2.set_ylabel("best cutoff - t")
        a2.set_xlabel("announced threshold t")
        fig.tight_layout()
        fig.savefig(args.sweep, dpi=130)
        print(f"\nwrote {args.sweep}")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
