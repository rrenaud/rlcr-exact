"""Independent check of data/poker_release: recompute p_win / p_tie by brute force from the card strings (plain
itertools loops, not the vectorized solvers used to build it) and replay each sampled outcome from its sampled cards.

usage: poker_release_verify.py [DIR] [--per-split 40]
"""
import argparse, itertools, json, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from rlcr_exact import easy_games as G, poker  # noqa: E402

DECK = list(range(52))
ids = lambda xs: [poker.cards(x)[0] for x in (xs or [])]
rk = lambda c: c // 4


def holdem_cmp(h, v, board):
    a, b = poker.eval7_any([h + board, v + board])
    return int(a > b) - int(a < b)


def three_cmp(h, v):
    a, b = G.eval3([h, v])
    return int(a > b) - int(a < b)


def high2(cs):
    r = sorted((rk(c) for c in cs), reverse=True)
    return r[0] * 13 + r[1]


def leduc(h, v, b):
    hp, vp = rk(h) == rk(b), rk(v) == rk(b)
    if hp != vp:
        return 1 if hp else -1
    return (rk(h) > rk(v)) - (rk(h) < rk(v))


def cases(r):
    """Yield the result (+1/0/-1) of every equally likely completion."""
    g, h, b, v = r["game"], ids(r["hero"]), ids(r["board"]), ids(r["villain"]) if r["villain"] else None
    used = set(h + b + (v or []))
    if g == "g1_high":
        for x in DECK:
            if x not in used:
                yield (rk(h[0]) > rk(x)) - (rk(h[0]) < rk(x))
    elif g == "g1b_high2":
        for x in itertools.combinations([c for c in DECK if c not in used], 2):
            yield (high2(h) > high2(x)) - (high2(h) < high2(x))
    elif g == "g2_leduc":
        rest = [c for c in G.LEDUC if c not in used]
        if b:
            for x in rest:
                yield leduc(h[0], x, b[0])
        else:
            for x, y in itertools.permutations(rest, 2):
                yield leduc(h[0], x, y)
    elif g == "g3_three":
        for x in itertools.combinations([c for c in DECK if c not in used], 3):
            yield three_cmp(h, list(x))
    else:  # hold'em: river / turn / flop, villain known or unknown
        rest = [c for c in DECK if c not in used]
        vs = [v] if v else [list(x) for x in itertools.combinations(rest, 2)]
        for vv in vs:
            rem = [c for c in rest if c not in vv]
            for ro in itertools.combinations(rem, 5 - len(b)):
                yield holdem_cmp(h, vv, b + list(ro))


def replay(r):
    g, h, b = r["game"], ids(r["hero"]), ids(r["board"])
    v = ids(r["villain"]) if r["villain"] else ids(r["sampled_villain"])
    ro = ids(r["sampled_runout"])
    if g == "g1_high":
        return (rk(h[0]) > rk(v[0])) - (rk(h[0]) < rk(v[0]))
    if g == "g1b_high2":
        return (high2(h) > high2(v)) - (high2(h) < high2(v))
    if g == "g2_leduc":
        return leduc(h[0], v[0], (b or ro)[0])
    if g == "g3_three":
        return three_cmp(h, v)
    return holdem_cmp(h, v, b + ro)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="data/poker_release"); ap.add_argument("--per-split", type=int, default=40)
    a = ap.parse_args()
    rnd = random.Random(0); bad = 0
    for game in sorted(os.listdir(a.dir)):
        d = os.path.join(a.dir, game)
        if not os.path.isdir(d):
            continue
        n_ok = n_rep = 0
        for f in sorted(os.listdir(d)):
            rows = [json.loads(l) for l in open(os.path.join(d, f))]
            for r in rows:  # replay every sampled outcome
                if replay(r) != r["sampled_outcome"]:
                    bad += 1; print("REPLAY MISMATCH", r["id"])
                n_rep += 1
            # brute force is slow for unknown-villain hold'em flops (~1M cases): fewer of those
            sample = rnd.sample(rows, min(a.per_split, len(rows)))
            for r in sample:
                if r["game"] == "holdem" and not r["villain_known"] and r["street"] == "flop" and rnd.random() > 0.1:
                    continue
                res = list(cases(r)); n = len(res)
                pw, pt = sum(x > 0 for x in res) / n, sum(x == 0 for x in res) / n
                if abs(pw - r["p_win"]) > 1e-9 or abs(pt - r["p_tie"]) > 1e-9 or n != r["n_cases"]:
                    bad += 1; print("EQUITY MISMATCH", r["id"], (pw, pt, n), (r["p_win"], r["p_tie"], r["n_cases"]))
                n_ok += 1
        print(f"{game:10s} brute-forced {n_ok} rows, replayed {n_rep} outcomes", flush=True)
    print("FAILURES", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
