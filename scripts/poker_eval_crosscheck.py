"""Cross-check the vectorized hand evaluators (poker.eval7_any, easy_games.eval3) against a slow pure-Python
reference on random head-to-head deals: the sign of every comparison must agree.

usage: poker_eval_crosscheck.py [--n 20000]
"""
import argparse, itertools, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from rlcr_exact import easy_games as G, poker  # noqa: E402


def rank5(cs):
    r = sorted((c // 4 for c in cs), reverse=True); s = {c % 4 for c in cs}
    cnt = Counter(r); groups = sorted(cnt.items(), key=lambda kv: (-kv[1], -kv[0]))
    shape = [k for k, _ in groups]; mult = [m for _, m in groups]
    u = sorted(set(r), reverse=True)
    straight = None
    if len(u) == 5 and u[0] - u[4] == 4:
        straight = u[0]
    if u == [12, 3, 2, 1, 0]:
        straight = 3
    flush = len(s) == 1
    if straight is not None and flush: return (8, straight)
    if mult == [4, 1]: return (7, *shape)
    if mult == [3, 2]: return (6, *shape)
    if flush: return (5, *r)
    if straight is not None: return (4, straight)
    if mult == [3, 1, 1]: return (3, *shape)
    if mult == [2, 2, 1]: return (2, *shape)
    if mult == [2, 1, 1, 1]: return (1, *shape)
    return (0, *r)


def best7(cs):
    return max(rank5(x) for x in itertools.combinations(cs, 5))


def rank3(cs):
    r = sorted((c // 4 for c in cs), reverse=True); flush = len({c % 4 for c in cs}) == 1
    straight = r[0] - r[2] == 2 and len(set(r)) == 3 and r[0] - r[1] == 1
    top = r[0]
    if r == [12, 1, 0]: straight, top = True, 1
    if straight and flush: return (5, top)
    if r[0] == r[2]: return (4, r[0])
    if straight: return (3, top)
    if flush: return (2, *r)
    if r[0] == r[1]: return (1, r[0], r[2])
    if r[1] == r[2]: return (1, r[1], r[0])
    return (0, *r)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20000); a = ap.parse_args()
    rnd = random.Random(1); bad7 = bad3 = 0; cats = Counter()
    deals = [rnd.sample(range(52), 9) for _ in range(a.n)]
    hs = [d[:2] + d[4:] for d in deals]; vs = [d[2:4] + d[4:] for d in deals]
    e = poker.eval7_any(hs + vs); eh, ev = e[:a.n], e[a.n:]
    for i, (h, v) in enumerate(zip(hs, vs)):
        rh, rv = best7(h), best7(v); cats[rh[0]] += 1
        if (rh > rv) - (rh < rv) != int(eh[i] > ev[i]) - int(eh[i] < ev[i]):
            bad7 += 1
    t = [rnd.sample(range(52), 6) for _ in range(a.n)]
    e3 = G.eval3([x[:3] for x in t] + [x[3:] for x in t])
    for i, x in enumerate(t):
        rh, rv = rank3(x[:3]), rank3(x[3:])
        if (rh > rv) - (rh < rv) != int(e3[i] > e3[a.n + i]) - int(e3[i] < e3[a.n + i]):
            bad3 += 1
    print(f"7-card: {a.n} pairs, {bad7} disagreements; categories seen {dict(sorted(cats.items()))}")
    print(f"3-card: {a.n} pairs, {bad3} disagreements")
    sys.exit(1 if bad7 or bad3 else 0)


if __name__ == "__main__":
    main()
