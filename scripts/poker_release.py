"""Build the publishable poker-equity dataset: data/poker_release/<config>/<split>.jsonl plus stats.json.

One config per game. Every row is a distinct deal (no duplicates within or across splits):
  g1_high, g2_leduc        every state (52 and 36): a single "train" split, the full enumeration (no held-out split
                           exists; these games are meant to be solved, not generalized to).
  g1b_high2, g3_three,     every state (1,326 hands, 22,100 hands, 17,296 flops), split by a hash of the deal into
  e2_akv88                 train / dev / test = 80 / 5 / 15 %.
  g4_river, g5_turn        random deals from data/easy_v1 (20,000 / 1,000 / 2,000), already disjoint.
  holdem                   random flop/turn/river spots, opponent face up or unknown, from data/poker_v1_claim
                           (8,000 / 500 / 1,000).
States come from the same samplers that made the training data (src/rlcr_exact/easy_games.py, poker_env.py), drawn
until every state is covered; each row keeps the first draw's sampled outcome.

Row schema (README.md in the output dir documents it):
  id, game, split, street, hero, board, villain (card strings "As", "Td"; villain null when unknown),
  villain_known, p_win, p_tie, p_lose (exact), n_cases (equally likely cases enumerated), sampled_outcome
  (+1 win / 0 tie / -1 loss of one random deal), sampled_villain, sampled_runout, prompt (claim format).

usage: poker_release.py [--out data/poker_release] [--seed 20261205]
"""
import argparse, hashlib, json, os, sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from rlcr_exact import easy_games as G, poker, poker_env  # noqa: E402

N_STATES = {"g1_high": 52, "g2_leduc": 36, "g1b_high2": 1326, "g3_three": 22100, "e2_akv88": 17296}
N_CASES = {"g1_high": 51, "g1b_high2": 1225, "g3_three": 18424, "g4_river": 1, "g5_turn": 44, "e2_akv88": 990}
HASH_SPLIT = {"g1b_high2", "g3_three", "e2_akv88"}


def cs(ids):
    return [poker.name(int(c)) for c in ids] if ids is not None else None


def key(r):
    return json.dumps([sorted(r["hero"]), sorted(r["board"]), sorted(r["villain"] or []), r.get("street")])


def hash_split(k):
    b = int(hashlib.sha1(k.encode()).hexdigest(), 16) % 100
    return "train" if b < 80 else "dev" if b < 85 else "test"


def release_row(r, game, split, i):
    """r: an easy_games / poker_env row with card ints."""
    street = r.get("street")
    if game in ("g4_river", "g5_turn"):
        street = "river" if game == "g4_river" else "turn"
    if game == "e2_akv88":
        street = "flop"
    if game == "g2_leduc":
        n = 4 if street == "board" else 20
    else:
        n = r.get("n_cases", N_CASES.get(game))
    villain = r.get("villain")
    sv = r.get("dealt_villain") or ([] if villain is None else None)
    out = dict(id=f"{game}-{split}-{i:05d}", game=game, split=split, street=street, hero=cs(r["hero"]), board=cs(r["board"]),
               villain=cs(villain), villain_known=villain is not None, p_win=r["p_win"], p_tie=r["p_tie"],
               p_lose=max(0.0, 1 - r["p_win"] - r["p_tie"]), n_cases=int(n), sampled_outcome=int(r["outcome"]),
               sampled_villain=cs(sv) if sv else None,
               sampled_runout=cs(r["dealt_board"] if game == "g2_leduc" and street == "pre" else r.get("runout")) or None)
    if game == "holdem":
        out["prompt"] = poker_env.problem_text(r, "claim", sym=True)
    else:
        out["prompt"] = G.problem_text(r)
    return out


def enumerate_game(game, rng):
    seen = {}
    while len(seen) < N_STATES[game]:
        r = G.sample(game, rng)
        seen.setdefault(key(r), r)
    return [seen[k] for k in sorted(seen)]


def check(rows):
    ks = Counter(key(dict(hero=[poker.cards(c)[0] for c in r["hero"]], board=[poker.cards(c)[0] for c in r["board"]],
                          villain=[poker.cards(c)[0] for c in r["villain"]] if r["villain"] else None, street=r["street"]))
                 for r in rows)
    dup = sum(v - 1 for v in ks.values())
    assert dup == 0, f"{dup} duplicate deals"
    for r in rows:
        assert 0 <= r["p_win"] <= 1 and 0 <= r["p_tie"] <= 1 and r["p_win"] + r["p_tie"] <= 1 + 1e-9, r["id"]
        assert r["sampled_outcome"] in (-1, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/poker_release"); ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--easy", default="data/easy_v1"); ap.add_argument("--holdem", default="data/poker_v1_claim")
    a = ap.parse_args()
    stats = {}
    for game in ["g1_high", "g2_leduc", "g1b_high2", "g3_three", "e2_akv88", "g4_river", "g5_turn", "holdem"]:
        by = {}
        if game in N_STATES:
            rng = np.random.default_rng([a.seed, G.GAMES.index(game)])
            for r in enumerate_game(game, rng):
                by.setdefault(hash_split(key(r)) if game in HASH_SPLIT else "train", []).append(r)
        else:
            src = a.holdem if game == "holdem" else os.path.join(a.easy, game)
            for split in ("train", "dev", "test"):
                by[split] = []
                for l in open(os.path.join(src, f"{split}.jsonl")):
                    r = json.loads(l); r.pop("prompt_ids", None); by[split].append(r)
        os.makedirs(os.path.join(a.out, game), exist_ok=True)
        all_rows = []
        stats[game] = {}
        for split in ("train", "dev", "test"):
            if split not in by:
                continue
            rows = [release_row(r, game, split, i) for i, r in enumerate(by[split])]
            all_rows += rows
            with open(os.path.join(a.out, game, f"{split}.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            p = np.array([r["p_win"] for r in rows])
            stats[game][split] = dict(rows=len(rows), mean_p_win=round(float(p.mean()), 4),
                                      var_p_win=round(float(p.var()), 4), coin_noise=round(float((p * (1 - p)).mean()), 4),
                                      distinct_p_win=int(len(np.unique(np.round(p, 9)))))
        check(all_rows)
        print(game, stats[game], file=sys.stderr)
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
