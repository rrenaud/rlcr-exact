"""Turn data/poker_release configs into tk/train.py rows (rlcr11-tinker): RLCR's tabc_long system prompt around the
release `prompt`, `answer` = "yes" if the sampled outcome is a win else "no" (the label arm's target), `source`
"hotpot" (RLCR's exact-match grader), and p_win for --oracle. Rows are used as released; only the mix is chosen here.

usage: release_to_tinker.py OUT_DIR [--games g1b_high2,g2_leduc,g3_three,g5_turn] [--train-per 2000] [--dev-per 50]
  Train rows per game are drawn from the release train split (with replacement when the split is smaller); dev rows
  from the release dev split, or train for games released as a full enumeration (g1_high, g2_leduc).
"""
import argparse, json, os, random, sys

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--release", default="data/poker_release")
ap.add_argument("--games", default="g1b_high2,g2_leduc,g3_three,g5_turn")
ap.add_argument("--train-per", type=int, default=2000); ap.add_argument("--dev-per", type=int, default=50)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--rlcr", default="/home/rrenaud/rlcr_platt/RLCR")
a = ap.parse_args()
sys.path.insert(0, a.rlcr)
from system_prompts import get_sys_prompt  # noqa: E402

SYS = get_sys_prompt("tabc_long"); rnd = random.Random(a.seed)
load = lambda g, s: [json.loads(l) for l in open(os.path.join(a.release, g, f"{s}.jsonl"))] \
    if os.path.exists(os.path.join(a.release, g, f"{s}.jsonl")) else None


def tk(r, i):
    return dict(id=f"{r['id']}#{i}", system=SYS, user=f"\n\nPROBLEM: {r['prompt']}\n\n",
                answer="yes" if r["sampled_outcome"] > 0 else "no", source="hotpot", game=r["game"],
                p_win=r["p_win"], p_tie=r["p_tie"], release_id=r["id"])


os.makedirs(a.out, exist_ok=True)
train, dev = [], []
for g in a.games.split(","):
    tr = load(g, "train"); dv = load(g, "dev") or tr
    pick = rnd.sample(tr, a.train_per) if len(tr) >= a.train_per else [rnd.choice(tr) for _ in range(a.train_per)]
    train += [tk(r, i) for i, r in enumerate(pick)]
    dev += [tk(r, i) for i, r in enumerate(rnd.sample(dv, min(a.dev_per, len(dv))))]
rnd.shuffle(train); rnd.shuffle(dev)
for name, rows in (("train", train), ("dev", dev)):
    with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"train {len(train)} dev {len(dev)} -> {a.out}")
