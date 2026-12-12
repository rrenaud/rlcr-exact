"""Tinker question files for the rarefact task (~/rare-facts-ds short Wikidata questions).

Same layout as data_tinker/*.jsonl: RLCR's tabc_long system prompt and HotpotQA's "PROBLEM: Question: ..." user turn
with its answer-format instruction, minus the supporting paragraphs (closed book). Knob vs the GPU rarefact runs
(~/rlcr-exact-rarefact, rarefact.SYSTEM_PROMPT): RLCR's own prompt, so the Tinker HotpotQA and rarefact runs differ
only in data. Correctness comes from rarefact.label.grade via tk/train.py --grader rarefact, which looks the item up by
`source` in --rarefact-items (the enriched pool written by ~/rlcr-exact-rarefact/scripts/build_rarefact.py).

Writes data_tinker/rarefact/{train,dev,test_seen_flat,test_heldout_flat}.jsonl and copies items.jsonl next to them.
usage: python tk/build_rarefact.py [--repo ~/rare-facts-ds] [--items ~/rlcr-exact-rarefact/data/rarefact/items.jsonl]
"""
import argparse, csv, json, os, random, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="/home/rrenaud/rare-facts-ds")
ap.add_argument("--items", default="/home/rrenaud/rlcr-exact-rarefact/data/rarefact/items.jsonl")
ap.add_argument("--hotpot", default=os.path.join(HERE, "..", "data_tinker", "dev.jsonl"), help="source of the system prompt")
ap.add_argument("--out", default=os.path.join(HERE, "..", "data_tinker", "rarefact"))
a = ap.parse_args()

SYSTEM = json.loads(open(a.hotpot).readline())["system"]
INSTR = (" \n\n Your answer will be verified with exact match score. To ensure correct verification, only provide the "
         "answer within the <answer> </answer> tags. Do not put any sentences or reasoning process within the <answer> "
         "</answer> tags. \n\n")
pool = {r["id"]: r for r in map(json.loads, open(os.path.join(a.repo, "data/pool.jsonl")))}
split = {r["id"]: r["split"] for r in csv.DictReader(open(os.path.join(a.repo, "data/splits/assignments.csv")))}
flat = {n: open(os.path.join(a.repo, f"data/splits/qwen3-8b/{n}.idx")).read().split() for n in ("test_seen_flat", "test_heldout_flat")}
os.makedirs(a.out, exist_ok=True)
shutil.copy(a.items, os.path.join(a.out, "items.jsonl"))


def write(name, ids):
    with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
        for i in ids:
            it = pool[i]
            f.write(json.dumps(dict(id=i, system=SYSTEM, user=f"\n\nPROBLEM: Question: {it['question']}{INSTR}",
                                    answer=it["answer"], source=i, relation=it["relation"])) + "\n")
    print(name, len(ids))


train = sorted(i for i, s in split.items() if s == "train")
random.Random(0).shuffle(train)
write("train", train)
dev = sorted(i for i, s in split.items() if s == "val")
random.Random(0).shuffle(dev)  # --dev-n N takes a random N
write("dev", dev)
for n, ids in flat.items():
    write(n, ids)
