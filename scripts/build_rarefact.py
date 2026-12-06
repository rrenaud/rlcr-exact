"""Question files for the rarefact task from ~/rare-facts-ds (pool, split assignments, flat test indices).

Writes data/rarefact/:
  items.jsonl                 every pool item, enriched for grading (partial_match, the relation-lexicon confusables)
  train.jsonl                 the train split (online rollouts sample from it: --train-questions)
  dev.jsonl                   the val split, shuffled (seed 0), so --dev-limit N takes a random N
  test_seen_flat.jsonl, test_heldout_flat.jsonl   the difficulty-flat test sets (data/splits/qwen3-8b/*_flat.idx)
Question lines: id, prompt_ids (Qwen3 chat template, rarefact.SYSTEM_PROMPT, thinking off), answer (gold label),
source (the item id, which the grader looks up), relation, p_hat (the 16-sample label of the untrained model).

usage (~/envs/pytorch): python scripts/build_rarefact.py [--repo ~/rare-facts-ds] [--model Qwen/Qwen3-8B]
"""
import argparse, csv, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from rlcr_exact.rarefact import SYSTEM_PROMPT

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="/home/rrenaud/rare-facts-ds")
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--labels", default="data/labels/qwen3-8b-vllm.parquet")
ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "rarefact"))
a = ap.parse_args()
sys.path.insert(0, a.repo)
import pandas as pd
from transformers import AutoTokenizer
from rarefact.label.grade import _enrich

pool = {r["id"]: r for r in map(json.loads, open(os.path.join(a.repo, "data/pool.jsonl")))}
split = {r["id"]: r["split"] for r in csv.DictReader(open(os.path.join(a.repo, "data/splits/assignments.csv")))}
p_hat = dict(pd.read_parquet(os.path.join(a.repo, a.labels), columns=["id", "p_hat"]).values)
flat = {name: open(os.path.join(a.repo, f"data/splits/qwen3-8b/{name}.idx")).read().split()
        for name in ("test_seen_flat", "test_heldout_flat")}
tok = AutoTokenizer.from_pretrained(a.model)
os.makedirs(a.out, exist_ok=True)

items_path = os.path.join(a.out, "items.jsonl")
if not os.path.exists(items_path):  # slow (minutes): confusables against every relation's full answer lexicon
    enriched = _enrich(pool)
    with open(items_path + ".tmp", "w") as f:
        for k in sorted(enriched):
            f.write(json.dumps(enriched[k]) + "\n")
    os.rename(items_path + ".tmp", items_path)


def write(name, ids):
    with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
        for i in ids:
            it = pool[i]
            text = tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                            {"role": "user", "content": it["question"]}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids_ = tok(text, add_special_tokens=False).input_ids
            f.write(json.dumps(dict(id=i, prompt_ids=list(ids_), answer=it["answer"], source=i, relation=it["relation"],
                                    p_hat=float(p_hat[i]))) + "\n")
    print(name, len(ids))


write("train", sorted(i for i, s in split.items() if s == "train"))
dev = sorted(i for i, s in split.items() if s == "val")
random.Random(0).shuffle(dev)
write("dev", dev)
for name, ids in flat.items():
    write(name, ids)
print(tok.decode(json.loads(open(os.path.join(a.out, "dev.jsonl")).readline())["prompt_ids"]))
