"""Write HotpotQA train/val parquet files in verl's RL format, with the digit-confidence system prompt.
usage: verl_hotpot_data.py OUT_DIR [N_TRAIN] [N_VAL]"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = open(os.path.join(HERE, "digit_system_prompt.txt")).read()
out, n_train, n_val = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 256, int(sys.argv[3]) if len(sys.argv) > 3 else 32
os.makedirs(out, exist_ok=True)
for split, path, n in (("train", "hotpot_fresh_train.jsonl", n_train), ("val", "hotpot_fresh_dev.jsonl", n_val)):
    rows = [json.loads(l) for l in open(f"/home/rrenaud/rlcr-exact/data/{path}")][:n]
    pd.DataFrame([{"data_source": "hotpot", "ability": "qa",
                   "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"\n\nPROBLEM: {r['problem']}\n\n"}],
                   "reward_model": {"style": "rule", "ground_truth": r["answer"]},
                   "extra_info": {"id": r["id"], "split": split}} for r in rows]).to_parquet(f"{out}/{split}.parquet")
