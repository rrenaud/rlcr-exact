"""Turn a rollout cache (Qwen prompt token ids) into model-agnostic chat questions for Tinker.

The cache's prompts are RLCR's tabc system prompt + the hotpot user message rendered with Qwen's chat template;
decoding and splitting on the template markers recovers the exact system and user text.
usage: export_prompts.py CACHE_JSONL OUT_JSONL [--limit N]   (run in envs/pytorch: needs the Qwen tokenizer)
"""
import argparse, json
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("cache"); ap.add_argument("out"); ap.add_argument("--limit", type=int)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained("mehuldamani/hotpot-v2-correctness-7b")
with open(a.out, "w") as f:
    for i, line in enumerate(open(a.cache)):
        if a.limit is not None and i >= a.limit:
            break
        q = json.loads(line)
        s = tok.decode(q["prompt_ids"])
        head = "<|im_start|>system\n"
        assert s.startswith(head) and s.endswith("<|im_end|>\n<|im_start|>assistant\n"), s[-80:]
        system, rest = s[len(head):].split("<|im_end|>\n<|im_start|>user\n", 1)
        user = rest.removesuffix("<|im_end|>\n<|im_start|>assistant\n")
        f.write(json.dumps(dict(id=q["id"], system=system, user=user, answer=q["answer"], source=q["source"])) + "\n")
