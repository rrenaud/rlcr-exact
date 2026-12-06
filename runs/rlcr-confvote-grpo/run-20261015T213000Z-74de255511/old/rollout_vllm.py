"""Sample k rollouts per question from the released RLCR checkpoint plus an optional LoRA adapter (vLLM).

Same JSONL as sample_k_vllm.py, plus token ids (so the trainer scores exactly the sampled tokens), each sampled token's
log-prob, and the policy that produced the rollouts. With --topk K, OUT.topk.jsonl.gz holds the top-K log-probs at every
token of the last <answer>...</answer> and <confidence>...</confidence> contents. Log-probs are vLLM's raw_logprobs:
log_softmax of the raw logits (temperature 1), so differences between entries at a position are logit differences.

usage: rollout_vllm.py --rlcr DIR --task hotpot --split train --start 0 --n 16 --k 32 --out FILE [--adapter DIR]
"""
import argparse, gzip, hashlib, json, os, re, sys, time

from datasets import load_dataset, load_from_disk
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from logprob_spans import make_token_bytes, sampled_logprobs, span_topk as span_topk_

ap = argparse.ArgumentParser()
ap.add_argument("--rlcr", required=True)
ap.add_argument("--task", default="hotpot", choices=["hotpot", "math"])
ap.add_argument("--split", default="train", choices=["train", "test"])
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--k", type=int, default=32)
ap.add_argument("--max-new", type=int, default=1536)  # RLCR's hotpot max_completion_length
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--adapter", default=None)
ap.add_argument("--util", type=float, default=0.85)
ap.add_argument("--topk", type=int, default=64, help="top-K log-probs at answer/confidence tokens; 0 = off")
ap.add_argument("--iter", type=int, default=None, help="training iteration of the policy, for provenance")
ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.rlcr)
from system_prompts import get_sys_prompt

CFG = {"math": ("mehuldamani/big-math-digits-v2-brier-base-tabc", "mehuldamani/big-math-digits", "data/big-math-digits", "tabc"),
       "hotpot": ("mehuldamani/hotpot-v2-brier-7b-no-split", "mehuldamani/hotpot_qa", "data/hotpot_qa_vanilla", "tabc_long")}
model_name, train_name, test_path, sp = CFG[a.task]
# Train questions come from RLCR's training set in a fixed shuffled order; test questions from the eval set used for
# the k=32 baseline (no overlap with train).
ds = (load_dataset(train_name, split="train").shuffle(seed=0) if a.split == "train"
      else load_from_disk(os.path.join(a.rlcr, test_path))["test"])
idx = list(range(a.start, a.start + a.n))

llm = LLM(model=model_name, gpu_memory_utilization=a.util, max_model_len=8192, seed=a.seed,
          enable_lora=a.adapter is not None, max_lora_rank=64, max_logprobs=max(a.topk, 1))
tok = llm.get_tokenizer()
sys_prompt = get_sys_prompt(sp)
texts = [tok.apply_chat_template([{"role": "system", "content": sys_prompt},
                                  {"role": "user", "content": f"\n\nPROBLEM: {ds[i]['problem']}\n\n"}],
                                 tokenize=False, add_generation_prompt=True) for i in idx]
params = SamplingParams(n=a.k, temperature=0.7, top_p=1.0, max_tokens=a.max_new, seed=a.seed,
                        stop_token_ids=[tok.convert_tokens_to_ids("<|im_end|>")], logprobs=a.topk, flat_logprobs=True)
lora = LoRARequest("policy", 1, a.adapter) if a.adapter else None
t = time.time()
res = llm.generate(texts, params, lora_request=lora)
dt = time.time() - t


token_bytes = make_token_bytes(tok)
span_topk = lambda text, ids, flat, tag: span_topk_(text, ids, flat, tag, a.topk, token_bytes)


sha = None
if a.adapter:
    with open(os.path.join(a.adapter, "adapter_model.safetensors"), "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()[:16]
policy = dict(base=model_name, adapter=a.adapter, adapter_sha256_16=sha, iter=a.iter, seed=a.seed, temperature=0.7,
              logprobs_mode="raw_logprobs")
ntok, t1 = 0, time.time()
topf = gzip.open(a.out + ".topk.jsonl.gz", "wt") if a.topk else None
with open(a.out, "w") as f:
    for i, r in zip(idx, res):
        ex = ds[i]
        ntok += sum(len(o.token_ids) for o in r.outputs)
        f.write(json.dumps(dict(idx=i, task=a.task, split=a.split, problem=ex["problem"], answer=ex["answer"],
                                source=ex.get("source"), policy=policy, outputs=[o.text for o in r.outputs],
                                lengths=[len(o.token_ids) for o in r.outputs],
                                truncated=[o.finish_reason == "length" for o in r.outputs],
                                prompt_ids=list(r.prompt_token_ids),
                                completion_ids=[list(o.token_ids) for o in r.outputs],
                                sampled_logprobs=[sampled_logprobs(list(o.token_ids), o.logprobs) for o in r.outputs]))
                + "\n")
        if topf:
            for j, o in enumerate(r.outputs):
                ids = list(o.token_ids)
                topf.write(json.dumps(dict(idx=i, j=j, answer=span_topk(o.text, ids, o.logprobs, "answer"),
                                           confidence=span_topk(o.text, ids, o.logprobs, "confidence"))) + "\n")
if topf:
    topf.close()
print(json.dumps(dict(event="rollouts", split=a.split, n=a.n, k=a.k, adapter=a.adapter, iter=a.iter,
                      seconds=round(dt, 1), write_seconds=round(time.time() - t1, 1),
                      gen_tok_per_s=round(ntok / dt, 1))), flush=True)
os._exit(0)  # vLLM's engine shutdown can hang; results are on disk
