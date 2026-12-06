"""vLLM throughput on Beast's W7900, in probe_vllm.py's shape (32 big-math train prompts x 16 samples, T=0.7,
max 4096 new tokens) so gen_tok_per_s compares with the 4090's runs/rlcr-4090-fit numbers (Qwen2.5-7B: 2560).
No RLCR checkout needed: a tabc-style system prompt, no grading.

usage: bench_vllm_rocm.py [--model M] [--tag T] [--mem 0.9] [--max-num-seqs N] [--eager] [--prompts 32] [--group 16]
Appends one JSON line to $GPUQ_RUN_DIR/bench.jsonl. Attention backend etc. come from the environment
(VLLM_ATTENTION_BACKEND, VLLM_ROCM_USE_AITER, ...), recorded in the line.
"""
import argparse, json, os, sys, time

import numpy as np
from datasets import load_dataset
from vllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mehuldamani/big-math-digits-v2-brier-base-tabc")
ap.add_argument("--tag", default="")
ap.add_argument("--mem", type=float, default=0.9)
ap.add_argument("--max-num-seqs", type=int, default=None)
ap.add_argument("--max-batched", type=int, default=None)
ap.add_argument("--eager", action="store_true")
ap.add_argument("--attn", default=None)
ap.add_argument("--prompts", type=int, default=32)
ap.add_argument("--group", type=int, default=16)
ap.add_argument("--max-tokens", type=int, default=4096)
a = ap.parse_args()
OUT = os.path.join(os.environ.get("GPUQ_RUN_DIR", "."), "bench.jsonl")
SYS = ("A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
       "first thinks about the reasoning process in the mind, provides the user with the final answer, then analyzes its "
       "confidence about the solution and then provides the user with its confidence level. The reasoning process, final "
       "answer, analysis and confidence are enclosed within <think> </think>, <answer> </answer>, <analysis> </analysis> "
       "and <confidence> </confidence> tags, respectively. The confidence is a number between 0 and 1.")

kw = dict(gpu_memory_utilization=a.mem, max_model_len=6144, enable_prefix_caching=True, seed=0, enforce_eager=a.eager)
if a.max_num_seqs: kw["max_num_seqs"] = a.max_num_seqs
if a.max_batched: kw["max_num_batched_tokens"] = a.max_batched
if a.attn: kw["attention_backend"] = a.attn
t = time.time()
llm = LLM(a.model, **kw)
init_s = time.time() - t
tok = llm.get_tokenizer()
ds = load_dataset("mehuldamani/big-math-digits", split="train").shuffle(seed=0).select(range(a.prompts))
texts = [tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": f"\n\nPROBLEM: {ex['problem']}\n\n"}],
                                 tokenize=False, add_generation_prompt=True) for ex in ds]
llm.generate(texts[:2], SamplingParams(max_tokens=16))  # warm-up
params = SamplingParams(n=a.group, temperature=0.7, max_tokens=a.max_tokens, seed=0)
t = time.time()
results = llm.generate(texts, params)
dt = time.time() - t
outs = [o for r in results for o in r.outputs]
lens = np.array([len(o.token_ids) for o in outs])
ok = np.mean(["<confidence>" in o.text and "</answer>" in o.text for o in outs])
env = {k: v for k, v in os.environ.items() if k.startswith(("VLLM_", "HIP_", "ROCM_", "PYTORCH_TUNABLE", "TORCH_ROCM"))}
rec = dict(tag=a.tag, model=a.model, kw={k: v for k, v in kw.items() if k != "seed"}, env=env, init_s=round(init_s, 1),
           seconds=round(dt, 1), gen_tok_per_s=round(lens.sum() / dt, 1), rollouts_per_s=round(len(outs) / dt, 2),
           len_p50=int(np.median(lens)), len_p90=int(np.percentile(lens, 90)), truncated=round(float((lens >= a.max_tokens).mean()), 3),
           tagged=round(float(ok), 3), sample=outs[0].text[-400:])
print(json.dumps(rec), flush=True)
with open(OUT, "a") as f:
    f.write(json.dumps(rec) + "\n")
# vLLM's shutdown can hang holding the GPU: kill the engine subprocesses and skip teardown.
import psutil
sys.stdout.flush()
children = psutil.Process().children(recursive=True)
for c in children:
    c.kill()
psutil.wait_procs(children, timeout=30)
os._exit(0)
