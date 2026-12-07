"""Stage B's vLLM side on Beast: rollout time at a given KV-cache size, and (with --ref) the answer-KL reference
(top-64 log-probs of the untrained model at every completion position) from HF's packed no-grad forward, as
online.OnlineRefTopk does now, vs vLLM prompt_logprobs with the LoRA off: time and agreement.
usage: perf_vllm_probe.py ADAPTER_DIR QUESTIONS_JSONL --kv-gb 2 [--ref]   (one KV size per process)
Appends to $GPUQ_RUN_DIR/perf_vllm_probe.jsonl."""
import argparse, json, os, random, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rlcr_exact import shared_vllm  # noqa: F401  (sets in-process vLLM before vllm is imported)
import torch
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.lora.request import LoRARequest

from rlcr_exact.online import Roller, load_questions
from rlcr_exact.trie_score import packed_candidate_logps

ap = argparse.ArgumentParser()
ap.add_argument("adapter"); ap.add_argument("questions")
ap.add_argument("--kv-gb", type=float, default=2.0); ap.add_argument("--ref", action="store_true")
ap.add_argument("--model", default="mehuldamani/hotpot-v2-correctness-7b")
ap.add_argument("--rlcr", default=os.path.expanduser("~/rlcr_platt/RLCR"))
ap.add_argument("--max-prefix", type=int, default=4608); ap.add_argument("--k", type=int, default=64)
ap.add_argument("--max-num-seqs", type=int, default=None)
ap.add_argument("--attn", default=None, help="vLLM attention backend (default: vLLM's pick)")
ap.add_argument("--fixed-len", type=int, default=0, help="also time batches with every rollout exactly this long (ignore_eos)")
ap.add_argument("--lora-off-too", action="store_true", help="repeat the batches with the adapter off")
a = ap.parse_args()
OUT = os.path.join(os.environ.get("GPUQ_RUN_DIR", "."), "perf_vllm_probe.jsonl")


def emit(rec):
    print(json.dumps(rec), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


extra = dict(max_num_seqs=a.max_num_seqs) if a.max_num_seqs else {}
if a.attn:
    extra["attention_backend"] = a.attn
t0 = time.time()
llm = LLM(model=a.model, enable_lora=True, max_lora_rank=8, max_loras=2, max_model_len=a.max_prefix + 1536, seed=200,
          kv_cache_memory_bytes=int(a.kv_gb * 2 ** 30), enable_prefix_caching=True, max_logprobs=a.k, **extra)
load_s = time.time() - t0
lora = LoRARequest("probe", 1, a.adapter)
roller = Roller(llm, a.rlcr, k=8, temperature=0.7, max_new=1536, seed=200)
qs_all = load_questions(a.questions)
random.seed(0)
batches = [random.sample(qs_all, 16) for _ in range(4)]
gens = []
for lora_on in ((True, False) if a.lora_off_too else (True,)):
  for i, qs in enumerate(batches):
    t = time.time(); out = roller(qs, lora if lora_on else None); dt = time.time() - t
    lens = [len(c) for q in out for c in q["completion_ids"]]
    toks = sum(lens)
    rec = dict(lora=lora_on, batch=i, gen_s=round(dt, 2), gen_tokens=toks, max_len=max(lens),
               p90_len=sorted(lens)[int(0.9 * len(lens))], prompt_tokens=sum(len(q["prompt_ids"]) for q in qs) * 8,
               tok_per_s=round(toks / dt, 1), truncated=sum(sum(q["truncated"]) for q in out))
    if lora_on:
        gens.append(rec)
    emit(dict(attn=a.attn, kv_gb=a.kv_gb, max_num_seqs=a.max_num_seqs, load_s=round(load_s, 1),
               format_ok=round(sum(sum(q["format_ok"]) for q in out) / len(lens), 4),
               correct=round(sum(sum(q["correct"]) for q in out) / len(lens), 4), **rec))
if a.fixed_len:  # identical work per backend: every rollout exactly fixed_len tokens
    fp = SamplingParams(n=8, temperature=0.7, max_tokens=a.fixed_len, min_tokens=a.fixed_len, ignore_eos=True, seed=1)
    for i, qs in enumerate(batches[:3]):
        t = time.time()
        llm.generate([TokensPrompt(prompt_token_ids=q["prompt_ids"]) for q in qs], fp, lora_request=lora, use_tqdm=False)
        dt = time.time() - t
        emit(dict(attn=a.attn, fixed_len=a.fixed_len, batch=i, gen_s=round(dt, 2), tok_per_s=round(128 * a.fixed_len / dt, 1)))
emit(dict(attn=a.attn, kv_gb=a.kv_gb, max_num_seqs=a.max_num_seqs, summary=True, mean_gen_s_after_first=round(sum(g["gen_s"] for g in gens[1:]) / 3, 2),
          gpu_used_gb=round((lambda f, t: (t - f) / 2 ** 30)(*torch.cuda.mem_get_info()), 2)))
if not a.ref:
    sys.exit(0)

# reference top-k: HF packed forward (adapter irrelevant: base model) vs vLLM prompt_logprobs without LoRA
from rlcr_exact.shared_vllm import bind_hf
model = bind_hf(llm, a.model); model.eval()
groups = [[(q["prompt_ids"] + c)[: a.max_prefix] for c in q["completion_ids"] if c] for q in out]
starts = [len(q["prompt_ids"]) for q in out]
head = model.lm_head
hf = []
torch.cuda.synchronize(); t = time.time()
with torch.no_grad():
    for prefixes, s in zip(groups, starts):
        states = packed_candidate_logps(model, prefixes, None)
        for p, h in zip(prefixes, states):
            top = head(h[s - 1: len(p) - 1]).float().log_softmax(-1).topk(a.k, dim=-1)
            hf.append((top.indices.cpu(), top.values.half().cpu()))
torch.cuda.synchronize(); hf_s = time.time() - t
flat = [p for g in groups for p in g]
flat_starts = [s for g, s in zip(groups, starts) for _ in g]
t = time.time()
res = llm.generate([TokensPrompt(prompt_token_ids=p) for p in flat], SamplingParams(max_tokens=1, prompt_logprobs=a.k),
                   use_tqdm=False)
vllm_s = time.time() - t
top1, dlogp, kls, n = 0, 0.0, 0.0, 0
for (ids, lp), r, p, s in zip(hf, res, flat, flat_starts):
    plp = r.prompt_logprobs  # [len(p)]: entry t is token t's distribution given tokens < t
    for i in range(ids.shape[0]):
        d = plp[s + i]
        vbest = max(d.items(), key=lambda kv: kv[1].logprob)[0]
        top1 += int(vbest == int(ids[i, 0]))
        hfl = lp[i].float()
        vl = torch.tensor([d[int(t)].logprob if int(t) in d else float("-inf") for t in ids[i]])
        dlogp += abs(float(vl[0]) - float(hfl[0])) if torch.isfinite(vl[0]) else 0.0
        ph = hfl.exp(); m = torch.isfinite(vl)
        kls += float((ph[m] * (hfl[m] - vl[m])).sum())
        n += 1
emit(dict(ref=True, positions=n, hf_packed_s=round(hf_s, 2), vllm_prompt_logprobs_s=round(vllm_s, 2),
          top1_agree=round(top1 / n, 4), mean_abs_dlogp_top1=round(dlogp / n, 4), mean_kl_topk_hf_vs_vllm=round(kls / n, 5)))
