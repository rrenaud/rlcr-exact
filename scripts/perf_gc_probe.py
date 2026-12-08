"""Gradient checkpointing on Beast's 48 GB: Stage B's training forward+backward per group (Qwen2.5-7B hotpot RLVR
start + a Stage B LoRA on layers 14-27, packed groups with the rlcr11 confidence trie, backward stopped at the first
adapter layer as train_frozen does) with checkpointing on every layer (as training runs now), off for the top
layers only, and off for every adapter layer. Per mode: s per group (mean over groups, second pass) and peak
allocated GB (no vLLM here: in training add its ~2 GB KV cache and workspace; weights are shared, counted once).
Checks the gradients match across modes (recompute is the same arithmetic). Then the longest groups, for the peak.
usage: perf_gc_probe.py ADAPTER_DIR ROLLOUTS_JSONL [--groups 8] [--longest 2]
Appends to $GPUQ_RUN_DIR/perf_gc_probe.jsonl."""
import argparse, json, os, sys, time

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src")); sys.path.insert(0, here)
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from rlcr_exact.confidence import rlcr11_candidates
from rlcr_exact.trie_score import packed_candidate_logps
from transformers import AutoTokenizer
from train_frozen import stop_backward_at_first_adapter

ap = argparse.ArgumentParser()
ap.add_argument("adapter"); ap.add_argument("rollouts")
ap.add_argument("--model", default="mehuldamani/hotpot-v2-correctness-7b")
ap.add_argument("--groups", type=int, default=8); ap.add_argument("--longest", type=int, default=2)
ap.add_argument("--scan", type=int, default=400, help="rows of the rollout file scanned for the longest groups")
ap.add_argument("--max-prefix", type=int, default=4608)
a = ap.parse_args()
OUT = os.path.join(os.environ.get("GPUQ_RUN_DIR", "."), "perf_gc_probe.jsonl")


def emit(rec):
    print(json.dumps(rec), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


tok = AutoTokenizer.from_pretrained(a.model)
trie = rlcr11_candidates(tok).trie
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model = PeftModel.from_pretrained(model, a.adapter, is_trainable=True)
stop_backward_at_first_adapter(model)
model.train()
params = [p for p in model.parameters() if p.requires_grad]
layers = model.get_base_model().model.layers
first = min(i for i, l in enumerate(layers) if any(p.requires_grad for p in l.parameters()))
torch.manual_seed(0)
proj = torch.randn(model.config.hidden_size, device="cuda", dtype=torch.float32) / model.config.hidden_size ** 0.5

groups = []
with open(a.rollouts) as f:
    for i, line in enumerate(f):
        if i >= a.scan:
            break
        q = json.loads(line)
        pre = [(q["prompt_ids"] + c)[: a.max_prefix] for c in q["completion_ids"] if c]
        if len(pre) >= 2:
            groups.append((pre, len(q["prompt_ids"]), len(pre[0]) + sum(len(p) - len(q["prompt_ids"]) for p in pre[1:])))
typical = groups[: a.groups]
longest = sorted(groups, key=lambda g: -g[2])[: a.longest]


def set_mode(no_ckpt_from):
    """checkpointing off for layers >= no_ckpt_from (None: on everywhere)."""
    for i, l in enumerate(layers):
        l.gradient_checkpointing = no_ckpt_from is None or i < no_ckpt_from


def run(prefixes, start):
    for p in params:
        p.grad = None
    cand, states = packed_candidate_logps(model, prefixes, trie, hidden=True)
    h = torch.stack([s[start - 1:].float().mean(0) for s in states])
    loss = (cand.softmax(-1) * cand).sum() + (h @ proj).sum()
    loss.backward()
    return torch.cat([p.grad.flatten().float() for p in params])


n = len(layers)
modes = [("ckpt_all", None), (f"no_ckpt_{(first + n) // 2}+", (first + n) // 2), (f"no_ckpt_{first}+", first)]
ref = None
for name, frm in modes:
    set_mode(frm)
    for label, gs in (("typical", typical), ("longest", longest)):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        times, grads = [], []
        try:
            for rep in range(2):
                for prefixes, start, _ in gs:
                    torch.cuda.synchronize(); t = time.time()
                    g = run(prefixes, start)
                    torch.cuda.synchronize()
                    if rep:
                        times.append(time.time() - t)
                    elif label == "typical":
                        grads.append(g.cpu())
            rec = dict(mode=name, groups=label, n=len(gs), tokens=[g[2] for g in gs] if label == "longest" else
                       round(sum(g[2] for g in gs) / len(gs)), per_group_s=round(sum(times) / len(times), 3),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
            if label == "typical":
                cur = torch.cat(grads)
                ref = cur if ref is None else ref
                rec["grad_rel_vs_ckpt_all"] = round(((cur - ref).norm() / ref.norm()).item(), 6)
        except torch.OutOfMemoryError as e:
            rec = dict(mode=name, groups=label, oom=str(e).splitlines()[0][:160])
        emit(rec)
