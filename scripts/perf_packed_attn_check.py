"""Split packed attention (rlcr_exact.packed_attn) vs the dense-mask SDPA call on real Stage B groups: Qwen2.5-7B
(hotpot RLVR start) + a Stage B LoRA, cached rollouts of 4k-train questions, the rlcr11 confidence trie.
Per group: candidate logps, hidden states and LoRA gradients (training mode, gradient checkpointing, backward
stopped at the first adapter layer as train_frozen does) of the split path vs dense; the bf16 noise scale is
dense vs dense with the other layout (tries_last=True, same values in exact arithmetic). Then time: train
forward+backward with the trie, and the no-grad reference forward (trie=None).
usage: perf_packed_attn_check.py ADAPTER_DIR ROLLOUTS_JSONL [--groups 6]
Appends to $GPUQ_RUN_DIR/perf_packed_attn.jsonl."""
import argparse, json, os, sys, time

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src")); sys.path.insert(0, here)
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from rlcr_exact.confidence import rlcr11_candidates
from rlcr_exact.trie_score import packed_candidate_logps
from train_frozen import stop_backward_at_first_adapter

ap = argparse.ArgumentParser()
ap.add_argument("adapter"); ap.add_argument("rollouts")
ap.add_argument("--model", default="mehuldamani/hotpot-v2-correctness-7b")
ap.add_argument("--groups", type=int, default=6); ap.add_argument("--max-prefix", type=int, default=4608)
a = ap.parse_args()
OUT = os.path.join(os.environ.get("GPUQ_RUN_DIR", "."), "perf_packed_attn.jsonl")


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
torch.manual_seed(0)
proj = torch.randn(model.config.hidden_size, device="cuda", dtype=torch.float32) / model.config.hidden_size ** 0.5

groups = []
with open(a.rollouts) as f:
    for line in f:
        q = json.loads(line)
        pre = [(q["prompt_ids"] + c)[: a.max_prefix] for c in q["completion_ids"] if c]
        if len(pre) >= 2:
            groups.append((pre, len(q["prompt_ids"])))
        if len(groups) == a.groups:
            break


def run(prefixes, start, packed, tries_last=False):
    for p in params:
        p.grad = None
    cand, states = packed_candidate_logps(model, prefixes, trie, hidden=True, tries_last=tries_last, force_packed_attn=packed)
    h = torch.stack([s[start - 1:].float().mean(0) for s in states])  # completion hidden states (the answer path)
    loss = (cand.softmax(-1) * cand).sum() + (h @ proj).sum()
    loss.backward()
    g = torch.cat([p.grad.flatten().float() for p in params])
    return cand.detach().float(), h.detach(), g


def diff(x, y):
    return dict(max=round((x - y).abs().max().item(), 5), rel=round(((x - y).norm() / y.norm()).item(), 6))


def cos(x, y):
    return round(torch.nn.functional.cosine_similarity(x, y, dim=0).item(), 7)


for gi, (prefixes, start) in enumerate(groups):
    L = len(prefixes[0]) + sum(len(p) - start for p in prefixes[1:])
    dense = run(prefixes, start, False)
    other = run(prefixes, start, False, tries_last=True)
    split = run(prefixes, start, True)
    rec = dict(group=gi, rows=len(prefixes), prompt=start, approx_tokens=L)
    for tag, i in (("cand", 0), ("hidden", 1), ("grad", 2)):
        rec[f"{tag}_split_vs_dense"] = diff(split[i], dense[i])
        rec[f"{tag}_noise_layout"] = diff(other[i], dense[i])
    rec["grad_cos_split"] = cos(split[2], dense[2]); rec["grad_cos_noise"] = cos(other[2], dense[2])
    emit(rec)

# timing: train fwd+bwd with the trie, and the reference forward (no grad, trie=None)
for packed in (False, True):
    for kind in ("train", "ref"):
        times = []
        for rep in range(2):
            for prefixes, start in groups:
                torch.cuda.synchronize(); t = time.time()
                if kind == "train":
                    run(prefixes, start, packed)
                else:
                    with torch.no_grad(), model.disable_adapter():
                        packed_candidate_logps(model, prefixes, None, force_packed_attn=packed)
                torch.cuda.synchronize()
                if rep:
                    times.append(time.time() - t)
        emit(dict(timing=kind, packed=packed, per_group_s=round(sum(times) / len(times), 3),
                  peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)))
