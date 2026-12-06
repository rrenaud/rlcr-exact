"""ROCm smoke on a real checkpoint: bf16 load, HF generate speed, packed trie scoring vs per-candidate full
sequences, LoRA backward through the packed scorer, peak memory. Writes $GPUQ_RUN_DIR/smoke_rocm_7b.json."""
import json, os, sys, time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rlcr_exact.confidence import make_candidates
from rlcr_exact.trie_score import packed_candidate_logps

M = "mehuldamani/big-math-digits-v2-brier-base-tabc"
OUT = os.path.join(os.environ.get("GPUQ_RUN_DIR", "."), "smoke_rocm_7b.json")
rec = dict(device=torch.cuda.get_device_name(0), torch=torch.__version__, hip=torch.version.hip)
def log(**kw):
    rec.update(kw); print(json.dumps(kw), flush=True)

tok = AutoTokenizer.from_pretrained(M)
t = time.time()
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}).eval()
log(load_s=round(time.time() - t, 1), mem_gb=round(torch.cuda.memory_allocated() / 2**30, 2))

SYS = ("Think step by step inside <think></think>, give the final answer inside <answer></answer>, then state your "
       "confidence that the answer is correct as a number between 0 and 1 inside <confidence></confidence>.")
prob = "What is the sum of all positive divisors of 36?"
prompt = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": prob}],
                                 tokenize=True, add_generation_prompt=True, return_dict=False)
prompt = list(prompt["input_ids"] if isinstance(prompt, dict) else prompt)
open_tag = tok("<confidence>", add_special_tokens=False).input_ids

with torch.no_grad():
    torch.cuda.synchronize(); t = time.time()
    g = model.generate(torch.tensor([prompt] * 4, device="cuda"), max_new_tokens=512, do_sample=True, temperature=1.0,
                       pad_token_id=tok.pad_token_id or tok.eos_token_id)
    torch.cuda.synchronize(); dt = time.time() - t
log(gen_tokens_per_s=round(4 * 512 / dt, 1), gen_s=round(dt, 1))
prefixes = []
for row in g[:, len(prompt):].tolist():
    text = tok.decode(row)
    k = text.find("<confidence>")
    body = tok(text[:k] if k >= 0 else text[:1500] + "\n<answer>91</answer>\n", add_special_tokens=False).input_ids
    prefixes.append(prompt + body + open_tag)
log(sample0=tok.decode(prefixes[0][len(prompt):])[-300:], prefix_lens=[len(p) for p in prefixes])

cands = make_candidates(tok); cands.values = cands.values.cuda()
seqs = [[cands.trie.tokens[i] for i in path] for path in cands.trie.leaf_paths]
with torch.no_grad():
    torch.cuda.synchronize(); t = time.time()
    packed, picks = packed_candidate_logps(model, prefixes, cands.trie, greedy=True)
    torch.cuda.synchronize(); packed_s = time.time() - t
    # Reference: every candidate as its own full causal sequence (batched per prefix).
    ref = []
    for p in prefixes:
        rows = []
        for i in range(0, len(seqs), 32):
            chunk = seqs[i:i + 32]; n = max(map(len, chunk))
            ids = torch.tensor([p + c + [0] * (n - len(c)) for c in chunk], device="cuda")
            lp = model(input_ids=ids, use_cache=False).logits[:, len(p) - 1:-1].float().log_softmax(-1)
            rows += [sum(lp[j, k, c[k]] for k in range(len(c))) for j, c in enumerate(chunk)]
        ref.append(torch.stack(rows))
    ref = torch.stack(ref)
d = (packed.float() - ref).abs()
pr, rr = packed.float().softmax(-1), ref.softmax(-1)
log(packed_s=round(packed_s, 2), max_abs_logp_diff=d.max().item(), mean_abs_logp_diff=d.mean().item(),
    max_prob_diff=(pr - rr).abs().max().item(),
    greedy_picks=[cands.strings[k] if k is not None else None for k in picks],
    ref_argmax=[cands.strings[k] for k in ref.argmax(-1).tolist()],
    expected_conf_packed=(pr * cands.values).sum(-1).tolist(), expected_conf_ref=(rr * cands.values).sum(-1).tolist(),
    mass_on_list=packed.float().logsumexp(-1).exp().tolist())

model.gradient_checkpointing_enable()
model.enable_input_require_grads()
pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                          "gate_proj", "up_proj", "down_proj"]))
pm.train(); torch.cuda.reset_peak_memory_stats()
opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-5)
for step in range(3):
    torch.cuda.synchronize(); t = time.time()
    lp = packed_candidate_logps(pm, prefixes, cands.trie)
    loss = -(lp.float().softmax(-1) * cands.values).sum()
    loss.backward(); opt.step(); opt.zero_grad()
    torch.cuda.synchronize()
    gn = None
    log(**{f"train_step{step}": dict(s=round(time.time() - t, 2), loss=loss.item())})
log(train_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), ok=True)
json.dump(rec, open(OUT, "w"), indent=1)
os._exit(0)
