"""Is ROCm's experimental AOTriton SDPA (TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1) accurate enough for trie scoring
and LoRA training? Paired: identical prefixes and LoRA init, scored with the bf16 model under the math kernel and
under the experimental kernels (efficient for trie_score's float mask), each compared with an fp32 math reference.
If experimental-vs-fp32 error ~ math-bf16-vs-fp32 error, the kernel adds nothing beyond bf16's own noise.
Run with the flag set. Writes $GPUQ_RUN_DIR/check_flash_rocm.json."""
import json, os, sys

import torch
from peft import LoraConfig, get_peft_model
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rlcr_exact.confidence import make_candidates
from rlcr_exact.trie_score import packed_candidate_logps

assert os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL") == "1"
M = "mehuldamani/big-math-digits-v2-brier-base-tabc"
OUT = os.path.join(os.environ.get("GPUQ_RUN_DIR", "."), "check_flash_rocm.json")
KERNELS = {"math": [SDPBackend.MATH], "experimental": [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]}
tok = AutoTokenizer.from_pretrained(M)
cands = make_candidates(tok); values = cands.values.cuda()
SYS = ("Think step by step inside <think></think>, give the final answer inside <answer></answer>, then state your "
       "confidence that the answer is correct as a number between 0 and 1 inside <confidence></confidence>.")
PROBS = ["What is the sum of all positive divisors of 36?", "How many primes are less than 100?",
         "Find the remainder when 2^100 is divided by 7.", "What is the area of a triangle with sides 13, 14, 15?"]
open_tag = tok("<confidence>", add_special_tokens=False).input_ids


def load(dtype):
    return AutoModelForCausalLM.from_pretrained(M, dtype=dtype, attn_implementation="sdpa", device_map={"": 0})


def run(model, kern, tag):
    """packed logps for all prefixes (no grad) and LoRA grads of the expected-confidence loss (fixed LoRA init)."""
    out = {}
    with sdpa_kernel(KERNELS[kern]), torch.no_grad():
        out["logp"] = torch.stack([packed_candidate_logps(model, ps, cands.trie)[0].float() for ps in groups]).cpu()
    torch.manual_seed(1)
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, init_lora_weights="gaussian",
                                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    pm.train()  # HF applies gradient checkpointing only in train mode (Qwen2 has no dropout)
    with sdpa_kernel(KERNELS[kern]):
        for ps in groups:
            lp = packed_candidate_logps(pm, ps, cands.trie)
            (-(lp.float().softmax(-1) * values).sum()).backward()
    out["grad"] = torch.cat([p.grad.float().flatten() for n, p in pm.named_parameters() if p.requires_grad]).cpu()
    pm.unload(); model.eval(); torch.cuda.empty_cache()
    print(tag, "done", flush=True)
    return out


# Prefixes: 4 problems x 4 sampled completions each (packed per problem), generated once with the bf16 math kernel.
model = load(torch.bfloat16).eval()
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
groups = []
for prob in PROBS:
    p = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": prob}],
                                tokenize=True, add_generation_prompt=True, return_dict=False)
    p = list(p["input_ids"] if isinstance(p, dict) else p)
    torch.manual_seed(0)
    with sdpa_kernel(KERNELS["math"]), torch.no_grad():
        g = model.generate(torch.tensor([p] * 4, device="cuda"), max_new_tokens=768, do_sample=True, temperature=1.0,
                           pad_token_id=tok.pad_token_id or tok.eos_token_id)
    rows = []
    for row in g[:, len(p):].tolist():
        text = tok.decode(row, skip_special_tokens=True); k = text.find("<confidence>")
        rows.append(p + tok(text[:k] if k >= 0 else text + "\n<answer>0</answer>\n", add_special_tokens=False).input_ids + open_tag)
    groups.append(rows)
res = {k: run(model, k, f"bf16-{k}") for k in KERNELS}
res["math2"] = run(model, "math", "bf16-math-again")  # run-to-run noise of the same kernel
del model; torch.cuda.empty_cache()
model = load(torch.float32).eval()
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
ref = run(model, "math", "fp32-math")


def cmp(a, b):
    pa, pb = a["logp"].softmax(-1), b["logp"].softmax(-1)
    ea, eb = (pa * cands.values).sum(-1), (pb * cands.values).sum(-1)
    ga, gb = a["grad"], b["grad"]
    return dict(max_abs_logp=(a["logp"] - b["logp"]).abs().max().item(),
                max_abs_logp_top10=max((a["logp"][i] - b["logp"][i])[b["logp"][i].topk(10).indices].abs().max().item()
                                       for i in range(len(a["logp"]))),
                max_prob=(pa - pb).abs().max().item(), max_expected_conf=(ea - eb).abs().max().item(),
                greedy_agree=float((pa.argmax(-1) == pb.argmax(-1)).float().mean()),
                grad_cos=torch.nn.functional.cosine_similarity(ga, gb, dim=0).item(),
                grad_rel_err=((ga - gb).norm() / gb.norm()).item())


report = dict(prefix_lens=[[len(r) for r in g] for g in groups],
              math_vs_fp32=cmp(res["math"], ref), experimental_vs_fp32=cmp(res["experimental"], ref),
              experimental_vs_math=cmp(res["experimental"], res["math"]), math_vs_math_again=cmp(res["math2"], res["math"]))
print(json.dumps(report, indent=1), flush=True)
json.dump(report, open(OUT, "w"), indent=1)
os._exit(0)
