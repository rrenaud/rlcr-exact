"""Activation-level anatomy of the Stage A digit-head run (docs/digit_head_stageA.md): what the trained digit-row delta
adds at the confidence slot, next to what the LoRA adds, on the fixed dev rollouts (teacher forced, no generation).

For each dev row (the RLVR model's cached rollout, cut after "<confidence>") one forward of prefix + `Ġ` `0` `.` gives
the post-norm hidden state h at the slot that picks 0 vs 1 (after `Ġ`) and the slot that picks the decimal digit
(after `Ġ0.`). Variants: the RLVR model itself (adapters off), the paired no-head rlcr11 A2 adapter, and the
digit-head adapter with its delta on and off (same h; the delta acts only at the head). The level distribution uses
the digit factorization (rlcr_exact/digit_score.py): q(0.d) = p(Ġ) p(0|Ġ) p(.|Ġ0) p(d|Ġ0.), q(1.0) = p(Ġ) p(1|Ġ),
renormalized over the 11 levels (the stop tail is not scored here).

Writes OUT/anatomy.json (metrics) and OUT/hidden.pt (h at both slots per variant, fp16, for offline probes).
usage: digit_head_anatomy.py OUT [--limit N] [--device cuda|cpu]
"""
import argparse, glob, json, os, sys, time

import numpy as np
import torch
from peft import PeftModel
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from train_frozen import load_rows  # noqa: E402
from rlcr_exact.logprob_spans import make_token_bytes  # noqa: E402

MODEL = "mehuldamani/hotpot-v2-correctness-7b"
DEV = "/data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-cache/run-20261016T073943Z-04bf759137/rollouts_hotpot_fresh_dev.jsonl"
R = "/data/gpuq-runs/rrenaud"
NOHEAD = glob.glob(f"{R}/rlcr-prereg-A/run-20261103T222844Z-9d2314faca/checkpoints/*/step1000")[0]
HEAD = glob.glob(f"{R}/rlcr-digit-head-A/run-20261206T181914Z-0b99fc9254/checkpoints/*/step1000")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--limit", type=int, default=500); ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = load_rows(DEV, make_token_bytes(tok), 4096, tail_ok=True)[0][: args.limit]
    y = np.array([r.correct for r in rows])
    t = tok.convert_tokens_to_ids
    sp, zero, one, dot = t("Ġ"), t("0"), t("1"), t(".")
    digits = [t(str(d)) for d in range(10)]
    dtype = torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype).to(args.device).eval()
    model = PeftModel.from_pretrained(base, NOHEAD, adapter_name="nohead")
    model.load_adapter(HEAD, adapter_name="head")
    W = base.lm_head.weight
    delta = torch.load(os.path.join(HEAD, "digit_head.pt"))["delta"].to(args.device).float()  # [10, d]

    def forward(r):
        ids = torch.tensor([r.prefix + [sp, zero, dot]], device=args.device)
        h = base.model(input_ids=ids, use_cache=False).last_hidden_state[0, -4:]  # predicts Ġ, 0/1, ., digit
        return h

    def levels(h, with_delta):
        z = (h.float() @ W.float().T)  # [4, vocab]
        if with_delta:
            z[:, digits] += h.float() @ delta.T
        lp = z.log_softmax(-1)
        q = torch.cat([(lp[0, sp] + lp[1, zero] + lp[2, dot] + lp[3, digits]), (lp[0, sp] + lp[1, one])[None]]).exp()
        return (q / q.sum()).cpu(), q.sum().item()

    variants = {"rlvr": None, "nohead": "nohead", "head": "head"}
    H, Q, mass = {}, {}, {}
    t0 = time.time()
    with torch.no_grad():
        for name, adapter in variants.items():
            hs = []
            for i, r in enumerate(rows):
                if adapter is None:
                    with model.disable_adapter():
                        hs.append(forward(r))
                else:
                    model.set_adapter(adapter)
                    hs.append(forward(r))
                if i % 100 == 0:
                    print(f"{name} {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
            H[name] = torch.stack(hs)  # [n, 4, d]
        for key, (hname, wd) in {"rlvr": ("rlvr", False), "nohead": ("nohead", False), "head": ("head", True),
                                 "head_off": ("head", False)}.items():
            out = [levels(h, wd) for h in H[hname]]
            Q[key] = torch.stack([o[0] for o in out]); mass[key] = float(np.mean([o[1] for o in out]))
    vals = torch.tensor([d / 10 for d in range(10)] + [1.0])
    res = dict(n=len(rows), accuracy=float(y.mean()), variants={})
    for k, q in Q.items():
        c = (q * vals).sum(-1).numpy()
        res["variants"][k] = dict(brier=float(np.mean((c - y) ** 2)), auroc=float(roc_auc_score(y, c)), mean_conf=float(c.mean()),
                                  mass=mass[k], level_p=q.mean(0).tolist(), conf=c.tolist())
    # Logit decomposition at the decimal-digit slot (row index 3), centered over the ten digit logits.
    Wd = W[digits].float()
    def centered(z): return z - z.mean(-1, keepdim=True)
    h_head, h_rlvr, h_nohead = (H[k][:, 3].float() for k in ("head", "rlvr", "nohead"))
    z_base = centered(h_rlvr @ Wd.T)                       # the RLVR model's own digit logits
    z_lora = centered((h_head - h_rlvr) @ Wd.T)            # what the (head run's) LoRA changes, read through W
    z_lora_nh = centered((h_nohead - h_rlvr) @ Wd.T)       # same for the no-head run's LoRA
    z_delta = centered(h_head @ delta.T)                   # what the delta adds
    rms = lambda z: z.pow(2).mean().sqrt().item()
    mean_delta = z_delta.mean(0)
    res["decomp"] = dict(rms_base=rms(z_base), rms_lora=rms(z_lora), rms_lora_nohead=rms(z_lora_nh), rms_delta=rms(z_delta),
                         delta_mean_per_digit=mean_delta.tolist(), delta_rowvar_rms=rms(z_delta - mean_delta),
                         lora_mean_per_digit=z_lora.mean(0).tolist(), lora_rowvar_rms=rms(z_lora - z_lora.mean(0)),
                         h_norm_mean=h_head.norm(dim=-1).mean().item(),
                         cos_delta_lora_mean=torch.nn.functional.cosine_similarity(mean_delta, z_lora.mean(0), 0).item())
    # Does the delta's row-varying part carry correctness? AUROC of its effect on expected confidence.
    dc = Q["head"] @ vals - Q["head_off"] @ vals
    res["delta_effect"] = dict(mean_dconf=dc.mean().item(), sd_dconf=dc.std().item(), max_abs_dconf=dc.abs().max().item(),
                               auroc_of_dconf=float(roc_auc_score(y, dc.numpy())))
    res["y"] = y.tolist()
    json.dump(res, open(os.path.join(args.out, "anatomy.json"), "w"))
    torch.save({k: v[:, [1, 3]].half().cpu() for k, v in H.items()} | {"y": torch.tensor(y)}, os.path.join(args.out, "hidden.pt"))
    print(json.dumps({k: v for k, v in res.items() if k not in ("y",)} | {"variants": {k: {kk: vv for kk, vv in v.items() if kk not in ("conf", "level_p")} for k, v in res["variants"].items()}}, indent=1), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
