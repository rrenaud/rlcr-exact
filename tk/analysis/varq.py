"""Confidence spread on rarefact dev, RLCR prompt: greedy rollout per question, then q over the 11 rlcr11 candidates at
the last <confidence> (11 scoring requests per row, as tk/train.py score_q). Reports between-question SD of the stated
value and of E_q[c], mean within-question SD_q, mean max q, and the variance split.
usage (from rlcr11-tinker): varq.py OUT.jsonl [--model-path tinker://..sampler_weights/..] [--no-think] [--n 200]"""
import argparse, json, os, re, sys
import numpy as np
import tinker
from tinker import types
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.renderers import get_renderer
sys.path.insert(0, "tk")
from cands import candidates, confidence_cut
sys.path.insert(0, "/home/rrenaud/rare-facts-ds")
from rarefact.label.grade import grade

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--model-path"); ap.add_argument("--no-think", action="store_true"); ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"; base = MODEL.split(":")[0]
tok = get_tokenizer(base); ren = get_renderer("tml_v0", tok, model_name=base)
TEXTS, VALUES, SEQS = candidates(tok); V = np.array(VALUES)
items = {it["id"]: it for it in map(json.loads, open("data_tinker/rarefact/items.jsonl"))}
THINK_SENT, THINK_FMT = "first thinks about the reasoning process in the mind, provides", "<think> reasoning process here </think>"
PREFILL = [200001, 200004] if a.no_think else []
sc = tinker.ServiceClient()
s = sc.create_sampling_client(model_path=a.model_path) if a.model_path else sc.create_sampling_client(base_model=MODEL)
dev = [json.loads(l) for l in open("data_tinker/rarefact/dev.jsonl")][: a.n]
params = types.SamplingParams(max_tokens=1536, temperature=0.0, stop=ren.get_stop_sequences())
prompts, futs = [], []
for q in dev:
    sp = q["system"]
    if a.no_think:
        sp = sp.replace(THINK_SENT, "provides").replace(THINK_FMT, "")
    p = ren.build_generation_prompt([dict(role="system", content=sp), dict(role="user", content=q["user"])], effort=0.0).to_ints() + PREFILL
    prompts.append(p); futs.append(s.sample(prompt=types.ModelInput.from_ints(p), num_samples=1, sampling_params=params))
rows = []
for q, p, f in zip(dev, prompts, futs):
    toks = list(f.result().sequences[0].tokens)
    text = tok.decode(toks); body = text.rsplit("</think>", 1)[-1]
    ans = re.findall(r"<answer>(.*?)</answer>", body, re.S); cf = re.findall(r"<confidence>\s*([0-9.]+)\s*</confidence>", body)
    cut = confidence_cut(tok, toks)
    try:
        c = float(cf[-1])
    except (IndexError, ValueError):
        c = None
    if cut is None or c is None:
        continue
    y = float(grade(ans[-1].strip(), items[q["source"]])[0]) if ans else 0.0
    rows.append(dict(id=q["id"], y=y, c=c, prefix=p + toks[:cut], ntok=len(toks)))
qf = [[s.sample(prompt=types.ModelInput.from_ints(r["prefix"] + sq), num_samples=1, sampling_params=types.SamplingParams(max_tokens=1),
                include_prompt_logprobs=True, prompt_logprobs_last_n=len(sq)) for sq in SEQS] for r in rows]
with open(a.out, "w") as fo:
    for r, fr in zip(rows, qf):
        lq = np.array([sum(x.result().prompt_logprobs[-len(sq):]) for x, sq in zip(fr, SEQS)])
        mass = float(np.exp(lq).sum()); qn = np.exp(lq - lq.max()); qn /= qn.sum()
        r.update(q=qn.round(4).tolist(), listed=mass, Eq=float(qn @ V), sdq=float(np.sqrt(qn @ (V - qn @ V) ** 2)), maxq=float(qn.max()))
        del r["prefix"]; fo.write(json.dumps(r) + "\n")
R = rows; c = np.array([r["c"] for r in R]); Eq = np.array([r["Eq"] for r in R]); y = np.array([r["y"] for r in R])
sdq = np.array([r["sdq"] for r in R])
print(json.dumps(dict(n=len(R), acc=round(y.mean(), 3), sd_stated=round(c.std(), 3), sd_Eq=round(Eq.std(), 3), mean_sdq=round(sdq.mean(), 3),
                      var_between=round(Eq.var(), 4), var_within=round(float((sdq ** 2).mean()), 4), mean_maxq=round(float(np.mean([r["maxq"] for r in R])), 3),
                      listed=round(float(np.mean([r["listed"] for r in R])), 3), brier_stated=round(float(((c - y) ** 2).mean()), 4),
                      brier_Eq=round(float(((Eq - y) ** 2).mean()), 4), exp_brier_q=round(float(np.mean([np.array(r["q"]) @ (V - r["y"]) ** 2 for r in R])), 4))), flush=True)
os._exit(0)
