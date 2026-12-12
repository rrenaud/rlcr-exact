"""Greedy rarefact dev rollouts, think vs no-think prompt, from base or a sampler_weights path; dumps full text.
usage: inspect_rollouts.py OUT.jsonl [--model-path tinker://...sampler_weights/...] [--no-think] [--n 60]"""
import argparse, json, sys
import tinker
from tinker import types
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.renderers import get_renderer

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--model-path"); ap.add_argument("--no-think", action="store_true")
ap.add_argument("--n", type=int, default=60); ap.add_argument("--dev", default="data_tinker/rarefact/dev.jsonl")
a = ap.parse_args()
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"; base = MODEL.split(":")[0]
tok = get_tokenizer(base); ren = get_renderer("tml_v0", tok, model_name=base)
THINK_SENT, THINK_FMT = "first thinks about the reasoning process in the mind, provides", "<think> reasoning process here </think>"
PREFILL = [200001, 200004] if a.no_think else []
sc = tinker.ServiceClient()
s = (sc.create_sampling_client(model_path=a.model_path) if a.model_path else sc.create_sampling_client(base_model=MODEL))
dev = [json.loads(l) for l in open(a.dev)][: a.n]
params = types.SamplingParams(max_tokens=1536, temperature=0.0, stop=ren.get_stop_sequences())
futs = []
for q in dev:
    sp = q["system"]
    if a.no_think:
        sp = sp.replace(THINK_SENT, "provides").replace(THINK_FMT, "")
    ids = ren.build_generation_prompt([dict(role="system", content=sp), dict(role="user", content=q["user"])], effort=0.0).to_ints() + PREFILL
    futs.append((q, s.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=params)))
with open(a.out, "w") as f:
    for q, fu in futs:
        t = fu.result().sequences[0].tokens
        f.write(json.dumps(dict(id=q["id"], q=q["user"].split("Question:")[1].split("Your answer")[0].strip(), gold=q["answer"],
                                ntok=len(t), text=tok.decode(t))) + "\n")
print("done", a.out, flush=True)
import os; os._exit(0)
