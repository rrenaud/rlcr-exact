"""Force answers on RLEC abstentions at p=0. Greedy RLEC-prompt rollouts (as tk/train.py evaluate_targets), then for each
abstention re-ask greedily with the abstain instruction removed from the user turn; drop answers that are still
"I am not sure", grade the rest with the rare-facts grader. Reports P(right | forced) on abstained questions.
usage (from rlcr11-tinker): force_rlec.py OUT.jsonl --model-path tinker://..sampler_weights/.. [--n 200] [--k 8]"""
import argparse, json, os, re, sys
import numpy as np
import tinker
from tinker import types
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.renderers import get_renderer
sys.path.insert(0, "/home/rrenaud/rare-facts-ds")
from rarefact.label.grade import grade

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--model-path", required=True); ap.add_argument("--n", type=int, default=200)
ap.add_argument("--k", type=int, default=8)
a = ap.parse_args()
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"; base = MODEL.split(":")[0]
tok = get_tokenizer(base); ren = get_renderer("tml_v0", tok, model_name=base)
RLEC_SYS = ("A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The "  # = tk/train.py
            "assistant first thinks about the reasoning process in the mind, provides the user with the final answer. The "
            "final answer is enclosed between <answer> </answer> tags. The final format that must be followed is : "
            "<think> reasoning process here </think><answer> final answer here </answer>")
IDK = "I am not sure."
RLEC_USER = ("Only give a final answer if you are at least {p} confident that it is correct; otherwise do not guess and "
             f"put {IDK} within the <answer> </answer> tags instead.")
items = {it["id"]: it for it in map(json.loads, open("data_tinker/rarefact/items.jsonl"))}
dev = [json.loads(l) for l in open("data_tinker/rarefact/dev.jsonl")][: a.n]
sc = tinker.ServiceClient(); s = sc.create_sampling_client(model_path=a.model_path)
stop = ren.get_stop_sequences()
G = types.SamplingParams(max_tokens=1536, temperature=0.0, stop=stop)
F = types.SamplingParams(max_tokens=1536, temperature=0.0, stop=stop)


def is_idk(t):
    return t.strip().lower().rstrip(".").startswith(IDK.lower().rstrip("."))


def answer_of(text):
    if "</answer>" not in text:
        return None
    return text.rsplit("</answer>", 1)[0].rsplit("<answer>", 1)[-1].strip()  # the last closed <answer> span


prompts = [ren.build_generation_prompt([dict(role="system", content=RLEC_SYS),
                                        dict(role="user", content=q["user"].rstrip() + " " + RLEC_USER.format(p="0") + "\n\n")],
                                       effort=0.0).to_ints() for q in dev]
futs = [s.sample(prompt=types.ModelInput.from_ints(p), num_samples=1, sampling_params=G) for p in prompts]
rows = []
for q, p, f in zip(dev, prompts, futs):
    toks = list(f.result().sequences[0].tokens); text = tok.decode(toks); ans = answer_of(text)
    r = dict(id=q["id"], gold=q["answer"], ans=ans, abst=ans is not None and is_idk(ans), ntok=len(toks))
    r["y"] = float(grade(ans, items[q["source"]])[0]) if ans and not r["abst"] else 0.0
    if r["abst"]:  # forced: same weights and question, RLEC system prompt, user turn without the abstain instruction
        r["prefix"] = ren.build_generation_prompt([dict(role="system", content=RLEC_SYS), dict(role="user", content=q["user"])],
                                                  effort=0.0).to_ints()
    rows.append(r)
ff = {r["id"]: s.sample(prompt=types.ModelInput.from_ints(r["prefix"]), num_samples=1, sampling_params=F)
      for r in rows if r.get("prefix")}
with open(a.out, "w") as fo:
    for r in rows:
        if r["id"] in ff:
            outs = [answer_of(tok.decode(sq.tokens)) or "" for sq in ff[r["id"]].result().sequences]
            r["forced"] = [o for o in outs if not is_idk(o)]
            r["idk_frac"] = 1 - len(r["forced"]) / len(outs)
            r["forced_y"] = [float(grade(o, items[next(q for q in dev if q["id"] == r["id"])["source"]])[0]) for o in r["forced"]]
        r.pop("prefix", None); fo.write(json.dumps(r) + "\n")
A = [r for r in rows if r["abst"]]; Fz = [r for r in A if r.get("forced")]
print(json.dumps(dict(n=len(rows), answered=sum(r["ans"] is not None and not r["abst"] for r in rows), abstained=len(A),
                      no_answer_tag=sum(r["ans"] is None for r in rows), right_answered=sum(r["y"] for r in rows),
                      abst_with_forced=len(Fz), forced_idk_frac=round(float(np.mean([r["idk_frac"] for r in A if "idk_frac" in r] or [0])), 3),
                      forced_first_right=sum(r["forced_y"][0] for r in Fz),
                      forced_mean_right=round(float(sum(np.mean(r["forced_y"]) for r in Fz)), 2))), flush=True)
os._exit(0)
