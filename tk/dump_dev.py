"""Per-question greedy dev dump (the eval of tk/train.py, kept per row) plus each row's per-token logprobs of the 11
rlcr11 candidates, for confidence distributions, reliability / isotonic analysis and the tail-mass check.

usage: dump_dev.py OUT.jsonl [--state tinker://.../weights/stepNNNN] [--dev-n 500]   (no --state = untrained base)
"""
import argparse, json, os, sys
import numpy as np
import tinker
from tinker import types
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.renderers import get_renderer
sys.path.insert(0, os.path.dirname(__file__))
from cands import FORMAT, candidates, confidence_cut

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--state"); ap.add_argument("--dev-n", type=int, default=500)
ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
ap.add_argument("--dev", default="data_tinker/dev.jsonl"); ap.add_argument("--max-tokens", type=int, default=1536)
ap.add_argument("--rlcr", default="/home/rrenaud/rlcr_platt/RLCR")
a = ap.parse_args()
sys.path.insert(0, a.rlcr)
from reward_fns import accuracy_reward

base = a.model.split(":")[0]
tok = get_tokenizer(base); ren = get_renderer("tml_v0", tok, model_name=base)
TEXTS, VALUES, SEQS = candidates(tok)
sc = tinker.ServiceClient()
if a.state and "/sampler_weights/" not in a.state:
    # a save_state checkpoint can't be sampled; converting it needs a training client (one of the free tier's 2)
    tc = sc.create_training_client_from_state(a.state).result()
    a.state = tc.save_weights_for_sampler(name=a.state.rstrip("/").split("/")[-1] + "_dump").result().path
    print("sampler weights:", a.state, flush=True)
    del tc
sampler = (sc.create_sampling_client(model_path=a.state) if a.state else sc.create_sampling_client(base_model=a.model)).result()
dev = [json.loads(l) for l in open(a.dev)][: a.dev_n]
pids = [ren.build_generation_prompt([dict(role="system", content=q["system"]), dict(role="user", content=q["user"])],
                                    effort=0.0).to_ints() for q in dev]
params = types.SamplingParams(max_tokens=a.max_tokens, temperature=0.0, stop=ren.get_stop_sequences())
futs = [sampler.sample(prompt=types.ModelInput.from_ints(p), num_samples=1, sampling_params=params) for p in pids]

rows = []
for q, p, f in zip(dev, pids, futs):
    seq = f.result().sequences[0]; toks = list(seq.tokens)
    msg, _ = ren.parse_response(toks)
    content = msg["content"] if isinstance(msg["content"], str) else "".join(
        x.get("text", "") for x in msg["content"] if isinstance(x, dict))
    m = FORMAT.match(content) if seq.stop_reason == "stop" else None
    cut = confidence_cut(tok, toks) if m else None
    y = float(accuracy_reward("tabc", [[{"role": "assistant", "content": content}]], [q["answer"]], [q["source"]])[0])
    conf = None
    if m:
        try:
            conf = float(m.group(2)); conf = conf if 0 <= conf <= 1 else None
        except ValueError:
            pass
    tail = toks[cut:] if cut else None
    rows.append(dict(id=q["id"], y=y, good=cut is not None, conf=conf, conf_text=m.group(2) if m else None,
                     onlist=next((i for i, s in enumerate(SEQS) if tail == s), None), truncated=seq.stop_reason != "stop",
                     n_tokens=len(toks), prefix=p + toks[:cut] if cut else None))
# per-token logprobs of every candidate after the row's own `<confidence>`
qf = [[sampler.sample(prompt=types.ModelInput.from_ints(r["prefix"] + s), num_samples=1,
                      sampling_params=types.SamplingParams(max_tokens=1), include_prompt_logprobs=True,
                      prompt_logprobs_last_n=len(s)) for s in SEQS] if r["prefix"] else None for r in rows]
with open(a.out, "w") as fo:
    for r, fr in zip(rows, qf):
        r.pop("prefix")
        r["cand_lp"] = [list(f.result().prompt_logprobs[-len(s):]) for f, s in zip(fr, SEQS)] if fr else None
        fo.write(json.dumps(r) + "\n")
g = [r for r in rows if r["conf"] is not None]
c, y = np.array([r["conf"] for r in g]), np.array([r["y"] for r in g])
print(json.dumps(dict(out=a.out, n=len(rows), format=np.mean([r["good"] for r in rows]), acc=np.mean([r["y"] for r in rows]),
                      brier=float(np.mean((c - y) ** 2)), mean_conf=float(c.mean()))), flush=True)
os._exit(0)
