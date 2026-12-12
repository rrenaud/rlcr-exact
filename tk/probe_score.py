"""Probe q-scoring on Tinker for rlcr11 (Inkling-2-Mini): per well-formed rollout from probe_sample.py,
(a) full log q(c) of the 11 candidates from 11 sampler requests (prefix + candidate, last-n prompt logprobs),
(b) the head (0/1 and the ten digits) from ONE request with target_prompt_logprobs,
(c) the trainer's forward with 2D target_tokens on one datum, against (a)/(b).
usage: probe_score.py --rollouts data_tinker/probe_native.jsonl --rows 12
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
import tinker
from tinker import types
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.renderers import get_renderer
sys.path.insert(0, os.path.dirname(__file__))
from cands import FORMAT, candidates, confidence_cut

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
ap.add_argument("--rollouts", required=True); ap.add_argument("--data", default="data_tinker/dev.jsonl")
ap.add_argument("--rows", type=int, default=12); ap.add_argument("--effort", type=float, default=0.0)
ap.add_argument("--train-check", action="store_true")
a = ap.parse_args()
base = a.model.split(":")[0]
tok = get_tokenizer(base); ren = get_renderer("tml_v0", tok, model_name=base)
texts, values, seqs = candidates(tok)
print("candidates", [tok.decode(s) for s in seqs[:1]], seqs[0])
qtext = {json.loads(l)["id"]: json.loads(l) for l in open(a.data)}
rows = []
for l in open(a.rollouts):
    q = json.loads(l)
    pr = ren.build_generation_prompt([dict(role="system", content=qtext[q["id"]]["system"]),
                                      dict(role="user", content=qtext[q["id"]]["user"])], effort=a.effort).to_ints()
    for r in q["rollouts"]:
        if r["stop_reason"] == "stop" and FORMAT.match(r["content"]):
            cut = confidence_cut(tok, r["tokens"])
            if cut:
                rows.append(pr + r["tokens"][:cut])
rows = rows[: a.rows]
sc = tinker.ServiceClient()
samp = sc.create_sampling_client(base_model=a.model).result()
one_tok = types.SamplingParams(max_tokens=1, temperature=1.0)
t0 = time.time()
# (a) 11 requests per row
futs = [[samp.sample(prompt=types.ModelInput.from_ints(p + s), num_samples=1, sampling_params=one_tok,
                     include_prompt_logprobs=True, prompt_logprobs_last_n=len(s)) for s in seqs] for p in rows]
logq = np.array([[sum(f.result().prompt_logprobs[-len(s):]) for f, s in zip(fr, seqs)] for fr in futs])
ta = time.time() - t0
pos_lp = [[f.result().prompt_logprobs[-len(s):] for f, s in zip(fr, seqs)] for fr in futs]
# (b) one request per row: prefix + "0.0" + tail, target ids at the first-token and digit positions
digits = [s[2] for s in seqs[:10]]; first = [seqs[0][0], seqs[10][0]]
t1 = time.time(); heads = []
for p in rows:
    full = p + seqs[0]
    ids = torch.full((len(full) - 1, 10), -1, dtype=torch.int64)
    ids[len(p) - 1, :2] = torch.tensor(first)        # row i scores prompt position i + 1: position len(p) is the first token
    ids[len(p) + 1, :] = torch.tensor(digits)         # position len(p) + 2 is the digit
    heads.append(samp.sample(prompt=types.ModelInput.from_ints(full), num_samples=1, sampling_params=one_tok,
                             target_prompt_logprobs=types.TensorData.from_torch_sparse(ids, pad_value=-1)))
heads = [h.result().target_prompt_logprobs.to_torch() for h in heads]
tb = time.time() - t1
for i, (p, h) in enumerate(zip(rows, heads)):
    q = np.exp(logq[i]); R1, R0 = [0.5 * (1 + y + 1 - (y - np.array(values)) ** 2) for y in (1, 0)]
    head_a = [pos_lp[i][d][2] for d in range(10)]  # digit logp from the full-sequence requests
    print(f"row {i}: listed mass {q.sum():.3f}  q(1.0) {q[10]:.3f}  argmax {texts[q.argmax()]}  "
          f"p(0) {math.exp(pos_lp[i][0][0]):.3f} vs head {math.exp(h[len(p) - 1, 0]):.3f}  "
          f"digit max|diff| {np.abs(np.array(head_a) - h[len(p) + 1].numpy()).max():.4f}  "
          f"tail mass(0.d) {np.exp([sum(pos_lp[i][d][3:]) for d in range(10)]).round(3).tolist()}")
print(json.dumps(dict(rows=len(rows), secs_11req=round(ta, 1), secs_head=round(tb, 1), mean_listed=float(np.exp(logq).sum(1).mean()))))
if a.train_check:
    tc = sc.create_lora_training_client(base_model=a.model, rank=4, train_unembed=False).result()
    p = rows[0]; full = p + seqs[0]
    T = len(full) - 1
    tgt = torch.zeros((T, 10), dtype=torch.int64); w = torch.zeros((T, 10))
    tgt[:, 0] = torch.tensor(full[1:]); w[:, 0] = 1.0
    tgt[len(p) - 1, :2] = torch.tensor(first); tgt[len(p) + 1, :] = torch.tensor(digits)
    d = types.Datum(model_input=types.ModelInput.from_ints(full[:-1]), loss_fn_inputs=dict(target_tokens=tgt, weights=w))
    out = tc.forward([d], "cross_entropy").result()
    lp = out.loss_fn_outputs[0]["logprobs"].to_torch().reshape(T, 10)
    print("trainer vs sampler: first-token", lp[len(p) - 1, :2].tolist(), heads[0][len(p) - 1, :2].tolist())
    print("  digits", lp[len(p) + 1].tolist()); print("  sampler", heads[0][len(p) + 1].tolist())
    print("  tail", lp[len(p) + 2:, 0].tolist(), "sampler", pos_lp[0][0][3:])
    print("  loss", out.metrics)
sys.stdout.flush(); os._exit(0)
