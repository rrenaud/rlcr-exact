"""Step-0 probe for the single-digit confidence format: no training, one model, one prompt per run.

The digit prompt is RLCR's tabc_long with the confidence asked as one digit 0-9 (value d/9). Each rollout is sampled
as usual; the read position is the first non-whitespace token after the last "<confidence>" (whitespace tokens such
as `Ġ` or a merged `>Ċ` are skipped), and the model's distribution there, from vLLM's top-K raw log-probs, gives:
  - digit mass: sum of p over the tokens 0..9 (the rest is format failure under the digit format);
  - q(d), the digits renormalised, and E_q[v] with v = d/9, scored against exact-match correctness of the last
    <answer> (Brier, AUROC), next to the confidence the rollout actually wrote.
With --prompt rlcr (the original prompt) the same read shows where a 0.x-trained model puts its first token, and the
written confidence is parsed as RLCR does (a float in [0, 1]).

usage: digit_probe.py --model M --prompt digit|rlcr --data SPLIT.jsonl --n 500 --k 4 --out OUT.jsonl
"""
import argparse, json, os, re, sys

from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rlcr_exact.grading import em_correct

RLCR = "/home/rrenaud/rlcr_platt/RLCR"
sys.path.insert(0, RLCR)
from system_prompts import get_sys_prompt

OLD_LEVEL = "The confidence level is a number between 0 and 1 (inclusive) enclosed within <confidence> </confidence> tags."
NEW_LEVEL = ("The confidence level is a single digit from 0 to 9 enclosed within <confidence> </confidence> tags, where 0 "
             "means the answer is certainly wrong, 9 means it is certainly correct, and each step in between is one ninth.")
OLD_FINAL = "<confidence> confidence level here (number between 0 and 1) </confidence>"
NEW_FINAL = "<confidence> confidence level here (a single digit from 0 to 9) </confidence>"


def system_prompt(kind):
    sp = get_sys_prompt("tabc_long")
    if kind == "rlcr":
        return sp
    assert OLD_LEVEL in sp and OLD_FINAL in sp
    return sp.replace(OLD_LEVEL, NEW_LEVEL).replace(OLD_FINAL, NEW_FINAL)


ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prompt", choices=["digit", "rlcr"], required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--max-new", type=int, default=1536)
ap.add_argument("--topk", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.data)][: a.n]
llm = LLM(model=a.model, gpu_memory_utilization=0.85, max_model_len=8192, seed=a.seed, enable_prefix_caching=True,
          max_logprobs=a.topk)
tok = llm.get_tokenizer()
piece = {}  # token id -> decoded text
digit_ids = {tok.convert_tokens_to_ids(str(d)): d for d in range(10)}
assert all(tok.decode([i]) == str(d) for i, d in digit_ids.items())
sp = system_prompt(a.prompt)
texts = [tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": f"\n\nPROBLEM: {r['problem']}\n\n"}],
                                 tokenize=False, add_generation_prompt=True) for r in rows]
params = SamplingParams(n=a.k, temperature=a.temperature, top_p=1.0, max_tokens=a.max_new, seed=a.seed,
                        stop_token_ids=[tok.convert_tokens_to_ids("<|im_end|>")], logprobs=a.topk)


def dec(i):
    if i not in piece:
        piece[i] = tok.decode([i])
    return piece[i]


def read_position(ids):
    """Index of the first non-whitespace token after the last '<confidence>', or None."""
    pieces = [dec(i) for i in ids]
    ends, pos = [], 0
    for p in pieces:
        pos += len(p)
        ends.append(pos)
    text = "".join(pieces)
    at = text.rfind("<confidence>")
    if at < 0:
        return None
    stop = at + len("<confidence>")
    for j, e in enumerate(ends):
        if e <= stop:
            continue
        rest = text[max(stop, e - len(pieces[j])): e]  # the part of token j after the tag
        if rest.strip():
            return j
    return None


res = llm.generate(texts, params, use_tqdm=False)
with open(a.out, "w") as f:
    for r, out in zip(rows, res):
        for j, o in enumerate(out.outputs):
            ids = list(o.token_ids)
            y = em_correct(o.text, r["answer"])
            found = re.findall(r"<confidence>(.*?)</confidence>", o.text, re.S)
            stated = found[-1].strip() if found else None
            rec = dict(id=r["id"], j=j, y=y, stated=stated, truncated=o.finish_reason == "length",
                       tail=o.text.split("</confidence>")[-1] if found else None, n_tokens=len(ids))
            p = read_position(ids)
            if p is not None:
                lp = o.logprobs[p]
                rec["read_token"] = dec(ids[p])
                rec["top"] = {dec(t): round(v.logprob, 5) for t, v in lp.items()}
                rec["digit_logp"] = {str(digit_ids[t]): round(v.logprob, 5) for t, v in lp.items() if t in digit_ids}
                rec["min_top_logp"] = round(min(v.logprob for v in lp.values()), 5)
                rec["prev_token"] = dec(ids[p - 1])
            f.write(json.dumps(rec) + "\n")
print(json.dumps(dict(event="done", model=a.model, prompt=a.prompt, rollouts=len(rows) * a.k)), flush=True)

# vLLM's engine shutdown can hang holding the GPU: kill the engine subprocesses, then exit (results are on disk).
import psutil
children = psutil.Process().children(recursive=True)
for ch in children:
    ch.kill()
psutil.wait_procs(children, timeout=30)
os._exit(0)
