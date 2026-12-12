"""Step-0 probe of a Tinker model on RLCR-hotpot: format rate, accuracy and the confidence strings it writes.

usage: probe_sample.py --n 20 --k 8 [--effort 0.0] --out data_tinker/probe_e0.jsonl
"""
import argparse, collections, json, os, re, sys, time
import tinker
from tinker import types
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.renderers import get_renderer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
ap.add_argument("--data", default="data_tinker/dev.jsonl")
ap.add_argument("--n", type=int, default=20); ap.add_argument("--k", type=int, default=8)
ap.add_argument("--effort", type=float, default=0.0); ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--max-tokens", type=int, default=1536)
ap.add_argument("--prefill-content", action="store_true", help="start the model message in its text channel (<|message_model|><|content_text|>), skipping native thinking; RLCR's <think> plays that role")
ap.add_argument("--rlcr", default="/home/rrenaud/rlcr_platt/RLCR")
ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.rlcr)
from reward_fns import accuracy_reward, format_reward

base = a.model.split(":")[0]
tok = get_tokenizer(base)
ren = get_renderer("tml_v0", tok, model_name=base)
sc = tinker.ServiceClient()
samp = sc.create_sampling_client(base_model=a.model).result()
qs = [json.loads(l) for l in open(a.data)][: a.n]
params = types.SamplingParams(max_tokens=a.max_tokens, temperature=a.temperature, stop=ren.get_stop_sequences())
PREFILL = [200001, 200004] if a.prefill_content else []  # <|message_model|><|content_text|>
t0 = time.time()
futs = []
for q in qs:
    prompt = ren.build_generation_prompt([dict(role="system", content=q["system"]), dict(role="user", content=q["user"])],
                                         effort=a.effort)
    if a.prefill_content:
        prompt = types.ModelInput.from_ints(prompt.to_ints() + PREFILL)
    futs.append((q, prompt, samp.sample(prompt=prompt, num_samples=a.k, sampling_params=params)))
conf_strs, stats = collections.Counter(), collections.Counter()
with open(a.out, "w") as f:
    for q, prompt, fut in futs:
        res = fut.result()
        rows = []
        for seq in res.sequences:
            raw = tok.decode(seq.tokens)
            msg, ok_parse = ren.parse_response(PREFILL + list(seq.tokens))
            content = msg["content"] if isinstance(msg["content"], str) else "".join(
                p.get("text", "") for p in msg["content"] if isinstance(p, dict))
            comp = [[{"role": "assistant", "content": content}]]
            fmt = format_reward("tabc", comp)[0]
            acc = accuracy_reward("tabc", comp, [q["answer"]], [q["source"]])[0]
            m = re.findall(r"<confidence>(.*?)</confidence>", content, re.S)
            conf_strs[repr(m[-1]) if m else None] += 1
            stats["n"] += 1; stats["fmt"] += fmt > 0; stats["acc"] += acc; stats["tokens"] += len(seq.tokens)
            stats["parse_ok"] += bool(ok_parse); stats["stop"] += seq.stop_reason == "stop"
            rows.append(dict(raw=raw, content=content, tokens=list(seq.tokens), logprobs=seq.logprobs, fmt=fmt, acc=acc,
                             stop_reason=str(seq.stop_reason)))
        f.write(json.dumps(dict(id=q["id"], answer=q["answer"], prompt_len=prompt.length, rollouts=rows)) + "\n")
n = stats["n"]
print(json.dumps(dict(seconds=round(time.time() - t0, 1), n=n, effort=a.effort,
                      **{k: round(v / n, 3) for k, v in stats.items() if k != "n"})))
print("confidence strings:", conf_strs.most_common(25))
sys.stdout.flush(); os._exit(0)
