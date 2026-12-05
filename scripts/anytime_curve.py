"""Read-only anytime-accuracy curve: if a rollout's reasoning were cut after b tokens, how likely is a forced answer
to be right? No training; first step of the anytime experiment (docs/anytime_design.md).

For each question of ROLLOUTS (tts_gen.py output or a cache file: id, prompt_ids, outputs, completion_ids, correct,
answer), builds the per-question answer trie (anytime.answer_candidates), cuts every rollout at each budget (completion
tokens, capped at the end of its thinking) and at the end of thinking, appends the question's forced
"</think>\\n<answer>" and reads the exact distribution over candidate answers at every cut in one packed forward per
chunk of rollouts (trie_score.branched_candidate_logps). Models: "base" (adapters off) and each NAME=DIR.

Writes OUT/anytime.jsonl, one line per rollout: id, split, j, correct (from the file), think_tokens, length, cuts
(completion-token offsets, one per budget then end), and per model, per cut:
  em      P(answer matches gold), RLCR's exact match       f1    P(token F1 >= 0.5)
  top_em  whether the most likely candidate matches gold    mass  trie mass (1 - off-list)
  own     P(the rollout's own final answer)
OUT/summary.json: per model, the means of those per budget, the anytime reward at a few end weights, mean think
tokens, the smallest budget whose mean top_em reaches 95% of the end cut's, and the end cut's top_em agreement with
the file's `correct` (a check on the forced suffix: it should be high).

usage: anytime_curve.py ROLLOUTS.jsonl [NAME=DIR ...] --out OUT_DIR [--budgets 0,16,32,64,128,256,512] [--limit N]
"""
import argparse, collections, glob, json, os, sys, time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rlcr_exact.anytime import answer_candidates, anytime_reward, budget_cuts, budget_weights, forced_suffix, think_end
from rlcr_exact.grading import last_answer, normalize_answer
from rlcr_exact.trie_score import branched_candidate_logps

ap = argparse.ArgumentParser()
ap.add_argument("rollouts")
ap.add_argument("adapters", nargs="*")
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="mehuldamani/hotpot-v2-correctness-7b")
ap.add_argument("--budgets", default="0,16,32,64,128,256,512")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--limit", type=int, default=0, help="questions (0: all)")
ap.add_argument("--tokens-per-forward", type=int, default=12000, help="packed length budget; rollouts are chunked to fit")
a = ap.parse_args()
budgets = [int(b) for b in a.budgets.split(",")]

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": a.device})
names = []
for spec in a.adapters:
    name, path = spec.split("=", 1)
    if not os.path.exists(os.path.join(path, "adapter_config.json")):
        path = sorted(glob.glob(os.path.join(path, "checkpoints", "*", "")))[0]
    if names:
        model.load_adapter(path, adapter_name=name.replace(".", "_"))
    else:
        model = PeftModel.from_pretrained(model, path, adapter_name=name.replace(".", "_"))
    names.append(name)
model.eval()
models = ["base"] + names


def score(name, prefixes, cuts, suffix, trie):
    if name == "base" and names:
        with model.disable_adapter():
            return branched_candidate_logps(model, prefixes, cuts, suffix, trie)
    if name != "base":
        model.set_adapter(name.replace(".", "_"))  # peft module names cannot hold "."
    return branched_candidate_logps(model, prefixes, cuts, suffix, trie)


def chunked(rows, cost):
    """Split rows into runs whose summed cost stays under --tokens-per-forward (a row over it goes alone)."""
    out, cur, used = [], [], 0
    for r in rows:
        if cur and used + cost(r) > a.tokens_per_forward:
            out.append(cur); cur, used = [], 0
        cur.append(r); used += cost(r)
    return out + ([cur] if cur else [])


os.makedirs(a.out, exist_ok=True)
t0, skipped = time.time(), collections.Counter()
acc = {m: collections.defaultdict(list) for m in models}  # model -> key -> per-rollout lists (one value per cut)
think_lens, end_vs_file = [], {m: [] for m in models}
with open(os.path.join(a.out, "anytime.jsonl"), "w") as f, torch.no_grad():
    for n, line in enumerate(open(a.rollouts)):
        if a.limit and n >= a.limit:
            break
        q = json.loads(line)
        cands = answer_candidates(tok, q["answer"], q["outputs"])
        if not cands.strings:
            skipped["no_candidates"] += 1; continue
        suffix = tok(forced_suffix(q["outputs"]), add_special_tokens=False).input_ids
        rows = []  # (j, completion ids up to the end of thinking, cut offsets, [K] mask of the rollout's own final answer)
        for j, (text, ids) in enumerate(zip(q["outputs"], q["completion_ids"])):
            end = think_end(tok.decode, text, ids)
            if end is None or "<answer>" not in text:
                skipped["no_think_or_answer"] += 1; continue
            own = normalize_answer(last_answer(text))
            rows.append((j, ids[:end], budget_cuts(end, budgets), torch.tensor([float(c == own) for c in cands.normalized])))
        if not rows:
            continue
        P = len(q["prompt_ids"])
        branch_cost = len(suffix) + len(cands.trie.tokens)
        res = {m: {} for m in models}
        for chunk in chunked(rows, lambda r: len(r[1]) + len(set(r[2])) * branch_cost):
            prefixes = [q["prompt_ids"] + r[1] for r in chunk]
            uniq = [sorted(set(r[2])) for r in chunk]  # budgets past the end share the end cut
            cuts = [[P + c for c in u] for u in uniq]
            for m in models:
                for r, u, lp in zip(chunk, uniq, score(m, prefixes, cuts, suffix, cands.trie)):
                    p = lp.float().exp().cpu()[[u.index(c) for c in r[2]]]  # [cuts, candidates]
                    res[m][r[0]] = dict(
                        em=(p @ cands.em).tolist(), f1=(p @ cands.f1).tolist(), mass=p.sum(-1).tolist(),
                        top_em=cands.em[p.argmax(-1)].tolist(),
                        own=(p @ r[3]).tolist())
        for j, ids, cuts, _ in rows:
            think_lens.append(len(ids))
            for m in models:
                for k, v in res[m][j].items():
                    acc[m][k].append(v)
                end_vs_file[m].append(float(res[m][j]["top_em"][-1] == float(q["correct"][j])))
            f.write(json.dumps(dict(id=q["id"], split=q.get("split"), j=j, correct=q["correct"][j], think_tokens=len(ids),
                                    length=len(q["completion_ids"][j]), cuts=cuts,
                                    **{m: {k: [round(x, 5) for x in v] for k, v in res[m][j].items()} for m in models})) + "\n")
        if n % 50 == 0:
            print(f"question {n} {time.time() - t0:.0f}s candidates {len(cands.strings)} skipped {dict(skipped)}", flush=True)

labels = [str(b) for b in budgets] + ["end"]
summary = dict(rollouts=len(think_lens), budgets=labels, skipped=dict(skipped),
               mean_think_tokens=sum(think_lens) / max(len(think_lens), 1), models={})
for m in models:
    means = {k: torch.tensor(v).mean(0).tolist() for k, v in acc[m].items()}
    em = torch.tensor(acc[m]["em"])
    top = means["top_em"]
    plateau = next((labels[i] for i in range(len(labels)) if top[i] >= 0.95 * top[-1]), "end")
    summary["models"][m] = dict(
        **{k: dict(zip(labels, [round(x, 4) for x in v])) for k, v in means.items()},
        anytime_reward={str(ew): round(anytime_reward(em, budget_weights(len(labels), ew)).mean().item(), 4)
                        for ew in (1.0, 0.5, 0.2)},
        plateau_budget_95=plateau, end_top_em_agrees_with_file=round(sum(end_vs_file[m]) / max(len(end_vs_file[m]), 1), 4))
json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
print("done", time.time() - t0)
