"""rlcr11 exact vs sampled (RLCR k = 1) online GRPO on Tinker, Inkling-2-Mini (free tier). The Stage B/C recipe of
scripts/train_frozen.py (--refresh-every 1 --answer-pg 1 --pg-balance rlcr), with each step's loss sent as built-in
`cross_entropy` weights (tk/objective.py): one datum per rollout in both arms, so the exact arm trains on the same
tokens as k = 1 and its extra cost is 11 short suffix-scoring sampler requests per well-formed rollout.

Deviations from the local recipe (knobs): model Inkling-2-Mini (MoE, native thinking at effort 0.0 stands in for
RLCR's <think>; format = [<think>..</think>] <answer> <analysis> <confidence>, tk/cands.py FORMAT); LoRA rank 4 on
every layer's attention + MLP (no layer subset on Tinker; no unembed); answer KL = k3 on sampled tokens against the
base model instead of a top-64 coarse KL; Adam beta2 0.999, eps 1e-8 as torch's defaults.

usage: train.py --arm exact|sampled --out DIR [--lr 2.4e-4 --W 0.0054 --steps 600 ...]   (resumes from DIR/state.json)
"""
import argparse, collections, json, os, random, re, sys, time
import numpy as np, torch
import tinker
from tinker import types
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.renderers import get_renderer
sys.path.insert(0, os.path.dirname(__file__))
from cands import FORMAT, candidates, confidence_cut
from objective import exact_terms, exact_terms_written, k3_weight, rlcr_reward

ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["exact", "sampled"], required=True)
ap.add_argument("--path", choices=["drawn", "written"], default="drawn",
                help="exact arm: tokens past the 2D head follow a candidate drawn ~ qR (drawn) or the value the rollout "
                "wrote, weight R (written; one datum = the rollout's own sequence, so rlec_rlcr's decision rides along)")
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
ap.add_argument("--train", default="data_tinker/train4k.jsonl"); ap.add_argument("--dev", default="data_tinker/dev.jsonl")
ap.add_argument("--lr", type=float, default=2.4e-4); ap.add_argument("--W", type=float, default=0.0054)
ap.add_argument("--steps", type=int, default=600); ap.add_argument("--questions", type=int, default=16)
ap.add_argument("--k", type=int, default=8); ap.add_argument("--max-tokens", type=int, default=1536)
ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--effort", type=float, default=0.0)
ap.add_argument("--rank", type=int, default=4); ap.add_argument("--seed", type=int, default=300)
ap.add_argument("--eval-every", type=int, default=50); ap.add_argument("--dev-n", type=int, default=500)
ap.add_argument("--save-every", type=int, default=25)
ap.add_argument("--log-q-every", type=int, default=10, help="sampled arm: score q on this step's rows for diagnostics "
                "(after the update is sent, off the critical path)")
ap.add_argument("--rlcr", default="/home/rrenaud/rlcr_platt/RLCR")
ap.add_argument("--fast-q", action="store_true", help="exact arm: q from ONE sparse request per rollout "
                "(target logprobs at the first-token, `.` and digit positions of prefix + `0.`), instead of 11 full "
                "candidate requests; drops the near-deterministic tail after the value (and `.0` after `1`)")
ap.add_argument("--check-q", action="store_true", help="also run the 11-request scorer and log the max |log q| gap")
ap.add_argument("--time-budget", type=float, default=0, help="stop once cumulative train-step seconds (evals excluded) "
                "reach this; with --eval-times, eval when the cumulative time first crosses each mark")
ap.add_argument("--step-cap", type=float, default=0, help="count at most this many seconds of a step toward "
                "--time-budget (Tinker stalls of ~1,000 s/step on 2026-12-05; the reference runs never exceeded 278 s)")
ap.add_argument("--eval-times", default="", help="comma-separated cumulative train seconds to eval at")
ap.add_argument("--conf-format", choices=["rlcr11", "bits4"], default="rlcr11", help="bits4 (sampled arm only): "
                "bitwise-conf's prompt (RLCR tabc_long with the confidence instruction swapped for 4 bits in "
                "<confidence_bits> </confidence_bits>), value int(bits, 2) / 15, graded by rewriting the tag as rlcr's")
ap.add_argument("--grader", choices=["rlcr", "rarefact"], default="rlcr", help="rarefact: correctness = "
                "~/rare-facts-ds rarefact.label.grade (year tolerance, aliases, surname credit) of the last <answer> "
                "after thinking, item looked up by `source` in --rarefact-items (tk/build_rarefact.py)")
ap.add_argument("--no-think", action="store_true", help="knob: skip Inkling's native thinking (the prompt ends with "
                "<|message_model|><|content_text|>, so the completion starts in the text channel) and drop the think step "
                "from RLCR's prompt (format <answer> <analysis> <confidence>)")
ap.add_argument("--objective", choices=["rlcr", "rlec", "rlec_rlcr"], default="rlcr", help="rlec (He et al., arXiv "
                "2610.35059): a target p in the user turn, answer or `I am not sure.`, reward (1-p)^b R_p with R_p = 1 / "
                "-p/(1-p) / 0, b ramped 0 -> 1, no confidence in the format. rlec_rlcr: RLCR's format plus <decision> "
                "ANSWER|IDK </decision> after the confidence; reward (1-p)^b R_Kalai(decision) + lam [(1-p)^b] "
                "rlcr_reward(q, y), the RLCR term scored on every response (sampled arm only)")
ap.add_argument("--lam", type=float, default=1.0, help="rlec_rlcr: weight of the RLCR term (sampled: R at the stated "
                "value; exact: sum_c q(c) R(c) on the answer tokens and the exact confidence-head gradient, the decision "
                "tokens trained on the actual continuation)")
ap.add_argument("--gamma", type=float, default=0.0, help="rlec_rlcr knob: correctness bonus gamma*y added to every "
                "row's reward whatever the decision, so the answer keeps a correctness signal when the model says IDK "
                "(the confidence head still carries only the RLCR term)")
ap.add_argument("--head-scale", type=float, default=1.0, help="rlec_rlcr exact knob: multiply the confidence-head "
                "weights (not the reward) by this; 1 + 2 gamma / lam keeps the head's weight relative to the answer's "
                "correctness weight (lam/2 + gamma) at its gamma = 0 ratio, since Adam normalises the shared LoRA update")
ap.add_argument("--lam-scale", action="store_true", help="rlec_rlcr: also scale the RLCR term by (1-p)^b")
ap.add_argument("--b", type=float, default=-1, help="rlec: fixed stability coefficient; < 0 = linear 0 -> 1 over --b-steps")
ap.add_argument("--b-steps", type=int, default=0, help="rlec: steps of the b ramp (0 = --steps)")
ap.add_argument("--p-max", type=float, default=0.9); ap.add_argument("--p-zero", type=float, default=0.1)
ap.add_argument("--eval-ps", default="0,0.3,0.6,0.9", help="rlec*: dev targets; rlcr: thresholds use 0, 0.1 .. 0.9")
ap.add_argument("--eval-p-n", type=int, default=200, help="rlec*: dev questions per target")
ap.add_argument("--rarefact-items", default="data_tinker/rarefact/items.jsonl")
ap.add_argument("--rarefact-repo", default="/home/rrenaud/rare-facts-ds")
ap.add_argument("--oracle", action="store_true", help="rows with p_win (poker claim format): y = exact P(the stated "
                "answer is right) = p_win for 'yes', 1 - p_win for 'no', 0 otherwise, instead of the one sampled label. "
                "rlcr_reward(v, p) differs from E_outcome[rlcr_reward(v, y)] by -p(1-p)/2, constant within a group")
a = ap.parse_args()
sys.path.insert(0, a.rlcr)
from reward_fns import accuracy_reward

assert not (a.conf_format == "bits4" and a.arm == "exact"), "bits4 is sampled-only on Tinker"
assert a.head_scale == 1.0 or (a.arm == "exact" and a.objective == "rlec_rlcr"), "--head-scale: exact rlec_rlcr only"
assert a.objective == "rlcr" or ((a.arm == "sampled" or a.objective == "rlec_rlcr") and a.conf_format == "rlcr11" and not a.oracle), \
    "rlec objectives: rlcr11 format, no oracle; rlec is sampled-only (no confidence), rlec_rlcr takes either arm"
RLEC_SYS = ("A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The "
            "assistant first thinks about the reasoning process in the mind, provides the user with the final answer. The "
            "final answer is enclosed between <answer> </answer> tags. The final format that must be followed is : "
            "<think> reasoning process here </think><answer> final answer here </answer>")
IDK_TEXT = "I am not sure."
RLEC_USER = ("Only give a final answer if you are at least {p} confident that it is correct; otherwise do not guess and "
             f"put {IDK_TEXT} within the <answer> </answer> tags instead.")
DEC_FINAL = " <decision> ANSWER or IDK </decision>"
DEC_USER = ("After your confidence, give your decision within <decision> </decision> tags: ANSWER if you are at least {p} "
            "confident that your answer is correct, otherwise IDK. Your answer and confidence are graded either way.")
RLEC_FORMAT = re.compile(r"\s*(<think>.*?</think>\s*)?<answer>(.*?)</answer>\s*\Z", re.S)
DEC_FORMAT = re.compile(FORMAT.pattern[: -len(r"\s*\Z")] + r"\s*<decision>\s*(ANSWER|IDK)\s*</decision>\s*\Z", re.S)
assert FORMAT.pattern.endswith(r"</confidence>\s*\Z")


def b_at(step):
    return a.b if a.b >= 0 else min(1.0, step / (a.b_steps or a.steps))


def kalai(p, b, ans, y):
    """RLEC's (1-p)^b R_p for one response: answered and right, answered and wrong, or abstained."""
    return 0.0 if not ans else (1 - p) ** b if y else -p * (1 - p) ** (b - 1)


def fmt_p(p):
    return f"{p:g}"
OLD_LEVEL = "The confidence level is a number between 0 and 1 (inclusive) enclosed within <confidence> </confidence> tags."
NEW_LEVEL = ("The confidence level is the probability that the answer is correct, given as the first 4 bits of its "
             "binary expansion, enclosed within <confidence_bits> </confidence_bits> tags. The first bit says whether it "
             "is above 1/2, and each later bit halves the remaining interval.")  # = bitwise-conf src/rlcr_exact/bits.py
OLD_FINAL = "<confidence> confidence level here (number between 0 and 1) </confidence>"
NEW_FINAL = "<confidence_bits> 4 bits here </confidence_bits>"
BITS_RE = re.compile(r"<confidence_bits>\s*([01]{4})\s*</confidence_bits>")


THINK_SENT, THINK_FMT = "first thinks about the reasoning process in the mind, provides", "<think> reasoning process here </think>"
PREFILL = [200001, 200004] if a.no_think else []  # <|message_model|><|content_text|> (Inkling tml_v0)


def system_prompt(sp):
    if a.objective == "rlec":
        sp = RLEC_SYS
    elif a.objective == "rlec_rlcr":
        assert sp.rstrip().endswith(OLD_FINAL), "not RLCR's tabc_long system prompt"
        sp = sp.rstrip() + DEC_FINAL
    if a.no_think:
        assert THINK_SENT in sp and THINK_FMT in sp, "not RLCR's tabc_long system prompt"
        sp = sp.replace(THINK_SENT, "provides").replace(THINK_FMT, "")
    if a.conf_format != "bits4":
        return sp
    assert OLD_LEVEL in sp and OLD_FINAL in sp, "not RLCR's tabc_long system prompt"
    return sp.replace(OLD_LEVEL, NEW_LEVEL).replace(OLD_FINAL, NEW_FINAL)


def bits_cut(tok, toks):
    """Index just past the last `<` `confidence` `_` `bits` `>` in a token list, or None."""
    want = [tok.encode(x)[0] for x in ("confidence", "_", "bits", ">")]
    for i in range(len(toks) - 4, 0, -1):
        if toks[i:i + 4] == want and tok.decode([toks[i - 1]]).strip() == "<":
            return i + 4
    return None


os.makedirs(a.out, exist_ok=True)
base = a.model.split(":")[0]
tok = get_tokenizer(base)
ren = get_renderer("tml_v0", tok, model_name=base)
TEXTS, VALUES, SEQS = candidates(tok)
FIRST = [SEQS[0][0], SEQS[10][0]]           # `0`, `1`
DIGITS = [s[2] for s in SEQS[:10]]           # `0` .. `9` after `0.`
CLOSE = SEQS[0][3:7]                         # `<` `/` `confidence` `>`
# rlec_rlcr: the decision follows `</confidence>`, so a candidate ends at the closing tag (no end-of-message tokens)
QSEQS = [s[:-2] for s in SEQS] if a.objective == "rlec_rlcr" else SEQS


def terms_of(g):
    """Exact-arm weights for one well-formed rollout (objective.exact_terms / exact_terms_written)."""
    if a.path == "written":
        return exact_terms_written(g["logq"], g["y"], g["onlist"])
    return exact_terms(g["logq"], g["y"], nrng)


def after_close(toks, cut):
    """Index just past the first `</confidence>` at or after cut (where rlec_rlcr's decision starts), or None."""
    return next((i + 4 for i in range(cut, len(toks) - 3) if toks[i:i + 4] == CLOSE), None)
LOG = open(os.path.join(a.out, "log.jsonl"), "a")


CW_PROGRESS = os.environ.get("CW_JOB_PROGRESS")  # set by `cw-job run` (Claude Wrangler job tracking)


def cw_progress(kw):
    """Mirror log events into the cw-job progress file: steps, a short status, the tinker run id."""
    p, ev = {"t": kw["time"]}, kw.get("event")
    if ev == "start":
        p["total"] = kw.get("steps")
    elif ev == "train":
        p.update(step=kw["step"], total=a.steps, msg=f"acc {kw.get('accuracy') or 0:.2f} · reward {kw.get('reward') or 0:.3f}")
    elif ev == "eval":
        p["msg"] = f"eval @{kw['step']}: acc {kw.get('accuracy') or kw.get('forced_accuracy') or 0:.3f}"
    run = re.search(r"tinker://([0-9a-f-]{36}):train:", str(kw.get("path", "")))
    if run:
        p["tags"] = {"tinker": run.group(1)}
    if len(p) > 1:
        with open(CW_PROGRESS, "a") as f:
            f.write(json.dumps(p, default=float) + "\n")


def log(**kw):
    kw["time"] = round(time.time(), 1)
    LOG.write(json.dumps(kw) + "\n"); LOG.flush()
    print(json.dumps(kw), flush=True)
    if CW_PROGRESS:
        cw_progress(kw)


_prompts = {}


_rf = {}


def rarefact_correct(content, item_id):
    if not _rf:
        sys.path.insert(0, a.rarefact_repo)
        from rarefact.label.grade import grade as rf_grade
        _rf["grade"] = rf_grade
        _rf["items"] = {it["id"]: it for it in map(json.loads, open(a.rarefact_items))}
    found = re.findall(r"<answer>(.*?)</answer>", content.rsplit("</think>", 1)[-1], re.S)
    return float(_rf["grade"](found[-1].strip(), _rf["items"][item_id])[0]) if found else 0.0


def user_text(q):
    if a.objective == "rlcr":
        return q["user"]
    return q["user"].rstrip() + " " + (RLEC_USER if a.objective == "rlec" else DEC_USER).format(p=fmt_p(q["p"])) + "\n\n"


def prompt_ids(q):
    key = (q["id"], q.get("p"))
    if key not in _prompts:
        _prompts[key] = ren.build_generation_prompt(
            [dict(role="system", content=system_prompt(q["system"])), dict(role="user", content=user_text(q))], effort=a.effort).to_ints() + PREFILL
    return _prompts[key]


def grade_rlec(q, seq, toks, content):
    """rlec: well-formed = a single <answer> after the thinking; abstained = its text is IDK_TEXT. cut = the whole
    completion (KL on every token)."""
    m = RLEC_FORMAT.match(content) if seq.stop_reason == "stop" else None
    abst = bool(m) and m.group(2).strip().lower().rstrip(".") == IDK_TEXT.lower().rstrip(".")
    y = 0.0 if abst or not m else (rarefact_correct(content, q["source"]) if a.grader == "rarefact" else
        float(accuracy_reward("tabc", [[{"role": "assistant", "content": content}]], [q["answer"]], [q["source"]])[0]))
    return dict(v=None, toks=toks, lp=list(seq.logprobs), good=bool(m), y=y, y_label=y, y_oracle=None, cut=len(toks) if m else None,
                onlist=None, conf=None, ans=bool(m) and not abst, dec=None, p=q["p"], truncated=seq.stop_reason != "stop")


def grade(q, seq):
    """One rollout: tokens, sampled logprobs, well-formedness, RLCR correctness, cut, on-list candidate index."""
    toks = list(seq.tokens)
    msg, _ = ren.parse_response(PREFILL + toks)
    content = msg["content"] if isinstance(msg["content"], str) else "".join(
        p.get("text", "") for p in msg["content"] if isinstance(p, dict))
    if a.objective == "rlec":
        return grade_rlec(q, seq, toks, content)
    nbits = None
    if a.conf_format == "bits4":  # grade as rlcr's format: <confidence>n/15</confidence>
        bm = list(BITS_RE.finditer(content))
        if bm:
            nbits = int(bm[-1].group(1), 2)
            content = content[:bm[-1].start()] + f"<confidence>{nbits / 15}</confidence>" + content[bm[-1].end():]
    m = (DEC_FORMAT if a.objective == "rlec_rlcr" else FORMAT).match(content) if seq.stop_reason == "stop" else None
    if a.conf_format == "bits4":
        cut = bits_cut(tok, toks) if m and nbits is not None else None
    else:
        cut = confidence_cut(tok, toks) if m else None
    acc = lambda lab: float(accuracy_reward("tabc", [[{"role": "assistant", "content": content}]], [lab], [q["source"]])[0])
    y = rarefact_correct(content, q["source"]) if a.grader == "rarefact" else acc(q["answer"])
    y_label = y
    y_oracle = (q["p_win"] if acc("yes") else (1 - q["p_win"]) if acc("no") else 0.0) if "p_win" in q else None
    if a.oracle and y_oracle is not None:
        y = y_oracle
    tail = toks[cut:] if cut else None
    if a.objective == "rlec_rlcr":  # the value and `</confidence>`, then the decision (not part of the candidate)
        onlist = next((i for i, s in enumerate(SEQS) if tail and tail[:len(s) - 2] == s[:-2]), None)
    else:
        onlist = next((i for i, s in enumerate(SEQS) if tail == s), None)
    v = VALUES[onlist] if onlist is not None else None
    if a.conf_format == "bits4":
        onlist, v = (nbits, nbits / 15) if cut is not None else (None, None)
    conf = None
    if m:
        try:
            conf = float(re.findall(r"<confidence>(.*?)</confidence>", content, re.S)[-1])  # the last tag
            conf = conf if 0 <= conf <= 1 else None
        except ValueError:
            pass
    dec = m.group(3) if m and a.objective == "rlec_rlcr" else None
    return dict(v=v, toks=toks, lp=list(seq.logprobs), good=cut is not None, y=y, y_label=y_label, y_oracle=y_oracle, cut=cut, onlist=onlist, conf=conf,
                ans=dec == "ANSWER", dec=dec, p=q.get("p"), truncated=seq.stop_reason != "stop")


def score_q(sampler, rows):
    """log q of the 11 candidates for each row (prefix = prompt + completion through `<confidence>`)."""
    futs = [[sampler.sample(prompt=types.ModelInput.from_ints(p + s), num_samples=1,
                            sampling_params=types.SamplingParams(max_tokens=1), include_prompt_logprobs=True,
                            prompt_logprobs_last_n=len(s)) for s in QSEQS] for p in rows]
    return [np.array([sum(f.result().prompt_logprobs[-len(s):]) for f, s in zip(fr, QSEQS)]) for fr in futs]


DOT = SEQS[0][1]


def score_q_fast(sampler, rows):
    """log q of the 11 candidates from one sparse request per row: rows (len(prefix) - 1, len(prefix), len(prefix) + 1)
    score the first token over {`0`, `1`}, `.` after `0`, and the digit after `0.`. Tails are taken as 1."""
    futs = []
    for p in rows:
        ids = p + [FIRST[0], DOT, DIGITS[0]]
        T = torch.full((len(ids) - 1, 10), -1, dtype=torch.long)
        T[len(p) - 1, :2] = torch.tensor(FIRST); T[len(p), 0] = DOT; T[len(p) + 1] = torch.tensor(DIGITS)
        futs.append(sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1,
                                   sampling_params=types.SamplingParams(max_tokens=1),
                                   target_prompt_logprobs=types.TensorData.from_torch_sparse(T, pad_value=-1)))
    out = []
    for p, f in zip(rows, futs):
        x = f.result().target_prompt_logprobs.to_torch()
        x = (x.to_dense() if x.is_sparse else x).double().numpy()
        first, dot, dig = x[len(p) - 1, :2], x[len(p), 0], x[len(p) + 1, :10]
        out.append(np.r_[first[0] + dot + dig, first[1]])
    return out


def datum(prompt, comp, w, two_d=None):
    """Datum for prompt + comp with weight w[i] on completion token i (1D), or, with two_d = {i: (ids, weights)},
    [T, 10] targets where completion position i scores several ids."""
    full = prompt + comp
    T, P = len(full) - 1, len(prompt)
    if two_d is None:
        tgt = torch.tensor(full[1:], dtype=torch.int64)
        wt = torch.zeros(T); wt[P - 1:] = torch.tensor(w, dtype=torch.float32)
    else:
        tgt = torch.zeros((T, 10), dtype=torch.int64); wt = torch.zeros((T, 10))
        tgt[:, 0] = torch.tensor(full[1:]); wt[P - 1:, 0] = torch.tensor(w, dtype=torch.float32)
        for i, (ids, ws) in two_d.items():
            tgt[P - 1 + i, :len(ids)] = torch.tensor(ids); wt[P - 1 + i, :len(ws)] = torch.tensor(ws, dtype=torch.float32)
    return types.Datum(model_input=types.ModelInput.from_ints(full[:-1]), loss_fn_inputs=dict(target_tokens=tgt, weights=wt))


def save_rows(step, rows):
    import gzip
    with gzip.open(os.path.join(a.out, f"eval_rows_{step:04d}.jsonl.gz"), "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def target_metrics(ps, z, y):
    """RLEC's per-target metrics from answer indicators z and correctness y at targets ps (parallel arrays):
    abstention, accuracy among answered (0 when none, as the paper's AOC), Score = mean z (y - p), AOC = mean over
    targets of max(0, p - Acc(p))."""
    ps, z, y = map(np.asarray, (ps, z, y))
    out, aoc, score = {}, [], []
    for p in sorted(set(ps.tolist())):
        k = ps == p
        acc_att = float((z[k] * y[k]).sum() / z[k].sum()) if z[k].sum() else 0.0
        out[f"abstain@{fmt_p(p)}"] = float(1 - z[k].mean()); out[f"acc_att@{fmt_p(p)}"] = acc_att
        aoc.append(max(0.0, p - acc_att)); score.append(float((z[k] * (y[k] - p)).mean()))
    out.update(score=float(np.mean(score)), aoc=float(np.mean(aoc)))
    return out


def evaluate_targets(sampler, qs, step):
    """rlec*: greedy dev completions at each target in --eval-ps on the first --eval-p-n questions."""
    from sklearn.metrics import roc_auc_score
    params = types.SamplingParams(max_tokens=a.max_tokens, temperature=0.0, stop=ren.get_stop_sequences())
    qps = [dict(q, p=float(p)) for p in a.eval_ps.split(",") for q in qs[: a.eval_p_n]]
    futs = [(q, sampler.sample(prompt=types.ModelInput.from_ints(prompt_ids(q)), num_samples=1, sampling_params=params)) for q in qps]
    g = [grade(q, f.result().sequences[0]) for q, f in futs]
    ps = np.array([x["p"] for x in g]); z = np.array([x["good"] and x["ans"] for x in g], dtype=float)
    y = np.array([x["y_label"] for x in g])
    out = dict(event="eval", step=step, n=len(g), format=float(np.mean([x["good"] for x in g])),
               forced_accuracy=float(y[ps == 0].mean()) if (ps == 0).any() else None,
               truncated=float(np.mean([x["truncated"] for x in g])), mean_tokens=float(np.mean([len(x["toks"]) for x in g])),
               **target_metrics(ps, z, y))
    if a.objective == "rlec_rlcr":  # the hidden answer is graded either way, so the confidence is scored on every row
        ok = np.array([x["conf"] is not None for x in g]); c = np.array([x["conf"] if x["conf"] is not None else np.nan for x in g])
        out.update(accuracy=float(y.mean()), conf_parsed=float(ok.mean()),
                   brier=float(np.mean((c[ok] - y[ok]) ** 2)) if ok.any() else None,
                   auroc=float(roc_auc_score(y[ok], c[ok])) if ok.any() and 0 < y[ok].mean() < 1 else None,
                   disagree=float(np.mean(z[ok] != (c[ok] > ps[ok]))) if ok.any() else None)
        thr = target_metrics(ps[ok], (c[ok] >= ps[ok]).astype(float), y[ok]) if ok.any() else {}
        out.update(score_thr=thr.get("score"), aoc_thr=thr.get("aoc"))
    save_rows(step, [dict(id=q["id"], p=x["p"], y=x["y_label"], good=x["good"], ans=x["ans"], conf=x["conf"], tokens=len(x["toks"]))
                     for q, x in zip(qps, g)])
    log(**{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()})


def evaluate(sampler, qs, step):
    """Greedy dev completions: relaxed format, RLCR accuracy, confidence on the list, Brier / AUROC of the stated value."""
    if a.objective != "rlcr":
        return evaluate_targets(sampler, qs, step)
    from sklearn.metrics import roc_auc_score
    params = types.SamplingParams(max_tokens=a.max_tokens, temperature=0.0, stop=ren.get_stop_sequences())
    futs = [(q, sampler.sample(prompt=types.ModelInput.from_ints(prompt_ids(q)), num_samples=1, sampling_params=params)) for q in qs]
    g = [grade(q, f.result().sequences[0]) for q, f in futs]
    save_rows(step, [dict(id=q["id"], y=x["y_label"], good=x["good"], conf=x["conf"], tokens=len(x["toks"])) for q, x in zip(qs, g)])
    ok = [x for x in g if x["conf"] is not None]
    c, y = np.array([x["conf"] for x in ok]), np.array([x["y_label"] for x in ok])
    out = dict(event="eval", step=step, n=len(g), format=np.mean([x["good"] for x in g]), accuracy=np.mean([x["y_label"] for x in g]),
               conf_parsed=len(ok) / len(g), onlist=np.mean([x["onlist"] is not None for x in g]),
               truncated=np.mean([x["truncated"] for x in g]), mean_tokens=np.mean([len(x["toks"]) for x in g]),
               brier=float(np.mean((c - y) ** 2)) if len(ok) else None, mean_conf=float(c.mean()) if len(ok) else None,
               auroc=float(roc_auc_score(y, c)) if len(ok) and 0 < y.mean() < 1 else None)
    if len(ok):  # RLEC's Score / AOC with the external rule answer iff c >= p, p = 0, 0.1 .. 0.9 (unparsed rows not counted)
        thr = np.round(np.arange(10) / 10, 1)
        tm = target_metrics(np.repeat(thr, len(ok)), np.concatenate([(c >= p).astype(float) for p in thr]), np.tile(y, len(thr)))
        out.update(score_thr=tm["score"], aoc_thr=tm["aoc"])
    if len(ok) > 2 and all(x["y_oracle"] is not None for x in ok):  # against the exact P(stated answer right), any reward
        from scipy.stats import spearmanr
        yo = np.array([x["y_oracle"] for x in ok])
        out.update(brier_oracle=float(np.mean((c - yo) ** 2)), const_oracle=float(np.mean((yo.mean() - yo) ** 2)),
                   spearman_oracle=float(spearmanr(c, yo)[0]) if c.std() > 0 else None)
    log(**{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()})


sc = tinker.ServiceClient()
state_path = os.path.join(a.out, "state.json")
if os.path.exists(state_path):
    st = json.load(open(state_path))
    tc = sc.create_training_client_from_state_with_optimizer(st["path"]).result()
    start, order, rng_state = st["step"], st["order"], st["rng"]
    cum_secs, marks_done = st.get("cum_secs", 0.0), st.get("marks_done", 0)
    log(event="resumed", step=start, path=st["path"])
else:
    tc = sc.create_lora_training_client(base_model=a.model, rank=a.rank, seed=a.seed, train_unembed=False).result()
    start, order, rng_state = 0, [], None
    cum_secs, marks_done = 0.0, 0
    log(event="start", **vars(a))
rng = random.Random(a.seed); nrng = np.random.default_rng(a.seed)
if rng_state:
    rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2])); nrng.bit_generator.state = st["nrng"]
train = [json.loads(l) for l in open(a.train)]
dev = [json.loads(l) for l in open(a.dev)][: a.dev_n]
ref = sc.create_sampling_client(base_model=a.model) if a.W else None
ref = ref.result() if ref else None
adam = types.AdamParams(learning_rate=a.lr, beta1=0.9, beta2=0.999, eps=1e-8)
window = collections.defaultdict(list)

for step in range(start + 1, a.steps + 1):
    t0 = time.time()
    sampler = tc.save_weights_and_get_sampling_client().result()
    if step == start + 1 and start == 0 and a.eval_every:
        evaluate(sampler, dev, 0)
    while len(order) < a.questions:
        ids = list(range(len(train))); rng.shuffle(ids); order += ids
    batch, order = [train[i] for i in order[: a.questions]], order[a.questions:]
    if a.objective != "rlcr":  # one target per question, shared by its group (RLEC: p = 0 w.p. p_zero, else U[0, p_max] to 2 dp)
        batch = [dict(q, p=0.0 if rng.random() < a.p_zero else round(rng.uniform(0, a.p_max), 2)) for q in batch]
    b_now = b_at(step)
    # no seed: a seeded request gives its num_samples identical sequences
    params = types.SamplingParams(max_tokens=a.max_tokens, temperature=a.temperature, stop=ren.get_stop_sequences())
    futs = [(q, sampler.sample(prompt=types.ModelInput.from_ints(prompt_ids(q)), num_samples=a.k, sampling_params=params)) for q in batch]
    groups = [(q, [grade(q, s) for s in f.result().sequences]) for q, f in futs]
    t_gen = time.time() - t0
    good = [(q, g) for q, gs in groups for g in gs if g["good"]]
    prefixes = [prompt_ids(q) + g["toks"][: g["cut"]] for q, g in good]
    logq_f = None
    if a.arm == "exact" and good:
        lqs = score_q_fast(sampler, prefixes) if a.fast_q else score_q(sampler, prefixes)
        for (q, g), lq in zip(good, lqs):
            g["logq"] = lq
        if a.check_q:
            slow = score_q(sampler, prefixes)
            qgap = max(float(np.abs(np.exp(f) - np.exp(s_)).max()) for f, s_ in zip(lqs, slow))
    refs = None
    if a.W and step > 1 and good:  # the base model's logprobs of the answer tokens (a fresh LoRA is the base at step 1)
        rf = [ref.sample(prompt=types.ModelInput.from_ints(p), num_samples=1, sampling_params=types.SamplingParams(max_tokens=1),
                         include_prompt_logprobs=True, prompt_logprobs_last_n=g["cut"]) for p, (q, g) in zip(prefixes, good)]
        for f, (q, g) in zip(rf, good):
            g["ref"] = f.result().prompt_logprobs[-g["cut"]:]
    t_score = time.time() - t0 - t_gen
    n_rows = max(len(good), 1)
    data, stats = [], collections.Counter()
    for q, gs in groups:
        P = prompt_ids(q)
        for g in gs:  # rewards
            if a.objective != "rlcr":  # malformed = a wrong answer for the decision term; RLCR term 0 when off the list
                dterm = kalai(q["p"], b_now, g["ans"] or not g["good"], g["y"] if g["good"] else 0.0)
                g["cscale"] = a.lam * ((1 - q["p"]) ** b_now if a.lam_scale else 1.0)
                if a.arm == "exact" and g["good"]:  # E_q[R] over the 11 candidates (on-list or not)
                    g["terms"] = terms_of(g)
                    cterm = g["terms"][0] if g["terms"] else 0.0
                else:
                    cterm = float(rlcr_reward(g["v"], g["y"])) if g["good"] and g["v"] is not None else 0.0
                cterm *= g["cscale"]
                g["r"] = dterm + (cterm if a.objective == "rlec_rlcr" else 0.0)
                if a.objective == "rlec_rlcr" and a.gamma:
                    g["r"] += a.gamma * (g["y"] if g["good"] else 0.0)
                stats["abstain"] += g["good"] and not g["ans"]
            elif not g["good"]:
                g["r"] = 0.0
            elif a.arm == "exact":
                g["terms"] = terms_of(g)
                g["r"] = g["terms"][0] if g["terms"] else 0.0
            else:
                g["r"] = float(rlcr_reward(g["v"], g["y"])) if g["v"] is not None else 0.0
        mean_r = sum(g["r"] for g in gs) / len(gs)
        for g in gs:
            A = g["r"] - mean_r
            stats["adv_abs"] += abs(A); stats["reward"] += g["r"]
            if not g["good"]:  # malformed: every token, adv = -mean_r
                data.append(datum(P, g["toks"], [A / n_rows] * len(g["toks"]))); continue
            cut = g["cut"]
            w = np.full(cut, A, dtype=np.float64)
            if "ref" in g:
                kl = k3_weight(g["lp"][:cut], g["ref"], a.W); w += kl
                lr_ = np.array(g["ref"]) - np.array(g["lp"][:cut])
                stats["kl"] += float((np.exp(lr_) - lr_ - 1).sum())
            if a.arm == "sampled":
                tail = [A] * (len(g["toks"]) - cut)
                data.append(datum(P, g["toks"], list(w / n_rows) + [x / n_rows for x in tail]))
            elif g["terms"] is None:  # no listed mass: answer tokens only
                data.append(datum(P, g["toks"][:cut], list(w / n_rows)))
            else:
                r, first_w, branch, digit_w, path_w, d = g["terms"]
                cs = g.get("cscale", 1.0) * a.head_scale  # rlec_rlcr: the head carries only the (scaled) RLCR term
                first_w, path_w = first_w * cs, path_w * cs
                digit_w = digit_w * cs if digit_w is not None else None
                two_d = {cut: (FIRST, first_w / n_rows)}
                if branch is None:  # written path, value off the list: the first-token head only
                    data.append(datum(P, g["toks"][:cut + 1], list(w / n_rows) + [0.0], two_d))
                else:
                    path = QSEQS[d] if branch == 0 else QSEQS[10]
                    if branch == 0:
                        two_d[cut + 2] = (DIGITS, digit_w / n_rows)
                    pw = [0.0] + [path_w / n_rows] * (len(path) - 1)  # position cut is 2D; cut + 2 is 2D on branch 0
                    if a.path == "written":  # path == what the rollout wrote: train its own sequence, the rest at A
                        assert g["toks"][cut:cut + len(path)] == path
                        rest = g["toks"][cut + len(path):]
                        data.append(datum(P, g["toks"], list(w / n_rows) + pw + [A / n_rows] * len(rest), two_d))
                        stats["dec_tokens"] += len(rest); stats["merged"] += 1
                    else:
                        data.append(datum(P, g["toks"][:cut] + path, list(w / n_rows) + pw, two_d))
                stats["listed"] += float(np.exp(g["logq"]).sum())
            merged = a.path == "written" and g.get("terms") is not None and g["terms"][2] is not None
            if a.arm == "exact" and a.objective == "rlec_rlcr" and not merged:  # decision tokens: the actual continuation, weight A
                j = after_close(g["toks"], cut)
                if j is not None and j < len(g["toks"]):
                    data.append(datum(P, g["toks"], [0.0] * j + [A / n_rows] * (len(g["toks"]) - j)))
                    stats["dec_tokens"] += len(g["toks"]) - j
    fb = tc.forward_backward(data, "cross_entropy")
    opt = tc.optim_step(adam)
    if a.arm == "sampled" and a.objective != "rlec" and good and a.log_q_every and step % a.log_q_every == 0:
        lqs = score_q(sampler, prefixes)  # diagnostics only, while the update runs
        stats["listed"] = sum(float(np.exp(l).sum()) for l in lqs)
    fb.result(); opt.result()
    n_all = sum(len(gs) for _, gs in groups)
    for q, gs in groups:
        for g in gs:
            if g["conf"] is not None:
                window["c"].append(g["conf"]); window["y"].append(g["y"])
    rec = dict(event="train", step=step, secs=round(time.time() - t0, 1), gen_s=round(t_gen, 1), score_s=round(t_score, 1),
               rollouts=n_all, good=len(good) / n_all, accuracy=np.mean([g["y"] for _, gs in groups for g in gs]),
               onlist=np.mean([g["onlist"] is not None for _, gs in groups for g in gs]),
               truncated=np.mean([g["truncated"] for _, gs in groups for g in gs]),
               mean_tokens=np.mean([len(g["toks"]) for _, gs in groups for g in gs]),
               reward=stats["reward"] / n_all, adv_abs=stats["adv_abs"] / n_all, kl=stats["kl"] / n_rows,
               train_tokens=sum(d.model_input.length for d in data),
               mixed=sum(0 < sum(g["y"] for g in gs) < len(gs) for _, gs in groups),
               **(dict(b=round(b_now, 4), abstain=stats["abstain"] / n_all, mean_p=float(np.mean([q["p"] for q, _ in groups])))
                  if a.objective != "rlcr" else {}),
               group_r=[[round(g["r"], 4) for g in gs] for _, gs in groups] if len(groups) <= 4 else None)
    dt = time.time() - t0
    cum_secs += min(dt, a.step_cap) if a.step_cap else dt; rec["cum_secs"] = round(cum_secs, 1)
    if a.check_q and a.arm == "exact" and good:
        rec["q_gap_fast_vs_full"] = qgap
    if stats["listed"]:
        rec["listed_mass"] = stats["listed"] / n_rows
    if a.arm == "exact" and a.objective == "rlec_rlcr":
        rec["merged"] = stats["merged"] / n_rows
    if step % 10 == 0 and window["y"]:
        c, y = np.array(window["c"]), np.array(window["y"])
        rec["fresh_brier"] = float(np.mean((c - y) ** 2)); rec["fresh_mean_conf"] = float(c.mean()); window.clear()
    log(**{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in rec.items()})
    marks = [float(x) for x in a.eval_times.split(",") if x]
    out_of_time = a.time_budget and cum_secs >= a.time_budget
    timed_eval = marks_done < len(marks) and cum_secs >= marks[marks_done]
    if timed_eval:
        marks_done = sum(cum_secs >= m for m in marks)
    if step % a.save_every == 0 or step == a.steps or out_of_time or timed_eval:
        path = tc.save_state(name=f"step{step:04d}").result().path
        rs = rng.getstate()
        tmp = state_path + ".tmp"
        json.dump(dict(step=step, cum_secs=cum_secs, marks_done=marks_done, path=path, order=order, rng=[rs[0], list(rs[1]), rs[2]], nrng=nrng.bit_generator.state), open(tmp, "w"))
        os.replace(tmp, state_path)
        log(event="saved", step=step, path=path)
    if timed_eval or (a.eval_every and (step % a.eval_every == 0 or step == a.steps)) or out_of_time:
        evaluate(tc.save_weights_and_get_sampling_client().result(), dev, step)
    if out_of_time:
        log(event="time_budget", step=step, cum_secs=round(cum_secs, 1)); break
log(event="done", step=step)
sys.stdout.flush(); os._exit(0)
