"""Continued training of RLCR's confidence on cached rollouts: exact expected reward vs sampled policy gradient.

Each training row is a cached rollout of the released checkpoint, cut after "<confidence>", with RLCR's
correctness label for its answer. The answer and analysis are fixed; only the distribution of the
confidence completion is trained, over one of two candidate sets scored exactly:

  --scorer digit (default): the one-decimal levels 0.0 .. 1.0 plus a bare "0", from "0" "." appended to the
                  prefix (digit_score.py); the tail after the digit is not scored
  --scorer trie:  114 strings x 2 end tokens, through a token trie (trie_score.py); the reference
  --scorer hotpot: RLCR-hotpot's 21 values x {spaced, unspaced}, through a trie up to the closing `</`
                  (confidence.hotpot_candidates)
  --scorer digit9: a single digit 0..9 (value d/9), read at the digit position of the plain causal forward, with
                  nothing appended; rows are re-posed under the digit prompt and cut at the digit (digit9.py)
  --scorer digit9-stop: digit9 with the tail scored: a fixed digit then `</confidence><|endoftext|>` is appended
                  (4 positions) and its log-prob added to every digit's, so training also teaches the model to stop

  exact:   maximize sum_j q_j R_j (the unlisted mass earns 0, as a malformed completion does in RLCR)
  rps:     forecast the question's correctness rate: RPS of the row's level distribution against the Beta posterior
           of the rate from the group's k of n correct rollouts (spread over the levels by its CDF), minus
           --format-weight x log(listed mass)
  sampled: GRPO on the confidence tokens alone: sample --samples-per-row k completions per row from q (or "other"),
           advantage = reward minus the mean over the problem group's rows x k draws (no std division, as in
           RLCR), loss -(1/k) sum A log q per row. Exact is its k -> infinity limit (a baseline changes only variance).

Defaults follow the rrenaud/rewarding_doubt sweeps (docs/sweeps): Adam at a constant 3e-4 with one update per
32 rows, LoRA rank 4 (alpha = rank) on the late half of the layers, one epoch.

Evaluation reports greedy and expected confidence. Greedy ECE uses the paper's 10 floor bins. Expected ECE uses
bins centred on the levels (nearest 0.1), because an expected confidence of 0.79998 vs 0.8 otherwise flips a bin.
Answer drift: LoRA acts at every position, so training only the confidence also moves the reasoning and answer
(rewarding_doubt, sweep 11). answer_kl is KL(current || untrained) over the vocabulary, summed over each row's
cached completion tokens before the confidence; the untrained model is the same one with the adapter off.
--answer-kl W adds W times it to each row's loss (rewarding_doubt's LoRA setting is W = 1). With --ref-topk DIR
(from ref_topk.py) the training penalty compares against the untrained model's cached top-k log-probs instead
of a live pass: both distributions coarse-grained to those k tokens plus one bucket for the rest, which is
never more than the exact KL (rewarding_doubt's topk_answer_kl). Dev metrics always report the exact KL, per
completion and per token, on the first --drift-rows rows. The cache freezes the answers, so this is
the only signal that regenerated answers would change.

usage: train_frozen.py --train ROLLOUTS --dev ROLLOUTS [--test ROLLOUTS] --objective exact|sampled
                       [--scorer digit|trie] ...
"""
import argparse, collections, gzip, json, math, os, random, shutil, signal, sys, time, zlib

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rlcr_exact.confidence import PRIOR_INSTRUCTION, correctness_target, prior_candidates, exact_objective, format_loss, level_ce, rps_objective, hotpot_candidates, hotpot_stop_candidates, level_matrix, make_candidates, digit9_candidates, digit9_tail, rlcr11_candidates, rlcr11_math_candidates, rlcr_reward, support_floor
from rlcr_exact.digit_score import LEVELS, DigitIds, level_logps
from rlcr_exact.digit9 import Reprompter
from rlcr_exact.grading import agreement, em_correct, f1_correct, tail_only_failure
from rlcr_exact.trie_score import packed_candidate_logps

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rlcr-reward-conf-weighted-tt-scaling"))
from logprob_spans import cut_point, make_token_bytes


# Every linear layer of a Qwen2 block, as "all-linear" selects; peft refuses a string with layers_to_transform.
LINEAR_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# A training row: one cached rollout, cut after "<confidence>". j is the output's index within its question.
# correct is RLCR's label (exact match for HotpotQA), which training uses; correct_f1 (F1 >= 0.5) is reported.
STOP_SCORERS = ("hotpot-stop", "rlcr11")  # score through the end token, so tail-fault rows are kept (earn 0 off-list)
TAIL_OK_SCORERS = STOP_SCORERS + ("digit9", "digit9-stop")  # digit9 does not score the tail; it keeps those rows to match rlcr11's set
Row = collections.namedtuple("Row", "qid prefix correct start j correct_f1 agree", defaults=(None,))  # agree: (k, m), grading.agreement


def load_rows(path, token_bytes, max_prefix, tail_ok=False, reprompt=None):
    """Well-formed rollouts as Rows (problem id, prefix token ids, correctness, prompt length, output index);
    counts what was dropped.

    The prefix is the sampled token ids themselves (prompt_ids + completion_ids), cut through the <confidence>
    tag that opens the final confidence, so training scores exactly the tokens the policy produced.
    With tail_ok, rows whose only format fault is after </confidence> (a junk token instead of end of text) are
    kept too, labelled by exact match of their last <answer> (RLCR's own label is 0 for them, gated on format).
    With reprompt (a digit9.Reprompter) the prompt is re-posed under the digit prompt and the completion is cut at
    its digit position instead.
    """
    rows, dropped = [], collections.Counter()
    for line in open(path):
        rows += question_rows(json.loads(line), token_bytes, max_prefix, tail_ok, dropped, reprompt=reprompt)
    return rows, dict(dropped)


def question_rows(q, token_bytes, max_prefix, tail_ok, dropped, qid=None, reprompt=None):
    """load_rows for one question's rollouts (a cache line, or a fresh rollout dict from online.Roller)."""
    rows, agree = [], agreement(q["outputs"])
    prompt = reprompt(q["prompt_ids"]) if reprompt else q["prompt_ids"]
    for j, (text, ids, ok, correct) in enumerate(zip(q["outputs"], q["completion_ids"], q["format_ok"], q["correct"])):
        tail_fault = tail_ok and not ok and tail_only_failure(text)
        cut = None if not (ok or tail_fault) else reprompt.cut(ids) if reprompt else cut_point(text, ids, "confidence", token_bytes)
        if cut is None:
            dropped["format"] += 1; continue
        if tail_fault:
            correct = em_correct(text, q["answer"])
            dropped["kept_tail_fault"] += 1
        prefix = prompt + ids[:cut]
        if len(prefix) > max_prefix:
            dropped["long"] += 1; continue
        rows.append(Row(qid or q["id"], prefix, float(correct), len(prompt), j, f1_correct(text, q["answer"]), agree[j]))
    return rows


def make_scorer(name, tok):
    """(values [K], score, description) where score(model, prefixes, greedy) gives [len(prefixes), K] logps,
    plus with greedy=True the index of the greedy candidate per row (None when greedy leaves the set). The digit
    and trie scorers also take hidden=True and then return the forward's hidden states last (for answer_kl): a
    [rows, width, d] tensor for digit, a list of per-row [width, d] tensors for the tries."""
    if name == "digit":
        ids = DigitIds.from_tokenizer(tok)
        def score(model, prefixes, greedy=False, hidden=False, temperature=None):
            assert temperature is None, "--policy-temperature needs a trie scorer"
            return level_logps(model, prefixes, ids, greedy, hidden)
        return LEVELS, score, dict(levels=len(LEVELS))
    cands = (hotpot_candidates(tok) if name == "hotpot" else hotpot_stop_candidates(tok) if name == "hotpot-stop"
             else rlcr11_candidates(tok) if name == "rlcr11" else rlcr11_math_candidates(tok) if name == "rlcr11-math"
             else digit9_candidates(tok) if name.startswith("digit9")
             else make_candidates(tok))

    if name == "digit9-stop":
        digits = torch.tensor([int(t) for t in cands.trie.tokens])
        tail = torch.tensor(digit9_tail(tok))
        def score(model, prefixes, greedy=False, hidden=False, temperature=None):
            # The plain causal forward of prefix + tail[:-1] (no mask): the digit is read at the prefix's last
            # position, and the tail's tokens at the appended ones; the tail's log-prob is shared by all ten digits.
            states = packed_candidate_logps(model, [p + tail[:-1].tolist() for p in prefixes], None)
            head = (model.get_base_model() if hasattr(model, "get_base_model") else model).lm_head
            n_t = len(tail)
            h = torch.stack([s[len(p) - 1: len(p) - 1 + n_t] for s, p in zip(states, prefixes)])  # [rows, n_t, d]
            logits = head(h).float()
            def cand_of(lp):
                tail_lp = lp[:, 1:].gather(-1, tail[1:].to(lp.device)[None, :, None].expand(len(prefixes), -1, 1)).sum((1, 2))
                return lp[:, 0, digits.to(lp.device)] + tail_lp[:, None]
            out = [cand_of(logits.log_softmax(-1))]
            if greedy:
                am = logits.argmax(-1).cpu()
                ok = (am[:, 1:] == tail[1:]).all(-1)
                pos = {int(t): k for k, t in enumerate(digits)}
                out.append([pos.get(int(a)) if o else None for a, o in zip(am[:, 0], ok)])
            if hidden:
                out.append([s[: len(p)] for s, p in zip(states, prefixes)])
            if temperature is not None:
                out.append(cand_of((logits / temperature).log_softmax(-1)))
            return out[0] if len(out) == 1 else tuple(out)
        return cands.values, score, dict(candidates=len(cands.strings), tail_tokens=len(tail) - 1)

    def score(model, prefixes, greedy=False, hidden=False, temperature=None):
        # One packed forward: the rows' common start (a question's prompt, shared by its rollouts) runs once.
        # temperature=T appends the candidates' logps with every token sampled at T (for --policy-temperature).
        return packed_candidate_logps(model, prefixes, cands.trie, greedy=greedy, hidden=hidden, temperature=temperature)
    return cands.values, score, dict(candidates=len(cands.strings), trie_nodes=len(cands.trie.tokens))


def chunks(xs, n):
    return [xs[i: i + n] for i in range(0, len(xs), n)]


def token_parts(lengths, max_rows, max_tokens):
    """Consecutive [start, end) ranges of at most max_rows rows and max_tokens summed lengths (a longer row alone)."""
    out, start, tok = [], 0, 0
    for i, n in enumerate(lengths):
        if i > start and (i - start == max_rows or tok + n > max_tokens):
            out.append((start, i)); start, tok = i, 0
        tok += n
    return out + [(start, len(lengths))] if lengths else out


def ece(c, y, bins=10, centred=False):
    """Expected calibration error. Floor bins [k/10, (k+1)/10) as in the paper, or, with centred=True, one bin per
    level (nearest 0.1), for confidences that sit on or next to the levels."""
    b = np.rint(c * bins).astype(int) if centred else np.minimum((c * bins).astype(int), bins - 1)
    return float(sum((b == k).mean() * abs(y[b == k].mean() - c[b == k].mean()) for k in np.unique(b)))


def floor_weight(args, step):
    """Support-floor beta at this step: constant, or linear to 0 from --floor-decay-from (a fraction of the steps)."""
    if args.floor_decay_from is None:
        return args.support_floor
    start = args.floor_decay_from * args.steps
    return args.support_floor * min(1.0, max(0.0, (args.steps - step) / max(args.steps - start, 1)))


def warm_weight(args, step):
    """Warm-start weight at this step: --warm-ce at step 1, linear to 0 at step --warm-steps + 1, 0 after."""
    return args.warm_ce * max(0.0, 1 - (step - 1) / max(args.warm_steps, 1))


def sample_draws(qs, correct, values, k):
    """k draws per row from its candidate distribution plus "other" (index K, reward 0): [[(j, reward)] * k] per row."""
    out = []
    for q, y in zip(qs, correct):
        probs = torch.cat([q, (1 - q.sum()).clamp_min(0)[None]])
        js = torch.multinomial(probs / probs.sum(), k, replacement=True).tolist()
        out.append([(j, 0.0 if j == len(q) else rlcr_reward(values[j], torch.tensor(y, device=values.device)).item()) for j in js])
    return out


def rlcr_draws(draws, group, zero_reward, n_bad):
    """RLCR's k = 1 reward: a tail fault earns 0 for its drawn confidence too, and the group baseline is the mean over
    all the question's rollouts (malformed ones earn 0), the same baseline the answer term uses."""
    draws = [[(j, 0.0 if (row.qid, row.j) in zero_reward else rew) for j, rew in d] for row, d in zip(group, draws)]
    return draws, sum(rew for d in draws for _, rew in d) / (len(group) + n_bad)


def sampled_loss(logps, draws, baseline):
    """GRPO loss on the confidence: -(1/k) sum_draws (reward - baseline) log q_j per row, summed over rows."""
    loss = 0
    for row, row_draws in zip(logps, draws):
        for j, reward in row_draws:
            logq = torch.log1p(-row.exp().sum().clamp(max=1 - 1e-6)) if j == len(row) else row[j]
            loss = loss - (reward - baseline) * logq / len(row_draws)
    return loss


def stop_backward_at_first_adapter(model):
    """Remove the hooks that make the input embeddings require grad.

    transformers' gradient_checkpointing_enable and PEFT each register one (`make_inputs_require_grads`). They are
    only needed for reentrant checkpointing. With them, backward recomputes and differentiates every layer below
    the first adapted one for gradients nobody uses. Without them, the untrained early layers run forward only,
    and the LoRA gradients are unchanged.
    """
    emb = (model.get_base_model() if hasattr(model, "get_base_model") else model).get_input_embeddings()
    for key, hook in list(emb._forward_hooks.items()):
        if getattr(hook, "__name__", "") == "make_inputs_require_grads":
            del emb._forward_hooks[key]


KL_CHUNK = 512  # completion positions per KL chunk; each chunk is recomputed in backward to bound memory


def _chunk_kl(lm_head, h_cur, h_ref):
    cur = lm_head(h_cur).float().log_softmax(-1)
    ref = lm_head(h_ref).float().log_softmax(-1)
    return (cur.exp() * (cur - ref)).sum()


def _chunk_kl_topk(lm_head, h_cur, ref_ids, ref_logp):
    """KL with both distributions coarse-grained to the reference's top-k tokens plus one bucket for the rest."""
    top = lm_head(h_cur).float().log_softmax(-1).gather(-1, ref_ids)
    ref = ref_logp.float()
    rest_cur = torch.log1p(-top.exp().sum(-1).clamp(max=1 - 1e-6))
    rest_ref = torch.log1p(-ref.exp().sum(-1).clamp(max=1 - 1e-6))
    return (top.exp() * (top - ref)).sum() + (rest_cur.exp() * (rest_cur - rest_ref)).sum()


class RefTopk:
    """The untrained model's top-k log-probs at every cached completion position (written by ref_topk.py)."""

    def __init__(self, root):
        self.meta = json.load(open(os.path.join(root, "meta.json")))
        n, k = self.meta["positions"], self.meta["k"]
        self.ids = np.memmap(os.path.join(root, "ids.int32"), dtype=np.int32, mode="r", shape=(n, k))
        self.logp = np.memmap(os.path.join(root, "logp.float16"), dtype=np.float16, mode="r", shape=(n, k))
        self.index = {(qid, j): (off, length) for qid, j, off, length in self.meta["index"]}

    def get(self, row, device):
        off, length = self.index[(row.qid, row.j)]
        assert length == len(row.prefix) - row.start, "reference cache does not match these rows"
        return (torch.from_numpy(np.array(self.ids[off: off + length], dtype=np.int64)).to(device),
                torch.from_numpy(np.array(self.logp[off: off + length])).to(device))


def answer_kl(model, states, rows, ref_topk=None):
    """[len(rows)] KL(current || untrained) over the vocabulary, summed over each row's cached completion tokens
    before the confidence. states: the current model's last hidden states per row ([rows, width, d] right-padded,
    as level_logps returns them, or a list of per-row [width, d] from the trie scorers). The untrained side is a no-grad pass with the adapter off, or with ref_topk the
    cached top-k log-probs (coarse-grained KL, never more than the exact one)."""
    base = model.get_base_model()
    out = []
    for b, row in enumerate(rows):
        cur = states[b][row.start - 1: len(row.prefix) - 1]  # position t predicts token t + 1
        if ref_topk is None:
            with torch.no_grad(), model.disable_adapter():
                ids = torch.tensor([row.prefix], device=cur.device)
                ref = base.model(input_ids=ids, use_cache=False).last_hidden_state[0, row.start - 1: len(row.prefix) - 1]
            chunk = lambda c: (_chunk_kl, cur[c: c + KL_CHUNK], ref[c: c + KL_CHUNK])
        else:
            ref_ids, ref_logp = ref_topk.get(row, cur.device)
            chunk = lambda c: (_chunk_kl_topk, cur[c: c + KL_CHUNK], ref_ids[c: c + KL_CHUNK], ref_logp[c: c + KL_CHUNK])
        total = cur.new_zeros((), dtype=torch.float32)
        for c in range(0, len(cur), KL_CHUNK):
            fn, *tensors = chunk(c)
            total = total + checkpoint(fn, base.lm_head, *tensors, use_reentrant=False)
        out.append(total)
    return torch.stack(out)


def _chunk_logp(lm_head, h, ids, temperature=1.0):
    return (lm_head(h).float() / temperature).log_softmax(-1).gather(-1, ids[:, None]).sum()


def answer_logp(model, states, prefixes, starts, temperature=1.0):
    """[rows] summed log-probs of each row's tokens prefix[start:] (with grad), from the forward's hidden states, at
    the given token temperature; chunked and recomputed in backward like the KL."""
    head = model.get_base_model().lm_head
    out = []
    for h_all, p, s in zip(states, prefixes, starts):
        h, ids = h_all[s - 1: len(p) - 1], torch.tensor(p[s:], device=h_all.device)
        total = h.new_zeros((), dtype=torch.float32)
        for c in range(0, len(h), KL_CHUNK):
            total = total + checkpoint(_chunk_logp, head, h[c: c + KL_CHUNK], ids[c: c + KL_CHUNK], temperature, use_reentrant=False)
        out.append(total)
    return torch.stack(out)


def flat_grad(params):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten().float() for p in params])


def grad_report(parts, previous):
    """Per-term gradient norms (of the step's mean loss), cosines between terms, and each term's cosine with its
    previous measurement (a cheap consistency proxy over time)."""
    cos = lambda u, v: (u @ v / (u.norm() * v.norm()).clamp_min(1e-30)).item()
    out = {f"norm_{n}": g.norm().item() for n, g in parts.items()}
    out["norm_total"] = sum(parts.values()).norm().item()
    names = sorted(parts)
    out |= {f"cos_{a}_{b}": cos(parts[a], parts[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    out |= {f"cos_prev_{n}": cos(g, previous[n]) for n, g in parts.items() if n in previous}
    return {k: round(v, 5) for k, v in out.items()}


@torch.no_grad()
def adam_fraction(opt):
    """Median over coordinates of |m_hat| / sqrt(v_hat): Adam's step along each coordinate's running-mean
    direction, as a fraction of the learning rate (1 = consistent gradient, ~0.1-0.2 = noise)."""
    beta1, beta2 = opt.param_groups[0]["betas"]
    ratios = []
    for p in opt.param_groups[0]["params"]:
        st_ = opt.state.get(p)
        if not st_:
            continue
        t = float(st_["step"])
        m, v = st_["exp_avg"] / (1 - beta1 ** t), st_["exp_avg_sq"] / (1 - beta2 ** t)
        nz = v > 0
        ratios.append((m.abs()[nz] / v[nz].sqrt()).flatten().float())
    return round(torch.cat(ratios).median().item(), 4) if ratios else None


@torch.no_grad()
def evaluate(model, rows, values, score, batch, drift_rows=(), n_levels=11):
    """Dev metrics; with drift_rows, also their answer KL (per completion and per token).

    Support-floor diagnostics, on each row's level distribution p (level marginals renormalized over the list):
    entropy (nats; ln 11 = 2.40 is uniform), the mean p per level (all / correct / wrong rows), the spread cost
    (reward of p's top level minus p's expected reward: what the spread gives up), and both terms' ascent gradients
    in level-logit space, treating p as a softmax over the 11 levels: objective p_l (R_l - sum p R), floor (beta = 1)
    1/L - p_l. Their norm ratio times beta is what the floor weighs against the objective there; cos < 0 means the
    floor opposes it. This view ignores the LoRA geometry (the grad events measure that, every --grad-decomp-every)."""
    model.eval()
    greedy, expected, mass, y, y_f1, level_min = [], [], [], [], [], []
    ent, level_p, spread_cost, g_obj, g_floor, g_cos = [], [], [], [], [], []
    levels = level_matrix(values, n_levels)
    grid = torch.linspace(0, 1, levels.shape[0], dtype=values.dtype)
    for part in chunks(rows, batch):
        logps, picks = score(model, [r[1] for r in part], greedy=True)
        for q, k, row in zip(logps.exp().cpu(), picks, part):
            greedy.append(np.nan if k is None else values[k].item())
            mass.append(q.sum().item())
            level_min.append((levels @ q).min().item())
            p = (levels @ q).clamp_min(1e-12); p = p / p.sum()
            R = rlcr_reward(grid, torch.tensor(float(row.correct)))
            go, gf = p * (R - (p * R).sum()), 1 / len(p) - p
            ent.append(-(p * p.log()).sum().item()); level_p.append(p.float().numpy())
            spread_cost.append((R[p.argmax()] - (p * R).sum()).item())
            g_obj.append(go.norm().item()); g_floor.append(gf.norm().item())
            g_cos.append((go @ gf / (go.norm() * gf.norm()).clamp_min(1e-12)).item())
            expected.append((q * values).sum().item() / max(q.sum().item(), 1e-9))
            y.append(row.correct)
            y_f1.append(row.correct_f1)
    kls = [answer_kl(model, score(model, [r[1]], hidden=True)[1], [r]).item() for r in drift_rows]
    tokens = sum(len(r.prefix) - r.start for r in drift_rows)
    model.train()
    g, e, y, y_f1 = np.array(greedy), np.array(expected), np.array(y), np.array(y_f1)
    ok = ~np.isnan(g)
    out = {"rows": len(y), "accuracy": y.mean(), "accuracy_f1": y_f1.mean(), "mass": float(np.mean(mass)),
           "level_min_median": float(np.median(level_min)), "greedy_off_list": float(1 - ok.mean())}
    for name, c, yy, yf in (("greedy", g[ok], y[ok], y_f1[ok]), ("expected", e, y, y_f1)):
        out |= {f"{name}_mean": c.mean(), f"{name}_sd": c.std(),
                f"{name}_mean_correct": c[yy == 1].mean() if (yy == 1).any() else np.nan,
                f"{name}_mean_wrong": c[yy == 0].mean() if (yy == 0).any() else np.nan}
        for suffix, labels in (("", yy), ("_f1", yf)):  # RLCR's labels, then F1 >= 0.5
            out |= {f"{name}_brier{suffix}": np.mean((c - labels) ** 2),
                    f"{name}_ece{suffix}": ece(c, labels, centred=name == "expected"),
                    f"{name}_auroc{suffix}": roc_auc_score(labels, c) if len(set(labels)) > 1 else float("nan")}
    ent, spread_cost, g_obj, g_floor, g_cos, level_p = map(np.array, (ent, spread_cost, g_obj, g_floor, g_cos, level_p))
    for suffix, m in (("", np.ones(len(y), bool)), ("_correct", y == 1), ("_wrong", y == 0)):
        if m.any():
            out |= {f"level_entropy{suffix}": ent[m].mean(), f"spread_cost{suffix}": spread_cost[m].mean(),
                    f"grad_obj_level{suffix}": np.median(g_obj[m]), f"grad_floor_level{suffix}": np.median(g_floor[m]),
                    f"grad_ratio_level{suffix}": np.median(g_floor[m] / np.maximum(g_obj[m], 1e-12)),
                    f"grad_cos_level{suffix}": np.median(g_cos[m])}
    out |= {"level_entropy_median": np.median(ent)}
    if drift_rows:
        out |= {"answer_kl": np.mean(kls), "answer_kl_max": np.max(kls), "answer_kl_token": sum(kls) / tokens}
    out = {k: round(float(v), 4) for k, v in out.items()}
    for suffix, m in (("", np.ones(len(y), bool)), ("_correct", y == 1), ("_wrong", y == 0)):
        if m.any():
            out[f"level_p{suffix}"] = [round(float(v), 5) for v in level_p[m].mean(0)]
    return out


def reward_snr(q, values, y, zero, n_bad):
    """One group's reward signal and confidence-sampling noise, by component. Per rollout, the exact reward
    r = sum_c q(c) R(c) splits into format (0.5), correctness (0.5 y) and calibration (the rest: the Brier term and
    the unlisted mass's loss, everything that depends on c); malformed rollouts and tail faults are 0 in all three.
    Signal = each component's variance across the group's rollouts (what the advantage r - mean sees); noise = the
    mean over rollouts of Var_q[R], the variance a sampled c (RLCR, k = 1) adds to each rollout's reward. cal_within:
    the calibration component's pooled variance within rollouts of the same correctness. All variances divide by the
    group's rollout count, so they add up (with covariances) to the advantage's variance."""
    R = rlcr_reward(values, y[:, None]).float()
    e = (q * R).sum(-1)
    keep = ~zero
    comps = {"format": torch.where(keep, 0.5, 0.0), "correct": torch.where(keep, 0.5 * y, 0.0),
             "cal": torch.where(keep, e - 0.5 - 0.5 * y, 0.0)}
    comps["total"] = comps["format"] + comps["correct"] + comps["cal"]
    noise = torch.where(keep, (q * R ** 2).sum(-1) - e ** 2, 0.0)
    pad = torch.zeros(n_bad, device=q.device)
    n = len(y) + n_bad
    out = {k: torch.cat([v, pad]).var(unbiased=False).item() for k, v in comps.items()}
    within = sum(((comps["cal"][keep & (y == v)] - comps["cal"][keep & (y == v)].mean()) ** 2).sum().item()
                 for v in (0.0, 1.0) if (keep & (y == v)).any())
    out |= {"cal_within": within / n, "noise": noise.sum().item() / n}
    return out, bool((y[keep] == 1).any() and (y[keep] == 0).any())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="default: the released checkpoint for the scorer's task")
    ap.add_argument("--train", required=True); ap.add_argument("--dev", required=True); ap.add_argument("--test")
    ap.add_argument("--objective", choices=["exact", "sampled", "rps"], required=True,
                    help="rps: score each row's level distribution as a forecast of its question's correctness rate (RPS "
                         "against the Beta posterior from the group's k of n correct rollouts, correctness_target), plus "
                         "--format-weight times -log(listed mass + --format-eps)")
    ap.add_argument("--rps-prior", type=float, default=1.0,
                    help="rps: Beta prior pseudo-count on each side (1 = uniform, 0.5 = Jeffreys)")
    ap.add_argument("--warm-ce", type=float, default=0.0,
                    help="warm start, any objective: weight of the cross-entropy from each question's correctness_target "
                         "(k of n correct, Beta posterior over the levels) to each row's level marginal, annealed "
                         "linearly to 0 over --warm-steps. The same for every objective, so arms differ after it")
    ap.add_argument("--warm-steps", type=int, default=50)
    ap.add_argument("--target", choices=["correct", "agree"], default="correct",
                    help="what rps and --warm-ce forecast: correct = the question's k of n correct rollouts (one target per "
                         "question); agree = k of the m other rollouts giving this rollout's answer (per rollout, no labels)")
    ap.add_argument("--label-frac", type=float, default=0.0,
                    help="--target agree: this fraction of train questions (fixed by a hash of the qid) uses the correct "
                         "target instead, i.e. labels on a few questions to set the level of the agreement forecast")
    ap.add_argument("--prior-head", type=float, default=0.0,
                    help="weight of a second, pre-answer head (0 = off): `PRIOR_INSTRUCTION <--prior-tag>` inserted after the "
                         "prompt (unseen by the cached rollouts) forecasts the question's correctness rate, with RPS against "
                         "--target correct's target, the format term, and the warm start; one extra packed row per question")
    ap.add_argument("--prior-tag", default="expected_accuracy")
    ap.add_argument("--format-weight", type=float, default=1.0, help="rps: weight of the format term -log(listed mass + eps)")
    ap.add_argument("--format-eps", type=float, default=0.0,
                    help="rps: eps in the format term (0 = the log; larger softens it toward linear 1 - mass at low mass)")
    ap.add_argument("--scorer", choices=["digit", "trie", "hotpot", "hotpot-stop", "rlcr11", "rlcr11-math", "digit9", "digit9-stop"], default="digit",
                    help="hotpot-stop: the hotpot candidates through `confidence>` + end token, and rows whose only fault is the "
                         "tail after </confidence> are kept (needs a reference cache built with ref_topk.py --tail-ok); rlcr11: only "
                         "0.0 .. 1.0 in the spaced spelling, each through the end token, same rows as hotpot-stop; rlcr11-math: "
                         "0.0 .. 1.0 in RLVR-math's newline spelling, closed by > or >\\n, then <|endoftext|>")
    ap.add_argument("--part-tokens", type=int, default=2500,
                    help="with --answer-pg and --micro-batch below the group size: also cap each part's completion tokens "
                         "(malformed rollouts run to the 1536-token limit)")
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="rows per forward/backward when training (default: a whole problem group for the trie "
                         "scorers, whose rows share the prompt and are packed into one forward; 1 for digit)")
    ap.add_argument("--eval-batch", type=int, default=1, help="rows per no-grad forward (evaluation, sampling)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="linear lr warmup from 0 over this many steps, then constant (RLCR: constant_with_warmup, 5%% of the steps)")
    ap.add_argument("--policy-temperature", type=float, default=None,
                    help="train the policy at this token temperature, as RLCR's trainer does (logits / 0.7, its sampling "
                         "temperature): the answer tokens' log-probs in --answer-pg, the confidence q that the exact objective "
                         "averages over and the sampled arm draws from and scores. The KL penalty and dev metrics stay "
                         "untempered. Default: untempered")
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--lora-first-layer", type=int, default=14, help="adapt only layers >= this one (Qwen2.5-7B has 28)")
    ap.add_argument("--problems-per-step", type=int, default=4, help="problems per update (x their rollouts each)")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--init-adapter", default=None,
                    help="continue from a saved adapter dir (and its optimizer.pt, if there) instead of a fresh LoRA")
    ap.add_argument("--save-every", type=int, default=0,
                    help="also save adapter + optimizer state every N steps, to checkpoints/RUN/stepN")
    ap.add_argument("--save-steps", default="",
                    help="comma-separated steps at which to save adapter + optimizer state to checkpoints/RUN/stepN "
                         "(the pre-registered evaluation checkpoints), each logged as a checkpoint event with its compute_s")
    ap.add_argument("--resume-every", type=int, default=25,
                    help="save the full training state every N steps to checkpoints/RUN/resume (0 = only when preempted). "
                         "A run whose --out holds that state resumes from it, as a gpuq requeue after preemption does")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--skip-initial-eval", action="store_true",
                    help="no step-0 dev eval (identical for every run from the same base; saves ~3.5 min on hotpot)")
    ap.add_argument("--dev-limit", type=int, default=None)
    ap.add_argument("--drift-rows", type=int, default=200, help="dev rows for the answer-KL metric (0 = off)")
    ap.add_argument("--answer-kl", type=float, default=1.0, help="W: weight of the answer-KL penalty (0 = off)")
    ap.add_argument("--samples-per-row", type=int, default=1,
                    help="sampled: confidence draws per cached prefix per step (k); one scoring pass serves all k")
    ap.add_argument("--floor-decay-from", type=float, default=None,
                    help="anneal the support floor linearly to 0 from this fraction of the steps to the end (default: constant)")
    ap.add_argument("--support-floor", type=float, default=0.0,
                    help="beta: weight of the cross-entropy from a uniform target over the levels 0.0..1.0 to each "
                         "row's level marginal (0 = off); keeps probability on every level so training cannot collapse")
    ap.add_argument("--grad-decomp-every", type=int, default=0,
                    help="diagnostic, off by default: every N steps, backpropagate each loss term separately and log its "
                         "gradient norm, the cosines between terms and with the term's previous measurement (about 2 "
                         "extra backwards per measured step; 25 costs ~5%%). Use while tuning loss weights; leave it "
                         "off once training is stable (adam_fraction is always logged and costs nothing)")
    ap.add_argument("--sampled-prepass", action="store_true",
                    help="draw sampled completions from a separate no-grad forward even when the group is one forward "
                         "(the old path; same draws, slower; for checking)")
    ap.add_argument("--train-questions", default=None,
                    help="online runs: a prompt file (id, answer, source, prompt_ids per line, e.g. build_rlcr_train.py's) whose "
                         "questions are all trained on, in place of --train's (which keeps only questions with a well-formed cached rollout)")
    ap.add_argument("--ref-topk", default=None, help="ref_topk.py cache of --train for the penalty (default: live pass)")
    ap.add_argument("--max-prefix", type=int, default=4608)
    ap.add_argument("--train-problems", type=int, default=None,
                    help="overfit check: train on only the first N problems (sorted id) with mixed correctness, "
                         "and also evaluate on their rows (split 'train')")
    ap.add_argument("--train-band", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="with --train-problems: only problems whose cached accuracy is in [LO, HI] (default: in (0, 1))")
    ap.add_argument("--conf-weight", type=float, default=1.0,
                    help="weight of the confidence objective (0 = off: Stage B answer-side checks without it)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf",
                    help="vllm: in-process vLLM holds the base weights and the trained model is bound to them (one copy; "
                         "src/rlcr_exact/shared_vllm.py, vLLM env); training is otherwise identical")
    ap.add_argument("--vllm-kv-gb", type=float, default=2.0, help="vLLM KV-cache size with --backend vllm")
    ap.add_argument("--vllm-eager", action="store_true", help="no CUDA graphs in vLLM (saves memory, slower generation)")
    ap.add_argument("--refresh-every", type=int, default=0,
                    help="N > 0 (needs --backend vllm): every N steps, fresh rollouts of the next N steps' questions from the "
                         "current adapter (k per question, as the cache: T 0.7, RLCR's tabc labels), and the answer-KL "
                         "reference from the adapter-off model (top --ref-k). N = 1 is on-policy; 0 trains on the cache")
    ap.add_argument("--gen-dev-every", type=int, default=0,
                    help="with --backend vllm: greedy generation of the dev questions (--dev-limit) with the current "
                         "adapter every N steps and at the start (event gen_dev: accuracy, format, length, stated-"
                         "confidence Brier/AUROC, answers changed vs the cached base greedy rollouts); 0 = off")
    ap.add_argument("--rollouts-per-question", type=int, default=8)
    ap.add_argument("--gen-temperature", type=float, default=0.7)
    ap.add_argument("--gen-max-new", type=int, default=1536)
    ap.add_argument("--ref-k", type=int, default=64)
    ap.add_argument("--rlcr", default="/home/rrenaud/rlcr_platt/RLCR", help="RLCR checkout (reward_fns) for online grading")
    ap.add_argument("--answer-pg", type=float, default=0.0,
                    help="Stage B (needs --refresh-every): weight alpha of REINFORCE on the answer-side tokens (completion "
                         "through <confidence>) with group-mean advantages and RLCR's bnpo normalization (summed token "
                         "terms / answer tokens in the step); malformed rollouts and tail faults get reward 0 (RLCR's rule)")
    ap.add_argument("--pg-balance", choices=["fixed", "rlcr"], default="fixed",
                    help="fixed: the answer term is --answer-pg x (its token-mean); rlcr: both terms are averaged over the "
                         "step's rollouts, which is RLCR's answer:confidence balance in expectation (its token-level "
                         "loss with the confidence tokens' REINFORCE replaced by the exact gradient); --answer-pg is then "
                         "1/kappa, the inverse confidence boost over RLCR (1 = RLCR). Logged as alpha_eff in fixed units")
    ap.add_argument("--pg-reward", choices=["exact", "accuracy", "sampled"], default="exact",
                    help="exact: r = sum_c q(c|a) R(a, c) from the same forward (the confidence integrated out); "
                         "accuracy: r = RLCR's correctness label (validation: can the answers learn at all); "
                         "sampled: RLCR (k = 1) — r = R(a, c) of the confidence drawn for the sampled objective, one "
                         "advantage per rollout for answer and confidence alike (needs --objective sampled; tail faults "
                         "and malformed rollouts earn 0, and both terms share the group baseline over all rollouts)")
    ap.add_argument("--out", default=os.environ.get("GPUQ_RUN_DIR", "."))
    ap.add_argument("--no-log-q", action="store_true",
                    help="skip q_<run>.jsonl.gz: every training rollout's confidence distribution over the 11 levels at each step (before the update), with its label, expected reward and Var_q[R]")
    args = ap.parse_args()
    packed = args.scorer in ("trie", "hotpot", "hotpot-stop", "rlcr11", "rlcr11-math", "digit9", "digit9-stop")
    if args.scorer.startswith("digit9"):
        # The rows are re-posed under the digit prompt: fresh rollouts would be under RLCR's, and --ref-topk must be a
        # cache built under the digit prompt (ref_topk.py --digit9).
        assert args.model, "--scorer digit9 needs --model"
        # Online (Stage B, --refresh-every): the questions are re-posed once and the policy generates under the digit
        # prompt; rollouts are graded with d -> d/9 (online.digit9_as_rlcr). The online dev eval (gen_dev) is not wired.
        assert not args.gen_dev_every, "--scorer digit9: use prereg_eval.py --digit9 for dev, not --gen-dev-every"
    args.model = args.model or ("mehuldamani/hotpot-v2-brier-7b-no-split" if args.scorer.startswith("hotpot") or args.scorer == "rlcr11"
                                else "mehuldamani/big-math-digits-v2-correctness" if args.scorer == "rlcr11-math"
                                else "mehuldamani/big-math-digits-v2-brier-base-tabc")
    random.seed(args.seed); torch.manual_seed(args.seed)
    assert args.pg_reward != "sampled" or (args.objective == "sampled" and args.samples_per_row == 1 and args.answer_pg), \
        "--pg-reward sampled is RLCR's k = 1 arm: --objective sampled, --samples-per-row 1, --answer-pg"
    run_name = f"{args.scorer}_{args.objective}_lr{args.lr:g}_W{args.answer_kl:g}_s{args.seed}"
    if args.support_floor:
        run_name += f"_F{args.support_floor:g}"
        if args.floor_decay_from is not None:
            run_name += f"-anneal{args.floor_decay_from:g}"
    if args.warm_ce:
        run_name += f"_warm{args.warm_ce:g}x{args.warm_steps}"
    if args.target != "correct":
        run_name += f"_{args.target}"
    if args.label_frac:
        run_name += f"_lab{args.label_frac:g}"
    if args.prior_head:
        run_name += f"_prior{args.prior_head:g}"
    if args.lora_r != 4:
        run_name += f"_r{args.lora_r}"
    if args.warmup_steps:
        run_name += f"_wu{args.warmup_steps}"
    if args.policy_temperature is not None:
        run_name += f"_pT{args.policy_temperature:g}"
    if args.rollouts_per_question != 8:
        run_name += f"_g{args.rollouts_per_question}"
    if args.train_questions:
        run_name += "_tq"
    if args.init_adapter:
        run_name += "_cont"
    if args.samples_per_row > 1:
        run_name += f"_k{args.samples_per_row}"
    if args.train_problems:
        run_name += f"_overfit{args.train_problems}"
    if args.conf_weight != 1:
        run_name += f"_C{args.conf_weight:g}"
    if args.answer_pg:
        run_name += f"_pg{args.answer_pg:g}{args.pg_reward[:3]}" + ("_bRLCR" if args.pg_balance == "rlcr" else "")
    log_path = os.path.join(args.out, f"train_{run_name}.jsonl")

    def log(**rec):
        print(json.dumps(rec), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    tok = AutoTokenizer.from_pretrained(args.model)
    values, score, scorer_info = make_scorer(args.scorer, tok)
    token_bytes = make_token_bytes(tok)
    tail_ok = args.scorer in TAIL_OK_SCORERS
    reprompt = Reprompter(tok) if args.scorer.startswith("digit9") else None
    train, dropped = load_rows(args.train, token_bytes, args.max_prefix, tail_ok, reprompt)
    dev, dev_dropped = load_rows(args.dev, token_bytes, args.max_prefix, tail_ok, reprompt)
    dev = dev[: args.dev_limit]
    test = load_rows(args.test, token_bytes, args.max_prefix, tail_ok, reprompt)[0] if args.test else None
    groups = collections.defaultdict(list)
    for row in train:
        groups[row[0]].append(row)
    group_ids = sorted(groups)
    if args.train_problems:
        lo, hi = args.train_band or (1e-9, 1 - 1e-9)
        group_ids = [g for g in group_ids if lo <= np.mean([r.correct for r in groups[g]]) <= hi][: args.train_problems]
        train = [r for g in group_ids for r in groups[g]]
    log(event="data", train_rows=len(train), train_problems=len(groups), dropped=dropped, dev_rows=len(dev),
        dev_dropped=dev_dropped, test_rows=len(test) if test else 0, **scorer_info, args=vars(args))

    # Preemption (gpuq --priority low): SIGUSR1 or $GPUQ_PREEMPT_FILE asks for the full state to be saved at the next
    # step boundary and an exit with 75; the requeued run (same --out) resumes from it.
    resume_dir = os.path.join(args.out, "checkpoints", run_name, "resume")
    if not os.path.isdir(resume_dir) and os.path.isdir(resume_dir + ".old"):  # interrupted between the two renames
        os.rename(resume_dir + ".old", resume_dir)
    resuming = os.path.exists(os.path.join(resume_dir, "state.pt"))
    preempt = {"requested": False}
    signal.signal(signal.SIGUSR1, lambda *_: preempt.update(requested=True))
    preempt_file = os.environ.get("GPUQ_PREEMPT_FILE")
    adapter_dir = resume_dir if resuming else args.init_adapter

    llm = None
    if args.backend == "vllm":
        from rlcr_exact.shared_vllm import bind_hf, start_vllm
        llm = start_vllm(args.model, kv_gb=args.vllm_kv_gb, max_model_len=args.max_prefix + 1536,
                         max_lora_rank=max(8, args.lora_r), seed=args.seed, eager=args.vllm_eager)
        model = bind_hf(llm, args.model)
        free, total = torch.cuda.mem_get_info()
        log(event="backend", backend="vllm", gpu_used_gb=round((total - free) / 2 ** 30, 2))
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                     device_map={"": 0})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = list(range(args.lora_first_layer, model.config.num_hidden_layers))
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_r, lora_dropout=0.0,
                                                 target_modules=LINEAR_MODULES, layers_to_transform=layers))
    stop_backward_at_first_adapter(model)
    model.train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    opt_path = os.path.join(adapter_dir or "", "optimizer.pt")
    if adapter_dir and os.path.exists(opt_path):
        opt.load_state_dict(torch.load(opt_path))
        for g in opt.param_groups:
            g["lr"] = args.lr
    def save(path):  # adapter + Adam state, so a run can be continued (--init-adapter path)
        model.save_pretrained(path)
        torch.save(opt.state_dict(), os.path.join(path, "optimizer.pt"))
    if args.prior_head:  # the pre-answer head: its own trie, scored on one extra row per question (prompt + tag)
        prior_c = prior_candidates(tok, args.prior_tag)
        prior_ids = tok(PRIOR_INSTRUCTION + f"<{args.prior_tag}>", add_special_tokens=False).input_ids
        prior_levels = level_matrix(prior_c.values.cuda())
        prior_logps = lambda prompts: packed_candidate_logps(model, [p + prior_ids for p in prompts], prior_c.trie)

    def prior_eval(rows):
        """The pre-answer head's readout on each row's prompt, scored against that row's correctness."""
        if not args.prior_head:
            return {}
        with torch.no_grad():
            p = torch.cat([prior_logps([r.prefix[: r.start]]) for r in rows]).exp().float() @ prior_levels.T.float()
        mass = p.sum(-1); pn = p / mass.clamp_min(1e-12)[:, None]
        c = (pn @ torch.linspace(0, 1, 11, device=p.device)).cpu().numpy(); y = np.array([r.correct for r in rows])
        return dict(prior_mass=mass.mean().item(), prior_entropy=-(pn * pn.clamp_min(1e-12).log()).sum(-1).mean().item(),
                    prior_expected_mean=float(c.mean()), prior_expected_brier=float(np.mean((c - y) ** 2)),
                    prior_expected_auroc=roc_auc_score(y, c) if 0 < y.mean() < 1 else float("nan"))
    n_levels = 10 if args.scorer.startswith("digit9") else 11  # digit9's values d/9 are their own 10 levels
    evaluate_on = lambda rows: evaluate(model, rows, values, score, args.eval_batch, n_levels=n_levels) | prior_eval(rows)
    values_gpu = values.cuda()
    levels_gpu = level_matrix(values_gpu, n_levels)
    ref_topk = RefTopk(args.ref_topk) if args.ref_topk and not args.refresh_every else None
    if args.refresh_every or args.gen_dev_every:
        assert llm is not None, "--refresh-every and --gen-dev-every need --backend vllm"
    assert not args.answer_pg or args.refresh_every, "--answer-pg needs --refresh-every (fresh rollouts)"
    if args.refresh_every or args.gen_dev_every:
        from rlcr_exact.online import OnlineRefTopk, Roller, gen_metrics, load_questions, rollout_stats
        from rlcr_exact.shared_vllm import AdapterPublisher
        if args.train_questions:
            assert args.refresh_every and not args.train_problems, "--train-questions needs --refresh-every"
            questions = {q["id"]: q for q in load_questions(args.train_questions)}
            group_ids = sorted(questions)
            log(event="train_questions", path=args.train_questions, questions=len(questions))
        else:
            questions = {q["id"]: q for q in load_questions(args.train) if q["id"] in groups}
        if reprompt:  # generate under the digit prompt; rows built from these prompts need only the digit cut
            questions = {k: q | dict(prompt_ids=reprompt(q["prompt_ids"])) for k, q in questions.items()}
            from rlcr_exact.online import digit9_as_rlcr
        roller = Roller(llm, args.rlcr, k=args.rollouts_per_question, temperature=args.gen_temperature,
                        max_new=args.gen_max_new, seed=args.seed, grade_text=digit9_as_rlcr if reprompt else None)
        publisher = AdapterPublisher(f"/dev/shm/{os.environ.get('USER', 'u')}_{os.path.basename(args.out.rstrip('/'))}_{run_name}")
    if args.gen_dev_every:
        dev_base = [json.loads(l) for l in open(args.dev)][: args.dev_limit]  # the cached base greedy rollouts
        dev_qs = [dict(id=q["id"], prompt_ids=q["prompt_ids"], answer=q["answer"], source=q.get("source")) for q in dev_base]
        dev_base = {q["id"]: q for q in dev_base}

        def gen_dev():
            t = time.time()
            lora = publisher.publish(model) if step > 0 or args.init_adapter else None
            m = gen_metrics(roller(dev_qs, lora, greedy=True), dev_base)
            log(event="gen_dev", step=step, seconds=round(time.time() - t, 1), **m)
    if args.refresh_every:
        ref_topk = OnlineRefTopk(args.ref_k) if args.answer_kl else None
        fresh, refreshes = {}, 0
    if ref_topk and not args.refresh_every:
        m = ref_topk.meta
        assert (m["rollouts"], m["max_prefix"], m["model"]) == (os.path.abspath(args.train), args.max_prefix, args.model), \
            f"--ref-topk was built for {m['rollouts']} (max_prefix {m['max_prefix']}, {m['model']})"
        assert m.get("digit9", False) == args.scorer.startswith("digit9"), "--ref-topk was built under the other prompt"
        assert all((r.qid, r.j) in ref_topk.index for r in train), "--ref-topk is missing training rows"

    drift_rows = dev[: args.drift_rows]
    def evaluate_dev():
        if args.train_problems:
            log(event="eval", step=step, split="train", **evaluate_on(train))
        return evaluate(model, dev, values, score, args.eval_batch, drift_rows, n_levels) | prior_eval(dev)
    step = 0
    if not args.skip_initial_eval and not resuming:
        log(event="eval", step=0, split="dev", **evaluate_dev())
    if args.gen_dev_every and not resuming:
        gen_dev()
    order, t0, previous_parts = [], time.time(), {}
    # Progressive readout: the last 10 steps' rows scored before their update (expected / argmax confidence, label).
    # Held out: fresh rollouts, or cached questions on their first pass (seen = questions already trained on).
    fresh_c, fresh_g, fresh_y, fresh_p, seen = [], [], [], [], set()
    snr = collections.defaultdict(float)  # reward_snr sums over the last 10 steps' groups (all / mixed / uniform)  # fresh_p: level marginals, as evaluate's level_p
    zero_reward = set()  # tail-fault rows (format fails only after the confidence); refreshed runs rebind it per refresh
    qlog = None if args.no_log_q else gzip.open(os.path.join(args.out, f"q_{run_name}.jsonl.gz"), "at")
    trainable = [p for p in model.parameters() if p.requires_grad]
    dT = args.policy_temperature

    def save_resume(step):
        """Everything the step loop carries across steps, so a resumed run continues it. Saved only where a refresh
        is about to start (fresh rollouts are not carried). vLLM's sampling state is not saved: a resumed run's
        rollouts are new draws, not the ones the uninterrupted run would have made."""
        tmp, old = resume_dir + ".tmp", resume_dir + ".old"
        shutil.rmtree(tmp, ignore_errors=True)
        save(tmp)
        torch.save(dict(step=step, order=order, seen=seen, refreshes=refreshes if args.refresh_every else 0, compute_s=compute_s,
                        rng=(random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()),
                        windows=(fresh_c, fresh_g, fresh_y, fresh_p, dict(snr))), os.path.join(tmp, "state.pt"))
        if os.path.isdir(resume_dir):
            os.rename(resume_dir, old)
        os.rename(tmp, resume_dir)
        shutil.rmtree(old, ignore_errors=True)

    # compute_s: training-loop GPU time (rollouts, scoring, updates), without evals, checkpoint saves, model loads or
    # time lost to preemption; carried across resumes. The cost axis of the pre-registered time/quality frontier.
    start, compute_s = 0, 0.0
    save_steps = {int(x) for x in args.save_steps.split(",") if x}
    if resuming:
        st = torch.load(os.path.join(resume_dir, "state.pt"), weights_only=False)
        start, order, seen, compute_s = st["step"], st["order"], st["seen"], st.get("compute_s", 0.0)
        if args.refresh_every:
            refreshes = st["refreshes"]
        fresh_c, fresh_g, fresh_y, fresh_p, snr_saved = st["windows"]
        snr.update(snr_saved)
        py, npy, cpu, cuda = st["rng"]
        random.setstate(py); np.random.set_state(npy); torch.set_rng_state(cpu); torch.cuda.set_rng_state_all(cuda)
        log(event="resumed", step=start, attempt=os.environ.get("GPUQ_ATTEMPT"))
    for step in range(start + 1, args.steps + 1):
        t_step = time.time()
        if args.warmup_steps:
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, step / args.warmup_steps)
        if len(order) < args.problems_per_step:
            order += random.sample(group_ids, len(group_ids))
        if args.refresh_every and (step - 1) % args.refresh_every == 0:
            need = args.refresh_every * args.problems_per_step
            while len(order) < need:
                order += random.sample(group_ids, len(group_ids))
            tg = time.time()
            lora = publisher.publish(model) if step > 1 or args.init_adapter else None  # a fresh LoRA is the base (B = 0)
            refreshes += 1
            qs = roller([questions[g] for g in order[:need]], lora)
            gen_s = time.time() - tg
            dropped_fresh = collections.Counter()
            fresh, bad, zero_reward = {}, {}, set()
            for q in qs:
                rows_q = question_rows(q, token_bytes, args.max_prefix, tail_ok, dropped_fresh, qid=f"{q['id']}#r{refreshes}",
                                     reprompt=reprompt and reprompt.cut_only)
                if rows_q:
                    fresh[q["id"]] = rows_q
                    kept = {r.j for r in rows_q}
                    # Stage B: rollouts without a confidence row (format failures) still get reward 0 in their group
                    bad[q["id"]] = [(q["prompt_ids"] + ids)[: args.max_prefix] for j, ids in enumerate(q["completion_ids"])
                                    if j not in kept and ids]
                    zero_reward |= {(r.qid, r.j) for r in rows_q if not q["format_ok"][r.j]}  # tail faults
            tr = time.time()
            if ref_topk is not None:
                ref_topk.drop({r.qid for g in fresh.values() for r in g[:1]})
                for g in fresh.values():
                    ref_topk.add(model, g)
            model.train()
            log(event="refresh", step=step, refresh=refreshes, adapter_version=publisher.version if lora else 0,
                questions=len(qs), groups=len(fresh), rows=sum(map(len, fresh.values())), gen_s=round(gen_s, 1),
                ref_s=round(time.time() - tr, 1), dropped=dict(dropped_fresh), **rollout_stats(qs),
                per_q={q["id"]: [int(sum(q["correct"])), sum(em_correct(t, q["answer"]) for t in q["outputs"])] for q in qs}
                if len(qs) <= 16 else None,
                mixed=sum(0 < sum(q["correct"]) < len(q["correct"]) for q in qs))
        if args.refresh_every:
            batch = [fresh[g] for g in order[: args.problems_per_step] if g in fresh]
        else:
            batch = [groups[g] for g in order[: args.problems_per_step]]
        del order[: args.problems_per_step]
        n_rows = sum(len(g) for g in batch)
        stats = collections.defaultdict(float)
        if args.answer_pg:  # bnpo: the answer-side term is divided by the step's answer tokens (good + malformed rollouts)
            n_tok = sum(len(r.prefix) - r.start for g in batch for r in g) + \
                sum(len(p) - len(questions[g[0].qid.split("#")[0]]["prompt_ids"]) for g in batch for p in bad[g[0].qid.split("#")[0]])
            stats["answer_tokens"] = n_tok / max(len(batch), 1)  # per question
        decompose = args.grad_decomp_every and step % args.grad_decomp_every == 0
        parts = {}
        for group in batch:
            unseen = bool(args.refresh_every) or group[0].qid.split("#")[0] not in seen
            seen.add(group[0].qid.split("#")[0])
            micro = args.micro_batch or (len(group) if packed else 1)
            # Sampled: every row's draws are needed for the group baseline before any backward. With the group in
            # one forward (packed), draw from that forward's own q; split into parts, draw first in a no-grad pass.
            # --answer-pg with the group split into parts (--micro-batch): the group's rewards, baseline and SNR come
            # from a no-grad pass first, so each part's advantages equal the one-forward ones.
            split = bool(args.answer_pg) and micro < len(group)
            ranges = token_parts([len(r.prefix) - r.start for r in group], micro, args.part_tokens) if split else \
                [(i, min(i + micro, len(group))) for i in range(0, len(group), micro)]
            prepass = (args.objective == "sampled" and (micro < len(group) or args.sampled_prepass)) or split
            if prepass:
                with torch.no_grad():
                    outs = [score(model, [r[1] for r in part], temperature=dT)
                            for part in ([group[a:b] for a, b in ranges] if split else
                                         chunks(group, len(group) if packed else args.eval_batch))]
                    lp_all = torch.cat([o if dT is None else o[0] for o in outs])
                    lp_pol_all = torch.cat([o if dT is None else o[-1] for o in outs])
                    qs = lp_pol_all.exp().float()
                if args.objective == "sampled":
                    draws = sample_draws(qs, [row.correct for row in group], values_gpu, args.samples_per_row)
                    baseline = np.mean([r for row_draws in draws for _, r in row_draws])
                    if args.pg_reward == "sampled":
                        draws, baseline = rlcr_draws(draws, group, zero_reward, len(bad[group[0].qid.split("#")[0]]))
            if split:
                qid0 = group[0].qid.split("#")[0]
                bad_p = bad[qid0]
                y_all = torch.tensor([r[2] for r in group], device=lp_all.device)
                r_all = exact_objective(lp_pol_all, values_gpu, y_all[:, None]) if args.pg_reward == "exact" else \
                    y_all.to(lp_all.dtype) if args.pg_reward == "accuracy" else \
                    torch.tensor([d[0][1] for d in draws], device=y_all.device, dtype=lp_all.dtype)
                zero_all = torch.tensor([(row.qid, row.j) in zero_reward for row in group], device=y_all.device)
                r_all = torch.where(zero_all, 0.0, r_all)
                mean_r_all = r_all.sum() / (len(group) + len(bad_p))
                adv_all = r_all - mean_r_all
                stats["pg_reward"] += r_all.sum().item() / n_rows
                stats["pg_adv_abs"] += adv_all.abs().sum().item() / n_rows
                acc = torch.where(r_all == 0, 0.0, 0.5 * y_all)
                acc_c = acc - acc.sum() / (len(group) + len(bad_p))
                stats["pg_adv_acc_abs"] += acc_c.abs().sum().item() / n_rows
                stats["pg_adv_cal_abs"] += (adv_all - acc_c).abs().sum().item() / n_rows
                stats["pg_malformed"] += len(bad_p) / n_rows
                parts_snr, mixed = reward_snr(lp_all.exp().float(), values_gpu.float(), y_all.float(), zero_all, len(bad_p))
                for kind in ("all", "mixed" if mixed else "uniform"):
                    snr[f"{kind}_groups"] += 1
                    for k, v in parts_snr.items():
                        snr[f"{kind}_{k}"] += v
            for start, end in ranges:
                part = group[start: end]
                if args.answer_kl or args.answer_pg:
                    out = score(model, [r[1] for r in part], hidden=True, temperature=dT)  # [rows, K], hidden states
                    logps, states = out[:2]
                else:
                    out = score(model, [r[1] for r in part], temperature=dT)
                    logps = out[0] if dT is not None else out
                logps_pol = logps if dT is None else out[-1]  # the policy's q (tempered with --policy-temperature)
                y = torch.tensor([r[2] for r in part], device=logps.device)
                expected = exact_objective(logps_pol, values_gpu, y[:, None])  # [rows], under the policy's q
                if qlog is not None:  # every rollout's q over the levels, before this step's update
                    with torch.no_grad():
                        q_ = logps.detach().exp().float(); R_ = rlcr_reward(values_gpu.float(), y[:, None].float())
                        e_ = (q_ * R_).sum(-1); v_ = (q_ * R_ ** 2).sum(-1) - e_ ** 2; lp_ = q_ @ levels_gpu.T.float()
                        for row, p_, m_, e1, v1 in zip(part, lp_.tolist(), q_.sum(-1).tolist(), e_.tolist(), v_.tolist()):
                            qlog.write(json.dumps(dict(step=step, qid=row.qid, j=row.j, y=row[2], tail_fault=(row.qid, row.j) in zero_reward,
                                                       p=[round(x, 5) for x in p_], mass=round(m_, 5), r=round(e1, 5), var_q=round(v1, 6))) + "\n")
                warm = warm_weight(args, step)
                if args.objective == "rps" or warm:  # correct: one target per question, k of its n kept rollouts correct
                    agree = args.target == "agree" and zlib.crc32(str(group[0].qid).encode()) % 1000 >= 1000 * args.label_frac
                    k_n = torch.tensor([r.agree for r in part] if agree else
                                       [[sum(r.correct for r in group), len(group)]], device=y.device)
                    target = correctness_target(k_n[:, 0], k_n[:, 1], levels_gpu.shape[0], args.rps_prior).expand(len(part), -1)
                if args.objective == "exact":
                    loss = -expected.sum()
                elif args.objective == "rps":
                    rps, mass = rps_objective(logps_pol, levels_gpu, target)
                    fmt = format_loss(mass, args.format_eps)
                    loss = rps.sum()
                    stats["rps"] += rps.sum().item() / n_rows
                    stats["format"] += fmt.sum().item() / n_rows
                else:
                    if not prepass:  # the whole group is this part
                        draws = sample_draws(logps_pol.detach().exp().float(), [row.correct for row in group], values_gpu, args.samples_per_row)
                        baseline = np.mean([r for row_draws in draws for _, r in row_draws])
                        if args.pg_reward == "sampled":
                            draws, baseline = rlcr_draws(draws, group, zero_reward, len(bad[group[0].qid.split("#")[0]]))
                    loss = sampled_loss(logps_pol, draws[start: start + len(part)], baseline)
                terms = [("objective", args.conf_weight * loss)] if args.conf_weight else []
                if args.objective == "rps" and args.format_weight:  # its own term, so --grad-decomp-every separates it
                    terms.append(("format", args.conf_weight * args.format_weight * fmt.sum()))
                if args.answer_pg and split:  # rewards and baseline from the prepass; malformed rollouts after the parts
                    lp = answer_logp(model, states, [row.prefix for row in part], [row.start for row in part], dT or 1.0)
                    scale = 1.0 if args.pg_balance == "rlcr" else n_rows / max(n_tok, 1)
                    terms.append(("pg", args.answer_pg * -(adv_all[start: start + len(part)] * lp).sum() * scale))
                    stats["alpha_eff"] = args.answer_pg * (n_tok / n_rows if args.pg_balance == "rlcr" else 1.0)
                elif args.answer_pg:
                    qid0 = group[0].qid.split("#")[0]
                    r = expected.detach() if args.pg_reward == "exact" else y if args.pg_reward == "accuracy" else \
                        torch.tensor([d[0][1] for d in draws[start: start + len(part)]], device=y.device, dtype=expected.dtype)
                    r = torch.where(torch.tensor([(row.qid, row.j) in zero_reward for row in part], device=r.device), 0.0, r)
                    bad_p = bad[qid0]
                    mean_r = r.sum() / (len(part) + len(bad_p))  # group mean over all its rollouts (malformed earn 0)
                    adv = r - mean_r
                    lp = answer_logp(model, states, [row.prefix for row in part], [row.start for row in part], dT or 1.0)
                    pg = -(adv * lp).sum()
                    if bad_p:
                        start_b = len(questions[qid0]["prompt_ids"])
                        states_b = packed_candidate_logps(model, bad_p, None)
                        pg = pg + mean_r * answer_logp(model, states_b, bad_p, [start_b] * len(bad_p), dT or 1.0).sum()  # adv = -mean_r
                    scale = 1.0 if args.pg_balance == "rlcr" else n_rows / max(n_tok, 1)
                    terms.append(("pg", args.answer_pg * pg * scale))
                    stats["alpha_eff"] = args.answer_pg * (n_tok / n_rows if args.pg_balance == "rlcr" else 1.0)
                    stats["pg_reward"] += r.sum().item() / n_rows
                    stats["pg_adv_abs"] += adv.abs().sum().item() / n_rows
                    acc = torch.where(r == 0, 0.0, 0.5 * y)  # the correctness part of the reward; the rest is format + calibration
                    acc_c = acc - acc.sum() / (len(part) + len(bad_p))
                    stats["pg_adv_acc_abs"] += acc_c.abs().sum().item() / n_rows
                    stats["pg_adv_cal_abs"] += (adv - acc_c).abs().sum().item() / n_rows
                    stats["pg_malformed"] += len(bad_p) / n_rows
                    with torch.no_grad():
                        zero = torch.tensor([(row.qid, row.j) in zero_reward for row in part], device=y.device)
                        parts_snr, mixed = reward_snr(logps.exp().float(), values_gpu.float(), y.float(), zero, len(bad_p))
                        for kind in ("all", "mixed" if mixed else "uniform"):
                            snr[f"{kind}_groups"] += 1
                            for k, v in parts_snr.items():
                                snr[f"{kind}_{k}"] += v
                if warm:
                    ce = level_ce(logps_pol, levels_gpu, target)
                    terms.append(("warm", warm * ce.sum()))
                    stats["warm_ce"] += ce.sum().item() / n_rows
                if args.support_floor:
                    floor = support_floor(logps, levels_gpu)
                    terms.append(("floor", floor_weight(args, step) * floor.sum()))
                    stats["support_floor"] += floor.sum().item() / n_rows
                if args.answer_kl:
                    kl = answer_kl(model, states, part, ref_topk)
                    terms.append(("kl", args.answer_kl * kl.sum()))
                    stats["answer_kl"] += kl.sum().item() / n_rows
                if args.prior_head and start == 0:  # once per question: the pre-answer head on the shared prompt
                    lp_prior = prior_logps([group[0].prefix[: group[0].start]])
                    kn = torch.tensor([[sum(r.correct for r in group), len(group)]], device=y.device)
                    t_prior = correctness_target(kn[:, 0], kn[:, 1], 11, args.rps_prior)
                    rps_p, mass_p = rps_objective(lp_prior, prior_levels, t_prior)
                    prior = rps_p + args.format_weight * format_loss(mass_p, args.format_eps)
                    if warm:
                        prior = prior + warm * level_ce(lp_prior, prior_levels, t_prior)
                    terms.append(("prior", args.prior_head * len(group) * prior.sum()))  # x rows: one question, weighted like its rows
                    stats["prior_rps"] += rps_p.sum().item() / len(batch)
                    stats["prior_mass"] += mass_p.sum().item() / len(batch)
                if decompose:  # one backward per term (graph kept), each term's gradient read off as a difference
                    for k, (name, term) in enumerate(terms):
                        before = flat_grad(trainable)
                        (term / n_rows).backward(retain_graph=k < len(terms) - 1)
                        parts[name] = parts.get(name, 0) + flat_grad(trainable) - before
                else:
                    (sum(t for _, t in terms) / n_rows).backward()
                stats["expected_reward"] += expected.sum().item() / n_rows
                if unseen:  # rows not trained on yet, before this step's update: a progressive (held-out) readout
                    with torch.no_grad():
                        q_ = logps.exp().float()
                        fresh_c += ((q_ * values_gpu).sum(-1) / q_.sum(-1).clamp_min(1e-9)).tolist()
                        fresh_g += values_gpu[logps.argmax(-1)].tolist(); fresh_y += y.tolist()
                        lp_ = (q_ @ levels_gpu.T.float()).clamp_min(1e-12); fresh_p += (lp_ / lp_.sum(-1, keepdim=True)).tolist()
                stats["mass"] += logps.exp().sum().item() / n_rows
            if split and bad_p:  # malformed rollouts (adv = -mean_r), in chunks of the same size, with their own backward
                start_b = len(questions[qid0]["prompt_ids"])
                scale = 1.0 if args.pg_balance == "rlcr" else n_rows / max(n_tok, 1)
                for a, b in token_parts([len(p) - start_b for p in bad_p], micro, args.part_tokens):
                    chunk_b = bad_p[a:b]
                    states_b = packed_candidate_logps(model, chunk_b, None)
                    term = args.answer_pg * mean_r_all * answer_logp(model, states_b, chunk_b, [start_b] * len(chunk_b), dT or 1.0).sum() * scale
                    before = flat_grad(trainable) if decompose else None
                    (term / n_rows).backward()
                    if decompose:
                        parts["pg"] = parts.get("pg", 0) + flat_grad(trainable) - before
        if decompose:
            log(event="grad", step=step, **grad_report(parts, previous_parts))
            previous_parts = parts
        opt.step(); opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            levels_log = {}
            for kind in ("all", "mixed", "uniform"):  # SNR = component signal variance / confidence-sampling noise
                if snr[f"{kind}_groups"]:
                    sfx = "" if kind == "all" else f"_{kind}"
                    levels_log[f"snr_groups{sfx}"] = int(snr[f"{kind}_groups"])
                    levels_log[f"snr_noise_var{sfx}"] = round(snr[f"{kind}_noise"] / snr[f"{kind}_groups"], 5)
                    for k in ("total", "format", "correct", "cal", "cal_within"):
                        levels_log[f"snr_{k}{sfx}"] = round(snr[f"{kind}_{k}"] / max(snr[f"{kind}_noise"], 1e-12), 4)
                        levels_log[f"snr_sig_{k}{sfx}"] = round(snr[f"{kind}_{k}"] / snr[f"{kind}_groups"], 5)
            snr.clear()
            if qlog is not None:
                qlog.flush()
            if fresh_y:
                c_, g_, y_ = map(np.array, (fresh_c, fresh_g, fresh_y))
                both = 0 < y_.mean() < 1
                stats |= dict(fresh_expected_brier=np.mean((c_ - y_) ** 2), fresh_argmax_brier=np.mean((g_ - y_) ** 2),
                              fresh_auroc=roc_auc_score(y_, c_) if both else float("nan"),
                              fresh_argmax_auroc=roc_auc_score(y_, g_) if both else float("nan"), fresh_rows=len(y_),
                              fresh_accuracy=y_.mean(), fresh_expected_mean=c_.mean(), fresh_argmax_mean=g_.mean(),
                              fresh_expected_mean_correct=c_[y_ == 1].mean() if both else float("nan"),
                              fresh_expected_mean_wrong=c_[y_ == 0].mean() if both else float("nan"),
                              fresh_argmax_mean_correct=g_[y_ == 1].mean() if both else float("nan"),
                              fresh_argmax_mean_wrong=g_[y_ == 0].mean() if both else float("nan"))
                p_ = np.array(fresh_p)
                levels_log |= {f"fresh_level_p{sfx}": [round(float(v), 5) for v in p_[m].mean(0)]
                              for sfx, m in (("", np.ones(len(y_), bool)), ("_correct", y_ == 1), ("_wrong", y_ == 0)) if m.any()}
                fresh_c, fresh_g, fresh_y, fresh_p = [], [], [], []
            log(event="train", step=step, seconds=round(time.time() - t0, 1), compute_s=round(compute_s + time.time() - t_step, 1), rows=n_rows, lr=opt.param_groups[0]["lr"], floor_beta=floor_weight(args, step),
                adam_fraction=adam_fraction(opt), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                **{k: round(v, 4) for k, v in stats.items()}, **levels_log)
            torch.cuda.reset_peak_memory_stats()  # peak_gb: the largest allocation since the last train record
        compute_s += time.time() - t_step
        if step in save_steps:
            save(os.path.join(args.out, "checkpoints", run_name, f"step{step}"))
            log(event="checkpoint", step=step, compute_s=round(compute_s, 1), attempt=os.environ.get("GPUQ_ATTEMPT"))
        if step % args.eval_every == 0 or step == args.steps:
            log(event="eval", step=step, split="dev", **evaluate_dev())
        if args.gen_dev_every and (step % args.gen_dev_every == 0 or step == args.steps):
            gen_dev()
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            save(os.path.join(args.out, "checkpoints", run_name, f"step{step}"))
        boundary = step < args.steps and (not args.refresh_every or step % args.refresh_every == 0)
        if boundary and (preempt["requested"] or (preempt_file and os.path.exists(preempt_file))):
            save_resume(step)
            log(event="preempted", step=step)
            if qlog is not None:
                qlog.close()
            if args.refresh_every:
                publisher.close()
            sys.stdout.flush()
            os._exit(75)  # EX_TEMPFAIL: gpuq requeues the run (os._exit: in-process vLLM's shutdown can hang)
        if boundary and args.resume_every and step % args.resume_every == 0:
            save_resume(step)
    if test:
        log(event="eval", step=args.steps, split="test", **evaluate_on(test))
    save(os.path.join(args.out, "checkpoints", run_name))
    shutil.rmtree(resume_dir, ignore_errors=True)
    if os.environ.get("GPUQ_RUN_DIR"):
        open(os.path.join(args.out, "train_done"), "w").close()  # run_frozen.sh: a requeued run skips to its evals
    if qlog is not None:
        qlog.close()
    if args.refresh_every:
        publisher.close()
    if llm is not None:  # in-process vLLM's shutdown can hang holding the GPU
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
