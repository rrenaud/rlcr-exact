"""Reference semantics of a tailored expected-reward training call (docs/tinker_interface.md), on a tiny random LM (CPU).

    forward_backward_grouped(group, objective=ExpectedReward(trie, R, answer_pg, baseline="group_mean"),
                             kl=KLToBase(W, positions="answer"))

One call, one forward over a packed tree: the group's prompt once, each rollout's completion as a branch, and the
candidate trie hung at each well-formed rollout's cut (tree attention: a node sees its ancestors only; position =
depth). From that forward the server gets q_i(c) for every candidate, r_i = sum_c q R, the group-mean advantages
(stop-gradient), and the loss
    L = -(1/n) sum_i [ A_i sum_{t < cut_i} log pi(a_t) + sum_c q_i(c) R_i(c) ] + (W/n) sum_i sum_{t < cut_i} KL(pi || ref)_t
whose gradient is exact (no sampled tails, no sampler pre-pass, no on-policy bit-exactness assumption).

check() verifies three implementations give the same gradient:
  packed  : the one-pass packed tree above;
  naive   : every rollout and every candidate as its own sequence (what the packing must equal);
  tinker  : Tinker's form, cross-entropy weights computed beforehand from q (the identity tk/objective.py relies on:
            grad sum_c q R = sum_c q R grad log q(c) at the current weights), with all 11 candidate paths as datums
            (the fully exact variant whose 11x prefix cost forces the sampled-tail estimator on Tinker).

usage: ideal_interface.py
"""
import torch, torch.nn.functional as F

V, D, H, L, MAXPOS = 6, 32, 4, 2, 256  # small vocabulary so q is not negligible


class TinyLM(torch.nn.Module):
    """Causal LM that takes an explicit attention mask and position ids, so a packed tree and plain sequences share code."""

    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        p = lambda *s: torch.nn.Parameter(torch.randn(*s, generator=g) * 0.3)
        self.emb, self.pos, self.out = p(V, D), p(MAXPOS, D), p(D, V)
        self.qkv = torch.nn.ParameterList([p(D, 3 * D) for _ in range(L)])
        self.mlp = torch.nn.ParameterList([p(D, D) for _ in range(L)])

    def forward(self, ids, pos, mask):  # ids, pos [N]; mask [N, N] bool, True = may attend
        x = self.emb[ids] + self.pos[pos]
        for wqkv, wm in zip(self.qkv, self.mlp):
            q, k, v = (x @ wqkv).view(len(ids), 3, H, D // H).unbind(1)
            att = torch.einsum("ihd,jhd->hij", q, k) / (D // H) ** 0.5
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            x = x + torch.einsum("hij,jhd->ihd", att, v).reshape(len(ids), D)
            x = x + torch.tanh(x @ wm)
        return x @ self.out  # [N, V] logits predicting each node's children


def seq_logprobs(model, toks):
    """Plain causal sequence: log p(toks[t] | toks[:t]) for t >= 1, and the per-position logits."""
    n = len(toks)
    logits = model(torch.tensor(toks), torch.arange(n), torch.ones(n, n, dtype=torch.bool).tril())
    lp = logits[:-1].log_softmax(-1)
    return lp.gather(1, torch.tensor(toks[1:])[:, None])[:, 0], logits[:-1]


class Tree:
    """Packed token tree: nodes with parents; position = depth; a node attends to its ancestors and itself."""

    def __init__(self):
        self.tok, self.parent, self.depth = [], [], []

    def add(self, tok, parent):
        self.tok.append(tok); self.parent.append(parent)
        self.depth.append(0 if parent < 0 else self.depth[parent] + 1)
        return len(self.tok) - 1

    def chain(self, toks, parent):
        ids = []
        for t in toks:
            parent = self.add(t, parent); ids.append(parent)
        return ids

    def mask(self):
        n = len(self.tok); m = torch.zeros(n, n, dtype=torch.bool)
        for i in range(n):
            j = i
            while j >= 0:
                m[i, j] = True; j = self.parent[j]
        return m

    def run(self, model):
        logits = model(torch.tensor(self.tok), torch.tensor(self.depth), self.mask())
        return logits.log_softmax(-1)

    def lp(self, logp, node):  # log p(node's token | its ancestors)
        return logp[self.parent[node], self.tok[node]]


def make_problem(seed=0, k=6, P=12, cand_len=4, n_cand=5):
    g = torch.Generator().manual_seed(seed)
    r = lambda n: torch.randint(0, V, (n,), generator=g).tolist()
    prompt = r(P)
    # candidates sharing a head, as rlcr11's `0 . d tail` / `1 . 0 tail`
    head0, head1, tail = r(2), r(2), r(cand_len - 3)
    cands = [head0 + [d] + tail for d in r(n_cand - 1)] + [head1 + r(1) + tail]
    rows = []
    for i in range(k):
        comp = r(int(torch.randint(4, 10, (1,), generator=g)))
        good = i % 3 != 2  # some malformed rows: they train every token at their advantage, reward 0
        y = float(torch.rand(1, generator=g) < 0.5)
        rows.append(dict(comp=comp, good=good, y=y))
    values = torch.linspace(0, 1, n_cand)
    return prompt, cands, values, rows


def reward_table(values, y):
    return 0.5 * (1 + y + 1 - (y - values) ** 2)  # RLCR: format + correctness + Brier, 0.5 each


def packed_loss(model, ref, prompt, cands, values, rows, W):
    """The tailored call: one forward over the packed tree (and one adapter-off forward for the KL reference)."""
    tr = Tree()
    p_nodes = tr.chain(prompt, -1)
    comp_nodes, cand_nodes = [], []
    for row in rows:
        comp_nodes.append(tr.chain(row["comp"], p_nodes[-1]))
        if row["good"]:  # the candidate trie hangs at the cut (end of the answer-side completion)
            trie, nodes = {}, []
            for c in cands:
                parent, path = comp_nodes[-1][-1], []
                for depth, t in enumerate(c):
                    key = (tuple(c[: depth + 1]))
                    if key not in trie:
                        trie[key] = tr.add(t, parent)
                    parent = trie[key]; path.append(parent)
                nodes.append(path)
            cand_nodes.append(nodes)
        else:
            cand_nodes.append(None)
    logp = tr.run(model)
    with torch.no_grad():
        ref_logp = tr.run(ref)
    n = len(rows)
    r, logq = [], []
    for row, nodes in zip(rows, cand_nodes):
        if nodes is None:
            r.append(torch.tensor(0.0)); logq.append(None); continue
        lq = torch.stack([sum(tr.lp(logp, x) for x in path) for path in nodes])
        logq.append(lq); r.append((lq.exp() * reward_table(values, row["y"])).sum())
    A = torch.stack(r).detach() - torch.stack(r).detach().mean()
    loss = 0.0
    for i, (row, nodes) in enumerate(zip(rows, cand_nodes)):
        ans = sum(tr.lp(logp, x) for x in comp_nodes[i])
        loss = loss - A[i] * ans / n
        if nodes is not None:
            loss = loss - r[i] / n  # expected reward, differentiated directly
        for x in comp_nodes[i]:  # KL(pi || ref) over the vocabulary at each answer position
            pa = tr.parent[x]
            loss = loss + W * (logp[pa].exp() * (logp[pa] - ref_logp[pa])).sum() / n
    return loss


def naive_loss(model, ref, prompt, cands, values, rows, W):
    """Every rollout and every candidate as its own plain sequence; the same loss."""
    n, r, parts = len(rows), [], []
    for row in rows:
        seq = prompt + row["comp"]
        lp, logits = seq_logprobs(model, seq)
        with torch.no_grad():
            _, ref_logits = seq_logprobs(ref, seq)
        P = len(prompt)
        ans = lp[P - 1:].sum()
        a_lp, r_lp = logits[P - 1:].log_softmax(-1), ref_logits[P - 1:].log_softmax(-1)
        kl = (a_lp.exp() * (a_lp - r_lp)).sum()
        if row["good"]:
            lq = torch.stack([seq_logprobs(model, seq + c)[0][-len(c):].sum() for c in cands])
            rr = (lq.exp() * reward_table(values, row["y"])).sum()
        else:
            rr = None
        r.append(rr if rr is not None else torch.tensor(0.0)); parts.append((ans, kl, rr))
    A = torch.stack(r).detach() - torch.stack(r).detach().mean()
    loss = 0.0
    for i, (ans, kl, rr) in enumerate(parts):
        loss = loss - A[i] * ans / n + W * kl / n - (rr / n if rr is not None else 0.0)
    return loss


def tinker_loss(model, ref, prompt, cands, values, rows, W):
    """Tinker's form: every coefficient computed beforehand (no_grad, as the sampler would), then a weighted
    cross-entropy over datums: the rollout's answer, and each candidate path as a separate datum weighted q R.
    The KL enters as weights too: d KL / d logits at each position needs the full distribution, which Tinker's
    cross_entropy cannot take; here it is added exactly (as a custom loss would) to isolate the reward terms."""
    n = len(rows)
    with torch.no_grad():  # pre-pass: the sampler's view of q (equal to the trainer's at the same weights)
        r, coef = [], []
        for row in rows:
            if row["good"]:
                seq = prompt + row["comp"]
                lq = torch.stack([seq_logprobs(model, seq + c)[0][-len(c):].sum() for c in cands])
                qR = lq.exp() * reward_table(values, row["y"])
                r.append(qR.sum()); coef.append(qR)
            else:
                r.append(torch.tensor(0.0)); coef.append(None)
        A = torch.stack(r) - torch.stack(r).mean()
    loss = 0.0
    for i, row in enumerate(rows):
        seq = prompt + row["comp"]; P = len(prompt)
        lp, logits = seq_logprobs(model, seq)
        loss = loss - A[i] * lp[P - 1:].sum() / n
        with torch.no_grad():
            _, ref_logits = seq_logprobs(ref, seq)
        a_lp, r_lp = logits[P - 1:].log_softmax(-1), ref_logits[P - 1:].log_softmax(-1)
        loss = loss + W * (a_lp.exp() * (a_lp - r_lp)).sum() / n
        if coef[i] is not None:
            for c, w in zip(cands, coef[i]):  # one datum per candidate: prefix + c, weight q R on c's tokens
                loss = loss - w * seq_logprobs(model, seq + c)[0][-len(c):].sum() / n
    return loss


def grads(fn, model, *a):
    model.zero_grad(); fn(model, *a).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def check():
    torch.manual_seed(0)
    model, ref = TinyLM(1), TinyLM(1)
    with torch.no_grad():  # the trained model has drifted from the reference a little
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    prob = make_problem(cand_len=3)
    prompt, cands, values, rows = prob
    flipped = (prompt, cands, values, [dict(r, y=1 - r["y"]) for r in rows])
    for W in (0.0, 0.1):  # W = 0 isolates the reward terms (expected reward + answer REINFORCE)
        g_packed = grads(packed_loss, model, ref, *prob, W)
        for name, fn in (("naive", naive_loss), ("tinker", tinker_loss)):
            g = grads(fn, model, ref, *prob, W)
            err = (g - g_packed).norm().item() / g_packed.norm().item()
            print(f"W={W}: packed vs {name}: rel diff {err:.2e}")
            assert err < 1e-5, (W, name)
        shift = (grads(packed_loss, model, ref, *flipped, W) - g_packed).norm().item() / g_packed.norm().item()
        print(f"W={W}: flipping the labels moves the gradient by {shift:.2f} of its norm")
        assert W > 0 or shift > 0.05  # with W = 0 the reward terms carry the whole gradient
    with torch.no_grad():
        print(f"listed mass q per good row: {[round(float(sum(seq_logprobs(model, prompt + r['comp'] + c)[0][-len(c):].sum().exp() for c in cands)), 3) for r in rows if r['good']]}")
    P, C = len(prompt), sum(len(r["comp"]) for r in rows)
    trie = len({tuple(c[: d + 1]) for c in cands for d in range(len(c))})
    good = sum(r["good"] for r in rows)
    tinker = sum(P + len(r["comp"]) for r in rows) + sum(P + len(r["comp"]) + len(c) for r in rows if r["good"] for c in cands)
    print(f"tokens through the trainer: packed {P + C + good * trie}, tinker all-paths {tinker}")
    print("ok")


if __name__ == "__main__":
    check()
