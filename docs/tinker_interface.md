# What Tinker's interface costs the exact objective, and a numeric-reward interface that would not

Companion to `docs/rlcr11_tinker.md`. Numbers: `tk/cost_model.py` on the s300 / s301 pairs (steps >= 50; mean prompt
1,772 tokens, mean completion ~774, 16 x 8 rollouts, ~127 well-formed per step). Reference semantics of the proposed
call, with a gradient check against the naive and the Tinker forms: `tk/ideal_interface.py`.

## The step we want

Per rollout i with answer a_i and confidence candidates c (rlcr11: 11 values, 9 tokens each, sharing `0 .` / `1 . 0`):
q_i(c) = p(c | prompt, a_i), r_i = sum_c q_i(c) R(c, y_i), A_i = r_i - mean over the group, and

    L = -(1/n) sum_i [ A_i log p(a_i) + sum_c q_i(c) R(c, y_i) ] + W * KL(pi || ref) on the answer tokens

All of it follows from one forward over (prompt, completion, candidates). The reward is numeric and known per candidate
before training (y_i comes from grading), so the only learned quantities in the objective are logprobs.

## Pessimizations forced by the interface

| # | Interface constraint | What tk/ does | Cost per step (measured / modeled) | Effect on the estimator |
|---|---|---|---|---|
| P1 | A datum is one independent sequence; no shared prefix across datums | Each of the 8 rollouts carries its own copy of the prompt | 198.5k of 326k trained tokens are repeated prompts (61%) | none |
| P2 | `cross_entropy` weights are fixed before the call; the call's own logprobs can't feed its own backward | q from a sampler pre-pass: 11 `prompt_logprobs_last_n` requests per well-formed rollout | 1,392 requests resending ~3.6M tokens to compute 12.5k; 17.8 s vs 3.6 s of request time (exact vs sampled), ~18% of an exact step | exact only because sampler and trainer logprobs match bit for bit, and only for one optimizer step per batch (no PPO epochs, no minibatches) |
| P3 | A datum is a single path; 2D targets score alternatives at one position under one prefix | Head exact (first token, digit as 2D targets); the rest of the candidates estimated from one sampled path | Summing every candidate exactly needs 11 datums per rollout: ~3.6M trained tokens per step, ~11x | unbiased, small extra variance: the sampled coefficients sit on tokens with p ~ 1 (tail mass >= 0.99), whose gradient is near 0 |
| P4 | The loss sees target-token logprobs, never a distribution | KL as k3 on the sampled token, reference from a base-model sampler | 127 base prefill requests, ~126k computed tokens, ~3.5 s | one-sample estimate; k3 as a loss has the gradient of KL(ref ‖ pi), not KL(pi ‖ ref) |
| P5 | Server-side custom losses are per datum | Not usable for this: the group-mean advantage couples a group's rows | (would need the P2 pre-pass anyway) | n/a |
| P6 | Sampling needs a saved sampler copy of the weights | `save_weights_and_get_sampling_client` every step | inside the 37-39 s generate time; not measured separately | none |
| P7 | Free tier: 2 concurrent training clients, a shared rate limit | Two arms at a time | step time 55-105 s depending on contention | none |

Modeled token work (trained token = 3, forward-only or prefill token = 1):

| | Tinker as run | Tailored call | Ratio |
|---|---|---|---|
| exact arm | 1.12M | 0.545M | 2.07x |
| sampled arm | 1.10M | 0.510M | 2.18x |
| exact over sampled | +1.9% work, +30% wall (78 vs 60 s per step) | +7% work (72 trie tokens per rollout), no extra round trips | |

On Tinker the exact arm costs almost nothing extra in compute but a lot in requests and wall time (P2). The fully
exact sum (P3) would cost about 11x. The tailored call makes exact roughly as cheap as sampled.

## A tailored numeric-reward call

```python
fb = tc.forward_backward_grouped(
    groups=[Group(prompt=ids, completions=[c1, ..., c8])],      # prompt once; completions as branches (tree attention)
    objective=ExpectedReward(
        cut=[cut_1, ..., cut_8],              # where each rollout's numeric answer starts (None = malformed)
        candidates=Trie(seqs, values),        # shared candidate set; any tokenization, any depth
        reward=Table(R),                      # R[i, c]: numeric reward per row and candidate, computed client-side
        answer_pg=1.0, baseline="group_mean", malformed_reward=0.0, normalize="rollouts"),
    kl=KLToBase(W=0.0054, top_k=64, direction="policy||ref", positions="answer"),
    returns=["q", "r", "A", "kl"])            # per-row diagnostics, no separate scoring requests
```

What the server does in one call:
1. One forward over the packed tree: prompt, then each completion, with the candidate trie hung at each cut. Position =
   depth; a node attends only to its ancestors. Plus one adapter-off forward over the same tree for the KL reference
   (for LoRA, that's the base weights already in memory).
2. q_i(c) = product of trie-edge probabilities, r_i = sum_c q R, A_i = r_i - group mean (stop-gradient).
3. L as above, with sum_c q R differentiated directly (exact, not sampled). Backward. Optimizer step as usual.

Why this is better:
- No pre-pass, so no dependence on sampler and trainer numerics agreeing, and multiple optimizer steps per batch become
  valid (the call re-reads q at the current weights).
- Exact tails: the trie costs 81 nodes per rollout (vs 9 for one path; `0 .` + 10 digits + 10 x 6 tail, `1 . 0` +
  6 tail), about +3% of a 2.5k-token row.
- Full-distribution KL in the chosen direction, computed where the logits already are.
- Prompt trained once per group (P1).

`tk/ideal_interface.py` implements these semantics on a tiny LM, with the packed tree, the naive per-sequence form, and
Tinker's precomputed-weights form with all candidate paths. The three gradients agree to < 1e-6 relative, both with the
KL and with W = 0. In that toy the trainer processes 88 tokens packed vs 571 for Tinker's all-paths form.

## It generalizes to any numeric reward from a finite answer set

Anything whose reward is a known function of a value read from a short span fits the same call: stated confidence
(rlcr11, rlcr21's 0.05 grid as a two-level digit trie: ~111 nodes + tails for 0.00..1.00), 1-10 scores, probability
forecasts, binned regression targets, multiple-choice letters. The client grades the rollout, fills R[i, c], and the
server integrates the confidence out exactly. Continuous-valued rewards become a table over the candidate values.

## Smallest Tinker extensions, by what they remove

1. Shared-prefix groups in `forward_backward` (P1): -58% (exact) to -61% (sampled) trained tokens.
2. Sampler `score_trie(prefix, trie)`: one request returning every candidate's logprob (P2): 1,392 -> 127 requests
   and ~3.2M fewer resent tokens per step.
3. A loss that reads the call's own logprobs with group coupling (P2, P3, P5): no pre-pass, exact tails, off-policy-safe.
4. A built-in top-k KL-to-base term (P4): no reference requests, correct direction, no one-sample noise.

## GPU implementation (`tk/ideal_gpu.py`, RTX 4090, 2026-11-27)

The packed tree in depth-first preorder: node j is an ancestor-or-self of i iff j <= i < end[j], so tree attention is
a two-comparison flex-attention mask_mod (compiled, block-sparse; position = depth for RoPE). Logits only at rows that
predict a scored token; reference = the same forward with the LoRA adapter off. Gradient check (float64, short tails
so q matters; flipping labels moves the gradient 54%): packed == all-paths to 1.3e-8 relative.

Benchmark at the rlcr11 step shape (16 groups x 8, prompt 1,772, completions 310-1,238, 127/128 well-formed), a
Llama-shaped 12-layer d=1024 model with V = 32k, bf16, LoRA rank 4, full-vocab KL on answer tokens, 3 timed steps:

| layout | estimator | s / step | trainer tokens | peak GB |
|---|---|---|---|---|
| packed tree (the tailored call) | exact | 3.75 | 134k | 12.7 |
| Tinker as run (datum per rollout + q pre-pass with prefix KV) | head exact, tails sampled | 8.57 | 324k | 9.2 |
| all-paths (every candidate its own datum) | exact | 53.5 | 3.88M | 8.6 |

Exact through the packed call is 2.3x faster than Tinker's sampled-tail layout and 14x faster than exact per-sequence.
flex needs dynamo's recompile limit raised (one kernel per padded length, padded to 2,048); past the default 8 it falls
back to the unfused path and materializes N x N scores (OOM at N ~ 10k).
