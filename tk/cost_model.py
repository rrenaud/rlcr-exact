"""Per-step cost of the rlcr11 exact step as run on Tinker vs the same step under a tailored expected-reward interface
(docs/tinker_interface.md), from the runs' logs. Token-work units: a trained token costs 3 (forward + backward), a
forward-only or prefill token 1, a sampler request's fixed overhead is reported separately (count).

usage: cost_model.py RUN_DIR [RUN_DIR ...]      (prints one table per run, averaged over its train steps >= 50)
"""
import json, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(__file__))
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.renderers import get_renderer

BASE = "thinkingmachines/Inkling-2-Mini"
CAND_LEN, N_CAND = 9, 11
# trie of the 11 candidates: `0` `.` + 10 digits + 10 x 6 tail tokens, and `1` `.` `0` + 6 tail tokens
TRIE_NODES = 2 + 10 + 60 + 3 + 6


def prompt_len(path="data_tinker/train4k.jsonl"):
    tok = get_tokenizer(BASE); ren = get_renderer("tml_v0", tok, model_name=BASE)
    qs = [json.loads(l) for l in open(path)]
    lens = [ren.build_generation_prompt([dict(role="system", content=q["system"]), dict(role="user", content=q["user"])],
                                        effort=0.0).length for q in qs]
    return st.mean(lens)


def model(rec, P, arm, Q=16):
    n = rec["rollouts"]; g = round(rec["good"] * n); C = rec["mean_tokens"]  # completion tokens per rollout (all rows)
    comp = n * C
    out = {}
    # --- as run on Tinker ---
    out["tinker_train_tokens"] = rec["train_tokens"]                       # one datum per rollout, prompt repeated
    out["tinker_prompt_copies"] = (n - Q) * P                              # prompt tokens trained beyond one per group
    q_req = N_CAND * g if arm == "exact" else 0
    out["tinker_q_requests"] = q_req
    out["tinker_q_submitted"] = q_req * (P + C)                            # each request resends prefix + candidate
    out["tinker_q_computed"] = q_req * CAND_LEN                            # prefix-cache hits: only the suffix runs
    out["tinker_ref_requests"] = g                                         # base-model prefill for the k3 KL
    out["tinker_ref_computed"] = Q * P + g * C                             # prompt cached per group on the base sampler
    out["tinker_work"] = 3 * out["tinker_train_tokens"] + out["tinker_q_computed"] + out["tinker_ref_computed"]
    # --- tailored interface: group-packed forward, candidate trie in the same forward, KL to base server-side ---
    packed = Q * P + comp + (g * (TRIE_NODES - CAND_LEN) if arm == "exact" else 0)
    out["ideal_train_tokens"] = packed
    out["ideal_ref_forward"] = Q * P + comp                                # adapter-off forward, packed the same way
    out["ideal_work"] = 3 * packed + out["ideal_ref_forward"]
    out["work_ratio"] = out["tinker_work"] / out["ideal_work"]
    return out


def main():
    P = prompt_len()
    print(f"mean prompt tokens (train4k): {P:.0f}")
    for d in sys.argv[1:]:
        rows = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
        start = next(r for r in rows if r.get("event") == "start")
        tr = [r for r in rows if r.get("event") == "train" and r["step"] >= 50]
        ms = [model(r, P, start["arm"]) for r in tr]
        avg = {k: st.mean(m[k] for m in ms) for k in ms[0]}
        wall = {k: st.mean(r[k] for r in tr) for k in ("secs", "gen_s", "score_s")}
        print(f"\n== {d} ({start['arm']}, {len(tr)} steps >= 50)")
        print(f"wall s/step: total {wall['secs']:.1f}, generate {wall['gen_s']:.1f}, q + ref requests {wall['score_s']:.1f}, "
              f"train + sync {wall['secs'] - wall['gen_s'] - wall['score_s']:.1f}")
        for k, v in avg.items():
            print(f"  {k:24s} {v:14,.2f}" if k == "work_ratio" else f"  {k:24s} {v:14,.0f}")


if __name__ == "__main__":
    main()
