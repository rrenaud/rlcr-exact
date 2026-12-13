"""Tables for docs/stage_b_hparam_report.md: every Stage B (HotpotQA, online) hparam run on Prune and Beast.

Reads only the exported run folders under runs/ (works in any checkout of main):
  python scripts/stageb_hparam_report.py [runs_dir] > /tmp/tables.md
"""
import csv, glob, gzip, json, os, sys
import numpy as np

RUNS = sys.argv[1] if len(sys.argv) > 1 else "runs"
BASE = "924698fd06"  # Prune B2 exact s202: the selected config's original run, reference for the paired tests

# (run id suffix, group, label); order = table order
ROWS = [
    # Prune: preregistered grid (Latin hypercube over lr x W), both arms, 16 q x 8 rollouts, 600 steps, LoRA r4 L14-27
    ("45a230b057", "grid", "B0 exact"), ("c337eaf8f4", "grid", "B0 sampled"),
    ("9ed83820d3", "grid", "B1 exact"), ("fe31cb2d94", "grid", "B1 sampled"),
    ("924698fd06", "grid", "B2 exact"), ("dbf0c5a301", "grid", "B2 sampled"),
    ("3ebfa9f968", "grid", "B3 exact"), ("9d65bdde51", "grid", "B3 sampled"),
    ("89d08c41e9", "grid", "B4 exact"), ("a76e31d4f8", "grid", "B4 sampled"),
    # Prune: replicates (seed + 1000k)
    ("905269e6e5", "rep", "B2r1 exact"), ("6b0292e176", "rep", "B2r2 exact"),
    ("94ca2d6060", "rep", "B0r1 exact"), ("0c3962510e", "rep", "B0r1 sampled"),
    ("b059b66262", "rep", "B0r2 exact"), ("1f9422108a", "rep", "B0r2 sampled"),
    ("5f9ce1ecfe", "rep", "B0r3 exact"), ("2f428c325a", "rep", "B0r3 sampled"),
    ("b9706fe940", "rep", "B0r4 exact"), ("8d3c2e3263", "rep", "B0r4 sampled"),
    # Beast: LoRA capacity / batch ablations around B2 exact
    ("ea42ced708", "beast", "B2 r4 L14-27 (Beast baseline)"),
    ("c441f7404f", "beast", "r8 L14-27"),
    ("d59ccd7280", "beast", "r8 L14-27, lr/2"),
    ("bc350490fe", "beast", "r4 L0-27, lr/2"),
    ("7945aa875d", "beast", "r64 L14-27, lr 1.5e-5 (cancelled)"),
    ("6deb9ccec4", "beast", "r64 L14-27"),
    ("cb1f46b08c", "beast", "r64 L14-27, seed 2202"),
    ("326b079f0f", "beast", "r4 L14-27, 32 q x 300"),
    ("a7aa3565fb", "beast", "r2 L14-27, 32 q x 300"),
]
PARENT = {"c441f7404f": "00c318bee1"}  # resumed after a preemption


def run_dir(suffix):
    d = glob.glob(f"{RUNS}/*/run-*-{suffix}")
    return d[0] if d else None


def load_jsonl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def dev(d):
    out = {}
    for f in glob.glob(f"{d}/prereg_eval/dev_step*.json"):
        s = int(os.path.basename(f)[8:-5])
        out[s] = json.load(open(f))
    return out


def per_q(d, step):
    f = f"{d}/prereg_eval/dev_step{step}.slim.jsonl.gz"
    if not os.path.exists(f):
        return None
    out = {}
    for r in load_jsonl(f):
        c = r["confs"][0] if r["confs"] and r["confs"][0] is not None else 0.5
        y = r["correct"][0] if r.get("format_ok", [1])[0] else 0.0
        out[r["id"]] = (min(max(c, 0), 1) - y) ** 2
    return out


def window_q(d, steps):
    qs = [per_q(d, s) for s in steps]
    if any(q is None for q in qs):
        return None
    ids = sorted(qs[0])
    return ids, np.array([[q[i] for i in ids] for q in qs]).mean(0)


def train(d):
    fs = [f for f in glob.glob(f"{d}/train_*.jsonl*")]
    return load_jsonl(fs[0]) if fs else []


def fmt(x, n=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


cat = {r["run_id"][-10:]: r for r in csv.DictReader(open(f"{RUNS}/catalog.csv"))}
rng = np.random.default_rng(0)
base_d = run_dir(BASE)
base_w = window_q(base_d, [300, 350, 400, 450, 500, 550, 600])

hp, ev, tr = [], [], []
for suf, grp, label in ROWS:
    d = run_dir(suf)
    if d is None:
        print(f"<!-- missing {suf} -->")
        continue
    recs = train(d)
    args = next((r["args"] for r in recs if r.get("event") == "data"), {})
    c = cat.get(suf, {})
    steps_total = int(args.get("steps") or 600)
    pps = args.get("problems_per_step") or 16
    host = c.get("host", "?")
    hours = float(c.get("hours") or 0) + (float(cat[PARENT[suf]]["hours"]) if suf in PARENT else 0)
    hp.append(f"| {label} | {host} | `{suf}` | {args.get('objective', '?')} | {args.get('lr', 0):.2g} | "
              f"{args.get('answer_kl', args.get('W', '?'))} | {args.get('seed')} | {args.get('lora_r', 4)} | "
              f"{args.get('lora_first_layer', 14)}-27 | {pps} x {args.get('rollouts_per_question', 8)} | {steps_total} | "
              f"{c.get('status', '?')} |")

    dv = dev(d)
    half = steps_total // 2
    late = [s for s in sorted(dv) if s >= half]
    late2 = [s for s in sorted(dv) if s >= steps_total * 2 // 3]
    m = lambda k, ss: float(np.mean([dv[s][k] for s in ss])) if ss else None
    best = min(dv, key=lambda s: dv[s]["brier"]) if dv else None
    last = max(dv) if dv else None
    best_s = f"{dv[best]['brier']:.3f} @{best}" if best else "–"
    tst = {int(os.path.basename(f)[9:-5]): json.load(open(f)) for f in glob.glob(f"{d}/prereg_eval/test_step*.json")}
    t600 = tst.get(steps_total, {}).get("brier")
    boot = "–"
    if base_w is not None and late and suf != BASE:
        w = window_q(d, late)
        if w is not None and w[0] == base_w[0]:
            diff = w[1] - base_w[1]
            bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
            boot = f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
    ev.append(f"| {label} | {host} | {fmt(m('brier', late))} | {fmt(m('brier', late2))} | {fmt(m('auroc', late))} | "
              f"{fmt(m('ece', late))} | {fmt(m('accuracy', late))} | {fmt(m('format_ok', late), 2)} | "
              f"{fmt(dv[last]['brier']) if last else '–'} | "
              f"{best_s} | "
              f"{fmt(t600)} | {boot} |")

    tre = [r for r in recs if r.get("event") == "train" and r["step"] > half]
    ref = [r for r in recs if r.get("event") == "refresh" and r["step"] > half]
    tm = lambda k, rs: float(np.mean([r[k] for r in rs if r.get(k) is not None])) if rs and any(r.get(k) is not None for r in rs) else None
    allt = [r for r in recs if r.get("event") == "train"]
    ds = [(b["compute_s"] - a["compute_s"]) / (b["step"] - a["step"]) for a, b in zip(allt, allt[1:])
          if b["step"] > a["step"] and b["compute_s"] > a["compute_s"]]
    s_step = float(np.median(ds)) if ds else None
    peak = max((r.get("peak_gb") or 0 for r in allt), default=None)
    tel = f"{d}/telemetry/summary.json"
    dev_peak = json.load(open(tel))["max"]["memory_used"] / 1024 if os.path.exists(tel) else None
    tr.append(f"| {label} | {host} | {fmt(tm('fresh_expected_brier', tre))} | {fmt(tm('fresh_auroc', tre))} | "
              f"{fmt(tm('accuracy', ref))} | {fmt(tm('format_ok', ref), 2)} | {fmt(tm('mean_tokens', ref), 0)} | "
              f"{fmt(tm('answer_kl', tre))} | {fmt(tm('pg_reward', tre))} | {fmt(s_step, 0)} | "
              f"{fmt(tm('gen_s', ref), 0)} / {fmt(tm('ref_s', ref), 0)} | {fmt(peak, 1)} | {fmt(dev_peak, 1)} | {hours:.1f} |")

print("### Configurations\n")
print("| run | host | gpuq id | arm | lr | W (answer KL) | seed | LoRA r | layers | q x rollouts/step | steps | status |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(hp))
print("\n### Dev and test metrics\n")
print("Late window = checkpoints in the second half of the run (steps 300-600; 150-300 for the 32 q x 300 runs).")
print("Last third = steps 400-600 (200-300). Δ vs B2 = paired bootstrap over the 500 dev questions of the run's")
print("late-window per-question Brier minus Prune B2 exact s202's (steps 300-600), 95% interval.\n")
print("| run | host | dev Brier late | dev Brier last third | AUROC late | ECE late | acc late | format late | "
      "Brier last ckpt | best ckpt | test Brier final | Δ Brier vs B2 (Prune) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(ev))
print("\n### Training metrics (second half of the run)\n")
print("Train Brier/AUROC: the confidence's expected Brier and AUROC on the step's fresh rollouts. acc, format, tokens:")
print("the rollouts. s/step: median training compute per step (rollouts + reference + update, no evals). Wall h:")
print("gpuq wall-clock including dev evals (and preempted attempts).\n")
print("| run | host | train Brier | train AUROC | rollout acc | format | tokens | answer KL | pg reward | s/step | "
      "gen / ref s | trainer peak GB | device peak GB | wall h |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(tr))
