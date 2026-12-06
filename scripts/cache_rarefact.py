"""Base-policy rollouts of Qwen3-8B on the rarefact question files (scripts/build_rarefact.py), graded by the rarefact
grader, in the rollout format train_frozen.py reads (online.Roller's dicts, one line per question).

  greedy (--k 0): one greedy completion per question: the cached dev / test rollouts (gen_dev's base reference)
  sampled (--k K): K rollouts at --temperature: the --train rows (online runs only need a few; rollouts are fresh)

With --adapter DIR the rollouts come from that LoRA instead (the generation eval of a trained checkpoint), and
--metrics FILE writes gen_metrics against the cached base rollouts given by --base.

usage (vLLM env): cache_rarefact.py --questions data/rarefact/dev.jsonl --k 0 --out ROLLOUTS [--limit N]
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
# in-process engine: os._exit below then also ends it (a V1 EngineCore child outlives os._exit and holds the GPU)
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("RAREFACT_ITEMS", os.path.join(HERE, "..", "data", "rarefact", "items.jsonl"))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--questions", required=True)
ap.add_argument("--k", type=int, default=0, help="0 = one greedy completion")
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--max-new", type=int, default=512)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--adapter", default=None)
ap.add_argument("--base", default=None, help="cached base rollouts of the same questions (for --metrics)")
ap.add_argument("--metrics", default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()

from vllm import LLM
from vllm.lora.request import LoRARequest
from rlcr_exact.online import Roller, gen_metrics, load_questions, rollout_stats

qs = load_questions(a.questions)[: a.limit]
llm = LLM(model=a.model, gpu_memory_utilization=0.85, max_model_len=2048, seed=a.seed, enable_prefix_caching=True,
          enable_lora=bool(a.adapter), max_lora_rank=16)
roller = Roller(llm, "rarefact", k=max(a.k, 1), temperature=a.temperature, max_new=a.max_new, seed=a.seed)
lora = LoRARequest("eval", 1, a.adapter) if a.adapter else None
t = time.time()
out = roller(qs, lora, greedy=a.k == 0)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w") as f:
    for q in out:
        f.write(json.dumps(q) + "\n")
stats = rollout_stats(out) | dict(questions=len(out), seconds=round(time.time() - t, 1))
print(json.dumps(dict(event="cached", out=a.out, **stats)), flush=True)
if a.metrics:
    base = {q["id"]: q for q in map(json.loads, open(a.base))} if a.base else {q["id"]: q for q in out}
    m = gen_metrics(out, base) | dict(adapter=a.adapter, questions_file=a.questions)
    with open(a.metrics, "w") as f:
        json.dump(m, f, indent=1)
    print(json.dumps(dict(event="metrics", **m)), flush=True)
os._exit(0)  # vLLM's engine can hang on interpreter shutdown while holding the GPU
