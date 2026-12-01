"""Smoke run of DigitConfidenceGRPOTrainer on HotpotQA (RLCR's tabc_long prompt, confidence asked as one digit 0-9).

usage: trl_hotpot_smoke.py --out DIR [--model M] [--exact 1|0] [--steps-per-generation 1] [--max-steps 10]
--steps-per-generation 2 makes TRL run its old-policy pass (gradient_accumulation_steps 1 is not a multiple of 2),
so the reward reuses it; 1 exercises the trainer's own scoring pass.
"""
import argparse, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig

from trl_digit_confidence import DigitConfidenceGRPOTrainer

SYSTEM = open(os.path.join(HERE, "digit_system_prompt.txt")).read()


def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def correct(completions, answer, **kw):
    """Exact match of the last <answer> after RLCR's normalize_answer."""
    out = []
    for c, gold in zip(completions, answer):
        found = re.findall(r"<answer>(.*?)</answer>", c[0]["content"], re.S)
        out.append(float(bool(found) and normalize(found[-1]) == normalize(gold)))
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--data", default="/home/rrenaud/rlcr-exact/data/hotpot_fresh_train.jsonl")
ap.add_argument("--exact", type=int, default=1)
ap.add_argument("--steps-per-generation", type=int, default=1)
ap.add_argument("--max-steps", type=int, default=10)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--generations", type=int, default=8)
ap.add_argument("--max-len", type=int, default=768)
ap.add_argument("--cpu", action="store_true", help="dry run")
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.data)][:200]
ds = Dataset.from_list([{"prompt": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": f"\n\nPROBLEM: {r['problem']}\n\n"}],
                         "answer": r["answer"]} for r in rows])
cfg = GRPOConfig(output_dir=a.out, per_device_train_batch_size=a.batch, num_generations=a.generations, max_completion_length=a.max_len,
                 temperature=1.0, learning_rate=1e-5, max_steps=a.max_steps, steps_per_generation=a.steps_per_generation,
                 gradient_accumulation_steps=1, logging_steps=1, report_to=[], save_strategy="no", bf16=not a.cpu, use_cpu=a.cpu,
                 gradient_checkpointing=not a.cpu, scale_rewards="none", beta=0.0, log_completions=False)
trainer = DigitConfidenceGRPOTrainer(model=a.model, args=cfg, train_dataset=ds, reward_funcs=[correct],
                                     correctness_func=correct, conf_coef=1.0, exact=bool(a.exact),
                                     peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"))
trainer.train()
json.dump(trainer.state.log_history, open(os.path.join(a.out, "log_history.json"), "w"), indent=1)
