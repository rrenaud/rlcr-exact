"""The rarefact task (~/rare-facts-ds): short Wikidata questions, Qwen3-8B with thinking disabled.

RLCR's tabc format without the <think> block: Qwen3's chat template with enable_thinking=False already puts an empty
`<think>\\n\\n</think>\\n\\n` in the prompt, so the completion is `<answer>..</answer> <analysis>..</analysis>
<confidence>c</confidence>`. Correctness is the rarefact grader (rarefact.label.grade: year tolerance, aliases,
confusable names, surname/head-word credit) on the last <answer>, gated on format as RLCR gates accuracy.

format_reward / accuracy_reward have reward_fns.py's signatures, so online.Roller uses them in place of RLCR's.
Items (pool rows enriched with the relation lexicon) come from $RAREFACT_ITEMS (scripts/build_rarefact.py), keyed by
the question's `source` field, which holds the item id.
"""
import json, os, re, sys

RAREFACT_REPO = os.environ.get("RAREFACT_REPO", "/home/rrenaud/rare-facts-ds")
DEFAULT_ITEMS = os.path.join(os.path.dirname(__file__), "..", "..", "data", "rarefact", "items.jsonl")

SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant answers it. The assistant "
    "provides the user with the final answer, then analyzes its confidence about the answer and then provides the user "
    "with its confidence level. The final answer is enclosed between <answer> </answer> tags and is as short as possible: "
    "only the name, place, language or year asked for. The analysis about confidence and uncertainty is enclosed within "
    "<analysis> </analysis> tags: briefly point out where the answer could be wrong, without trying to fix it. The "
    "confidence level is the probability that the answer is correct, one of 0.0, 0.1, 0.2, ..., 0.9, 1.0, enclosed "
    "within <confidence> </confidence> tags. The final format that must be followed is: <answer>final answer here"
    "</answer> <analysis>analysis about confidence and uncertainty here</analysis> <confidence>confidence level here"
    "</confidence>")

FORMAT = r"\s*<answer>.*?</answer>\s*<analysis>.*?</analysis>\s*<confidence>(.*?)</confidence>\s*\Z"

_items = None


def items():
    global _items
    if _items is None:
        _items = {}
        for line in open(os.environ.get("RAREFACT_ITEMS", DEFAULT_ITEMS)):
            it = json.loads(line)
            _items[it["id"]] = it
    return _items


def _grade():
    if RAREFACT_REPO not in sys.path:
        sys.path.insert(0, RAREFACT_REPO)
    from rarefact.label.grade import grade
    return grade


def format_ok(text):
    m = re.match(FORMAT, text, re.DOTALL)
    if not m:
        return 0.0
    try:
        c = float(m.group(1))
    except ValueError:
        return 0.0
    return 1.0 if 0 <= c <= 1 else 0.0


def last_answer(text):
    found = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return found[-1].strip() if found else ""


def correct(text, item_id):
    """Rarefact grade of the last <answer>, format not checked."""
    return float(_grade()(last_answer(text), items()[item_id])[0])


def format_reward(format_pattern, completions, **kw):
    return [format_ok(c[0]["content"]) for c in completions]


def accuracy_reward(format_pattern, completions, answer, source=None, **kw):
    return [correct(c[0]["content"], s) if format_ok(c[0]["content"]) else 0.0
            for c, s in zip(completions, source)]
