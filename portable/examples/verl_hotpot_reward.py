"""verl custom reward for the HotpotQA smoke: exact match of the last <answer> (RLCR's normalize_answer).
Returns {"score": y, "acc": y}; verl_digit_confidence reads "acc" as the correctness y of the confidence reward."""
import re


def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    found = re.findall(r"<answer>(.*?)</answer>", solution_str, re.S)
    y = float(bool(found) and normalize(found[-1]) == normalize(ground_truth))
    return {"score": y, "acc": y}
