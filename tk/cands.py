"""rlcr11 confidence candidates for Inkling-2 (h200k tokenizer), in the model's own unspaced spelling:
`>` | `0` `.` `7` `<` `/` `confidence` `>` <|end_message|> <|content_model_end_sampling|>, and `1` `.` `0` ... for 1.0.
The prefix ends at the `>` that closes the last `<confidence>` tag. Off the list (two decimals such as `0` `.` `95`,
spaces, a junk stop) earns 0, as in rlcr11. Head positions shared by candidates: the first token (0 / 1) and, on the
0-branch, the digit; everything after is per-candidate."""
import re

END_MSG, END_SAMPLING = 200010, 200006


def candidates(tok):
    enc = lambda s: tok.encode(s)
    one = lambda s: (lambda ids: (ids[0] if len(ids) == 1 else (_ for _ in ()).throw(ValueError((s, ids)))))(enc(s))
    tail = [one("<"), one("/"), one("confidence"), one(">"), END_MSG, END_SAMPLING]
    texts = [f"0.{d}" for d in range(10)] + ["1.0"]
    seqs = [[one(t[0]), one("."), one(t[2])] + tail for t in texts]
    return texts, [float(t) for t in texts], seqs


def confidence_cut(tok, tokens):
    """Index just past the `>` closing the last `<confidence>` opening tag in a token list, or None."""
    conf, gt = tok.encode("confidence"), tok.encode(">")
    assert len(conf) == 1 and len(gt) == 1
    for i in range(len(tokens) - 2, 0, -1):
        if tokens[i] == conf[0] and tokens[i + 1] == gt[0] and tok.decode([tokens[i - 1]]).strip() == "<":
            return i + 2
    return None


FORMAT = re.compile(r"\s*(<think>.*?</think>\s*)?<answer>.*?</answer>\s*<analysis>.*?</analysis>\s*<confidence>(.*?)</confidence>\s*\Z", re.S)
