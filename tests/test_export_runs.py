import gzip, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import export_runs as er  # noqa: E402


def _write_jsonl_gz(path, rows, cut=False):
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    blob = gzip.compress(data)
    with open(path, "wb") as f:
        f.write(blob[: len(blob) // 2] if cut else blob)


def _read_gz(path):
    return [json.loads(l) for l in gzip.open(path, "rt")]


def test_slim_replaces_completions_with_answer_and_conf():
    text = "<think>x</think><answer> Paris </answer><analysis>a</analysis><confidence>0.7</confidence>"
    rec = {"id": "q1", "outputs": [text, "no tags"], "correct": [1.0, 0.0], "prompt_ids": [1] * 10,
           "problem": "Q" * 1000, "policy": {"seed": 3, "notes": "z" * 400}}
    dropped = set()
    out, changed = er.slim(rec, dropped)
    assert changed
    assert out["answers"] == ["Paris", None] and out["confs"] == [0.7, None]
    assert out["correct"] == [1.0, 0.0] and out["id"] == "q1"
    assert "prompt_ids" not in out and "problem" not in out and "outputs" not in out
    assert out["policy"]["seed"] == 3 and "notes" not in out["policy"]
    assert {"outputs", "prompt_ids", "problem", "notes"} <= dropped


def test_records_without_text_pass_through(tmp_path):
    src = tmp_path / "q_x.jsonl"
    rows = [{"step": i, "qid": f"a#{i}", "p": [0.1] * 11, "y": 1.0} for i in range(3)]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    kind, written, info = er.process_jsonl(str(src), str(tmp_path / "out" / "q_x"), str(tmp_path))
    assert kind == "records" and written.endswith("q_x.jsonl") and info["rows"] == 3
    assert [json.loads(l) for l in open(written)] == rows


def test_truncated_gzip_keeps_complete_rows(tmp_path):
    src = tmp_path / "dev.jsonl.gz"
    rows = [{"id": str(i), "outputs": ["<answer>a</answer><confidence>0.5</confidence>" + "w" * 50]}
            for i in range(2000)]
    _write_jsonl_gz(src, rows, cut=True)
    kind, written, info = er.process_jsonl(str(src), str(tmp_path / "out" / "dev"), str(tmp_path))
    assert kind == "slim" and info["partial_source"] and 0 < info["rows"] < 2000
    got = _read_gz(written)
    assert got[0]["confs"] == [0.5] and got[0]["answers"] == ["a"]


def test_redact():
    s = 'HF_TOKEN=hf_' + "a" * 34 + ' api_key: "abcdefgh12345" ok'
    r = er.redact(s)
    assert "hf_aaaa" not in r and "abcdefgh12345" not in r and r.endswith("ok")


def test_export_run_tiers_and_missing(tmp_path):
    run = tmp_path / "src" / "run-1"
    (run / "prereg_eval").mkdir(parents=True)
    (run / "checkpoints" / "step50").mkdir(parents=True)
    (run / "checkpoints" / "step50" / "adapter_model.safetensors").write_bytes(b"\0" * 10)
    (run / "logs").mkdir()
    (run / "logs" / "stderr.log").write_text("boom\n")
    (run / "telemetry").mkdir()
    (run / "telemetry" / "gpu.jsonl").write_text('{"u": 1}\n')
    (run / "telemetry" / "summary.json").write_text('{"gpu_hours": 1}')
    (run / "manifest.json").write_text('{"state": "completed"}')
    (run / "prereg_eval" / "dev_step50.json").write_text('{"brier": 0.2, "auroc": 0.8}')
    _write_jsonl_gz(run / "prereg_eval" / "dev_step50.jsonl.gz",
                    [{"id": "a", "outputs": ["<answer>x</answer><confidence>0.9</confidence>"], "correct": [1.0]}])
    (run / "train_x.jsonl").write_text('{"event": "step", "step": 1, "loss": 0.5}\n')
    dst = tmp_path / "runs" / "exp" / "run-1"
    report, n_missing = er.export_run(str(run), str(dst), raw_budget=5e6, tmpdir=str(tmp_path))
    files = {os.path.relpath(os.path.join(r, f), dst) for r, _, fs in os.walk(dst) for f in fs}
    assert {"manifest.json", "logs/stderr.log", "telemetry/summary.json", "prereg_eval/dev_step50.json",
            "train_x.jsonl", "prereg_eval/dev_step50.slim.jsonl.gz", "prereg_eval/dev_step50.jsonl.gz",
            "MISSING.txt"} <= files
    assert "telemetry/gpu.jsonl" not in files and not any("checkpoints" in f for f in files)
    assert n_missing == 1 and "checkpoints/" in (dst / "MISSING.txt").read_text()
    # over budget: raw completions go to MISSING, slim stays
    report, n_missing = er.export_run(str(run), str(dst), raw_budget=0, tmpdir=str(tmp_path))
    assert not report["tier3"] and n_missing == 2 and (dst / "prereg_eval" / "dev_step50.slim.jsonl.gz").exists()
