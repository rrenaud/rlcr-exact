#!/usr/bin/env python3
"""Export finished gpuq runs into the repo's runs/ tree so cloud sessions can analyze them without the GPU box.

For each terminal run (completed / failed / cancelled after starting) in this host's gpuq run directory
(/data/gpuq-runs/rrenaud on Prune, ~/gpuq-runs on Beast) whose working directory is an rlcr checkout, writes runs/<experiment>/<run-id>/ with:

  Tier 1 (always): manifest.json, outcome.json, preempt.json, telemetry/summary.json, log tails, small json/text
    files (eval metrics, configs), and every jsonl record file that has no completion text in it (train records,
    q records, scored records, eval tables), gzipped when large.
  Tier 2 (always): <file>.slim.jsonl.gz for every jsonl file that does carry completion text or token ids: the same
    records with prompts, token ids and logprobs dropped and each completion replaced by its parsed last <answer>
    (answers / <key>_answer) and <confidence> (confs / <key>_conf) plus its length in characters.
  Tier 3: the raw completion files themselves (gzipped) when they total under --raw-budget-mb (default 5) for the
    run; otherwise their source paths go in MISSING.txt.

Never exported: checkpoints, adapters, optimizer state, ref_topk arrays, binary/npy/parquet/zst files, per-second GPU
telemetry. Their paths (minus checkpoint trees) also go in MISSING.txt. Text is passed through a secret redactor.

Idempotent: runs/<exp>/<run>/EXPORT.json records what was exported; a run is redone only when its manifest's
state / ended_at / requeues change or EXPORTER_VERSION bumps. Also regenerates runs/catalog.csv and appends new runs
to runs/INDEX.md. Several hosts export into the same runs/: the catalog is rebuilt from every exported run folder
(its manifest.json), not only from the runs this host can see, so one host's sync never drops another's rows. Stdlib only (runs under /usr/bin/python3 from a systemd timer).
"""
import argparse, csv, glob, gzip, io, json, os, re, shutil, sys

EXPORTER_VERSION = 1
HOME = "/home/rrenaud"
# gpuq run dirs: Prune keeps them on /data, Beast under the home dir (never ~/prune-data, a copy of Prune's)
SRC = next((d for d in ("/data/gpuq-runs/rrenaud", f"{HOME}/gpuq-runs") if os.path.isdir(d)), "/data/gpuq-runs/rrenaud")
# A run is in scope when its gpuq cwd starts with one of these (the rlcr repo, its worktrees and sibling checkouts).
SCOPE = (f"{HOME}/rlcr-", f"{HOME}/projects/prime-rl-rlcr")
TERMINAL = {"completed", "failed", "cancelled"}

SKIP_DIRS = {"checkpoints", "adapters", "broadcasts", ".git", "__pycache__", "wandb"}
SKIP_DIR_RE = re.compile(r"^(adapter_\d+|ref_topk.*|step\d+|.*hf_cache.*)$")
BINARY_EXT = (".safetensors", ".pt", ".bin", ".pth", ".npy", ".npz", ".pkl", ".parquet", ".arrow", ".zst",
              ".int32", ".int16", ".int64", ".float16", ".float32", ".bfloat16", ".gguf", ".onnx", ".tar", ".zip")
TEXT_EXT = (".json", ".txt", ".log", ".toml", ".yaml", ".yml", ".csv", ".tsv", ".md", ".sh", ".py", ".cfg", ".ini")
SMALL_TEXT = 256 << 10      # text files up to this are copied whole; larger logs keep their tail
TAIL_LINES = 300
GZ_OVER = 256 << 10         # record files over this are gzipped
MAX_OUT = 40 << 20          # a single exported file over this (compressed) goes to MISSING instead

# Completion-carrying keys: dropped from tier 2 records (parsed answer/conf kept instead).
DROP_KEYS = {"prompt_ids", "completion_ids", "sampled_logprobs", "logprobs", "top_logprobs", "token_ids",
             "problem", "prompt", "messages", "input_ids"}
TEXT_LIST_KEYS = {"outputs", "completions", "responses", "texts", "generations"}
LONG_STR = 300
LONG_LIST = 512

SECRET_RES = [
    re.compile(r"hf_[A-Za-z0-9]{30,}"),
    re.compile(r"sk-(?:ant-)?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{30,}"),
    re.compile(r"tml-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|wandb_api_key|hf_token)"
               r"[\"']?\s*[:=]\s*[\"']?)([^\s\"',}]{8,})"),
]


def redact(s):
    for i, rx in enumerate(SECRET_RES):
        s = rx.sub((lambda m: m.group(1) + "[REDACTED]") if i == len(SECRET_RES) - 1 else "[REDACTED]", s)
    return s


def confidence(text):
    """Last <confidence> in [0, 1] (as scripts/prereg_analysis.confidence), else None."""
    found = re.findall(r"<confidence>(.*?)</confidence>", text, re.S)
    try:
        c = float(found[-1].strip())
    except (IndexError, ValueError):
        return None
    return c if 0 <= c <= 1 else None


def last_answer(text):
    found = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    return found[-1].strip()[:200] if found else None


# ---------------------------------------------------------------- record slimming

def slim(rec, dropped):
    """Return (slim record, changed). Long text becomes parsed answer/conf; token-level arrays are dropped."""
    out, changed = {}, False
    for k, v in rec.items():
        if k in DROP_KEYS:
            dropped.add(k); changed = True
            continue
        if k in TEXT_LIST_KEYS and isinstance(v, list) and v and all(isinstance(t, str) for t in v):
            out["answers"] = [last_answer(t) for t in v]
            out["confs"] = [confidence(t) for t in v]
            out["n_chars"] = [len(t) for t in v]
            dropped.add(k); changed = True
            continue
        if isinstance(v, str) and len(v) > LONG_STR:
            out[f"{k}_answer"], out[f"{k}_conf"], out[f"{k}_chars"] = last_answer(v), confidence(v), len(v)
            dropped.add(k); changed = True
            continue
        if isinstance(v, list) and len(v) > LONG_LIST:
            dropped.add(k); changed = True
            continue
        if isinstance(v, dict):
            sub, ch = slim(v, dropped)
            out[k] = sub; changed |= ch
            continue
        out[k] = v
    return out, changed


def open_text(path):
    return gzip.open(path, "rt", errors="replace") if path.endswith(".gz") else open(path, errors="replace")


def process_jsonl(src, dst_noext, tmpdir):
    """Stream a jsonl(.gz) file. Returns (kind, written_path, info) where kind is 'records' (tier 1, no text dropped)
    or 'slim' (tier 2; raw is a tier 3 candidate) or 'bad'."""
    tmp = os.path.join(tmpdir, "slim.jsonl.gz")
    dropped, any_changed, n = set(), False, 0
    truncated = False

    def lines(f):
        nonlocal truncated
        try:
            yield from f
        except EOFError:  # gzip cut off by a kill/preempt: keep the complete rows before the cut
            truncated = True

    bad_lines = 0
    with open_text(src) as f, gzip.open(tmp, "wt", compresslevel=6) as g:
        for line in lines(f):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1  # one is a half-written last row from a killed writer; more means not jsonl
                if bad_lines > 1:
                    return "bad", None, {"reason": "not jsonl"}
                continue
            if isinstance(rec, dict):
                rec, ch = slim(rec, dropped)
                any_changed |= ch
            g.write(redact(json.dumps(rec, separators=(",", ":"))) + "\n")
            n += 1
    info = {"rows": n, "dropped": sorted(dropped)}
    if truncated or bad_lines:
        info["partial_source"] = True  # source was cut off mid-write; complete rows only
    if any_changed:
        dst = dst_noext + ".slim.jsonl.gz"
    else:
        # unchanged records: keep them under their own name; plain if small, gzipped otherwise
        raw_size = os.path.getsize(src)
        if src.endswith(".gz") or raw_size > GZ_OVER:
            dst = dst_noext + ".jsonl.gz"
        else:
            dst = dst_noext + ".jsonl"
            with gzip.open(tmp, "rt") as a, open(tmp + ".plain", "w") as b:
                shutil.copyfileobj(a, b)
            os.replace(tmp + ".plain", tmp)
    if os.path.getsize(tmp) > MAX_OUT:
        os.remove(tmp)
        return "toobig", None, info
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(tmp, dst)
    return ("slim" if any_changed else "records"), dst, info


def strip_jsonl_ext(rel):
    for ext in (".jsonl.gz", ".jsonl", ".json.gz"):
        if rel.endswith(ext):
            return rel[: -len(ext)]
    return rel


def tail(path, n=TAIL_LINES):
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - (n * 400)))
        data = f.read().decode("utf-8", "replace")
    lines = data.splitlines()[-n:]
    return "\n".join(lines) + "\n"


def write_text(dst, s):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as f:
        f.write(redact(s))


def gz_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if src.endswith(".gz"):
        shutil.copyfile(src, dst)
    else:
        with open(src, "rb") as a, gzip.open(dst, "wb", compresslevel=6) as b:
            shutil.copyfileobj(a, b)


# ---------------------------------------------------------------- one run

def walk(run_dir):
    """(relpath, abspath) of every file worth considering; skipped trees are reported separately."""
    files, skipped = [], []
    for root, dirs, names in os.walk(run_dir, followlinks=True):
        keep = []
        for d in dirs:
            if d in SKIP_DIRS or SKIP_DIR_RE.match(d):
                skipped.append(os.path.relpath(os.path.join(root, d), run_dir) + "/")
            else:
                keep.append(d)
        dirs[:] = sorted(keep)
        for nm in sorted(names):
            p = os.path.join(root, nm)
            if os.path.isfile(p):
                files.append((os.path.relpath(p, run_dir), p))
    return files, skipped


def export_run(run_dir, dst, raw_budget, tmpdir):
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    files, skipped = walk(run_dir)
    missing = [f"{os.path.join(run_dir, s)}  (not exported: weights/caches)" for s in skipped]
    report = {"tier1": [], "tier2": [], "tier3": []}
    raw_candidates = []
    for rel, src in files:
        size = os.path.getsize(src)
        base = os.path.basename(rel)
        out = os.path.join(dst, rel)
        if rel == "telemetry/gpu.jsonl" or rel.startswith("telemetry/") and base != "summary.json":
            continue  # per-second GPU samples; summary.json carries the totals
        if rel.endswith(BINARY_EXT) or ".jsonl.zst" in rel:
            missing.append(f"{src}  ({size / 1e6:.1f} MB, binary)")
            continue
        if ".topk" in base:
            missing.append(f"{src}  ({size / 1e6:.1f} MB, top-K logprob cache)")
            continue
        if re.search(r"\.jsonl(\.gz)?$", rel):
            try:
                kind, written, info = process_jsonl(src, os.path.join(dst, strip_jsonl_ext(rel)), tmpdir)
            except (OSError, EOFError, UnicodeDecodeError) as e:
                kind, written, info = "unreadable", None, {"error": f"{type(e).__name__}: {e}"}
            if kind == "records":
                report["tier1"].append(os.path.relpath(written, dst))
            elif kind == "slim":
                report["tier2"].append({"file": os.path.relpath(written, dst), "source": rel, **info})
                raw_candidates.append((rel, src, size))
            else:
                missing.append(f"{src}  ({size / 1e6:.1f} MB, {kind}: {info})")
            continue
        if rel in ("logs/stdout.log", "logs/stderr.log") or (base.endswith((".log", ".txt")) and size > SMALL_TEXT):
            if size > SMALL_TEXT:
                write_text(out + ".tail", tail(src))
                report["tier1"].append(rel + ".tail")
                missing.append(f"{src}  ({size / 1e6:.1f} MB, only last {TAIL_LINES} lines exported)")
            else:
                write_text(out, open(src, errors="replace").read())
                report["tier1"].append(rel)
            continue
        if size <= (1 << 20) and (base.endswith(TEXT_EXT) or "." not in base):
            try:
                s = open(src, encoding="utf-8").read()
            except UnicodeDecodeError:
                missing.append(f"{src}  ({size / 1e6:.2f} MB, binary)")
                continue
            write_text(out, s)
            report["tier1"].append(rel)
            continue
        missing.append(f"{src}  ({size / 1e6:.1f} MB)")
    # Tier 3: raw completions, all-or-nothing per run against the budget (estimated on gz size).
    est = sum(size if rel.endswith(".gz") else size // 4 for rel, _, size in raw_candidates)
    if raw_candidates and est <= raw_budget:
        for rel, src, _ in raw_candidates:
            gdst = os.path.join(dst, rel if rel.endswith(".gz") else rel + ".gz")
            gz_copy(src, gdst)
            report["tier3"].append(os.path.relpath(gdst, dst))
    else:
        for rel, src, size in raw_candidates:
            missing.append(f"{src}  ({size / 1e6:.1f} MB, raw completions; parsed in {strip_jsonl_ext(rel)}.slim.jsonl.gz)")
    if missing:
        write_text(os.path.join(dst, "MISSING.txt"),
                   "# Files left on the GPU box (Prune). Paths are as gpuq wrote them.\n" + "\n".join(missing) + "\n")
    return report, len(missing)


# ---------------------------------------------------------------- catalog / index

def headline(dst):
    """Last dev checkpoint metrics from prereg_eval/dev_step*.json, if any."""
    best = None
    for p in glob.glob(os.path.join(dst, "**", "prereg_eval", "dev_step*.json"), recursive=True):
        m = re.search(r"dev_step(\d+)\.json$", p)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), p)
    if not best:
        return {}
    try:
        d = json.load(open(best[1]))
    except Exception:
        return {}
    return {"dev_step": best[0], "dev_brier": d.get("brier"), "dev_auroc": d.get("auroc"),
            "dev_acc": d.get("accuracy", d.get("em"))}


def train_args(dst):
    for p in sorted(glob.glob(os.path.join(dst, "**", "train_*.jsonl*"), recursive=True)):
        try:
            with open_text(p) as f:
                for _, line in zip(range(5), f):
                    r = json.loads(line)
                    if isinstance(r, dict) and isinstance(r.get("args"), dict):
                        return r["args"]
        except Exception:
            continue
    return None


def status(man, dst):
    try:
        oc = json.load(open(os.path.join(dst, "outcome.json")))
    except Exception:
        oc = {}
    if oc.get("preempted"):
        return "preempted"
    return {"completed": "ok"}.get(man["state"], man["state"])


CAT_COLS = ["experiment", "run_id", "host", "status", "exit_code", "submitted_at", "started_at", "ended_at", "hours",
            "git_rev", "cwd", "description", "command", "dev_step", "dev_brier", "dev_auroc", "dev_acc",
            "n_missing", "args"]


def hours(man):
    from datetime import datetime
    try:
        a, b = (datetime.fromisoformat(man[k]) for k in ("started_at", "ended_at"))
        return round((b - a).total_seconds() / 3600, 3)
    except Exception:
        return None


def catalog_row(man, dst, n_missing):
    h = headline(dst)
    a = train_args(dst)
    return {"experiment": man["experiment_id"], "run_id": man["run_id"], "host": man.get("host"),
            "status": status(man, dst),
            "exit_code": man.get("exit_code"), "submitted_at": man.get("submitted_at"),
            "started_at": man.get("started_at"), "ended_at": man.get("ended_at"), "hours": hours(man),
            "git_rev": ((man.get("provenance") or {}).get("git_revision_at_start") or "")[:10],
            "cwd": (man.get("cwd") or "").replace(HOME + "/", "~/"), "description": man.get("description"),
            "command": " ".join(man.get("command") or []), **h, "n_missing": n_missing,
            "args": json.dumps(a, separators=(",", ":"), sort_keys=True) if a else ""}


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def index_line(row):
    date = (row["ended_at"] or row["submitted_at"] or "")[:10]
    met = (f"step{row['dev_step']} {fmt(row['dev_brier'])} / {fmt(row['dev_auroc'])}"
           if row.get("dev_step") is not None else "—")
    desc = (row["description"] or "").replace("|", "/")
    if row.get("host") and row["host"] != "prune":
        desc = f"[{row['host']}] {desc}"
    return f"| {date} | {row['experiment']} | {row['run_id']} | {desc} | {row['status']} | {met} |"


# ---------------------------------------------------------------- main

def in_scope(man):
    return (man.get("cwd") or "").startswith(SCOPE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="repo checkout to write runs/ into (default: this script's repo)")
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--experiment", action="append", help="only these experiments (repeatable)")
    ap.add_argument("--limit", type=int, help="export at most N runs this call (smoke tests)")
    ap.add_argument("--raw-budget-mb", type=float, default=5.0)
    ap.add_argument("--force", action="store_true", help="re-export even when EXPORT.json is current")
    ap.add_argument("--summary", help="write a JSON list of newly exported runs here (for the commit message)")
    a = ap.parse_args()

    runs_root = os.path.join(a.root, "runs")
    tmpdir = os.path.join(runs_root, ".export_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    new, rows = [], []
    for mpath in sorted(glob.glob(os.path.join(a.src, "*", "run-*", "manifest.json"))):
        try:
            man = json.load(open(mpath))
        except Exception as e:
            print(f"skip unreadable {mpath}: {e}", file=sys.stderr)
            continue
        if not in_scope(man) or (a.experiment and man["experiment_id"] not in a.experiment):
            continue
        if man.get("state") not in TERMINAL or not man.get("started_at"):
            continue  # still queued/running, or cancelled before it started
        dst = os.path.join(runs_root, man["experiment_id"], man["run_id"])
        stamp = {"exporter_version": EXPORTER_VERSION, "state": man.get("state"), "ended_at": man.get("ended_at"),
                 "requeues": man.get("requeues")}
        marker = os.path.join(dst, "EXPORT.json")
        try:
            old = json.load(open(marker))
        except Exception:
            old = None
        if old and not a.force and all(old.get(k) == v for k, v in stamp.items()):
            rows.append(catalog_row(man, dst, old.get("n_missing", 0)))
            continue
        if a.limit is not None and len(new) >= a.limit:
            continue
        report, n_missing = export_run(os.path.dirname(mpath), dst, a.raw_budget_mb * 1e6, tmpdir)
        with open(marker, "w") as f:
            json.dump({**stamp, "n_missing": n_missing, **report}, f, indent=1)
        row = catalog_row(man, dst, n_missing)
        rows.append(row)
        new.append(row)
        print(f"exported {man['experiment_id']}/{man['run_id']} {row['status']} "
              f"t1={len(report['tier1'])} t2={len(report['tier2'])} t3={len(report['tier3'])} missing={n_missing}",
              flush=True)
    shutil.rmtree(tmpdir, ignore_errors=True)
    # runs exported earlier, by this host or another one, that this host's run dir doesn't hold
    seen = {r["run_id"] for r in rows}
    for marker in sorted(glob.glob(os.path.join(runs_root, "*", "run-*", "EXPORT.json"))):
        dst = os.path.dirname(marker)
        if os.path.basename(dst) in seen:
            continue
        try:
            man = json.load(open(os.path.join(dst, "manifest.json")))
            n_missing = json.load(open(marker)).get("n_missing", 0)
        except Exception as e:
            print(f"catalog: skip {dst}: {e}", file=sys.stderr)
            continue
        rows.append(catalog_row(man, dst, n_missing))

    # catalog.csv: every exported run, regenerated each call
    rows.sort(key=lambda r: (r["experiment"], r["run_id"]))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CAT_COLS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    with open(os.path.join(runs_root, "catalog.csv"), "w") as f:
        f.write(redact(buf.getvalue()))

    # INDEX.md: append runs not yet listed (hand-written lines are kept as they are)
    idx = os.path.join(runs_root, "INDEX.md")
    text = open(idx).read() if os.path.exists(idx) else (
        "# Run index (one line per finished gpuq run; written by scripts/export_runs.py)\n\n"
        "| date | experiment | run-id | what | status | dev Brier / AUROC |\n|---|---|---|---|---|---|\n")
    add = [index_line(r) for r in sorted(rows, key=lambda r: (r["ended_at"] or "", r["run_id"]))
           if r["run_id"] not in text]
    if add:
        with open(idx, "w") as f:
            f.write(text.rstrip("\n") + "\n" + "\n".join(add) + "\n")
    if a.summary:
        with open(a.summary, "w") as f:
            json.dump(new, f)
    print(f"{len(new)} newly exported, {len(rows)} in catalog")


if __name__ == "__main__":
    main()
