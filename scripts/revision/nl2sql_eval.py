"""
Generic zero-shot NL2SQL EA evaluation over registry systems (scripts/revision/systems.py).

Backends (same schema serialisation, prompt, post-processing, execution, comparison — taken
from spider|bird/phase3_gpt/02_evaluate.py):
  gpt  : gpt-5.4-nano via OpenRouter (C21 / E4)             → results/revision/C21/{ds}[_{lang}]/
  qwen : Qwen2.5-Coder-7B-Instruct 4-bit NF4, local GPU (G6) → results/revision/G6/{ds}_{lang}/
  qwen-other : any HF causal LM given by --model (G7)       → results/revision/G7/{tag}/{ds}_{lang}/

Robustness: one JSONL line per finished item (resume by key); gpt backend skips transient
failures and stops on fatal ones; --limit for pilots.

  python scripts/revision/nl2sql_eval.py --backend gpt  --dataset spider --lang es --systems all
  python scripts/revision/nl2sql_eval.py --backend qwen --dataset spider --lang tr --systems all
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def out_dir(backend: str, ds: str, lang: str, model_tag: str) -> Path:
    if backend == "gpt":
        return ROOT / "results/revision/C21" / (ds if lang == "vi" else f"{ds}_{lang}")
    if backend == "qwen":
        return ROOT / "results/revision/G6" / f"{ds}_{lang}"
    return ROOT / "results/revision/G7" / model_tag / f"{ds}_{lang}"


def model_input(ev, ds: str, r: dict) -> str:
    return ev._format_input_with_evidence(r["tgt_q"], r["tgt_e"]) if ds == "bird" else r["tgt_q"]


def exec_one(ev, ds, r, raw, db_dir, name):
    db_path = db_dir / r["db_id"] / f"{r['db_id']}.sqlite"
    if ds == "spider":
        x = ev._exec_item({"sql_pred_raw": raw, "gold_sql": r["gold"], "db_path": db_path,
                           "id": r["id"], "round_label": name})
    else:
        x = ev._exec_item({"sql_pred_raw": raw, "sql_gold": r["gold"], "db_path": db_path,
                           "id": r["id"], "round": name})
        x["exec_error"] = not (x["pred_ok"] and x["gold_ok"])
    return {"key": r["key"], "id": r["id"], "system": name, "ea": int(bool(x["ea"])),
            "exec_error": bool(x.get("exec_error")), "sql_pred": x["sql_pred"], "raw": raw}


def done_keys(path: Path) -> set[str]:
    s = set()
    if path.exists():
        for l in open(path, encoding="utf-8"):
            try:
                s.add(json.loads(l)["key"])
            except Exception:
                pass
    return s


def run_gpt(ev, ds, name, rows, schemas, db_dir, path, workers):
    from utils.gpt_client import LLMCallError, LLMFatalError, responses_completion
    os.environ["LLM_RUN_TAG"] = f"EA-gpt-{ds}-{path.parent.name}-{name}"
    fatal = threading.Event()
    lock = threading.Lock()
    n_ok = n_skip = 0

    def work(r):
        if fatal.is_set():
            return None
        msgs = ev._nl2sql_messages(model_input(ev, ds, r), ev._compact_ddl(schemas, r["db_id"]))
        try:
            raw = responses_completion(msgs[0]["content"], msgs[1]["content"])
        except LLMCallError:
            return "skip"
        return exec_one(ev, ds, r, raw, db_dir, name)

    with ThreadPoolExecutor(max_workers=workers) as pool, open(path, "a", encoding="utf-8") as fo:
        for f in as_completed([pool.submit(work, r) for r in rows]):
            try:
                res = f.result()
            except LLMFatalError as e:
                fatal.set()
                print(f"[FATAL] {e}", file=sys.stderr)
                continue
            except Exception as e:
                n_skip += 1
                print(f"[warn] {type(e).__name__}: {e}", file=sys.stderr)
                continue
            if res is None:
                continue
            if res == "skip":
                n_skip += 1
                continue
            with lock:
                fo.write(json.dumps(res, ensure_ascii=False) + "\n")
                fo.flush()
            n_ok += 1
    if fatal.is_set():
        sys.exit(2)
    return n_ok, n_skip


def run_local(ev, ds, name, rows, schemas, db_dir, path, model_id, batch_size, sql_workers):
    global _MODEL
    if _MODEL.get("id") != model_id:
        tok, mdl = ev._load_qwen(model_id)
        _MODEL = {"id": model_id, "tok": tok, "mdl": mdl}
    tok, mdl = _MODEL["tok"], _MODEL["mdl"]
    n_ok = 0
    with open(path, "a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=sql_workers) as pool:
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            qs = [(model_input(ev, ds, r), ev._compact_ddl(schemas, r["db_id"])) for r in batch]
            try:
                raws = ev._generate_sql_batch(tok, mdl, qs)
            except Exception as e:  # e.g. OOM on a long batch → fall back to one by one
                print(f"[warn] batch failed ({type(e).__name__}); retrying singly", file=sys.stderr)
                raws = []
                for q in qs:
                    try:
                        raws.append(ev._generate_sql_batch(tok, mdl, [q])[0])
                    except Exception:
                        raws.append("")
            for res in pool.map(lambda t: exec_one(ev, ds, t[0], t[1], db_dir, name), zip(batch, raws)):
                fo.write(json.dumps(res, ensure_ascii=False) + "\n")
                n_ok += 1
            fo.flush()
    return n_ok, 0


_MODEL: dict = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["gpt", "qwen", "qwen-other"], required=True)
    ap.add_argument("--dataset", choices=["spider", "bird"], required=True)
    ap.add_argument("--lang", choices=["vi", "es", "tr"], default="vi")
    ap.add_argument("--systems", nargs="+", default=["all"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--model-tag", default="other")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()

    ev = _load_module(ROOT / f"scripts/{a.dataset}/phase3_gpt/02_evaluate.py", f"ev_{a.dataset}")
    schemas = ev._load_schemas(ev.TABLES_JSON)
    db_dir = ev._find_db_dir()
    names = S.list_systems(a.dataset, a.lang) if a.systems == ["all"] else a.systems
    od = out_dir(a.backend, a.dataset, a.lang, a.model_tag)
    od.mkdir(parents=True, exist_ok=True)
    for name in names:
        rows = S.load_system(a.dataset, a.lang, name)
        if a.limit:
            rows = rows[: a.limit]
        path = od / f"{name}.jsonl"
        done = done_keys(path)
        todo = [r for r in rows if r["key"] not in done]
        print(f"[{a.backend}:{a.dataset}/{a.lang}/{name}] {len(rows)} rows, {len(done)} done, {len(todo)} to run")
        if not todo:
            continue
        if a.backend == "gpt":
            ok, skip = run_gpt(ev, a.dataset, name, todo, schemas, db_dir, path, a.workers)
        else:
            mid = a.model if a.backend == "qwen-other" else "Qwen/Qwen2.5-Coder-7B-Instruct"
            ok, skip = run_local(ev, a.dataset, name, todo, schemas, db_dir, path, mid, a.batch_size, a.workers)
        ea = [json.loads(l)["ea"] for l in open(path, encoding="utf-8")]
        print(f"  wrote {ok}, skipped {skip}; EA={sum(ea) / max(1, len(ea)):.4f} (n={len(ea)})")


if __name__ == "__main__":
    main()
