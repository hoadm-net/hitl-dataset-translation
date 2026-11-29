"""
C21 / E4 — NL2SQL evaluator outside the Qwen family: gpt-5.4-nano (via OpenRouter), zero-shot.

Reuses the exact schema serialisation, prompt, SQL post-processing, execution and result
comparison of the Qwen evaluators (spider/phase3_gpt/02_evaluate.py, bird/phase3_gpt/02_evaluate.py);
only the SQL generator changes.

Systems (dev):
  spider: en r1..r7 madlad oss human_ms_vi  es_human_A es_human_B tr_human_A tr_human_B
  bird  : en r1..r7 madlad oss
All items keyed by EN question(+evidence); gold SQL and db_id taken from extracted dev.

Robustness: one JSONL line per finished item (resume skips done keys); transient LLM failures
are skipped (retried on the next run); fatal LLM errors stop the run. Use --limit for pilots.

Usage:
  python scripts/revision/c21_nl2sql_gpt.py --dataset spider --systems r1 --limit 20
  python scripts/revision/c21_nl2sql_gpt.py --dataset spider --systems all
Output: results/revision/C21/{dataset}/{system}.jsonl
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
from utils.gpt_client import LLMCallError, LLMFatalError, responses_completion  # noqa: E402

OUT = ROOT / "results/revision/C21"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def J(p):
    return json.loads((ROOT / p).read_text())


def qkey(q: str, e: str = "") -> str:
    return (q.strip() + " || " + (e or "").strip()).lower()


# ── system definitions: list of (key, id, question_text_for_model, evidence_text_for_model) ──

def _from_translations(path: str, ds: str, q_field="question_vi", e_field="evidence_vi"):
    out = []
    for r in J(path):
        q = r.get(q_field) or ""
        e = r.get(e_field) if ds == "bird" else ""
        out.append((qkey(r["question"], r.get("evidence", "") if ds == "bird" else ""), r["id"], q, e or ""))
    return out


def systems_for(ds: str) -> dict:
    s = {}
    if ds == "spider":
        dev = J("data/spider/extracted/dev.json")
        s["en"] = lambda: [(qkey(r["question"]), r["id"], r["question"], "") for r in dev]
        for k in range(1, 8):
            s[f"r{k}"] = (lambda k=k: _from_translations(f"data/spider/gpt/dev_rounds/round_{k}/translations.json", ds))
        s["madlad"] = lambda: _from_translations("data/spider/baselines/madlad_dev.json", ds)
        s["oss"] = lambda: _from_translations("data/spider/oss/oss_dev.json", ds)
        ms_vi = "data/external/multispider/dataset/multispider/with_english_value/dev_vi.json"
        s["human_ms_vi"] = lambda: [(qkey(d["question"]), d["id"], m["question"], "")
                                    for d, m in zip(dev, J(ms_vi))]
        for lang in ["es", "tr"]:
            for v in ["A", "B"]:
                s[f"{lang}_human_{v}"] = (lambda lang=lang, v=v: [
                    (qkey(r["question"]), r["id"], r[f"question_tgt_{v}"], "")
                    for r in J(f"data/spider/multilingual/{lang}/dev.json")])
    else:
        dev = J("data/bird/extracted/dev.json")
        s["en"] = lambda: [(qkey(r["question"], r.get("evidence", "")), r["id"], r["question"],
                            r.get("evidence", "")) for r in dev]
        for k in range(1, 8):
            s[f"r{k}"] = (lambda k=k: _from_translations(f"data/bird/gpt/dev_rounds/round_{k}/translations.json", ds))
        s["madlad"] = lambda: _from_translations("data/bird/baselines/madlad_dev.json", ds)
        s["oss"] = lambda: _from_translations("data/bird/oss/oss_dev.json", ds)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["spider", "bird"], required=True)
    ap.add_argument("--systems", nargs="+", default=["all"])
    ap.add_argument("--limit", type=int, default=0, help="pilot: first N items per system")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    ds = a.dataset
    ev = _load_module(ROOT / f"scripts/{ds}/phase3_gpt/02_evaluate.py", f"ev_{ds}")
    schemas = ev._load_schemas(ev.TABLES_JSON)
    db_dir = ev._find_db_dir()
    dev = J(f"data/{ds}/extracted/dev.json")
    gold = {qkey(r["question"], r.get("evidence", "") if ds == "bird" else ""):
            (r["db_id"], r["query"] if ds == "spider" else r["SQL"]) for r in dev}

    defs = systems_for(ds)
    names = list(defs) if a.systems == ["all"] else a.systems
    (OUT / ds).mkdir(parents=True, exist_ok=True)

    for name in names:
        items = defs[name]()
        if a.limit:
            items = items[: a.limit]
        out_path = OUT / ds / f"{name}.jsonl"
        done = set()
        if out_path.exists():
            for line in open(out_path, encoding="utf-8"):
                try:
                    done.add(json.loads(line)["key"])
                except Exception:
                    pass
        todo = [it for it in items if it[0] not in done and it[0] in gold]
        print(f"[{ds}/{name}] {len(items)} items, {len(done)} done, {len(todo)} to run")
        if not todo:
            continue
        os.environ["LLM_RUN_TAG"] = f"C21-{ds}-{name}"
        lock = threading.Lock()
        stats = {"ok": 0, "skipped": 0}
        fatal = threading.Event()

        def work(it):
            if fatal.is_set():
                return None
            key, iid, q, e = it
            db_id, gold_sql = gold[key]
            schema = ev._compact_ddl(schemas, db_id)
            if ds == "bird":
                msgs = ev._nl2sql_messages(ev._format_input_with_evidence(q, e), schema)
            else:
                msgs = ev._nl2sql_messages(q, schema)
            try:
                raw = responses_completion(msgs[0]["content"], msgs[1]["content"])
            except LLMCallError:
                return "skip"
            db_path = db_dir / db_id / f"{db_id}.sqlite"
            if ds == "spider":
                r = ev._exec_item({"sql_pred_raw": raw, "gold_sql": gold_sql, "db_path": db_path,
                                   "id": iid, "round_label": name})
            else:
                r = ev._exec_item({"sql_pred_raw": raw, "sql_gold": gold_sql, "db_path": db_path,
                                   "id": iid, "round": name})
                r["exec_error"] = not (r["pred_ok"] and r["gold_ok"])
            return {"key": key, "id": iid, "system": name, "ea": int(bool(r["ea"])),
                    "exec_error": bool(r.get("exec_error")), "sql_pred": r["sql_pred"], "raw": raw}

        with ThreadPoolExecutor(max_workers=a.workers) as pool, open(out_path, "a", encoding="utf-8") as fo:
            futs = [pool.submit(work, it) for it in todo]
            try:
                for i, f in enumerate(as_completed(futs), 1):
                    try:
                        res = f.result()
                    except LLMFatalError as e:
                        fatal.set()
                        print(f"[FATAL] {e} — stopping; finished items are saved.", file=sys.stderr)
                        continue
                    except Exception as e:  # unexpected per-item error: skip, keep going
                        stats["skipped"] += 1
                        print(f"[warn] item error: {type(e).__name__}: {e}", file=sys.stderr)
                        continue
                    if res is None:
                        continue
                    if res == "skip":
                        stats["skipped"] += 1
                        continue
                    with lock:
                        fo.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fo.flush()
                        stats["ok"] += 1
                    if i % 200 == 0:
                        print(f"  {i}/{len(todo)}")
            except KeyboardInterrupt:
                fatal.set()
                print("[interrupt] stopping; finished items are saved.", file=sys.stderr)
                raise
        n = sum(1 for _ in open(out_path, encoding="utf-8"))
        ea = [json.loads(l)["ea"] for l in open(out_path, encoding="utf-8")]
        print(f"[{ds}/{name}] wrote {stats['ok']}, skipped {stats['skipped']}; file has {n}, EA={sum(ea)/max(1,len(ea)):.4f}")
        if fatal.is_set():
            sys.exit(2)


if __name__ == "__main__":
    main()
