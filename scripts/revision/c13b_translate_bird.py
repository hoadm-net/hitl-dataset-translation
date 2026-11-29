"""
C15–C17 (BIRD, vi) — GPT dual-field translation reusing bird/phase3_gpt/01_translate_dev.py
(prompts, evidence-aware QF-BKD, response parser).

Splits:
  dev      : BIRD dev from data/bird/extracted/dev.json (1-indexed ids)
  heldout  : L5 \ L3 train ids (E6)
  ft40     : L3 ∪ GPT-25% train ids (E5, zero-shot only)
Rounds: 1 = zero-shot, 3–7 = human L1–L5 exemplars. Selectors: qfbkd | random | rbm25.
Train splits use the train schema file for prompts.

Robustness: per-item JSONL checkpoint (resume), transient LLM errors skipped, fatal errors stop,
--limit for pilots. Output: data/bird/revision/gpt/{split}/{tag}/translations.jsonl (+ .json)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/revision"))
from utils.gpt_client import LLMCallError, LLMFatalError, responses_completion  # noqa: E402


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TB = _load_module(ROOT / "scripts/bird/phase3_gpt/01_translate_dev.py", "bird_td")
from c13_translate_spider_ml import RBM25, random_select  # noqa: E402

OUT = ROOT / "data/bird/revision/gpt"
ROUND_LEVEL = {3: 1, 4: 2, 5: 3, 6: 4, 7: 5}


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def ids_of(p) -> list[str]:
    return [x["id"] for x in J(p)]


def targets(split: str) -> list[dict]:
    if split == "dev":
        return J(ROOT / "data/bird/extracted/dev.json")
    train = {r["id"]: r for r in J(ROOT / "data/bird/extracted/train.json")}
    l3 = ids_of(ROOT / "data/bird/extracted/seeds/L3_greedy.json")
    l5 = ids_of(ROOT / "data/bird/extracted/seeds/L5_greedy.json")
    t25 = ids_of(ROOT / "data/bird/gpt/gpt_train_25pct.json")
    ids = {"heldout": [i for i in l5 if i not in set(l3)], "ft40": l3 + t25}[split]
    return [train[i] for i in ids]


def to_ex(e: dict) -> dict:
    return {"id": e["id"], "db_id": e["db_id"], "question": e["question"], "evidence": e.get("evidence", ""),
            "query": e.get("SQL", e.get("query", "")), "question_vi": e["question_vi"],
            "evidence_vi": e.get("evidence_vi", "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "heldout", "ft40"], default="dev")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--selector", choices=["qfbkd", "random", "rbm25"], default="qfbkd")
    ap.add_argument("--sel-seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    tag = "r1" if a.round == 1 else f"r{a.round}"
    if a.selector != "qfbkd":
        tag += f"_sel-{a.selector}" + (str(a.sel_seed) if a.selector == "random" else "")
    out_dir = OUT / a.split / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.split != "dev":
        TB.TABLES_JSON = str(ROOT / "data/bird/train/train_tables.json")
    tmpl = TB._load_templates()

    items = targets(a.split)
    for it in items:
        it["query"] = it.get("SQL", it.get("query", ""))
    if a.limit:
        items = items[: a.limit]

    if a.round == 1:
        pick = lambda it: []
    else:
        seed = J(ROOT / f"data/bird/manual/L{ROUND_LEVEL[a.round]}_greedy_vi.json")
        if a.selector == "qfbkd":
            qs = TB._load_quality_scores()
            by_class = defaultdict(list)
            for s in seed:
                by_class[s.get("sql_class", "")].append(s)
            emb = TB._load_or_compute_embeddings(items + seed, ROOT / "data/bird/revision/emb_e5.npz", "bird")
            pick = lambda it: TB.select_bkd(it, emb[it["id"]], by_class, emb, qs)
        elif a.selector == "random":
            pick = lambda it: random_select(seed, it["id"], a.sel_seed, TB.FEW_SHOT_K)
        else:
            rb = RBM25(seed)
            pick = lambda it: rb.select(it["question"] + " " + (it.get("evidence") or ""), TB.FEW_SHOT_K)

    path = out_dir / "translations.jsonl"
    done = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    todo = [it for it in items if it["id"] not in done]
    run_tag = f"C13b-bird-{a.split}-{tag}"
    print(f"[{run_tag}] {len(items)} items, {len(done)} done, {len(todo)} to run → {path}")
    os.environ["LLM_RUN_TAG"] = run_tag
    jobs = [(it, [to_ex(e) for e in pick(it)]) for it in todo]
    fatal = threading.Event()
    stats = Counter()

    def work(job):
        if fatal.is_set():
            return None
        it, fs = job
        sp, up = TB._build_prompt({**it, "few_shot_examples": fs}, tmpl)
        try:
            raw = responses_completion(sp, up)
        except LLMCallError:
            return "skip"
        q, e = TB._parse_dual_field_response(raw)
        return {"id": it["id"], "db_id": it["db_id"], "question": it["question"],
                "evidence": it.get("evidence", ""), "SQL": it["query"], "sql_class": it.get("sql_class", ""),
                "difficulty": it.get("difficulty"), "question_vi": q, "evidence_vi": e, "raw": raw,
                "exemplar_ids": [x["id"] for x in fs]}

    with ThreadPoolExecutor(max_workers=a.workers) as pool, open(path, "a", encoding="utf-8") as fo:
        for f in as_completed([pool.submit(work, j) for j in jobs]):
            try:
                r = f.result()
            except LLMFatalError as e:
                fatal.set()
                print(f"[FATAL] {e}", file=sys.stderr)
                continue
            except Exception as e:
                stats["skipped"] += 1
                print(f"[warn] {type(e).__name__}: {e}", file=sys.stderr)
                continue
            if r is None:
                continue
            if r == "skip":
                stats["skipped"] += 1
                continue
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            fo.flush()
            stats["ok"] += 1
    if fatal.is_set():
        sys.exit(2)
    total = len(done) + stats["ok"]
    print(f"[{run_tag}] ok={stats['ok']} skipped={stats['skipped']} total_done={total}/{len(items)}")
    if not a.limit and total == len(items):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        order = {it["id"]: i for i, it in enumerate(items)}
        rows.sort(key=lambda r: order.get(r["id"], 1e9))
        (out_dir / "translations.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
