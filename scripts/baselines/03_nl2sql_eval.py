"""
MADLAD Baseline: NL2SQL Downstream Evaluation

Runs Qwen2.5-Coder-7B-Instruct (4-bit NF4) zero-shot on MADLAD-translated
dev set to measure Execution Accuracy (EA).  Identical model / prompt setup
as Phase 3 and Phase 5 — enables apples-to-apples comparison.

For BIRD: evidence_vi is included in the prompt (same as Phase 5).

Outputs:
  data/spider/baselines/nl2sql_items.json      per-item EA results
  data/spider/baselines/nl2sql_report.json     summary EA + breakdown
  data/bird/baselines/nl2sql_items.json
  data/bird/baselines/nl2sql_report.json

Usage:
  python scripts/baselines/03_nl2sql_eval.py --dataset spider
  python scripts/baselines/03_nl2sql_eval.py --dataset bird
  python scripts/baselines/03_nl2sql_eval.py --dataset spider --dry-run
  python scripts/baselines/03_nl2sql_eval.py --dataset spider --force
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

QWEN_MODEL   = "Qwen/Qwen2.5-Coder-7B-Instruct"
BATCH_SIZE   = 8
SQL_WORKERS  = 16
EXEC_TIMEOUT = 30
RUN_LABEL    = "madlad"

# ── Dataset-specific paths ─────────────────────────────────────────────────────

def _cfg(dataset: str) -> dict:
    if dataset == "spider":
        return {
            "madlad_dev":   ROOT / "data/spider/baselines/madlad_dev.json",
            "tables":       ROOT / "data/spider/tables.json",
            "dev":          None,   # gold SQL is in oss_dev.json
            "oss_dev":      ROOT / "data/spider/oss/oss_dev.json",
            "db_candidates": [
                ROOT / "data/spider/database",
                ROOT / "data/spider/databases/spider_data/database",
                ROOT / "data/spider/databases",
            ],
            "out_dir":      ROOT / "data/spider/baselines",
            "phase3_ea":    0.7427,
            "phase5_ea":    None,   # will be loaded if exists
        }
    else:
        return {
            "madlad_dev":   ROOT / "data/bird/baselines/madlad_dev.json",
            "tables":       ROOT / "data/bird/dev/dev_tables.json",
            "dev":          ROOT / "data/bird/extracted/dev.json",
            "oss_dev":      ROOT / "data/bird/oss/oss_dev.json",
            "db_candidates": [
                ROOT / "data/bird/dev/dev_databases",
                ROOT / "data/bird/dev_databases",
            ],
            "out_dir":      ROOT / "data/bird/baselines",
            "phase3_ea":    0.3488,
            "phase5_ea":    None,
        }


# ── Schema formatter ───────────────────────────────────────────────────────────

_TYPE_MAP = {
    "text": "TEXT", "number": "REAL", "time": "TEXT",
    "boolean": "INT", "others": "TEXT",
}


def _compact_ddl(schemas: dict, db_id: str) -> str:
    s = schemas.get(db_id)
    if not s:
        return ""
    tables    = s["table_names_original"]
    cols      = s["column_names_original"]
    col_types = s["column_types"]
    tbl_cols: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for i, (tbl_idx, col_name) in enumerate(cols):
        if tbl_idx < 0:
            continue
        tbl_cols[tbl_idx].append((col_name, _TYPE_MAP.get(col_types[i], "TEXT")))
    pks: set[str] = set()
    for pk_col in s.get("primary_keys", []):
        if isinstance(pk_col, int) and 0 <= pk_col < len(cols):
            pks.add(cols[pk_col][1])
    lines = []
    for ti, tbl in enumerate(tables):
        col_defs = []
        for col_name, col_type in tbl_cols[ti]:
            pk_hint = " PRIMARY KEY" if col_name in pks else ""
            col_defs.append(f"  {col_name} {col_type}{pk_hint}")
        lines.append(f"CREATE TABLE {tbl} (\n" + ",\n".join(col_defs) + "\n);")
    return "\n\n".join(lines)


# ── Prompts ────────────────────────────────────────────────────────────────────

_SYSTEM_SQL = (
    "You are an expert Text-to-SQL translator. "
    "Given a database schema and a question (which may be in Vietnamese), "
    "write a correct SQLite SQL query to answer it. "
    "Return ONLY the SQL query — no explanation, no markdown, no code fence."
)


def _spider_messages(question_vi: str, schema: str) -> list[dict]:
    return [
        {"role": "system", "content": _SYSTEM_SQL},
        {"role": "user",   "content": f"Schema:\n{schema}\n\nQuestion: {question_vi}\n\nSQL:"},
    ]


def _bird_messages(question_vi: str, evidence_vi: str, schema: str) -> list[dict]:
    ev = evidence_vi.strip() if evidence_vi and evidence_vi.strip() not in ("(no evidence)", "") else ""
    content = f"Schema:\n{schema}\n\nQuestion: {question_vi}"
    if ev:
        content += f"\nEvidence: {ev}"
    content += "\n\nSQL:"
    return [
        {"role": "system", "content": _SYSTEM_SQL},
        {"role": "user",   "content": content},
    ]


# ── SQL helpers ────────────────────────────────────────────────────────────────

def _postprocess_sql(raw: str) -> str:
    raw = re.sub(r"```(?:sql)?", "", raw, flags=re.IGNORECASE).replace("```", "")
    lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("--")]
    return " ".join(lines).strip().rstrip(";")


def _execute_sql_timed(db_path: str, sql: str) -> tuple[bool, list, float]:
    result_holder: list = []
    t0 = time.monotonic()
    def _run():
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=EXEC_TIMEOUT)
            cur = con.execute(sql)
            result_holder.append(("ok", [list(r) for r in cur.fetchall()]))
            con.close()
        except Exception as exc:
            result_holder.append(("err", str(exc)))
    t = threading.Thread(target=_run, daemon=True)
    t.start(); t.join(EXEC_TIMEOUT + 2)
    elapsed = (time.monotonic() - t0) * 1000
    if not result_holder:
        return False, [], elapsed
    status, payload = result_holder[0]
    return status == "ok", (payload if status == "ok" else []), elapsed


def _result_eq(gold: list, pred: list, order_matters: bool) -> bool:
    if not gold and not pred:
        return True
    if len(gold) != len(pred):
        return False
    if not gold or not gold[0] or not pred or len(pred[0]) != len(gold[0]):
        return False
    def _unorder(row):
        return tuple(sorted(str(x) for x in row))
    g = [_unorder(r) for r in gold]
    p = [_unorder(r) for r in pred]
    return g == p if order_matters else sorted(g) == sorted(p)


def _ves_ratio(gold_ms: float, pred_ms: float) -> float:
    if pred_ms <= 0:
        return 1.0
    return min(1.0, (gold_ms / pred_ms) ** 0.5)


# ── Model ──────────────────────────────────────────────────────────────────────

def _load_qwen():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    print(f"[model] Loading {QWEN_MODEL} (4-bit NF4) …")
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print("[model] Ready.")
    return tokenizer, model


def _generate_sql_batch(tokenizer, model, batch_messages: list[list[dict]]) -> list[str]:
    import torch
    texts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in batch_messages
    ]
    inputs = tokenizer(
        texts, return_tensors="pt", padding=True,
        truncation=True, max_length=1024,
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    input_len = inputs["input_ids"].shape[1]
    return [
        tokenizer.decode(out[i][input_len:], skip_special_tokens=True).strip()
        for i in range(len(texts))
    ]


# ── Bootstrap CI ──────────────────────────────────────────────────────────────

def _bootstrap_ci(vec: list[float], n: int = 2000, seed: int = 42) -> dict:
    rng   = np.random.default_rng(seed)
    a     = np.array(vec, dtype=float)
    means = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n)]
    return {
        "mean":     round(float(a.mean()), 4),
        "ci_lower": round(float(np.percentile(means, 2.5)), 4),
        "ci_upper": round(float(np.percentile(means, 97.5)), 4),
    }


# ── SQL class detection ────────────────────────────────────────────────────────

_SQL_PATTERNS = {
    "JOIN":      re.compile(r'\bJOIN\b',           re.IGNORECASE),
    "AGG_ONLY":  re.compile(r'\b(COUNT|SUM|AVG|MIN|MAX)\b', re.IGNORECASE),
    "NESTED":    re.compile(r'\bSELECT\b.*\bSELECT\b', re.IGNORECASE | re.DOTALL),
    "ORDER_LIMIT": re.compile(r'\b(ORDER\s+BY|LIMIT)\b', re.IGNORECASE),
    "SIMPLE":    re.compile(r'SELECT', re.IGNORECASE),
}


def _classify_sql(sql: str) -> str:
    if _SQL_PATTERNS["NESTED"].search(sql):
        return "NESTED"
    if _SQL_PATTERNS["JOIN"].search(sql):
        return "JOIN"
    if _SQL_PATTERNS["ORDER_LIMIT"].search(sql):
        return "ORDER_LIMIT"
    if _SQL_PATTERNS["AGG_ONLY"].search(sql):
        return "AGG_ONLY"
    return "SIMPLE"


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["spider", "bird"], required=True)
    parser.add_argument("--force",   action="store_true", help="Ignore checkpoint.")
    parser.add_argument("--dry-run", action="store_true", help="Print sample prompt, exit.")
    args = parser.parse_args()

    cfg = _cfg(args.dataset)
    out_dir = cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    items_path  = out_dir / "nl2sql_items.json"
    report_path = out_dir / "nl2sql_report.json"

    # ── DB dir ────────────────────────────────────────────────────────────────
    db_dir = next((p for p in cfg["db_candidates"] if p.is_dir()), None)
    if not db_dir:
        raise FileNotFoundError(
            f"DB directory not found for {args.dataset}. Checked:\n"
            + "\n".join(f"  {p}" for p in cfg["db_candidates"])
        )

    # ── Load data ─────────────────────────────────────────────────────────────
    tables  = json.loads(cfg["tables"].read_text())
    schemas = {t["db_id"]: t for t in tables}
    madlad  = json.loads(cfg["madlad_dev"].read_text())

    if args.dataset == "bird" and cfg["dev"]:
        dev_raw = json.loads(cfg["dev"].read_text())
        dev_map = {x["id"]: x for x in dev_raw}
        items = []
        for m in madlad:
            gold = dev_map.get(m["id"])
            if not gold:
                continue
            items.append({
                **m,
                "SQL":        gold.get("SQL", gold.get("query", "")),
                "difficulty": gold.get("difficulty", "unknown"),
            })
    else:
        oss_dev = json.loads(cfg["oss_dev"].read_text())
        oss_map = {x["id"]: x for x in oss_dev}
        items = [{**m, "query": oss_map[m["id"]].get("query", m.get("query", ""))}
                 for m in madlad if m["id"] in oss_map]

    print(f"[data] MADLAD dev: {len(items)} items")
    print(f"[db]   {db_dir}")

    if args.dry_run:
        sample = items[0]
        schema = _compact_ddl(schemas, sample["db_id"])
        if args.dataset == "bird":
            msgs = _bird_messages(sample["question_vi"], sample.get("evidence_vi", ""), schema)
        else:
            msgs = _spider_messages(sample["question_vi"], schema)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        print(f"\n[dry-run] Sample prompt:\n{rendered[:1000]}\n")
        return

    # ── Checkpoint ────────────────────────────────────────────────────────────
    done: dict[str, dict] = {}
    if not args.force and items_path.exists():
        existing = json.loads(items_path.read_text())
        done = {r["id"]: r for r in existing if r.get("run") == RUN_LABEL}
    todo = [it for it in items if it["id"] not in done]
    print(f"[checkpoint] {len(done)} done, {len(todo)} remaining")

    if todo:
        tokenizer, model = _load_qwen()

        for start in tqdm(range(0, len(todo), BATCH_SIZE), desc="NL2SQL zero-shot"):
            batch = todo[start: start + BATCH_SIZE]
            if args.dataset == "bird":
                batch_messages = [
                    _bird_messages(
                        it["question_vi"],
                        it.get("evidence_vi", ""),
                        _compact_ddl(schemas, it["db_id"]),
                    )
                    for it in batch
                ]
            else:
                batch_messages = [
                    _spider_messages(
                        it["question_vi"],
                        _compact_ddl(schemas, it["db_id"]),
                    )
                    for it in batch
                ]

            raw_preds = _generate_sql_batch(tokenizer, model, batch_messages)

            exec_tasks = []
            for it, raw in zip(batch, raw_preds):
                pred_sql = _postprocess_sql(raw)
                gold_sql = it.get("SQL", it.get("query", ""))
                db_path  = str(db_dir / it["db_id"] / f"{it['db_id']}.sqlite")
                exec_tasks.append((it["id"], it, pred_sql, gold_sql, db_path))

            def _eval(task):
                tid, it, pred_sql, gold_sql, db_path = task
                gold_ok, gold_rows, gold_ms = _execute_sql_timed(db_path, gold_sql)
                pred_ok, pred_rows, pred_ms = _execute_sql_timed(db_path, pred_sql)

                order_matters = bool(re.search(r'\bORDER\b', gold_sql, re.IGNORECASE))
                ea = int(pred_ok and _result_eq(gold_rows, pred_rows, order_matters))

                rec: dict = {
                    "id":         tid,
                    "run":        RUN_LABEL,
                    "ea":         ea,
                    "exec_error": not pred_ok,
                    "sql_class":  it.get("sql_class", _classify_sql(gold_sql)),
                }
                if args.dataset == "bird":
                    rec["difficulty"] = it.get("difficulty", "unknown")
                    ves_val = 0.0
                    if pred_ok and ea:
                        ves_val = _ves_ratio(gold_ms, pred_ms)
                    rec["ves"] = ves_val
                return rec

            with ThreadPoolExecutor(max_workers=SQL_WORKERS) as pool:
                results = list(pool.map(_eval, exec_tasks))

            for rec in results:
                done[rec["id"]] = rec

            # Checkpoint
            items_path.write_text(
                json.dumps(list(done.values()), ensure_ascii=False, indent=2)
            )

    # ── Report ────────────────────────────────────────────────────────────────
    all_items = list(done.values())
    ea_scores = [r["ea"] for r in all_items]

    report: dict = {
        "dataset":     args.dataset,
        "run":         RUN_LABEL,
        "n":           len(ea_scores),
        "ea_overall":  _bootstrap_ci(ea_scores),
        "phase3_r5_ea": cfg["phase3_ea"],
    }

    if args.dataset == "bird":
        # Difficulty breakdown
        diff_groups: dict[str, list[float]] = defaultdict(list)
        for r in all_items:
            diff_groups[r.get("difficulty", "unknown")].append(r["ea"])
        report["ea_by_difficulty"] = {
            d: _bootstrap_ci(v) for d, v in sorted(diff_groups.items())
        }
        # SQL class breakdown
        cls_groups: dict[str, list[float]] = defaultdict(list)
        for r in all_items:
            cls_groups[r.get("sql_class", "SIMPLE")].append(r["ea"])
        report["ea_by_sql_class"] = {
            c: _bootstrap_ci(v) for c, v in sorted(cls_groups.items())
        }
        # VES
        ves_scores = [r["ves"] for r in all_items if r.get("ves") is not None]
        report["ves_overall"] = _bootstrap_ci(ves_scores) if ves_scores else None
    else:
        cls_groups: dict[str, list[float]] = defaultdict(list)
        for r in all_items:
            cls_groups[r.get("sql_class", "SIMPLE")].append(r["ea"])
        report["ea_by_sql_class"] = {
            c: _bootstrap_ci(v) for c, v in sorted(cls_groups.items())
        }

    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    # ── Summary ───────────────────────────────────────────────────────────────
    ea  = report["ea_overall"]
    ref = cfg["phase3_ea"]
    print(f"""
═══ MADLAD NL2SQL Eval — {args.dataset.upper()} (n={len(ea_scores)}) ═══

  EA (MADLAD) : {ea['mean']:.4f}  [{ea['ci_lower']:.4f}, {ea['ci_upper']:.4f}] 95% CI
  Phase 3 GPT : {ref:.4f}
  Δ (vs GPT)  : {ea['mean'] - ref:+.4f}
""")

    if args.dataset == "bird":
        print("  Difficulty:")
        for diff, v in report["ea_by_difficulty"].items():
            print(f"    {diff:12s}: {v['mean']:.4f}")
        if report.get("ves_overall"):
            ves = report["ves_overall"]
            print(f"\n  VES: {ves['mean']:.4f}  [{ves['ci_lower']:.4f}, {ves['ci_upper']:.4f}]")
    else:
        print("  SQL class:")
        for cls, v in report["ea_by_sql_class"].items():
            print(f"    {cls:14s}: {v['mean']:.4f}")

    print(f"\n  Report → {report_path}")


if __name__ == "__main__":
    main()
