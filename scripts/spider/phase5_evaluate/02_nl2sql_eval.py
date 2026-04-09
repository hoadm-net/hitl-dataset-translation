"""
Phase 5b — Spider: NL2SQL Downstream Evaluation (Zero-shot, Hybrid VI Dev)

Uses Qwen2.5-Coder-7B-Instruct (4-bit NF4) zero-shot — same setup as Phase 3 —
to evaluate Execution Accuracy (EX) on the OSS-translated hybrid dev set.

This directly answers: "Do our hybrid VI translations support downstream NL2SQL
at the same level as Phase 3 GPT-only translations?"

Methodology (mirrors Phase 3 02_evaluate.py):
  - No fine-tuning — model used exactly as in Phase 3
  - Input: oss_dev.json (1,034 items, VI from hybrid L3+GPT25+OSS pipeline)
  - EX = fraction where Qwen-predicted SQL result set matches gold (30s timeout)

Phase 5c then TOST-compares these EA scores against Phase 3 R5 EA scores
(both produced by the same zero-shot Qwen on VI dev), which is an apples-to-apples
comparison of translation quality.

Output → data/spider/phase5/
  nl2sql_vi_items.json   per-item EA: {id, run="vi_hybrid", ea, exec_error, sql_class}
  nl2sql_vi_report.json  summary EA + bootstrap CI

Usage:
  python scripts/spider/phase5_evaluate/02_nl2sql_eval.py
  python scripts/spider/phase5_evaluate/02_nl2sql_eval.py --dry-run
  python scripts/spider/phase5_evaluate/02_nl2sql_eval.py --force   (ignore checkpoint)
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Paths ──────────────────────────────────────────────────────────────────────
OSS_DEV_PATH  = ROOT / "data/spider/oss/oss_dev.json"
TABLES_PATH   = ROOT / "data/spider/tables.json"
DB_DIR_CANDIDATES = [
    ROOT / "data/spider/database",
    ROOT / "data/spider/databases/spider_data/database",
    ROOT / "data/spider/databases",
]
PHASE5_DIR    = ROOT / "data/spider/phase5"
ITEMS_PATH    = PHASE5_DIR / "nl2sql_vi_items.json"
REPORT_PATH   = PHASE5_DIR / "nl2sql_vi_report.json"

QWEN_MODEL    = "Qwen/Qwen2.5-Coder-7B-Instruct"
BATCH_SIZE    = 8
SQL_WORKERS   = 16
EXEC_TIMEOUT  = 30

# ── System prompt (identical to Phase 3) ──────────────────────────────────────
_SYSTEM_SQL = (
    "You are an expert Text-to-SQL translator. "
    "Given a database schema and a question (which may be in Vietnamese), "
    "write a correct SQLite SQL query to answer it. "
    "Return ONLY the SQL query — no explanation, no markdown, no code fence."
)

# ── Schema formatter (identical to Phase 3) ───────────────────────────────────
_TYPE_MAP = {
    "text": "TEXT", "number": "REAL", "time": "TEXT",
    "boolean": "INT", "others": "TEXT",
}


def _compact_ddl(schemas: dict, db_id: str) -> str:
    s = schemas[db_id]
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
        if 0 <= pk_col < len(cols):
            pks.add(cols[pk_col][1])
    lines = []
    for ti, tbl in enumerate(tables):
        col_defs = []
        for col_name, col_type in tbl_cols[ti]:
            pk_hint = " PRIMARY KEY" if col_name in pks else ""
            col_defs.append(f"  {col_name} {col_type}{pk_hint}")
        lines.append(f"CREATE TABLE {tbl} (\n" + ",\n".join(col_defs) + "\n);")
    return "\n\n".join(lines)


# ── SQL helpers ────────────────────────────────────────────────────────────────

def _postprocess_sql(raw: str) -> str:
    raw = re.sub(r"```(?:sql)?", "", raw, flags=re.IGNORECASE).replace("```", "")
    lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("--")]
    return " ".join(lines).strip().rstrip(";")


def _execute_sql(db_path: str, sql: str) -> tuple[bool, list]:
    result_holder: list = []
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
    if not result_holder:
        return False, []
    status, payload = result_holder[0]
    return status == "ok", (payload if status == "ok" else [])


def _result_eq(gold: list, pred: list, order_matters: bool) -> bool:
    if not gold and not pred:
        return True
    if len(gold) != len(pred):
        return False
    if not gold or not gold[0]:
        return False
    if not pred or len(pred[0]) != len(gold[0]):
        return False
    def _unorder(row):
        return tuple(sorted(str(x) for x in row))
    g = [_unorder(r) for r in gold]
    p = [_unorder(r) for r in pred]
    return g == p if order_matters else sorted(g) == sorted(p)


# ── NL2SQL prompt ──────────────────────────────────────────────────────────────

def _nl2sql_messages(question: str, schema: str) -> list[dict]:
    return [
        {"role": "system", "content": _SYSTEM_SQL},
        {"role": "user",   "content": f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"},
    ]


# ── Model loader (identical to Phase 3) ───────────────────────────────────────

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


# ── Batch generation (identical to Phase 3) ───────────────────────────────────

def _generate_sql_batch(tokenizer, model, questions_schemas: list[tuple[str, str]]) -> list[str]:
    import torch
    texts = [
        tokenizer.apply_chat_template(
            _nl2sql_messages(q, s), tokenize=False, add_generation_prompt=True
        )
        for q, s in questions_schemas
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


# ── Checkpoint ─────────────────────────────────────────────────────────────────

def _load_checkpoint() -> dict[str, dict]:
    if not ITEMS_PATH.exists():
        return {}
    data = json.loads(ITEMS_PATH.read_text())
    return {r["id"]: r for r in data if r.get("run") == "vi_hybrid"}


def _save_checkpoint(done: dict[str, dict]) -> None:
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    ITEMS_PATH.write_text(
        json.dumps(list(done.values()), ensure_ascii=False, indent=2)
    )


# ── Bootstrap CI ───────────────────────────────────────────────────────────────

def _bootstrap_ci(vec: list[int], n: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    a   = np.array(vec, dtype=float)
    means = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n)]
    return {
        "mean":     round(float(a.mean()), 4),
        "ci_lower": round(float(np.percentile(means, 2.5)), 4),
        "ci_upper": round(float(np.percentile(means, 97.5)), 4),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force",   action="store_true", help="Ignore checkpoint, re-run all.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and first prompt, then exit.")
    args = parser.parse_args()

    # ── DB dir ────────────────────────────────────────────────────────────
    db_dir = None
    for p in DB_DIR_CANDIDATES:
        if p.is_dir():
            db_dir = p; break
    if not db_dir:
        raise FileNotFoundError(f"SQLite DB dir not found. Checked: {DB_DIR_CANDIDATES}")

    # ── Load data ─────────────────────────────────────────────────────────
    tables  = json.loads(TABLES_PATH.read_text())
    schemas = {t["db_id"]: t for t in tables}
    dev     = json.loads(OSS_DEV_PATH.read_text())
    print(f"[data] OSS hybrid dev: {len(dev)} items")
    print(f"[db]   {db_dir}")

    if args.dry_run:
        sample = dev[0]
        schema = _compact_ddl(schemas, sample["db_id"])
        msgs   = _nl2sql_messages(sample["question_vi"], schema)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        print(f"\n[dry-run] Sample prompt (first 600 chars):\n{rendered[:600]}\n")
        print(f"[dry-run] Output → {ITEMS_PATH}")
        return

    # ── Checkpoint ────────────────────────────────────────────────────────
    done = {} if args.force else _load_checkpoint()
    todo = [it for it in dev if it["id"] not in done]
    print(f"[checkpoint] {len(done)} done, {len(todo)} remaining")

    if todo:
        tokenizer, model = _load_qwen()

        for start in tqdm(range(0, len(todo), BATCH_SIZE), desc="NL2SQL zero-shot"):
            batch = todo[start: start + BATCH_SIZE]
            qs_schemas = [
                (_compact_ddl(schemas, it["db_id"]), it["question_vi"])
                for it in batch
            ]
            # Note: question is first arg in _nl2sql_messages, but we pass schema as second
            qs_schemas_correct = [
                (it["question_vi"], _compact_ddl(schemas, it["db_id"]))
                for it in batch
            ]
            raw_preds = _generate_sql_batch(tokenizer, model, qs_schemas_correct)

            exec_tasks = []
            for it, raw in zip(batch, raw_preds):
                db_path = db_dir / it["db_id"] / f"{it['db_id']}.sqlite"
                exec_tasks.append({
                    "id":           it["id"],
                    "db_path":      str(db_path),
                    "gold_sql":     it["query"],
                    "sql_pred_raw": raw,
                    "sql_class":    it.get("sql_class", "unknown"),
                })

            def _exec(t: dict) -> dict:
                sql_pred = _postprocess_sql(t["sql_pred_raw"])
                gold     = _postprocess_sql(t["gold_sql"])
                order_matters = "order by" in gold.lower()
                ok_p, pred_rows = _execute_sql(t["db_path"], sql_pred)
                ok_g, gold_rows = _execute_sql(t["db_path"], gold)
                ea = int(_result_eq(gold_rows, pred_rows, order_matters)) if (ok_p and ok_g) else 0
                return {
                    "id":         t["id"],
                    "run":        "vi_hybrid",
                    "ea":         ea,
                    "exec_error": not (ok_p and ok_g),
                    "sql_class":  t["sql_class"],
                    "sql_pred":   sql_pred,
                }

            with ThreadPoolExecutor(max_workers=SQL_WORKERS) as ex:
                for res in ex.map(_exec, exec_tasks):
                    done[res["id"]] = res

            _save_checkpoint(done)

    # ── Summary ───────────────────────────────────────────────────────────
    items    = list(done.values())
    ea_vec   = [r["ea"] for r in items]
    ea_ci    = _bootstrap_ci(ea_vec)
    exec_err = sum(r["exec_error"] for r in items)

    per_class: dict[str, dict] = defaultdict(lambda: {"n": 0, "ea": 0})
    for r in items:
        per_class[r["sql_class"]]["n"]  += 1
        per_class[r["sql_class"]]["ea"] += r["ea"]

    report = {
        "n":            len(items),
        "ea":           ea_ci,
        "exec_errors":  exec_err,
        "per_sql_class": {
            cls: {"n": v["n"], "ea": round(v["ea"] / v["n"], 4)}
            for cls, v in sorted(per_class.items())
        },
        "model":  QWEN_MODEL,
        "mode":   "zero-shot (no fine-tuning)",
        "input":  "oss_dev.json (hybrid L3+GPT25+OSS VI translations)",
        "phase3_gpt_r5_reference": {
            "ea":   0.7427,
            "mode": "zero-shot, GPT-only translations",
            "note": "from data/spider/gpt/eval/ea_summary.json round=r5",
        },
    }

    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print(f"""
─── Phase 5b: NL2SQL Zero-shot on Hybrid VI Dev (n={len(items)}) ───

  EA (hybrid VI): {ea_ci['mean']:.4f}  [{ea_ci['ci_lower']:.4f}, {ea_ci['ci_upper']:.4f}]
  exec_errors:    {exec_err}
  Phase 3 GPT R5 reference (zero-shot): EA=0.7427

  → Phase 5c will TOST-compare these scores to determine equivalence.

  Report → {REPORT_PATH}
""")


if __name__ == "__main__":
    main()
