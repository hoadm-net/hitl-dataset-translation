"""
Phase 5b — BIRD: NL2SQL Downstream Evaluation (Zero-shot, Hybrid VI Dev)

Uses Qwen2.5-Coder-7B-Instruct (4-bit NF4) zero-shot — same setup as Phase 3 —
to evaluate Execution Accuracy (EX) on the OSS-translated hybrid BIRD dev set.

BIRD-specific adaptations vs Spider:
  - Evidence field is appended to question in NL2SQL prompt
  - Difficulty breakdown: simple / moderate / challenging
  - VES (Valid Efficiency Score) reported as supplementary metric
  - Item IDs: "bird-dev-XXXXX"

Outputs → data/bird/phase5/
  nl2sql_vi_items.json   per-item: {id, run, ea, exec_error, sql_class, difficulty}
  nl2sql_vi_report.json  EA summary + bootstrap CI + per-difficulty + VES

Usage:
  python scripts/bird/phase5_evaluate/02_nl2sql_eval.py
  python scripts/bird/phase5_evaluate/02_nl2sql_eval.py --dry-run
  python scripts/bird/phase5_evaluate/02_nl2sql_eval.py --force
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Paths ────────────────────────────────────────────────────────────────────────
OSS_DEV_PATH   = ROOT / "data/bird/oss/oss_dev.json"
DEV_PATH       = ROOT / "data/bird/extracted/dev.json"
TABLES_PATH    = ROOT / "data/bird/dev/dev_tables.json"
DB_DIR_CANDIDATES = [
    ROOT / "data/bird/dev/dev_databases",
    ROOT / "data/bird/dev_databases",
]
PHASE5_DIR     = ROOT / "data/bird/phase5"
ITEMS_PATH     = PHASE5_DIR / "nl2sql_vi_items.json"
REPORT_PATH    = PHASE5_DIR / "nl2sql_vi_report.json"

QWEN_MODEL     = "Qwen/Qwen2.5-Coder-7B-Instruct"
BATCH_SIZE     = 8
SQL_WORKERS    = 16
EXEC_TIMEOUT   = 30

# Phase 3 BIRD R5 reference (from ea_summary.json)
PHASE3_R5_EA   = 0.3488

# ── System prompt ────────────────────────────────────────────────────────────────
_SYSTEM_SQL = (
    "You are an expert Text-to-SQL translator. "
    "Given a database schema and a question (which may be in Vietnamese), "
    "write a correct SQLite SQL query to answer it. "
    "Return ONLY the SQL query — no explanation, no markdown, no code fence."
)

# ── Schema formatter ─────────────────────────────────────────────────────────────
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


# ── NL2SQL prompt (BIRD: include evidence_vi) ────────────────────────────────────

def _nl2sql_messages(question_vi: str, evidence_vi: str, schema: str) -> list[dict]:
    ev = evidence_vi.strip() if evidence_vi and evidence_vi.strip() not in ("(no evidence)", "") else ""
    user_content = f"Schema:\n{schema}\n\nQuestion: {question_vi}"
    if ev:
        user_content += f"\nEvidence: {ev}"
    user_content += "\n\nSQL:"
    return [
        {"role": "system", "content": _SYSTEM_SQL},
        {"role": "user",   "content": user_content},
    ]


# ── SQL helpers ──────────────────────────────────────────────────────────────────

def _postprocess_sql(raw: str) -> str:
    raw = re.sub(r"```(?:sql)?", "", raw, flags=re.IGNORECASE).replace("```", "")
    lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("--")]
    return " ".join(lines).strip().rstrip(";")


def _execute_sql_timed(db_path: str, sql: str) -> tuple[bool, list, float]:
    """Returns (ok, rows, elapsed_ms)."""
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
    """Valid Efficiency Score component: sqrt(gold_ms / pred_ms), clamped [0,1]."""
    if pred_ms <= 0:
        return 1.0
    return min(1.0, (gold_ms / pred_ms) ** 0.5)


# ── Model loader ─────────────────────────────────────────────────────────────────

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


# ── Batch generation ─────────────────────────────────────────────────────────────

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


# ── Checkpoint ───────────────────────────────────────────────────────────────────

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


# ── Bootstrap CI ─────────────────────────────────────────────────────────────────

def _bootstrap_ci(vec: list[float], n: int = 2000, seed: int = 42) -> dict:
    rng  = np.random.default_rng(seed)
    a    = np.array(vec, dtype=float)
    means = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n)]
    return {
        "mean":     round(float(a.mean()), 4),
        "ci_lower": round(float(np.percentile(means, 2.5)), 4),
        "ci_upper": round(float(np.percentile(means, 97.5)), 4),
    }


# ── Main ─────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force",   action="store_true", help="Ignore checkpoint, re-run all.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and sample prompt, then exit.")
    args = parser.parse_args()

    # ── DB dir ─────────────────────────────────────────────────────────────────
    db_dir = None
    for p in DB_DIR_CANDIDATES:
        if p.is_dir():
            db_dir = p
            break
    if not db_dir:
        raise FileNotFoundError(
            "BIRD dev databases not found. Expected one of:\n"
            + "\n".join(f"  {p}" for p in DB_DIR_CANDIDATES)
            + "\n\nDownload from https://bird-bench.github.io/ and unzip to "
              "data/bird/dev/dev_databases/"
        )

    # ── Load data ──────────────────────────────────────────────────────────────
    tables  = json.loads(TABLES_PATH.read_text())
    schemas = {t["db_id"]: t for t in tables}
    dev     = json.loads(DEV_PATH.read_text())          # for gold SQL + difficulty
    oss_dev = json.loads(OSS_DEV_PATH.read_text())      # for VI translations

    dev_map = {x["id"]: x for x in dev}
    # Merge gold SQL and difficulty into oss_dev items
    items = []
    for oss in oss_dev:
        gold = dev_map.get(oss["id"])
        if not gold:
            continue
        items.append({**oss, "SQL": gold.get("SQL", gold.get("query", "")),
                      "difficulty": gold.get("difficulty", "unknown")})

    print(f"[data] OSS hybrid dev: {len(items)} items")
    print(f"[db]   {db_dir}")

    if args.dry_run:
        sample = items[0]
        schema = _compact_ddl(schemas, sample["db_id"])
        msgs   = _nl2sql_messages(sample["question_vi"], sample.get("evidence_vi",""), schema)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        print(f"\n[dry-run] Sample prompt (first 800 chars):\n{rendered[:800]}\n")
        print(f"[dry-run] Output → {ITEMS_PATH}")
        return

    # ── Checkpoint ─────────────────────────────────────────────────────────────
    done = {} if args.force else _load_checkpoint()
    todo = [it for it in items if it["id"] not in done]
    print(f"[checkpoint] {len(done)} done, {len(todo)} remaining")

    if todo:
        tokenizer, model = _load_qwen()

        for start in tqdm(range(0, len(todo), BATCH_SIZE), desc="NL2SQL zero-shot"):
            batch = todo[start: start + BATCH_SIZE]
            batch_messages = [
                _nl2sql_messages(
                    it["question_vi"],
                    it.get("evidence_vi", ""),
                    _compact_ddl(schemas, it["db_id"]),
                )
                for it in batch
            ]
            raw_preds = _generate_sql_batch(tokenizer, model, batch_messages)

            exec_tasks = []
            for it, raw in zip(batch, raw_preds):
                db_path = db_dir / it["db_id"] / f"{it['db_id']}.sqlite"
                exec_tasks.append({
                    "id":           it["id"],
                    "db_path":      str(db_path),
                    "gold_sql":     it["SQL"],
                    "sql_pred_raw": raw,
                    "sql_class":    it.get("sql_class", ""),
                    "difficulty":   it.get("difficulty", "unknown"),
                })

            def _exec(t: dict) -> dict:
                sql_pred  = _postprocess_sql(t["sql_pred_raw"])
                gold_sql  = _postprocess_sql(t["gold_sql"])
                order_matters = "order by" in gold_sql.lower()
                ok_p, pred_rows, pred_ms = _execute_sql_timed(t["db_path"], sql_pred)
                ok_g, gold_rows, gold_ms = _execute_sql_timed(t["db_path"], gold_sql)
                ea = int(_result_eq(gold_rows, pred_rows, order_matters)) if (ok_p and ok_g) else 0
                ves = _ves_ratio(gold_ms, pred_ms) if (ok_p and ok_g and ea) else 0.0
                return {
                    "id":          t["id"],
                    "run":         "vi_hybrid",
                    "ea":          ea,
                    "ves":         round(ves, 4),
                    "exec_error":  not (ok_p and ok_g),
                    "sql_class":   t["sql_class"],
                    "difficulty":  t["difficulty"],
                    "sql_pred":    sql_pred,
                }

            with ThreadPoolExecutor(max_workers=SQL_WORKERS) as ex:
                for res in ex.map(_exec, exec_tasks):
                    done[res["id"]] = res

            _save_checkpoint(done)

    # ── Summary ────────────────────────────────────────────────────────────────
    all_items  = list(done.values())
    ea_vec     = [r["ea"]  for r in all_items]
    ves_valid  = [r["ves"] for r in all_items if r["ea"] == 1]
    exec_err   = sum(r["exec_error"] for r in all_items)

    per_diff: dict[str, dict] = defaultdict(lambda: {"n": 0, "ea": 0, "ves": []})
    per_class: dict[str, dict] = defaultdict(lambda: {"n": 0, "ea": 0})
    for r in all_items:
        per_diff[r["difficulty"]]["n"]   += 1
        per_diff[r["difficulty"]]["ea"]  += r["ea"]
        if r["ea"]:
            per_diff[r["difficulty"]]["ves"].append(r["ves"])
        per_class[r["sql_class"]]["n"]  += 1
        per_class[r["sql_class"]]["ea"] += r["ea"]

    report = {
        "n":              len(all_items),
        "ea":             _bootstrap_ci(ea_vec),
        "ves_mean":       round(float(np.mean(ves_valid)), 4) if ves_valid else None,
        "exec_errors":    exec_err,
        "per_difficulty": {
            diff: {
                "n":   v["n"],
                "ea":  round(v["ea"] / v["n"], 4),
                "ves": round(float(np.mean(v["ves"])), 4) if v["ves"] else None,
            }
            for diff, v in sorted(per_diff.items())
        },
        "per_sql_class": {
            cls: {"n": v["n"], "ea": round(v["ea"] / v["n"], 4)}
            for cls, v in sorted(per_class.items())
        },
        "model":  QWEN_MODEL,
        "mode":   "zero-shot (no fine-tuning), BIRD evidence included in prompt",
        "input":  "oss_dev.json (hybrid L3+GPT25+OSS VI translations)",
        "phase3_gpt_r5_reference": {
            "ea":   PHASE3_R5_EA,
            "mode": "zero-shot, GPT-only translations with 15% human seed",
            "note": "from data/bird/gpt/eval/ea_summary.json round=r5",
        },
    }

    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    ea_ci = report["ea"]
    print(f"""
─── Phase 5b: NL2SQL Zero-shot on Hybrid BIRD VI Dev (n={len(all_items)}) ───

  EA (hybrid VI): {ea_ci['mean']:.4f}  [{ea_ci['ci_lower']:.4f}, {ea_ci['ci_upper']:.4f}]
  VES (correct items only): {report['ves_mean'] if report['ves_mean'] is not None else 'n/a'}
  exec_errors:    {exec_err}

  Per difficulty:""")
    for diff, v in report["per_difficulty"].items():
        print(f"    {diff:12s}: EA={v['ea']:.4f} (n={v['n']})")
    print(f"""
  Phase 3 GPT R5 reference (zero-shot): EA={PHASE3_R5_EA}
  → Phase 5c will TOST-compare these scores.

  Report → {REPORT_PATH}
""")


if __name__ == "__main__":
    main()
