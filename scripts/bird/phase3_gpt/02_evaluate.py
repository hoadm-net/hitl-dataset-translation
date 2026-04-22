"""
02_evaluate.py — Phase 3 BIRD Execution Accuracy (EX) evaluation
================================================================
Uses Qwen2.5-Coder-7B-Instruct (4-bit NF4) as the NL2SQL judge.

Runs on the dev set (1,534 items) for:
  - English baseline: original (question + evidence) → SQL via Qwen
  - VI rounds R1–R7: (question_vi + evidence_vi) from dev_rounds/round_{k}/translations.json

EX = fraction of items where Qwen-predicted SQL result set matches gold SQL
result set (order-insensitive, column-permutation-tolerant, 30s timeout).

BIRD-specific:
  - Evidence field is concatenated with question as input to NL2SQL model
  - Difficulty labels are manual (simple/moderate/challenging) not computed
  - Uses BIRD dev databases

Outputs → data/bird/gpt/eval/
  ea_items.json     per-item × per-round: {id, round, ea, sql_pred}
  ea_summary.json   per-round EA mean + per-sql_class + per-difficulty breakdown
  ea_tests.json     TOST R1 vs Rk, bootstrap CIs, EN vs R1 gap

Usage:
  python scripts/bird/phase3_gpt/02_evaluate.py                # all rounds
  python scripts/bird/phase3_gpt/02_evaluate.py --rounds 1 3 6
  python scripts/bird/phase3_gpt/02_evaluate.py --en-baseline  # English only
  python scripts/bird/phase3_gpt/02_evaluate.py --force
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Paths ──────────────────────────────────────────────────────────────────
DEV_EXTRACTED    = ROOT / "data/bird/dev/dev.json"
DEV_ROUNDS       = ROOT / "data/bird/gpt/dev_rounds"
TABLES_JSON      = ROOT / "data/bird/dev/dev_tables.json"
DB_DIR_CANDIDATES = [
    ROOT / "data/bird/dev/dev_databases",
    ROOT / "data/bird/dev_databases",
    ROOT / "data/bird/databases",
]
EVAL_DIR         = ROOT / "data/bird/gpt/eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

ALL_ROUNDS       = [1, 2, 3, 4, 5, 6, 7]
SEED_PCT         = {1: 0, 2: None, 3: 5, 4: 10, 5: 15, 6: 20, 7: 25}
CONTROL_ROUND    = 2

QWEN_MODEL       = "Qwen/Qwen2.5-Coder-7B-Instruct"
FLOAT_TOL        = 1e-3
EXEC_TIMEOUT     = 30
EQUIV_MARGIN     = 0.03
DEFAULT_BATCH_SIZE = int(os.getenv("EA_BATCH_SIZE", "16"))
DEFAULT_SQL_WORKERS = int(os.getenv("EA_SQL_WORKERS", "16"))

# ── Schema formatter ───────────────────────────────────────────────────────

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
    lines = []
    for ti, tbl in enumerate(tables):
        col_defs = ", ".join(f"{c} {t}" for c, t in tbl_cols[ti])
        lines.append(f"CREATE TABLE {tbl} ({col_defs})")
    return "\n".join(lines)


def _load_schemas(p: Path) -> dict:
    return {e["db_id"]: e for e in json.loads(p.read_text(encoding="utf-8"))}


def _find_db_dir() -> Path:
    for p in DB_DIR_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"SQLite database directory not found. Checked: {DB_DIR_CANDIDATES}"
    )


# ── SQL normalisation ──────────────────────────────────────────────────────

def _postprocess_sql(query: str) -> str:
    query = re.sub(r'^```\w*\s*', '', query.strip())
    query = re.sub(r'\s*```$', '', query.strip())
    query = query.replace('> =', '>=').replace('< =', '<=').replace('! =', '!=')
    return query.strip().rstrip(';')


# ── SQLite execution ───────────────────────────────────────────────────────

def _execute_sql(db_path: Path, sql: str) -> tuple[bool, list | None]:
    result: list[Any] = [None, None]

    def _run():
        try:
            con = sqlite3.connect(str(db_path), timeout=5)
            con.text_factory = lambda b: b.decode(errors="ignore")
            cur = con.execute(sql)
            result[0], result[1] = True, cur.fetchall()
            con.close()
        except Exception:
            result[0], result[1] = False, None

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=EXEC_TIMEOUT)
    return (False, None) if t.is_alive() else (result[0], result[1])


# ── Result set comparison ──────────────────────────────────────────────────

def _result_eq(gold: list, pred: list, order_matters: bool) -> bool:
    if not gold and not pred:
        return True
    if len(gold) != len(pred):
        return False
    if not gold or not gold[0]:
        return False
    num_cols = len(gold[0])
    if not pred or len(pred[0]) != num_cols:
        return False

    def _unorder(row):
        return tuple(sorted(str(x) for x in row))

    g = [_unorder(r) for r in gold]
    p = [_unorder(r) for r in pred]
    if order_matters:
        return g == p
    return sorted(g) == sorted(p)


# ── Qwen 2.5 Coder NL2SQL ──────────────────────────────────────────────────

_SYSTEM_SQL = (
    "You are an expert Text-to-SQL translator. "
    "Given a database schema, a question, and optional evidence (domain knowledge), "
    "write a correct SQLite SQL query to answer it. "
    "Return ONLY the SQL query — no explanation, no markdown, no code fence."
)


def _format_input_with_evidence(question: str, evidence: str) -> str:
    """Format question + evidence for NL2SQL model input (BIRD standard)."""
    evidence_clean = evidence.strip()
    if evidence_clean:
        return f"Question: {question}\nEvidence: {evidence_clean}"
    else:
        return f"Question: {question}"


def _nl2sql_messages(question_with_evidence: str, schema: str) -> list[dict]:
    return [
        {"role": "system", "content": _SYSTEM_SQL},
        {"role": "user",   "content": f"Schema:\n{schema}\n\n{question_with_evidence}\n\nSQL:"},
    ]


def _load_qwen(model_id: str = QWEN_MODEL):
    print(f"[model] Loading {model_id} (4-bit NF4) …")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print("[model] Ready.")
    return tokenizer, model


def _generate_sql_batch(
    tokenizer, model, inputs_schemas: list[tuple[str, str]]
) -> list[str]:
    """Batch SQL generation — input is (question_with_evidence, schema)."""
    texts = [
        tokenizer.apply_chat_template(
            _nl2sql_messages(inp, sch), tokenize=False, add_generation_prompt=True
        )
        for inp, sch in inputs_schemas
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
    decoded = [
        tokenizer.decode(out[i][input_len:], skip_special_tokens=True).strip()
        for i in range(len(texts))
    ]
    return decoded


# ── Per-item SQL execution ─────────────────────────────────────────────────

def _exec_item(t: dict) -> dict:
    """Execute predicted SQL vs gold and return EA result."""
    sql_pred = _postprocess_sql(t["sql_pred_raw"])
    db_path = t["db_path"]
    sql_gold = t["sql_gold"]

    pred_ok, pred_res = _execute_sql(db_path, sql_pred)
    gold_ok, gold_res = _execute_sql(db_path, sql_gold)

    ea = False
    if pred_ok and gold_ok and pred_res is not None and gold_res is not None:
        ea = _result_eq(gold_res, pred_res, order_matters=False)

    return {
        "id":        t["id"],
        "round":     t["round"],
        "ea":        ea,
        "sql_pred":  sql_pred,
        "pred_ok":   pred_ok,
        "gold_ok":   gold_ok,
    }


# ── Main evaluation ────────────────────────────────────────────────────────

def evaluate_rounds(
    rounds: list[int | str],
    en_baseline: bool = False,
    force: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    sql_workers: int = DEFAULT_SQL_WORKERS,
) -> None:
    """Run EX evaluation on specified rounds + optionally English baseline."""
    schemas = _load_schemas(TABLES_JSON)
    db_dir = _find_db_dir()
    print(f"[eval] DB directory: {db_dir}")

    # Load dev set
    raw_dev = json.loads(DEV_EXTRACTED.read_text(encoding="utf-8"))
    dev_items = {
        it.get("id", f"bird-dev-{i:05d}"): {
            "id": it.get("id", f"bird-dev-{i:05d}"),
            "db_id": it["db_id"],
            "question": it["question"],
            "evidence": it.get("evidence", ""),
            "sql_gold": it.get("SQL", ""),
            "sql_class": it.get("sql_class", ""),
            "hardness": it.get("hardness", ""),
            "difficulty": it.get("difficulty", ""),
        }
        for i, it in enumerate(raw_dev)
    }
    print(f"[eval] Dev set: {len(dev_items)} items")

    batch_size = max(1, int(batch_size))
    sql_workers = max(1, int(sql_workers))

    # Load Qwen
    tokenizer, model = _load_qwen()
    print(f"[eval] Runtime config: batch_size={batch_size}, sql_workers={sql_workers}")

    all_results = []

    # ── English baseline ───────────────────────────────────────────────────
    if en_baseline:
        print("\n[eval] English baseline")
        en_path = EVAL_DIR / "ea_items_en.json"
        if en_path.exists() and not force:
            print(f"  → cached: {en_path}")
            all_results.extend(json.loads(en_path.read_text(encoding="utf-8")))
        else:
            tasks_en = []
            batch_inputs = []
            item_order = []
            for item_id, item in tqdm(dev_items.items(), desc="gen_en"):
                schema = _compact_ddl(schemas, item["db_id"])
                input_text = _format_input_with_evidence(item["question"], item["evidence"])
                batch_inputs.append((input_text, schema))
                item_order.append(item_id)

                if len(batch_inputs) >= batch_size:
                    preds = _generate_sql_batch(tokenizer, model, batch_inputs)
                    for iid, pred in zip(item_order, preds):
                        tasks_en.append({
                            "id": iid,
                            "round": "en",
                            "sql_pred_raw": pred,
                            "sql_gold": dev_items[iid]["sql_gold"],
                            "db_path": db_dir / f"{dev_items[iid]['db_id']}" / f"{dev_items[iid]['db_id']}.sqlite",
                        })
                    batch_inputs = []
                    item_order = []

            if batch_inputs:
                preds = _generate_sql_batch(tokenizer, model, batch_inputs)
                for iid, pred in zip(item_order, preds):
                    tasks_en.append({
                        "id": iid,
                        "round": "en",
                        "sql_pred_raw": pred,
                        "sql_gold": dev_items[iid]["sql_gold"],
                        "db_path": db_dir / f"{dev_items[iid]['db_id']}" / f"{dev_items[iid]['db_id']}.sqlite",
                    })

            with ThreadPoolExecutor(max_workers=sql_workers) as pool:
                results_en = list(tqdm(
                    pool.map(_exec_item, tasks_en),
                    total=len(tasks_en), desc="exec_en"
                ))

            en_path.write_text(json.dumps(results_en, indent=2, ensure_ascii=False), encoding="utf-8")
            all_results.extend(results_en)
            ea_en = sum(r["ea"] for r in results_en) / len(results_en)
            print(f"  EA(en) = {ea_en:.4f}")

    # ── VI rounds ──────────────────────────────────────────────────────────
    for k in rounds:
        print(f"\n[eval] Round {k}")
        round_dir = DEV_ROUNDS / f"round_{k}"
        trans_path = round_dir / "translations.json"
        if not trans_path.exists():
            print(f"  → missing: {trans_path}")
            continue

        out_path = EVAL_DIR / f"ea_items_r{k}.json"
        if out_path.exists() and not force:
            print(f"  → cached: {out_path}")
            all_results.extend(json.loads(out_path.read_text(encoding="utf-8")))
            continue

        translations = json.loads(trans_path.read_text(encoding="utf-8"))
        trans_map = {t["id"]: t for t in translations}

        tasks_vi = []
        batch_inputs = []
        item_order = []
        for item_id, item in tqdm(dev_items.items(), desc=f"gen_r{k}"):
            trans = trans_map.get(item_id)
            if not trans:
                continue
            schema = _compact_ddl(schemas, item["db_id"])
            input_text = _format_input_with_evidence(
                trans.get("question_vi", item["question"]),
                trans.get("evidence_vi", item["evidence"])
            )
            batch_inputs.append((input_text, schema))
            item_order.append(item_id)

            if len(batch_inputs) >= batch_size:
                preds = _generate_sql_batch(tokenizer, model, batch_inputs)
                for iid, pred in zip(item_order, preds):
                    tasks_vi.append({
                        "id": iid,
                        "round": f"r{k}",
                        "sql_pred_raw": pred,
                        "sql_gold": dev_items[iid]["sql_gold"],
                        "db_path": db_dir / f"{dev_items[iid]['db_id']}" / f"{dev_items[iid]['db_id']}.sqlite",
                    })
                batch_inputs = []
                item_order = []

        if batch_inputs:
            preds = _generate_sql_batch(tokenizer, model, batch_inputs)
            for iid, pred in zip(item_order, preds):
                tasks_vi.append({
                    "id": iid,
                    "round": f"r{k}",
                    "sql_pred_raw": pred,
                    "sql_gold": dev_items[iid]["sql_gold"],
                    "db_path": db_dir / f"{dev_items[iid]['db_id']}" / f"{dev_items[iid]['db_id']}.sqlite",
                })

        with ThreadPoolExecutor(max_workers=sql_workers) as pool:
            results_vi = list(tqdm(
                pool.map(_exec_item, tasks_vi),
                total=len(tasks_vi), desc=f"exec_r{k}"
            ))

        out_path.write_text(json.dumps(results_vi, indent=2, ensure_ascii=False), encoding="utf-8")
        all_results.extend(results_vi)
        ea_vi = sum(r["ea"] for r in results_vi) / len(results_vi)
        print(f"  EA(r{k}) = {ea_vi:.4f}")

    # ── Summary statistics ─────────────────────────────────────────────────
    print("\n[eval] Computing summary statistics …")
    by_round = defaultdict(list)
    for r in all_results:
        by_round[r["round"]].append(r)

    summary = {}
    for rnd, items in sorted(by_round.items()):
        ea_mean = sum(r["ea"] for r in items) / len(items)
        
        # Per sql_class
        by_class = defaultdict(list)
        for r in items:
            item = dev_items[r["id"]]
            by_class[item["sql_class"]].append(r["ea"])
        class_stats = {
            cls: sum(vals) / len(vals) if vals else 0.0
            for cls, vals in by_class.items()
        }
        
        # Per difficulty
        by_diff = defaultdict(list)
        for r in items:
            item = dev_items[r["id"]]
            diff = item.get("difficulty", "unknown")
            by_diff[diff].append(r["ea"])
        diff_stats = {
            d: sum(vals) / len(vals) if vals else 0.0
            for d, vals in by_diff.items()
        }

        summary[rnd] = {
            "ea": round(ea_mean, 4),
            "n": len(items),
            "by_sql_class": {k: round(v, 4) for k, v in class_stats.items()},
            "by_difficulty": {k: round(v, 4) for k, v in diff_stats.items()},
        }

    summary_path = EVAL_DIR / "ea_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  → {summary_path}")

    # ── Statistical tests ──────────────────────────────────────────────────
    if "r1" in by_round:
        tests = {}
        r1_ea = [r["ea"] for r in by_round["r1"]]
        
        for rnd in sorted(by_round.keys()):
            if rnd == "r1":
                continue
            rk_ea = [r["ea"] for r in by_round[rnd]]
            
            # Match by item_id
            matched_r1 = []
            matched_rk = []
            id_to_r1 = {r["id"]: r["ea"] for r in by_round["r1"]}
            id_to_rk = {r["id"]: r["ea"] for r in by_round[rnd]}
            for iid in id_to_r1:
                if iid in id_to_rk:
                    matched_r1.append(id_to_r1[iid])
                    matched_rk.append(id_to_rk[iid])
            
            if len(matched_r1) > 10:
                # Convert bool labels to numeric before arithmetic for Wilcoxon.
                rk_arr = np.array(matched_rk, dtype=np.int32)
                r1_arr = np.array(matched_r1, dtype=np.int32)
                diff = rk_arr - r1_arr
                stat, pval = wilcoxon(diff, alternative='two-sided')
                tests[rnd] = {
                    "n_matched": len(matched_r1),
                    "mean_diff": round(float(np.mean(diff)), 4),
                    "wilcoxon_stat": float(stat),
                    "p_value": float(pval),
                }

        tests_path = EVAL_DIR / "ea_tests.json"
        tests_path.write_text(json.dumps(tests, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  → {tests_path}")

    print("\n[eval] Done.")


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="BIRD Phase 3: Evaluate EX (execution accuracy) per round"
    )
    parser.add_argument(
        "--rounds", "-r", type=int, nargs="+", default=ALL_ROUNDS,
        help=f"Round numbers to evaluate (default: {ALL_ROUNDS})",
    )
    parser.add_argument(
        "--en-baseline", action="store_true",
        help="Also evaluate English baseline (question + evidence)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite cached ea_items_*.json files",
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help=f"Generation batch size (default: {DEFAULT_BATCH_SIZE}, or EA_BATCH_SIZE env)",
    )
    parser.add_argument(
        "--sql-workers", type=int, default=DEFAULT_SQL_WORKERS,
        help=f"Parallel SQL workers (default: {DEFAULT_SQL_WORKERS}, or EA_SQL_WORKERS env)",
    )
    args = parser.parse_args()

    evaluate_rounds(
        rounds=args.rounds,
        en_baseline=args.en_baseline,
        force=args.force,
        batch_size=args.batch_size,
        sql_workers=args.sql_workers,
    )


if __name__ == "__main__":
    main()
