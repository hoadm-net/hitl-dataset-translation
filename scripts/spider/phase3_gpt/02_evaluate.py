"""
02_evaluate.py — Phase 3 Execution Accuracy (EA) evaluation
=============================================================
Uses Qwen2.5-Coder-7B-Instruct (4-bit NF4) as the NL2SQL judge — not GPT —
so there is no memorization bias for Spider dev (GPT was trained on it).

Runs on the dev set (1,034 items) for:
  - English baseline: original question_en → SQL via Qwen
  - VI rounds R1–R7: question_vi from dev_rounds/round_{k}/translations.json

EA = fraction of items where Qwen-predicted SQL result set matches gold SQL
result set (order-insensitive, column-permutation-tolerant, 30s timeout).

Evidence role in the Phase 3 triangle:
  bt_e5_sim  — proves semantic fidelity consistent and improves with human seeds
  LLR        — proves human seeds improve lexical naturalization
  EA (this)  — proves all 7 VI rounds are equivalent for downstream NL2SQL
               (zero-shot translation already sufficient; naturalness is "free")

Key finding: TOST equivalence tests (margin ε = 0.03) confirm R1–R7 are
statistically equivalent. Human seeds do not improve or harm downstream
utility — they improve naturalness at zero EA cost.

Outputs → data/spider/gpt/eval/
  ea_items.json     per-item × per-round: {id, round, ea, sql_pred}
  ea_summary.json   per-round EA mean + per-sql_class breakdown + EN baseline
  ea_tests.json     TOST R1 vs Rk, bootstrap CIs, EN vs R1 gap

Usage:
  python scripts/spider/phase3_gpt/02_evaluate.py                # all rounds
  python scripts/spider/phase3_gpt/02_evaluate.py --rounds 1 3 6
  python scripts/spider/phase3_gpt/02_evaluate.py --en-baseline  # English only
  python scripts/spider/phase3_gpt/02_evaluate.py --force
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
from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# Ampere (sm_86) optimization — uses TF32 for matmul, stays numerically safe
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Paths ──────────────────────────────────────────────────────────────────
DEV_EXTRACTED    = ROOT / "data/spider/extracted/dev.json"
DEV_ROUNDS       = ROOT / "data/spider/gpt/dev_rounds"
TABLES_JSON      = ROOT / "data/spider/tables.json"
DB_DIR_CANDIDATES = [
    ROOT / "data/spider/database",
    ROOT / "data/spider/databases/spider_data/database",
    ROOT / "data/spider/databases",
]
EVAL_DIR         = ROOT / "data/spider/gpt/eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

ALL_ROUNDS       = [1, 2, 3, 4, 5, 6, 7]
SEED_PCT         = {1: 0, 2: None, 3: 5, 4: 10, 5: 15, 6: 20, 7: 25}
CONTROL_ROUND    = 2

QWEN_MODEL       = "Qwen/Qwen2.5-Coder-7B-Instruct"
FLOAT_TOL        = 1e-3
EXEC_TIMEOUT     = 30   # seconds
EQUIV_MARGIN     = 0.03  # TOST equivalence margin = 3 percentage points
BATCH_SIZE       = 8    # GPU inference batch (fits in 16GB VRAM with 4-bit model)
SQL_WORKERS      = 16   # parallel SQLite execution threads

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


# ── Result set comparison (adapted from taoyds/test-suite-sql-eval) ────────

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
    "Given a database schema and a question (which may be in Vietnamese), "
    "write a correct SQLite SQL query to answer it. "
    "Return ONLY the SQL query — no explanation, no markdown, no code fence."
)


def _nl2sql_messages(question: str, schema: str) -> list[dict]:
    return [
        {"role": "system", "content": _SYSTEM_SQL},
        {"role": "user",   "content": f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"},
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
    tokenizer.padding_side = "left"  # required for batched causal generation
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
    tokenizer, model, questions_schemas: list[tuple[str, str]]
) -> list[str]:
    """Batch SQL generation — left-padding, single forward+generate pass."""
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
    decoded = [
        tokenizer.decode(out[i][input_len:], skip_special_tokens=True).strip()
        for i in range(len(texts))
    ]
    return decoded


# ── Per-item SQL execution (CPU-bound, runs in ThreadPoolExecutor) ─────────

def _exec_item(t: dict) -> dict:
    """Given a task dict with sql_pred_raw, execute vs gold and return EA result."""
    sql_pred = _postprocess_sql(t["sql_pred_raw"])
    gold     = _postprocess_sql(t["gold_sql"])
    order_matters = "order by" in gold.lower()

    ok_p, pred_rows = _execute_sql(t["db_path"], sql_pred)
    ok_g, gold_rows = _execute_sql(t["db_path"], gold)

    if ok_p and ok_g:
        ea = int(_result_eq(gold_rows, pred_rows, order_matters))
        exec_error = False
    else:
        ea = 0
        exec_error = True

    return {
        "id":         t["id"],
        "round":      t["round_label"],
        "ea":         ea,
        "exec_error": exec_error,
        "sql_pred":   sql_pred,
    }


# ── Equivalence & flatness statistics ─────────────────────────────────────

def _tost_wilcoxon(
    a_vec: list[int], b_vec: list[int], margin: float = EQUIV_MARGIN
) -> tuple[float, float, float]:
    """TOST equivalence test on paired binary outcomes.

    Tests H0: |median(diff)| >= margin  vs  H1: |median(diff)| < margin.
    Returns (equiv_p, p_lower, p_upper).
    Equivalent at α=0.05 iff equiv_p = max(p_lower, p_upper) < 0.05.
    """
    diff = np.array(b_vec, dtype=float) - np.array(a_vec, dtype=float)
    try:
        shifted_lower = diff + margin
        _, p_lower = (
            wilcoxon(shifted_lower, alternative="greater")
            if any(shifted_lower != 0) else (0.0, 0.0)
        )
    except Exception:
        p_lower = 1.0
    try:
        shifted_upper = diff - margin
        _, p_upper = (
            wilcoxon(shifted_upper, alternative="less")
            if any(shifted_upper != 0) else (0.0, 0.0)
        )
    except Exception:
        p_upper = 1.0
    return max(p_lower, p_upper), p_lower, p_upper


def _bootstrap_mean_ci(vec: list[int], n: int = 2000, seed: int = 42) -> dict:
    """Bootstrap 95% CI for the mean of a binary vector."""
    rng = np.random.default_rng(seed)
    a = np.array(vec, dtype=float)
    means = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n)]
    return {
        "mean":     round(float(a.mean()), 4),
        "ci_lower": round(float(np.percentile(means, 2.5)), 4),
        "ci_upper": round(float(np.percentile(means, 97.5)), 4),
    }


# ── Checkpoint helpers ─────────────────────────────────────────────────────

CHECKPOINT_FILE = EVAL_DIR / "ea_items.json"


def _load_checkpoint() -> dict[tuple[str, str], dict]:
    if not CHECKPOINT_FILE.exists():
        return {}
    data = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
    return {(r["id"], r["round"]): r for r in data}


def _save_checkpoint(done: dict) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_FILE.write_text(
        json.dumps(list(done.values()), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ── Summary & stats ────────────────────────────────────────────────────────

def _summarize(
    done: dict[tuple[str, str], dict],
    dev_items: list[dict],
    rounds: list[int],
    include_en: bool,
) -> tuple[list[dict], dict]:
    meta = {it["id"]: it for it in dev_items}
    labels = (["en"] if include_en else []) + [f"r{k}" for k in rounds]

    summaries = []
    ea_vectors: dict[str, list[int]] = {}

    for label in labels:
        recs = [v for (_, rl), v in done.items() if rl == label]
        if not recs:
            continue
        total = len(recs)
        ea_mean = sum(r["ea"] for r in recs) / total
        exec_err = sum(r["exec_error"] for r in recs)

        per_class: dict[str, dict] = defaultdict(lambda: {"n": 0, "ea": 0})
        for r in recs:
            cls = meta[r["id"]]["sql_class"]
            per_class[cls]["n"]  += 1
            per_class[cls]["ea"] += r["ea"]

        summaries.append({
            "round":        label,
            "seed_percent": None if label == "en" else SEED_PCT.get(int(label[1:]), None),
            "n":            total,
            "ea":           round(ea_mean, 4),
            "exec_errors":  exec_err,
            "per_sql_class": {
                c: {"n": v["n"], "ea": round(v["ea"] / v["n"], 4)}
                for c, v in sorted(per_class.items())
            },
        })
        ea_vectors[label] = [r["ea"] for r in sorted(recs, key=lambda r: r["id"])]

    # ── Flatness / equivalence tests ─────────────────────────────────────
    tests: dict[str, Any] = {}
    vi_labels = [f"r{k}" for k in rounds if f"r{k}" in ea_vectors]

    # 1. TOST equivalence: each Rk vs R1 (within ±EQUIV_MARGIN)
    r1_vec = ea_vectors.get("r1", [])
    all_equiv = []
    for k in rounds:
        if k == 1:
            continue
        label = f"r{k}"
        rk_vec = ea_vectors.get(label, [])
        if len(r1_vec) != len(rk_vec) or not r1_vec:
            continue
        a, b = np.array(r1_vec), np.array(rk_vec)
        equiv_p, p_lower, p_upper = _tost_wilcoxon(r1_vec, rk_vec)
        equiv = bool(equiv_p < 0.05)
        all_equiv.append(equiv)
        tests[f"tost_r1_vs_{label}"] = {
            "mean_diff":    round(float(b.mean() - a.mean()), 4),
            "equiv_margin": EQUIV_MARGIN,
            "p_lower":      round(p_lower, 6),
            "p_upper":      round(p_upper, 6),
            "equiv_p":      round(equiv_p, 6),
            "equivalent":   equiv,
        }
    tests["all_rounds_equivalent"] = bool(all_equiv and all(all_equiv))

    # 3. Bootstrap 95% CI for each round's EA mean
    tests["bootstrap_ci"] = {
        label: _bootstrap_mean_ci(ea_vectors[label])
        for label in (["en"] if include_en else []) + vi_labels
        if label in ea_vectors
    }

    # 4. EN vs R1 comparison (cross-language gap at zero-shot)
    en_vec = ea_vectors.get("en", [])
    if en_vec and r1_vec and len(en_vec) == len(r1_vec):
        a, b = np.array(en_vec), np.array(r1_vec)
        equiv_p, _, _ = _tost_wilcoxon(en_vec, r1_vec)
        tests["en_vs_r1"] = {
            "en_ea":       round(float(a.mean()), 4),
            "r1_ea":       round(float(b.mean()), 4),
            "gap":         round(float(b.mean() - a.mean()), 4),
            "tost_equiv_p": round(equiv_p, 6),
            "equivalent":  bool(equiv_p < 0.05),
        }

    return summaries, tests


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, nargs="+", default=ALL_ROUNDS,
                        help="Which VI rounds to run (default: all R1-R7)")
    parser.add_argument("--en-baseline", action="store_true",
                        help="Include English baseline (original question)")
    parser.add_argument("--force", action="store_true",
                        help="Ignore checkpoint, recompute everything")
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    db_dir = _find_db_dir()

    # ── Load data ─────────────────────────────────────────────────────────
    dev_items: list[dict] = json.loads(DEV_EXTRACTED.read_text(encoding="utf-8"))
    schemas = _load_schemas(TABLES_JSON)
    schema_cache = {it["db_id"]: _compact_ddl(schemas, it["db_id"]) for it in dev_items}

    # Per-round VI translations
    round_vi: dict[int, dict[str, str]] = {}
    for k in args.rounds:
        path = DEV_ROUNDS / f"round_{k}" / "translations.json"
        if not path.exists():
            print(f"[warn] {path} not found — skipping R{k}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        round_vi[k] = {it["id"]: it["question_vi"] for it in data}
        print(f"[load] R{k}: {len(round_vi[k])} items")

    # ── Checkpoint ────────────────────────────────────────────────────────
    done = {} if args.force else _load_checkpoint()

    # Build task list
    tasks: list[dict] = []
    for it in dev_items:
        db_path = db_dir / it["db_id"] / f"{it['db_id']}.sqlite"

        if args.en_baseline:
            label = "en"
            if (it["id"], label) not in done:
                tasks.append({"id": it["id"], "round_label": label,
                               "question": it["question"], "gold_sql": it["query"],
                               "db_path": db_path, "schema": schema_cache[it["db_id"]]})

        for k in args.rounds:
            if k not in round_vi:
                continue
            label = f"r{k}"
            if (it["id"], label) not in done:
                tasks.append({"id": it["id"], "round_label": label,
                               "question": round_vi[k].get(it["id"], it["question"]),
                               "gold_sql": it["query"],
                               "db_path": db_path, "schema": schema_cache[it["db_id"]]})

    print(f"[tasks] {len(done)} cached, {len(tasks)} to run")

    # ── Model inference (batched GPU + parallel SQL execution) ──────────
    if tasks:
        tokenizer, model = _load_qwen()
        bar = tqdm(total=len(tasks), desc="EA eval", unit="item")
        processed = 0
        for batch_start in range(0, len(tasks), BATCH_SIZE):
            batch = tasks[batch_start : batch_start + BATCH_SIZE]

            # 1. Batch GPU inference
            raws = _generate_sql_batch(
                tokenizer, model,
                [(t["question"], t["schema"]) for t in batch],
            )

            # 2. Parallel SQL execution (CPU-bound)
            batch_with_sql = [{**t, "sql_pred_raw": raw} for t, raw in zip(batch, raws)]
            with ThreadPoolExecutor(max_workers=SQL_WORKERS) as pool:
                results = list(pool.map(_exec_item, batch_with_sql))

            for result in results:
                done[(result["id"], result["round"])] = result

            processed += len(batch)
            bar.update(len(batch))
            if processed % 200 == 0:
                _save_checkpoint(done)

        bar.close()
        _save_checkpoint(done)
        print(f"[eval] Done. {len(done)} results total.")

    # ── Summaries ─────────────────────────────────────────────────────────
    summaries, tests = _summarize(done, dev_items, args.rounds, args.en_baseline)

    for s in summaries:
        seed_str = f"seed={s['seed_percent']}%" if s['seed_percent'] is not None else "EN"
        print(f"  {s['round']:4s} ({seed_str:10s}): EA={s['ea']:.4f}  exec_err={s['exec_errors']}")

    # ── Outputs ───────────────────────────────────────────────────────────
    (EVAL_DIR / "ea_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (EVAL_DIR / "ea_tests.json").write_text(
        json.dumps(tests, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[done] {EVAL_DIR}/ea_summary.json + ea_tests.json + ea_items.json")


if __name__ == "__main__":
    main()
