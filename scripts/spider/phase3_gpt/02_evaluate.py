"""
03_evaluate.py — Phase 3 Spider Translation Quality Evaluation

Execution Consistency (EC) metric: call GPT-5.4-nano as a NL2SQL model on the
fixed 1,732-item eval set (Pool\L5) using question_vi from each of the 6 rounds.
Execute predicted SQL vs gold SQL on local SQLite DBs and compare result sets.

Statistical tests:
  - McNemar (adjacent round pairs R_k vs R_{k+1}, k=0..4)
  - Bootstrap 95% CI (N=1,000) on EC difference per adjacent pair
  - Saturation curve fit: EC(k) = c + a*(1−e^{−b·k})

Outputs → data/spider/gpt/eval/
  ec_results.json        per-item × per-round: {id, round, ec, sql_pred, similarity_score}
  ec_summary.json        aggregate EC + per-sql_class breakdown per round
  statistical_tests.json McNemar p-values, bootstrap CIs, saturation curve params

Usage:
  python scripts/spider/phase3_gpt/03_evaluate.py [--workers N] [--force]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import chi2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.gpt_client import responses_completion  # noqa: E402

# ── Paths ──────────────────────────────────────────────────────────────────
GPT_DIR          = ROOT / "data/spider/gpt"
EVAL_DIR         = GPT_DIR / "eval"
EXTRACTED_TRAIN  = ROOT / "data/spider/extracted/train.json"
TABLES_JSON      = ROOT / "data/spider/tables.json"
DB_DIR           = ROOT / "data/spider/database"
EVAL_IDS_SOURCE  = GPT_DIR / "round_7/samples_with_fewshot.json"

ROUNDS           = [1, 3, 4, 5, 6, 7]  # R1=zero-shot, R3-R7=human few-shot
SEED_PERCENTS    = [0, 5, 10, 15, 20, 25]
MODEL            = "gpt-5.4-nano"
FLOAT_TOL        = 1e-3
BOOTSTRAP_N      = 1_000
EXEC_TIMEOUT     = 30  # seconds per SQL execution

# ── Compact DDL schema formatter ───────────────────────────────────────────
_TYPE_MAP = {
    "text": "TEXT",
    "number": "REAL",
    "time": "TEXT",
    "boolean": "INT",
    "others": "TEXT",
}


def _compact_ddl(schemas: dict, db_id: str) -> str:
    """Return compact DDL: one CREATE TABLE line per table with typed columns."""
    s = schemas[db_id]
    tables    = s["table_names_original"]
    cols      = s["column_names_original"]   # list of [tbl_idx, col_name]
    col_types = s["column_types"]

    tbl_cols: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for i, (tbl_idx, col_name) in enumerate(cols):
        if tbl_idx < 0:
            continue  # skip the wildcard '*' entry
        sql_type = _TYPE_MAP.get(col_types[i], "TEXT")
        tbl_cols[tbl_idx].append((col_name, sql_type))

    lines = []
    for ti, tbl in enumerate(tables):
        col_defs = ", ".join(f"{c} {t}" for c, t in tbl_cols[ti])
        lines.append(f"CREATE TABLE {tbl} ({col_defs})")
    return "\n".join(lines)


def _load_schemas(tables_json: Path) -> dict:
    """Load tables.json → dict keyed by db_id."""
    raw = json.loads(tables_json.read_text(encoding="utf-8"))
    return {entry["db_id"]: entry for entry in raw}


# ── SQLite execution (adapted from taoyds/test-suite-sql-eval) ────────────

def _postprocess_sql(query: str) -> str:
    """Normalize SQL operator spacing (from official Spider eval)."""
    query = query.replace('> =', '>=').replace('< =', '<=').replace('! =', '!=')
    # Strip markdown code fences if GPT wraps output
    query = re.sub(r'^```\w*\s*', '', query.strip())
    query = re.sub(r'\s*```$', '', query.strip())
    return query.strip()


def _execute_sql(db_path: Path, sql: str) -> tuple[bool, list | None]:
    """Execute SQL on SQLite with a hard timeout. Returns (success, rows)."""
    result: list[Any] = [None, None]  # [success, rows]

    def _run():
        try:
            con = sqlite3.connect(str(db_path), timeout=5)
            con.text_factory = lambda b: b.decode(errors="ignore")
            con.row_factory = None
            cur = con.execute(sql)
            rows = cur.fetchall()
            con.close()
            result[0], result[1] = True, rows
        except Exception:
            result[0], result[1] = False, None

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=EXEC_TIMEOUT)
    if t.is_alive():
        return False, None  # timed out
    return result[0], result[1]


# ── Result set comparison (adapted from taoyds/test-suite-sql-eval) ─────────

def _unorder_row(row: tuple) -> tuple:
    """Sort values within a row for column-permutation-insensitive comparison."""
    return tuple(sorted(row, key=lambda x: str(x) + str(type(x))))


def _multiset_eq(l1: list, l2: list) -> bool:
    """Check if two lists are equal as multisets (bags)."""
    if len(l1) != len(l2):
        return False
    d: dict = defaultdict(int)
    for e in l1:
        d[e] += 1
    for e in l2:
        d[e] -= 1
        if d[e] < 0:
            return False
    return True


def _get_constraint_permutation(tab1_sets_by_columns: list, result2: list):
    """Constrain column permutation space using sampled rows (official eval)."""
    num_cols = len(result2[0])
    perm_constraints = [{i for i in range(num_cols)} for _ in range(num_cols)]
    if num_cols <= 3:
        return product(*perm_constraints)
    for _ in range(20):
        random_row = random.choice(result2)
        for col1 in range(num_cols):
            for col2 in set(perm_constraints[col1]):
                if random_row[col2] not in tab1_sets_by_columns[col1]:
                    perm_constraints[col1].discard(col2)
    return product(*perm_constraints)


def _result_eq(result1: list, result2: list, order_matters: bool) -> bool:
    """
    Check if two result sets are semantically equivalent.
    Adapted from taoyds/test-suite-sql-eval exec_eval.py.
    Handles column permutations and bag semantics.
    """
    if len(result1) == 0 and len(result2) == 0:
        return True
    if len(result1) != len(result2):
        return False
    if not result1 or not result2:
        return False

    num_cols = len(result1[0])
    if len(result2[0]) != num_cols:
        return False

    # Quick reject: compare bags of unordered rows
    s1 = [_unorder_row(r) for r in result1]
    s2 = [_unorder_row(r) for r in result2]
    if order_matters:
        if s1 != s2:
            return False
    else:
        if set(s1) != set(s2):
            return False

    # Try column permutations to find an alignment that works
    tab1_sets = [{r[i] for r in result1} for i in range(num_cols)]
    for perm in _get_constraint_permutation(tab1_sets, result2):
        if len(perm) != len(set(perm)):
            continue
        if num_cols == 1:
            result2_perm = result2
        else:
            result2_perm = [tuple(r[i] for i in perm) for r in result2]
        if order_matters:
            if result1 == result2_perm:
                return True
        else:
            if set(result1) == set(result2_perm) and _multiset_eq(result1, result2_perm):
                return True
    return False


# ── GPT NL2SQL ─────────────────────────────────────────────────────────────

_SYSTEM_NL2SQL = (
    "You are an expert text-to-SQL translator. "
    "Given a database schema and a user question in Vietnamese (Tiếng Việt), "
    "generate the correct SQLite SQL query.\n"
    "Return ONLY the SQL query — no explanation, no markdown, no code block."
)


def _nl2sql_prompt(question_vi: str, schema_text: str) -> str:
    return (
        f"Schema:\n{schema_text}\n\n"
        f"Question (Tiếng Việt): {question_vi}\n\n"
        "SQL query:"
    )


def _evaluate_one(
    item_id: str,
    round_k: int,
    question_vi: str,
    similarity_score: float,
    gold_sql: str,
    db_path: Path,
    schema_text: str,
) -> dict:
    """Single-item evaluation: predict SQL → execute → compare."""
    sql_pred_raw = responses_completion(
        _SYSTEM_NL2SQL,
        _nl2sql_prompt(question_vi, schema_text),
        model=MODEL,
    )
    sql_pred = _postprocess_sql(sql_pred_raw)
    gold_sql  = _postprocess_sql(gold_sql)

    # order matters only if gold has ORDER BY (official Spider convention)
    order_matters = 'order by' in gold_sql.lower()

    ok_pred, pred_rows = _execute_sql(db_path, sql_pred)
    ok_gold, gold_rows = _execute_sql(db_path, gold_sql)

    if ok_pred and ok_gold:
        ec = int(_result_eq(gold_rows, pred_rows, order_matters=order_matters))
        exec_error = False
    else:
        ec = 0
        exec_error = True

    return {
        "id":              item_id,
        "round":           round_k,
        "ec":              ec,
        "exec_error":      exec_error,
        "sql_pred":        sql_pred,
        "similarity_score": similarity_score,
    }


# ── Statistics ─────────────────────────────────────────────────────────────

def _mcnemar(a_vec: list[int], b_vec: list[int]) -> float:
    """McNemar test p-value comparing two binary outcome vectors."""
    # b = A correct, B wrong; c = A wrong, B correct
    b = sum(1 for x, y in zip(a_vec, b_vec) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(a_vec, b_vec) if x == 0 and y == 1)
    denom = b + c
    if denom == 0:
        return 1.0  # no discordant pairs → no difference
    stat = (abs(b - c) - 1) ** 2 / denom  # with continuity correction
    return float(1 - chi2.cdf(stat, df=1))


def _bootstrap_ci(a_vec: list[int], b_vec: list[int], n: int = BOOTSTRAP_N, seed: int = 42) -> dict:
    """Bootstrap 95% CI on EC_b - EC_a."""
    rng = np.random.default_rng(seed)
    a = np.array(a_vec)
    b = np.array(b_vec)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(a), size=len(a))
        diffs.append(b[idx].mean() - a[idx].mean())
    diffs = np.array(diffs)
    return {
        "mean_diff": float(b.mean() - a.mean()),
        "ci_lower":  float(np.percentile(diffs, 2.5)),
        "ci_upper":  float(np.percentile(diffs, 97.5)),
    }


def _saturation_curve(ec_per_round: list[float]) -> dict:
    """Fit EC(k) = c + a*(1-exp(-b*k)) over k in SEED_PERCENTS."""
    x = np.array(SEED_PERCENTS, dtype=float)
    y = np.array(ec_per_round, dtype=float)

    def model(k, a, b, c):
        return c + a * (1.0 - np.exp(-b * k))

    try:
        popt, _ = curve_fit(
            model, x, y,
            p0=[0.1, 0.1, y[0]],
            bounds=([0, 0, 0], [1, 10, 1]),
            maxfev=5_000,
        )
        a, b, c = popt
        y_pred = model(x, *popt)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 1.0
        return {"a": float(a), "b": float(b), "c": float(c), "r_squared": round(r2, 4)}
    except Exception as exc:
        return {"error": str(exc)}


# ── Checkpoint helpers ─────────────────────────────────────────────────────

CHECKPOINT = EVAL_DIR / "ec_results.json"


def _load_checkpoint() -> dict[tuple[str, int], dict]:
    """Load existing results keyed by (id, round)."""
    if not CHECKPOINT.exists():
        return {}
    records = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    return {(r["id"], r["round"]): r for r in records}


def _save_checkpoint(done: dict[tuple[str, int], dict]) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    records = list(done.values())
    CHECKPOINT.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Spider EC evaluation")
    parser.add_argument("--workers", type=int, default=10,
                        help="ThreadPoolExecutor max_workers (default: 10)")
    parser.add_argument("--force", action="store_true",
                        help="Recompute all items, ignore existing checkpoint")
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load static data ──────────────────────────────────────────────────
    print("[load] eval IDs …")
    eval_ids: set[str] = {
        it["id"]
        for it in json.loads(EVAL_IDS_SOURCE.read_text(encoding="utf-8"))
    }
    print(f"       {len(eval_ids)} eval items")

    print("[load] extracted train metadata …")
    meta: dict[str, dict] = {}
    for it in json.loads(EXTRACTED_TRAIN.read_text(encoding="utf-8")):
        if it["id"] in eval_ids:
            meta[it["id"]] = {
                "db_id":     it["db_id"],
                "sql_gold":  it["query"],
                "sql_class": it["sql_class"],
            }

    print("[load] schemas …")
    schemas = _load_schemas(TABLES_JSON)

    print("[load] per-round translations …")
    # round_vi[k][id] = {question_vi, similarity_score}
    round_vi: dict[int, dict[str, dict]] = {}
    for k in ROUNDS:
        path = GPT_DIR / f"round_{k}/translations.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        round_vi[k] = {
            it["id"]: {"question_vi": it["question_vi"], "similarity_score": it["similarity_score"]}
            for it in data
            if it["id"] in eval_ids
        }
        print(f"       round_{k}: {len(round_vi[k])} eval items loaded")

    # Build the full task list
    tasks: list[dict] = []
    for k in ROUNDS:
        for item_id in sorted(eval_ids):
            if item_id not in round_vi[k]:
                continue
            if item_id not in meta:
                continue
            tasks.append({
                "item_id":          item_id,
                "round_k":          k,
                "question_vi":      round_vi[k][item_id]["question_vi"],
                "similarity_score": round_vi[k][item_id]["similarity_score"],
                "gold_sql":         meta[item_id]["sql_gold"],
                "db_id":            meta[item_id]["db_id"],
                "sql_class":        meta[item_id]["sql_class"],
            })

    print(f"\n[tasks] {len(tasks)} total evaluation tasks ({len(eval_ids)} items × {len(ROUNDS)} rounds)")

    # Pre-build schema texts
    schema_cache: dict[str, str] = {}
    for t in tasks:
        db_id = t["db_id"]
        if db_id not in schema_cache:
            schema_cache[db_id] = _compact_ddl(schemas, db_id)

    # ── Checkpoint resume ─────────────────────────────────────────────────
    done: dict[tuple[str, int], dict] = {} if args.force else _load_checkpoint()
    pending = [t for t in tasks if (t["item_id"], t["round_k"]) not in done]
    print(f"[checkpoint] {len(done)} already done, {len(pending)} remaining")

    if pending:
        print(f"[evaluate] Starting with {args.workers} workers …")

        def _run(t: dict) -> dict:
            db_path = DB_DIR / t["db_id"] / f"{t['db_id']}.sqlite"
            return _evaluate_one(
                t["item_id"], t["round_k"], t["question_vi"],
                t["similarity_score"], t["gold_sql"],
                db_path, schema_cache[t["db_id"]],
            )

        save_every = 50
        counter = 0

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run, t): t for t in pending}
            bar = tqdm(as_completed(futures), total=len(pending), unit="item")
            for fut in bar:
                result = fut.result()
                done[(result["id"], result["round"])] = result
                counter += 1
                if counter % save_every == 0:
                    _save_checkpoint(done)
                    bar.set_postfix(saved=counter)

        _save_checkpoint(done)
        print(f"[evaluate] Done. {len(done)} results saved.")

    # ── Compute summaries ─────────────────────────────────────────────────
    print("[summary] Aggregating results …")

    # Organise by round
    by_round: dict[int, dict[str, dict]] = defaultdict(dict)
    for (item_id, round_k), rec in done.items():
        by_round[round_k][item_id] = rec

    # Per-round, per-class breakdowns
    summaries = []
    ec_per_round: list[float] = []
    for k in ROUNDS:
        records = list(by_round[k].values())
        total = len(records)
        ec_total = sum(r["ec"] for r in records)
        ec_mean  = ec_total / total if total else 0.0
        ec_per_round.append(ec_mean)

        exec_errors = sum(r["exec_error"] for r in records)
        mean_sim    = sum(r["similarity_score"] for r in records) / total if total else 0.0

        per_class: dict[str, dict] = defaultdict(lambda: {"total": 0, "ec_sum": 0})
        for item_id, rec in by_round[k].items():
            cls = meta[item_id]["sql_class"]
            per_class[cls]["total"]  += 1
            per_class[cls]["ec_sum"] += rec["ec"]

        class_breakdown = {
            cls: {
                "count": v["total"],
                "ec":    round(v["ec_sum"] / v["total"], 4) if v["total"] else 0.0,
            }
            for cls, v in sorted(per_class.items())
        }

        summaries.append({
            "round":            k,
            "seed_percent":     SEED_PERCENTS[k],
            "items_evaluated":  total,
            "ec":               round(ec_mean, 4),
            "exec_errors":      exec_errors,
            "mean_similarity":  round(mean_sim, 4),
            "per_sql_class":    class_breakdown,
        })
        print(f"  round_{k} (seed={SEED_PERCENTS[k]}%): EC={ec_mean:.4f}, "
              f"exec_errors={exec_errors}, mean_sim={mean_sim:.4f}")

    # ── Statistical tests ─────────────────────────────────────────────────
    print("[stats] Running statistical tests …")

    # Build per-item EC vectors per round (ordered by eval_ids for alignment)
    ordered_ids = sorted(eval_ids)
    ec_vectors: dict[int, list[int]] = {}
    for k in ROUNDS:
        ec_vectors[k] = [by_round[k].get(iid, {}).get("ec", 0) for iid in ordered_ids]

    tests = {"mcnemar": [], "bootstrap_ci": [], "saturation_curve": None}

    for k in range(len(ROUNDS) - 1):
        pair_label = f"round_{k}_vs_round_{k+1}"
        a_vec = ec_vectors[k]
        b_vec = ec_vectors[k + 1]

        pval = _mcnemar(a_vec, b_vec)
        ci   = _bootstrap_ci(a_vec, b_vec)

        tests["mcnemar"].append({"comparison": pair_label, "p_value": round(pval, 6)})
        tests["bootstrap_ci"].append({"comparison": pair_label, **ci})

        print(f"  McNemar {pair_label}: p={pval:.4f}  "
              f"EC diff={ci['mean_diff']:+.4f} "
              f"[{ci['ci_lower']:+.4f}, {ci['ci_upper']:+.4f}]")

    sat = _saturation_curve(ec_per_round)
    tests["saturation_curve"] = {
        "formula": "EC(k) = c + a*(1 - exp(-b*k))",
        "x_values": SEED_PERCENTS,
        "y_values": [round(v, 4) for v in ec_per_round],
        **sat,
    }
    print(f"  Saturation curve: a={sat.get('a', 'n/a'):.4f}  "
          f"b={sat.get('b', 'n/a'):.4f}  "
          f"c={sat.get('c', 'n/a'):.4f}  "
          f"R²={sat.get('r_squared', 'n/a')}")

    # ── Write outputs ──────────────────────────────────────────────────────
    print("[write] Saving outputs …")

    (EVAL_DIR / "ec_results.json").write_text(
        json.dumps(list(done.values()), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (EVAL_DIR / "ec_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (EVAL_DIR / "statistical_tests.json").write_text(
        json.dumps(tests, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n[done] Results in {EVAL_DIR}")
    print(f"  ec_results.json      {len(done)} records")
    print(f"  ec_summary.json      {len(summaries)} rounds")
    print(f"  statistical_tests.json")


if __name__ == "__main__":
    main()
