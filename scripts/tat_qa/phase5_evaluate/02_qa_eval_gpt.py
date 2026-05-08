"""
Phase 5 — TAT-QA: Question-Answering Evaluation via GPT (Translation Quality)

Evaluates translation conditions by measuring whether translated Vietnamese
questions still elicit correct answers from GPT (zero-shot, no context).

Backbone: gpt-5.4-nano (OpenAI Responses API, reasoning=none)
Context:  English table + English paragraphs (unchanged)
Question: Vietnamese (per condition)

Conditions:
  mt       : MADLAD-400-3B-MT baseline
  zeroshot : GPT zero-shot translation (round 1)
  gpt_r5   : GPT with L3 exemplars (round 5)
  oss      : Fine-tuned Qwen2.5-7B-Instruct (OSS Hybrid)

Metrics (official TAT-QA metric — tatqa_metric.py):
  EM   — normalized exact match
  F1   — token-level F1 with optimal multi-span alignment
         (for arithmetic/count types, F1 = EM per official spec)

TOST equivalence test (ε = 0.02) on F1: oss vs gpt_r5.

Inputs:
  data/tat_qa/baselines/madlad_dev.json
  data/tat_qa/gpt/dev_rounds/round_1/translations.json
  data/tat_qa/gpt/dev_rounds/round_5/translations.json
  data/tat_qa/oss/oss_dev.json
  data/tat_qa/extracted/dev.json  (gold answers + context)

Output: data/tat_qa/phase5/results_gpt.json

Usage:
  python scripts/tat_qa/phase5_evaluate/02_qa_eval_gpt.py
  python scripts/tat_qa/phase5_evaluate/02_qa_eval_gpt.py --condition mt oss
  python scripts/tat_qa/phase5_evaluate/02_qa_eval_gpt.py --dry-run
  python scripts/tat_qa/phase5_evaluate/02_qa_eval_gpt.py --max-items 100
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

# Official TAT-QA metric
_EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_EVAL_DIR))
from tatqa_metric import get_metrics, extract_gold_answers, get_answer_str  # noqa: E402
from tatqa_utils import to_number  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.gpt_client import responses_completion  # noqa: E402

# ── Paths ─────────────────────────────────────────────────────────────────────
DEV_PATH = ROOT / "data/tat_qa/extracted/dev.json"
COND_PATHS = {
    "mt":       ROOT / "data/tat_qa/baselines/madlad_dev.json",
    "zeroshot": ROOT / "data/tat_qa/gpt/dev_rounds/round_1/translations.json",
    "gpt_r5":   ROOT / "data/tat_qa/gpt/dev_rounds/round_5/translations.json",
    "oss":      ROOT / "data/tat_qa/oss/oss_dev.json",
}
OUT_DIR  = ROOT / "data/tat_qa/phase5"
OUT_PATH = OUT_DIR / "results_gpt.json"
CKPT_DIR = OUT_DIR / "gpt_ckpts"

DEFAULT_MODEL  = "gpt-5.4-nano"
DEFAULT_WORKERS = 20
CHECKPOINT_EVERY = 50
TOST_EPSILON = 0.02

SYSTEM_PROMPT = (
    "You are a financial question answering assistant. "
    "Given a table and paragraphs from a financial report, answer the question accurately. "
    "For numeric answers, provide only the number (digits and decimal point only, no units). "
    "For text answers, copy the exact span from the table or paragraphs. "
    "Answer in English. Do not explain."
)


# ── Formatting helpers ────────────────────────────────────────────────────────

def _fmt_table(table: list[list]) -> str:
    if not table:
        return "(no table)"
    col_widths = [0] * max(len(row) for row in table)
    for row in table:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))
    lines = []
    for row in table:
        padded = [str(cell).ljust(col_widths[i]) for i, cell in enumerate(row)]
        lines.append(" | ".join(padded))
    return "\n".join(lines)


def _fmt_paragraphs(paragraphs: list[dict], rel_orders: set[str] | None = None) -> str:
    if not paragraphs:
        return "(no paragraphs)"
    sorted_paras = sorted(paragraphs, key=lambda p: p.get("order", 0))
    if rel_orders:
        sorted_paras = [p for p in sorted_paras if str(p.get("order", "")) in rel_orders]
    if not sorted_paras:
        return "(no paragraphs)"
    return "\n\n".join(f"[P{i+1}] {p['text']}" for i, p in enumerate(sorted_paras))


def _build_user_prompt(item: dict, question_vi: str) -> str:
    table_str = _fmt_table(item.get("table") or [])
    rel_orders = set(item.get("rel_paragraphs") or [])
    paras_str = _fmt_paragraphs(item.get("paragraphs") or [], rel_orders or None)
    return (
        f"Table:\n{table_str}\n\n"
        f"Paragraphs:\n{paras_str}\n\n"
        f"Question (Vietnamese): {question_vi}\n\n"
        f"Answer:"
    )


# ── Scoring (official TAT-QA metric) ─────────────────────────────────────────

def _clean_pred(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^(answer|the answer is|result)[:\s]+", "", text, flags=re.IGNORECASE)
    return text.strip()


def _score_item(prediction: str, item: dict) -> dict:
    pred = _clean_pred(prediction)
    answer_type, gold_answers, gold_scale = extract_gold_answers(item)

    if not pred or not gold_answers:
        return {"em": 0.0, "f1": 0.0, "numeric_em": None}

    gold_strings = get_answer_str(gold_answers, gold_scale)

    pred_num = to_number(pred)
    if pred_num is not None and gold_scale:
        pred_strings = get_answer_str([pred], gold_scale)
    else:
        pred_strings = get_answer_str([pred], "")

    em, f1 = get_metrics(pred_strings, gold_strings)

    if answer_type in ("arithmetic", "count"):
        f1 = em

    numeric_em = float(em) if answer_type == "arithmetic" else None
    return {"em": float(em), "f1": float(f1), "numeric_em": numeric_em}


# ── TOST test ─────────────────────────────────────────────────────────────────

def tost_test(a: list[float], b: list[float], epsilon: float) -> dict:
    from scipy import stats as scipy_stats

    diffs = [ai - bi for ai, bi in zip(a, b)]
    n = len(diffs)
    mean_diff = sum(diffs) / n
    stderr = (sum((d - mean_diff) ** 2 for d in diffs) / (n * (n - 1))) ** 0.5

    if stderr == 0:
        return {"mean_diff": mean_diff, "stderr": 0.0, "p_low": 0.0, "p_high": 0.0,
                "equivalence_p": 0.0, "equivalent_at_05": True}

    t_low  = (mean_diff - (-epsilon)) / stderr
    t_high = (mean_diff -  epsilon)   / stderr
    df = n - 1

    p_low  = float(scipy_stats.t.sf(t_low,  df))
    p_high = float(scipy_stats.t.cdf(t_high, df))
    equivalence_p = max(p_low, p_high)

    return {
        "mean_diff":        float(mean_diff),
        "stderr":           float(stderr),
        "t_low":            float(t_low),
        "t_high":           float(t_high),
        "p_low":            p_low,
        "p_high":           p_high,
        "equivalence_p":    equivalence_p,
        "equivalent_at_05": bool(equivalence_p < 0.05),
    }


# ── GPT inference ─────────────────────────────────────────────────────────────

def _call_one(item: dict, question_vi: str, model: str) -> str:
    user_prompt = _build_user_prompt(item, question_vi)
    try:
        return responses_completion(SYSTEM_PROMPT, user_prompt, model=model)
    except Exception as exc:
        print(f"[warn] GPT error for {item['id']}: {exc}")
        return ""


def _run_condition(
    condition: str,
    cond_data: dict[str, dict],
    dev_items: list[dict],
    model: str,
    workers: int,
) -> list[dict]:
    ckpt_path = CKPT_DIR / f"{condition}.json"
    completed: dict[str, dict] = {}
    if ckpt_path.exists():
        completed = json.loads(ckpt_path.read_text(encoding="utf-8"))
        print(f"  [resume] {len(completed)}/{len(dev_items)} done")

    pending = [it for it in dev_items if it["id"] not in completed]

    def _process(item: dict):
        item_trans = cond_data.get(item["id"])
        q_vi = item_trans.get("question_vi", "") if item_trans else ""
        if not q_vi:
            q_vi = item["question"]  # fallback to English
        pred_raw = _call_one(item, q_vi, model)
        pred_clean = _clean_pred(pred_raw)
        scores = _score_item(pred_clean, item)
        return item["id"], {
            "id":         item["id"],
            "pred":       pred_clean,
            "em":         scores["em"],
            "f1":         scores["f1"],
            "numeric_em": scores["numeric_em"],
        }

    with tqdm(total=len(dev_items), initial=len(completed),
              unit="item", desc=f"  {condition}") as pbar:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_process, item): item for item in pending}
            for fut in as_completed(futures):
                item_id, record = fut.result()
                completed[item_id] = record
                pbar.update(1)
                if len(completed) % CHECKPOINT_EVERY == 0:
                    ckpt_path.write_text(
                        json.dumps(completed, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

    ckpt_path.write_text(
        json.dumps(completed, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return [completed[it["id"]] for it in dev_items if it["id"] in completed]


def _aggregate(records: list[dict], answer_types: dict[str, str]) -> dict:
    em_all  = [r["em"]  for r in records]
    f1_all  = [r["f1"]  for r in records]
    num_ems = [r["numeric_em"] for r in records if r.get("numeric_em") is not None]

    result = {
        "n":          len(records),
        "em":         sum(em_all) / len(em_all) if em_all else 0.0,
        "f1":         sum(f1_all) / len(f1_all) if f1_all else 0.0,
        "numeric_em": sum(num_ems) / len(num_ems) if num_ems else None,
        "by_type":    {},
    }
    type_records: dict[str, list] = {}
    for r in records:
        atype = answer_types.get(r["id"], "unknown")
        type_records.setdefault(atype, []).append(r)
    for atype, recs in type_records.items():
        result["by_type"][atype] = {
            "n":  len(recs),
            "em": sum(r["em"] for r in recs) / len(recs),
            "f1": sum(r["f1"] for r in recs) / len(recs),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", nargs="+",
                        choices=list(COND_PATHS.keys()),
                        default=list(COND_PATHS.keys()),
                        help="Conditions to evaluate (default: all 4)")
    parser.add_argument("--model",     default=DEFAULT_MODEL,
                        help=f"OpenAI model (default: {DEFAULT_MODEL})")
    parser.add_argument("--workers",   type=int, default=DEFAULT_WORKERS,
                        help=f"Concurrent GPT calls (default: {DEFAULT_WORKERS})")
    parser.add_argument("--dry-run",   action="store_true")
    parser.add_argument("--force",     action="store_true",
                        help="Delete checkpoints and re-run from scratch")
    parser.add_argument("--max-items", type=int, default=None,
                        help="Limit to first N items per condition (quick test)")
    args = parser.parse_args()

    # ── Load dev set ─────────────────────────────────────────────────────────
    print("[load] Loading dev items …")
    dev_items: list[dict] = json.loads(DEV_PATH.read_text(encoding="utf-8"))
    print(f"       {len(dev_items)} items")
    answer_types = {item["id"]: item["answer_type"] for item in dev_items}

    if args.max_items:
        dev_items = dev_items[:args.max_items]
        answer_types = {item["id"]: item["answer_type"] for item in dev_items}
        print(f"[filter] --max-items {args.max_items}: using first {len(dev_items)} items")

    # ── Load translation conditions ──────────────────────────────────────────
    cond_data: dict[str, dict[str, dict]] = {}
    for cond in args.condition:
        path = COND_PATHS[cond]
        if not path.exists():
            print(f"[warn] Condition '{cond}' file not found: {path}  — skipping.")
            continue
        records = json.loads(path.read_text(encoding="utf-8"))
        cond_data[cond] = {r["id"]: r for r in records}
        vi_count = sum(1 for r in records if r.get("question_vi"))
        print(f"[load] {cond:10s}: {vi_count}/{len(records)} with question_vi")

    if args.dry_run:
        item = dev_items[0]
        first_cond = next(iter(cond_data))
        trans = cond_data[first_cond].get(item["id"], {})
        q_vi = trans.get("question_vi", item["question"])
        print(f"\n─── Sample user prompt ({first_cond}) ───")
        print(_build_user_prompt(item, q_vi)[:600])
        print("\n[dry-run] OK — imports and prompt building work.")
        return

    # ── Setup dirs / checkpoints ─────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if args.force:
        for f in CKPT_DIR.glob("*.json"):
            f.unlink()
        print("[force] Cleared all GPT checkpoints.")

    print(f"\n[model] {args.model}  workers={args.workers}")

    # ── Run evaluation per condition ─────────────────────────────────────────
    results: dict[str, dict] = {}
    all_preds: dict[str, list] = {}

    for cond, cond_records in cond_data.items():
        print(f"\n[eval] Condition: {cond}")
        preds = _run_condition(
            condition=cond,
            cond_data=cond_records,
            dev_items=dev_items,
            model=args.model,
            workers=args.workers,
        )
        all_preds[cond] = preds
        results[cond] = _aggregate(preds, answer_types)
        agg = results[cond]
        print(f"  EM={agg['em']:.4f}  F1={agg['f1']:.4f}"
              + (f"  NumEM={agg['numeric_em']:.4f}" if agg["numeric_em"] is not None else ""))

    # ── TOST: oss vs gpt_r5 ──────────────────────────────────────────────────
    tost_result = None
    if "oss" in all_preds and "gpt_r5" in all_preds:
        oss_f1    = {r["id"]: r["f1"] for r in all_preds["oss"]}
        gpt_r5_f1 = {r["id"]: r["f1"] for r in all_preds["gpt_r5"]}
        shared    = [it["id"] for it in dev_items
                     if it["id"] in oss_f1 and it["id"] in gpt_r5_f1]
        tost_result = tost_test(
            [oss_f1[i] for i in shared],
            [gpt_r5_f1[i] for i in shared],
            TOST_EPSILON,
        )
        print(f"\n[TOST] oss vs gpt_r5 (ε={TOST_EPSILON}):")
        print(f"  mean diff = {tost_result['mean_diff']:.4f} ± {tost_result['stderr']:.4f}")
        print(f"  equivalence_p = {tost_result['equivalence_p']:.4f}")
        print(f"  equivalent @ α=0.05: {tost_result['equivalent_at_05']}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n═══ Summary ═══")
    print(f"{'Condition':<12}  {'EM':>7}  {'F1':>7}  {'NumEM':>7}  {'N':>5}")
    print("─" * 48)
    for cond, agg in results.items():
        num_em_str = f"{agg['numeric_em']:.4f}" if agg["numeric_em"] is not None else "   —  "
        print(f"{cond:<12}  {agg['em']:>7.4f}  {agg['f1']:>7.4f}  {num_em_str:>7}  {agg['n']:>5}")

    # ── Write output ─────────────────────────────────────────────────────────
    output = {
        "model":              args.model,
        "n_items":            len(dev_items),
        "tost_epsilon":       TOST_EPSILON,
        "results":            results,
        "tost_oss_vs_gpt_r5": tost_result,
        "per_item": {
            cond: [
                {"id": r["id"], "pred": r["pred"],
                 "em": r["em"], "f1": r["f1"], "numeric_em": r["numeric_em"]}
                for r in preds
            ]
            for cond, preds in all_preds.items()
        },
    }
    OUT_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] → {OUT_PATH}")


if __name__ == "__main__":
    main()
