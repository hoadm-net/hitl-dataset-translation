"""
Phase 5 — TAT-QA: Question-Answering Evaluation (Translation Quality)

Evaluates 4 translation conditions by measuring whether translated Vietnamese
questions still elicit correct answers from a QA backbone model.

Backbone: Qwen2.5-Math-7B-Instruct (4-bit NF4, zero-shot)
Context:  English table + English paragraphs (context unchanged)
Question: Vietnamese (per condition)

Conditions:
  mt       : MADLAD-400-3B-MT baseline
  zeroshot : GPT zero-shot (round 1)
  gpt_r5   : GPT with L3 exemplars (round 5)
  oss      : Fine-tuned Qwen2.5-7B-Instruct (OSS Hybrid)

Metrics:
  EM (Exact Match) — normalized string equality
  F1               — token-level overlap after normalization
  Numeric EM       — exact float match (within 1e-4 relative tolerance)

TOST equivalence test (ε = 0.02) on F1: oss vs gpt_r5.

Inputs:
  data/tat_qa/baselines/madlad_dev.json
  data/tat_qa/gpt/dev_rounds/round_1/translations.json
  data/tat_qa/gpt/dev_rounds/round_5/translations.json
  data/tat_qa/oss/oss_dev.json
  data/tat_qa/extracted/dev.json  (gold answers + context)

Output: data/tat_qa/phase5/results.json

Usage:
  python scripts/tat_qa/phase5_evaluate/01_qa_eval.py
  python scripts/tat_qa/phase5_evaluate/01_qa_eval.py --condition gpt_r5 oss
  python scripts/tat_qa/phase5_evaluate/01_qa_eval.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Paths ─────────────────────────────────────────────────────────────────────
DEV_PATH = ROOT / "data/tat_qa/extracted/dev.json"
COND_PATHS = {
    "mt":       ROOT / "data/tat_qa/baselines/madlad_dev.json",
    "zeroshot": ROOT / "data/tat_qa/gpt/dev_rounds/round_1/translations.json",
    "gpt_r5":   ROOT / "data/tat_qa/gpt/dev_rounds/round_5/translations.json",
    "oss":      ROOT / "data/tat_qa/oss/oss_dev.json",
}
OUT_DIR  = ROOT / "data/tat_qa/phase5"
OUT_PATH = OUT_DIR / "results.json"
CKPT_DIR = OUT_DIR / "qa_ckpts"

QA_MODEL  = "Qwen/Qwen2.5-Math-7B-Instruct"
BATCH_SIZE = 4
MAX_NEW_TOKENS = 256

SYSTEM_PROMPT = (
    "You are a financial question answering assistant. "
    "Given a table and paragraphs from a financial report, answer the question accurately. "
    "For numeric answers, provide only the number. "
    "For text answers, copy the exact span. "
    "Answer in English."
)

TOST_EPSILON = 0.02


# ── Formatting helpers ────────────────────────────────────────────────────────

def _fmt_table(table: list[list]) -> str:
    """Format 2D list as a markdown-style plain-text table."""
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


def _fmt_paragraphs(paragraphs: list[dict]) -> str:
    if not paragraphs:
        return "(no paragraphs)"
    sorted_paras = sorted(paragraphs, key=lambda p: p.get("order", 0))
    return "\n\n".join(f"[P{i+1}] {p['text']}" for i, p in enumerate(sorted_paras))


def _build_prompt(item: dict, question_vi: str) -> str:
    table_str = _fmt_table(item.get("table") or [])
    paras_str = _fmt_paragraphs(item.get("paragraphs") or [])
    user = (
        f"Table:\n{table_str}\n\n"
        f"Paragraphs:\n{paras_str}\n\n"
        f"Question (Vietnamese): {question_vi}\n\n"
        f"Answer:"
    )
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# ── Answer normalization / metrics ────────────────────────────────────────────

_SCALE_MAP = {
    "million":  1e6,
    "billions": 1e9,
    "billion":  1e9,
    "trillion": 1e12,
    "thousand": 1e3,
    "hundred":  1e2,
    "percent":  1.0,  # already in percent — don't scale further
}


def _normalize_str(text: str) -> str:
    """Strip punctuation/articles/whitespace for string comparison."""
    text = str(text).lower().strip()
    text = re.sub(r"[$,€£¥]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Remove leading "answer:" prefix from model output
    text = re.sub(r"^(answer|the answer is|result)[:\s]+", "", text, flags=re.IGNORECASE).strip()
    return text


def _try_float(text: str) -> Optional[float]:
    try:
        return float(re.sub(r"[%,\s]", "", str(text)))
    except (ValueError, TypeError):
        return None


def _normalize_answer_list(answers) -> list[str]:
    """Normalise gold answer (can be list, float, or string) to a list of strings."""
    if isinstance(answers, list):
        return [_normalize_str(a) for a in answers]
    return [_normalize_str(answers)]


def _compute_f1(prediction: str, gold_strs: list[str]) -> float:
    """Token-level F1 between prediction and the best-matching gold answer."""
    pred_tokens = _normalize_str(prediction).split()
    best_f1 = 0.0
    for g in gold_strs:
        gold_tokens = _normalize_str(g).split()
        if not pred_tokens and not gold_tokens:
            best_f1 = max(best_f1, 1.0)
            continue
        if not pred_tokens or not gold_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_common = sum(common.values())
        if num_common == 0:
            continue
        precision = num_common / len(pred_tokens)
        recall    = num_common / len(gold_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)
    return best_f1


def _compute_em(prediction: str, gold_strs: list[str]) -> float:
    pred_norm = _normalize_str(prediction)
    return float(any(pred_norm == g for g in gold_strs))


def _compute_numeric_em(prediction: str, gold_answers, scale: str) -> Optional[float]:
    """EM for arithmetic answers: compare floats with 1e-4 relative tolerance."""
    # Gold numeric value
    gold_vals = []
    if isinstance(gold_answers, (int, float)):
        gold_vals.append(float(gold_answers))
    elif isinstance(gold_answers, list):
        for g in gold_answers:
            v = _try_float(g)
            if v is not None:
                gold_vals.append(v)
    if not gold_vals:
        return None

    pred_val = _try_float(prediction)
    if pred_val is None:
        return 0.0

    for gv in gold_vals:
        denom = abs(gv) if abs(gv) > 1e-9 else 1.0
        if abs(pred_val - gv) / denom < 1e-4:
            return 1.0
        # Try if model output value needs scale applied
        scale_factor = _SCALE_MAP.get(scale.lower(), None)
        if scale_factor and scale_factor != 1.0:
            scaled_pred = pred_val * scale_factor
            scaled_gold = gv * scale_factor
            d = abs(scaled_gold) if abs(scaled_gold) > 1e-9 else 1.0
            if abs(scaled_pred - scaled_gold) / d < 1e-4:
                return 1.0
    return 0.0


def _score_item(prediction: str, item: dict) -> dict:
    """Compute F1, EM, numeric_em for one item."""
    gold = item["answer"]
    answer_type = item["answer_type"]
    scale = item.get("scale", "")

    gold_strs = _normalize_answer_list(gold)

    em = _compute_em(prediction, gold_strs)
    f1 = _compute_f1(prediction, gold_strs)
    num_em = None
    if answer_type == "arithmetic":
        num_em = _compute_numeric_em(prediction, gold, scale)

    return {"em": em, "f1": f1, "numeric_em": num_em}


# ── TOST test ─────────────────────────────────────────────────────────────────

def tost_test(a: list[float], b: list[float], epsilon: float) -> dict:
    """
    Two One-Sided Tests (TOST) for equivalence of means (a - b).
    H0: |μ_a - μ_b| >= epsilon  (not equivalent)
    H1: |μ_a - μ_b| <  epsilon  (equivalent)
    Returns equivalence_p = max(p_low, p_high); reject H0 if < 0.05.
    """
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

    p_low  = scipy_stats.t.sf(t_low,  df)   # one-sided: H0 mean_diff <= -eps
    p_high = scipy_stats.t.cdf(t_high, df)  # one-sided: H0 mean_diff >= +eps

    equivalence_p = max(p_low, p_high)
    return {
        "mean_diff":        mean_diff,
        "stderr":           stderr,
        "t_low":            t_low,
        "t_high":           t_high,
        "p_low":            p_low,
        "p_high":           p_high,
        "equivalence_p":    equivalence_p,
        "equivalent_at_05": equivalence_p < 0.05,
    }


# ── Inference helpers ─────────────────────────────────────────────────────────

def _batch_generate(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    import torch

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048,
    )
    input_ids      = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_tokens = outputs[:, input_ids.shape[1]:]
    return tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)


def _run_condition(
    condition: str,
    cond_data: dict[str, dict],
    dev_items: list[dict],
    model,
    tokenizer,
    batch_size: int,
    max_new_tokens: int,
) -> list[dict]:
    """Run QA inference for all items in one condition, with checkpoint."""
    ckpt_path = CKPT_DIR / f"{condition}.json"
    completed: dict[str, dict] = {}
    if ckpt_path.exists():
        completed = json.loads(ckpt_path.read_text(encoding="utf-8"))
        print(f"  [resume] {len(completed)}/{len(dev_items)} done")

    pending = [it for it in dev_items if it["id"] not in completed]

    with tqdm(total=len(dev_items), initial=len(completed),
              unit="item", desc=f"  {condition}") as pbar:
        for batch_start in range(0, len(pending), batch_size):
            batch = pending[batch_start : batch_start + batch_size]
            prompts = []
            for item in batch:
                item_trans = cond_data.get(item["id"])
                q_vi = item_trans.get("question_vi", "") if item_trans else ""
                if not q_vi:
                    q_vi = item["question"]  # fallback to EN
                prompts.append(_build_prompt(item, q_vi))

            predictions = _batch_generate(model, tokenizer, prompts, max_new_tokens)
            for item, pred in zip(batch, predictions):
                pred_clean = pred.strip().split("\n")[0].strip()  # first line only
                scores = _score_item(pred_clean, item)
                completed[item["id"]] = {
                    "id":        item["id"],
                    "pred":      pred_clean,
                    "em":        scores["em"],
                    "f1":        scores["f1"],
                    "numeric_em": scores["numeric_em"],
                }
                pbar.update(1)

            # Checkpoint every 100
            if len(completed) % 100 == 0:
                ckpt_path.write_text(json.dumps(completed, ensure_ascii=False, indent=2), encoding="utf-8")

    ckpt_path.write_text(json.dumps(completed, ensure_ascii=False, indent=2), encoding="utf-8")
    return [completed[it["id"]] for it in dev_items if it["id"] in completed]


def _aggregate(records: list[dict], answer_types: dict[str, str]) -> dict:
    """Compute overall + per-answer_type F1/EM."""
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
    # Per answer_type breakdown
    type_records: dict[str, list] = {}
    for r in records:
        atype = answer_types.get(r["id"], "unknown")
        type_records.setdefault(atype, []).append(r)
    for atype, recs in type_records.items():
        result["by_type"][atype] = {
            "n":   len(recs),
            "em":  sum(r["em"]  for r in recs) / len(recs),
            "f1":  sum(r["f1"]  for r in recs) / len(recs),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", nargs="+",
                        choices=list(COND_PATHS.keys()),
                        default=list(COND_PATHS.keys()),
                        help="Conditions to evaluate (default: all 4)")
    parser.add_argument("--batch-size",     type=int, default=BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--dry-run",  action="store_true")
    parser.add_argument("--force",    action="store_true", help="Ignore checkpoints")
    parser.add_argument("--filter-by-oss", action="store_true",
                        help="Only evaluate items where OSS condition has a question_vi")
    args = parser.parse_args()

    # ── Load gold dev set ────────────────────────────────────────────────────
    print("[load] Loading dev items …")
    dev_items: list[dict] = json.loads(DEV_PATH.read_text(encoding="utf-8"))
    print(f"       {len(dev_items)} items")

    answer_types = {item["id"]: item["answer_type"] for item in dev_items}

    # ── Filter to OSS-translated items only ──────────────────────────────────
    if args.filter_by_oss:
        oss_path = COND_PATHS["oss"]
        if not oss_path.exists():
            sys.exit(f"[error] --filter-by-oss requires oss file: {oss_path}")
        oss_records = json.loads(oss_path.read_text(encoding="utf-8"))
        oss_ids = {r["id"] for r in oss_records if r.get("question_vi")}
        before = len(dev_items)
        dev_items = [it for it in dev_items if it["id"] in oss_ids]
        answer_types = {item["id"]: item["answer_type"] for item in dev_items}
        print(f"[filter] --filter-by-oss: {before} → {len(dev_items)} items (OSS with question_vi)")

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
        cond_records = next(iter(cond_data.values()))
        trans = cond_records.get(item["id"], {})
        print("\n─── Sample prompt ───")
        print(_build_prompt(item, trans.get("question_vi", item["question"]))[:600])
        return

    # ── Load QA model ────────────────────────────────────────────────────────
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"\n[model] Loading {QA_MODEL} (4-bit NF4) …")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(QA_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # required for decoder-only batch generation
    model = AutoModelForCausalLM.from_pretrained(
        QA_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # ── Run evaluation per condition ─────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if args.force:
        for f in CKPT_DIR.glob("*.json"):
            f.unlink()

    results: dict[str, dict] = {}
    all_preds: dict[str, list] = {}

    for cond, cond_records in cond_data.items():
        print(f"\n[eval] Condition: {cond}")
        preds = _run_condition(
            condition=cond,
            cond_data=cond_records,
            dev_items=dev_items,
            model=model,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
        all_preds[cond] = preds
        results[cond] = _aggregate(preds, answer_types)
        agg = results[cond]
        print(f"  EM={agg['em']:.4f}  F1={agg['f1']:.4f}"
              + (f"  NumEM={agg['numeric_em']:.4f}" if agg['numeric_em'] is not None else ""))

    # ── TOST: oss vs gpt_r5 ──────────────────────────────────────────────────
    tost_result = None
    if "oss" in all_preds and "gpt_r5" in all_preds:
        oss_preds   = {r["id"]: r["f1"] for r in all_preds["oss"]}
        gpt_r5_preds = {r["id"]: r["f1"] for r in all_preds["gpt_r5"]}
        shared_ids = [it["id"] for it in dev_items
                      if it["id"] in oss_preds and it["id"] in gpt_r5_preds]
        f1_oss   = [oss_preds[i]    for i in shared_ids]
        f1_gpt_r5 = [gpt_r5_preds[i] for i in shared_ids]
        tost_result = tost_test(f1_oss, f1_gpt_r5, TOST_EPSILON)
        print(f"\n[TOST] oss vs gpt_r5 (ε={TOST_EPSILON}):")
        print(f"  mean diff = {tost_result['mean_diff']:.4f} ± {tost_result['stderr']:.4f}")
        print(f"  equivalence_p = {tost_result['equivalence_p']:.4f}")
        print(f"  equivalent @ α=0.05: {tost_result['equivalent_at_05']}")

    # ── Print summary table ──────────────────────────────────────────────────
    print("\n═══ Summary ═══")
    print(f"{'Condition':<12}  {'EM':>7}  {'F1':>7}  {'NumEM':>7}  {'N':>5}")
    print("─" * 48)
    for cond, agg in results.items():
        num_em_str = f"{agg['numeric_em']:.4f}" if agg['numeric_em'] is not None else "   —  "
        print(f"{cond:<12}  {agg['em']:>7.4f}  {agg['f1']:>7.4f}  {num_em_str:>7}  {agg['n']:>5}")

    # ── Write output ─────────────────────────────────────────────────────────
    output = {
        "model":       QA_MODEL,
        "n_items":     len(dev_items),
        "tost_epsilon": TOST_EPSILON,
        "results":     results,
        "tost_oss_vs_gpt_r5": tost_result,
        "per_item":    {cond: [
            {"id": r["id"], "pred": r["pred"],
             "em": r["em"], "f1": r["f1"], "numeric_em": r["numeric_em"]}
            for r in preds
        ] for cond, preds in all_preds.items()},
    }
    OUT_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] → {OUT_PATH}")


if __name__ == "__main__":
    main()
