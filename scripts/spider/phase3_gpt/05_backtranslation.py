"""
05_backtranslation.py — Back-translation Fidelity for H1 Validation

Provides an INDEPENDENT metric for H1 (few-shot > zero-shot) that does NOT
depend on a downstream NL2SQL model.

Method
──────
  question_vi (R0–R5)
      ↓  Helsinki-NLP/opus-mt-vi-en  (MarianMT, ~300 MB, CPU/GPU)
  question_en_back
      ↓  multilingual-e5-large cosine similarity vs original question
  back_translation_sim

Rationale
─────────
  If few-shot translations preserve the original meaning better, the
  back-translated text should be semantically closer to the English original.
  This metric does NOT require query execution or a fine-tuned NL2SQL model.

  Known caveat: both this metric and direct similarity mildly favor
  literal translations (R0).  Any advantage of R1–R5 here is a conservative
  lower bound.  Ground-truth validation of H1 requires Phase 5 (EX).

Inputs
──────
  data/spider/gpt/dev_rounds/round_{k}/translations.json  (R0-R5)

Outputs → data/spider/gpt/analysis/
  backtrans_items.json     per-item per-round back-translation + scores
  backtrans_report.json    aggregate statistics + McNemar/Wilcoxon tests

Usage
─────
  python scripts/spider/phase3_gpt/05_backtranslation.py
  python scripts/spider/phase3_gpt/05_backtranslation.py --rounds 0 1 --batch-size 64
  python scripts/spider/phase3_gpt/05_backtranslation.py --force
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon
from tqdm import tqdm
from transformers import MarianMTModel, MarianTokenizer


def _to_py(obj: object) -> object:
    """Recursively convert numpy scalars/arrays to plain Python types."""
    if isinstance(obj, dict):
        return {k: _to_py(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_py(x) for x in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.similarity import compute_similarities_batch  # noqa: E402

# ── Paths ────────────────────────────────────────────────────────────────────
DEV_ROUNDS_DIR = ROOT / "data/spider/gpt/dev_rounds"
OUT_DIR        = ROOT / "data/spider/gpt/analysis"

ROUNDS             = list(range(6))
CONTROL_ROUND_LABEL = "0_5"   # Round 0.5: GPT-exemplar control group
VI_EN_MODEL        = "Helsinki-NLP/opus-mt-vi-en"
DEFAULT_BATCH_SIZE = 32


# ── Translation helpers ───────────────────────────────────────────────────────

def load_backtrans_model(device: str) -> tuple:
    print(f"Loading {VI_EN_MODEL}...")
    tokenizer = MarianTokenizer.from_pretrained(VI_EN_MODEL)
    model = MarianMTModel.from_pretrained(VI_EN_MODEL).to(device)
    model.eval()
    print(f"  Loaded on {device}.")
    return tokenizer, model


def batch_backtranslate(
    texts: list[str],
    tokenizer: MarianTokenizer,
    model: MarianMTModel,
    device: str,
    batch_size: int,
) -> list[str]:
    """Translate a list of Vietnamese texts to English in batches."""
    results: list[str] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="  back-translating", leave=False):
        batch = texts[start : start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=128, num_beams=4)
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        results.extend(decoded)
    return results


# ── Statistical helpers (mirrors 04_analyze_hypotheses.py) ───────────────────

def _wilcoxon_safe(x: list[float], y: list[float]) -> tuple[float, float]:
    try:
        stat, p = wilcoxon(x, y, alternative="two_sided", zero_method="zsplit")
        return float(stat), float(p)
    except Exception:
        return float("nan"), 1.0


def _mcnemar_p(x: list[int], y: list[int]) -> float:
    b = sum(1 for xi, yi in zip(x, y) if xi == 1 and yi == 0)
    c = sum(1 for xi, yi in zip(x, y) if xi == 0 and yi == 1)
    if b + c == 0:
        return 1.0
    from scipy.stats import chi2
    stat = (abs(b - c) - 1.0) ** 2 / (b + c)
    return float(1.0 - chi2.cdf(stat, df=1))


# ── Core computation ─────────────────────────────────────────────────────────

def compute_round(
    k,
    tokenizer: MarianTokenizer,
    model: MarianMTModel,
    device: str,
    batch_size: int,
) -> tuple[list[str], list[float], list[float]]:
    """
    Returns back-translated texts and e5 similarity scores for one round.
    k can be an int (0-5) or the string "0_5" for the control group.
    Also returns chrF if sacrebleu is available.
    """
    path = DEV_ROUNDS_DIR / f"round_{k}" / "translations.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    questions_en = [d["question"]    for d in data]
    questions_vi = [d["question_vi"] for d in data]

    print(f"\nRound {k}: back-translating {len(questions_vi)} items...")
    back_en = batch_backtranslate(questions_vi, tokenizer, model, device, batch_size)

    print(f"  Computing e5 similarity (back_EN ↔ original_EN)...")
    sim_scores = compute_similarities_batch(
        questions_en,
        back_en,
        batch_size=64,
    )

    # Optional: chrF score (requires sacrebleu)
    chrf_scores: list[float] = []
    try:
        from sacrebleu.metrics import CHRF
        chrf_metric = CHRF()
        print(f"  Computing chrF...")
        chrf_scores = [
            float(chrf_metric.sentence_score(hyp, [ref]).score)
            for hyp, ref in zip(back_en, questions_en)
        ]
    except ImportError:
        pass  # sacrebleu not installed — skip chrF silently

    return back_en, sim_scores, chrf_scores


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Back-translation fidelity analysis for H1 validation."
    )
    parser.add_argument(
        "--rounds", nargs="+", type=int, default=ROUNDS,
        help="Which rounds to process (default: 0 1 2 3 4 5).",
    )
    parser.add_argument(
        "--include-control", action="store_true",
        help=(
            "Also process Round 0.5 (GPT-exemplar control group). "
            "Requires round_0_5/translations.json to exist first "
            "(run: python 02_translate_dev.py --control)."
        ),
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help="Translation batch size (default: 32).",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite existing outputs.",
    )
    args = parser.parse_args()

    items_path  = OUT_DIR / "backtrans_items.json"
    report_path = OUT_DIR / "backtrans_report.json"

    # Determine which rounds actually need back-translation
    all_round_labels = list(args.rounds)
    if args.include_control:
        ctrl_path = DEV_ROUNDS_DIR / f"round_{CONTROL_ROUND_LABEL}" / "translations.json"
        if not ctrl_path.exists():
            print(f"[warn] --include-control: {ctrl_path} not found — skipping control round.")
        else:
            all_round_labels.append(CONTROL_ROUND_LABEL)

    # If existing results cover all requested rounds and not --force, skip
    existing_items: dict[str, list[dict]] = {}
    if items_path.exists() and not args.force:
        existing_items = json.loads(items_path.read_text(encoding="utf-8"))
        already_done = [k for k in all_round_labels if f"round_{k}" in existing_items]
        todo = [k for k in all_round_labels if f"round_{k}" not in existing_items]
        if not todo:
            print(f"All rounds already in {items_path.name}. Use --force to recompute.")
            # Still regenerate report & print summary
        else:
            print(f"Rounds already computed: {already_done}. Running only: {todo}")
            all_round_labels = todo
    elif report_path.exists() and not args.force and not args.include_control:
        print(f"Output already exists at {report_path}. Use --force to overwrite.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Per-item results keyed by round — start from existing if merging
    items_by_round: dict[str, list[dict]] = dict(existing_items)
    # Aggregate e5 sim per round (for statistical comparison)
    sim_by_round: dict = {}
    # Pre-populate sim_by_round from existing items
    for k in list(args.rounds):
        key = f"round_{k}"
        if key in items_by_round:
            sim_by_round[k] = [d["bt_e5_sim"] for d in items_by_round[key]]
    ctrl_key = f"round_{CONTROL_ROUND_LABEL}"
    if ctrl_key in items_by_round:
        sim_by_round[CONTROL_ROUND_LABEL] = [d["bt_e5_sim"] for d in items_by_round[ctrl_key]]

    if not all_round_labels:
        # Nothing new to compute — fall through to stats + summary
        pass
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer, model = load_backtrans_model(device)

    for k in all_round_labels:
        back_en, sim_scores, chrf_scores = compute_round(
            k, tokenizer, model, device, args.batch_size
        )
        path = DEV_ROUNDS_DIR / f"round_{k}" / "translations.json"
        data = json.loads(path.read_text(encoding="utf-8"))

        has_chrf = len(chrf_scores) == len(data)
        items = []
        for idx, d in enumerate(data):
            record: dict = {
                "id":       d["id"],
                "round":    k,
                "back_en":  back_en[idx],
                "bt_e5_sim": round(float(sim_scores[idx]), 4),
            }
            if has_chrf:
                record["chrf"] = round(float(chrf_scores[idx]), 4)
            items.append(record)

        items_by_round[f"round_{k}"] = items
        sim_by_round[k] = sim_scores

        n = len(sim_scores)
        chrf_mean = float(np.mean(chrf_scores)) if has_chrf else None
        print(
            f"  R{k}: bt_e5_sim={float(np.mean(sim_scores)):.4f}"
            + (f"  chrF={chrf_mean:.2f}" if chrf_mean is not None else "")
        )

    # Save per-item file
    items_path.write_text(
        json.dumps(items_by_round, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ── Statistical tests across processed rounds ──────────────────────────
    # Use all rounds present in sim_by_round (existing + newly computed)
    all_present_labels = sorted(sim_by_round.keys(),
                                key=lambda x: (1, float(str(x).replace("_", ".")))
                                if isinstance(x, str) else (0, x))
    aggregate: dict[str, dict] = {}
    for k in all_present_labels:
        sc = sim_by_round[k]
        has_chrf  = bool(items_by_round.get(f"round_{k}") and
                         "chrf" in items_by_round[f"round_{k}"][0])
        chrf_vals = [x["chrf"] for x in items_by_round[f"round_{k}"]] if has_chrf else []
        aggregate[f"round_{k}"] = {
            "round":       k,
            "n":           len(sc),
            "bt_e5_sim_mean": round(float(np.mean(sc)),       4),
            "bt_e5_sim_std":  round(float(np.std(sc)),        4),
            **({"chrf_mean": round(float(np.mean(chrf_vals)), 2)} if chrf_vals else {}),
        }

    # Pairwise Wilcoxon: R0 vs Rk on back-translation e5 sim
    comparisons: dict[str, dict] = {}
    if 0 in sim_by_round:
        sim_r0 = sim_by_round[0]
        for k in all_present_labels:
            if k == 0:
                continue
            sim_rk = sim_by_round[k]
            label  = f"R0_vs_R{k}"
            _, p   = _wilcoxon_safe(sim_r0, sim_rk)
            comparisons[label] = {
                "bt_e5_sim_R0": round(float(np.mean(sim_r0)), 4),
                "bt_e5_sim_Rk": round(float(np.mean(sim_rk)), 4),
                "mean_diff":    round(float(np.mean([b - a for a, b in zip(sim_r0, sim_rk)])), 4),
                "wilcoxon_p":   round(float(p), 4),
                "significant":  bool(p < 0.05),
                "direction":    "R0>Rk" if float(np.mean(sim_r0)) > float(np.mean(sim_rk)) else "Rk>R0",
                **({
                    "control_note": (
                        "GPT-translated exemplars at 5%. Compare with R0_vs_R1 "
                        "(human-translated) to isolate human quality benefit."
                    )
                } if k == CONTROL_ROUND_LABEL else {}),
            }

    # Trend across rounds: Spearman r on integer rounds only (exclude control)
    int_rounds   = sorted(k for k in sim_by_round if isinstance(k, int))
    round_indices = int_rounds
    mean_sims     = [float(np.mean(sim_by_round[k])) for k in int_rounds]
    rho, p_trend  = spearmanr(round_indices, mean_sims)

    report = {
        "model":              VI_EN_MODEL,
        "metric":             "back_translation_e5_similarity (bt_e5_sim)",
        "aggregate_by_round": aggregate,
        "pairwise_R0_vs_Rk":  comparisons,
        "model":              VI_EN_MODEL,
        "metric":             "back_translation_e5_similarity (bt_e5_sim)",
        "aggregate_by_round": aggregate,
        "pairwise_R0_vs_Rk":  comparisons,
        "trend_spearman": {
            "r":           round(float(rho), 4),
            "p":           round(float(p_trend), 4),
            "significant": bool(p_trend < 0.05),
            "interpretation": (
                "Positive r = back-translation fidelity increases with more rounds. "
                "This supports H1 (few-shot produces semantically more faithful translations). "
                "Negative r = zero-shot is more literal (not necessarily better)."
            ),
        },
        "_note": (
            "Back-translation e5 similarity is less biased than downstream EC. "
            "However, it still mildly favors literal translations. "
            "The primary ground truth is Phase 5 downstream EX evaluation."
        ),
    }

    report_path.write_text(
        json.dumps(_to_py(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Print summary
    print("\n── Back-translation Fidelity Summary ───────────────────────────────")
    print(f"  {'Round':<10}  {'bt_e5_sim':>10}  {'chrF':>8}")
    print(f"  {'─'*10}  {'─'*10}  {'─'*8}")
    for k in all_present_labels:
        agg = aggregate[f"round_{k}"]
        label = f"R{k}" if isinstance(k, int) else f"R{k} (ctrl)"
        chrf_str = f"{agg['chrf_mean']:>8.2f}" if "chrf_mean" in agg else "       N/A"
        print(f"  {label:<10}  {agg['bt_e5_sim_mean']:>10.4f}  {chrf_str}")

    if comparisons:
        print()
        print(f"  Wilcoxon (R0 vs Rk on bt_e5_sim):")
        for cmp_key, c in comparisons.items():
            sig = "✓ p<.05" if c["significant"] else "  n.s. "
            print(
                f"    {cmp_key}: R0={c['bt_e5_sim_R0']:.4f}  Rk={c['bt_e5_sim_Rk']:.4f}"
                f"  Δ={c['mean_diff']:+.4f}  p={c['wilcoxon_p']:.4f}  {sig}"
            )

    t = report["trend_spearman"]
    sig_t = "✓ p<.05" if t["significant"] else "  n.s. "
    print()
    print(f"  Trend Spearman r={t['r']:.4f}  p={t['p']:.4f}  {sig_t}")
    print(f"\nOutputs → {OUT_DIR}/")
    print(f"  {report_path.name}")
    print(f"  {items_path.name}")


if __name__ == "__main__":
    main()
