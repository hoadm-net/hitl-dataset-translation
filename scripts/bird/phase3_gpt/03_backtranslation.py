"""
03_backtranslation.py — BIRD Dual-Field Back-translation Fidelity Analysis

Provides independent validation that few-shot improves translation quality
for BOTH question and evidence fields without requiring downstream NL2SQL.

Method (per field):
──────
  field_vi (R1–R7)
      ↓  Helsinki-NLP/opus-mt-vi-en  (MarianMT for back-translation)
  field_en_back
      ↓  multilingual-e5-large cosine similarity vs original English
  bt_e5_sim_field

BIRD-specific:
  - Compute back-translation for question_vi AND evidence_vi separately
  - Combined metric: bt_e5_sim = min(bt_e5_sim_question, bt_e5_sim_evidence)
  - Empty evidence items: bt_e5_sim_evidence = 1.0 (perfect match for empty→empty)

Inputs:
  data/bird/gpt/dev_rounds/round_{k}/translations.json  (R1-R7)

Outputs → data/bird/gpt/analysis/
  backtrans_items.json     per-item per-round: bt_question, bt_evidence, scores
  backtrans_report.json    per-round aggregate stats + statistical tests

Usage:
  python scripts/bird/phase3_gpt/03_backtranslation.py
  python scripts/bird/phase3_gpt/03_backtranslation.py --rounds 1 3 5 --batch-size 128
  python scripts/bird/phase3_gpt/03_backtranslation.py --force
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from tqdm import tqdm
from transformers import MarianMTModel, MarianTokenizer


def _to_py(obj: object) -> object:
    """Recursively convert numpy types to Python types for JSON serialization."""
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
DEV_EXTRACTED  = ROOT / "data/bird/dev/dev.json"
DEV_ROUNDS_DIR = ROOT / "data/bird/gpt/dev_rounds"
OUT_DIR        = ROOT / "data/bird/gpt/analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROUNDS             = [1, 3, 4, 5, 6, 7]
VI_EN_MODEL        = "Helsinki-NLP/opus-mt-vi-en"
DEFAULT_BATCH_SIZE = 128


# ── Back-translation model ──────────────────────────────────────────────────

def load_backtrans_model(device: str) -> tuple:
    print(f"[bt] Loading {VI_EN_MODEL}...")
    tokenizer = MarianTokenizer.from_pretrained(VI_EN_MODEL)
    model = MarianMTModel.from_pretrained(VI_EN_MODEL).to(device)
    model.eval()
    print(f"[bt] Loaded on {device}.")
    return tokenizer, model


def batch_backtranslate(
    texts: list[str],
    tokenizer: MarianTokenizer,
    model: MarianMTModel,
    device: str,
    batch_size: int,
) -> list[str]:
    """Translate VI texts to EN in batches."""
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


# ── Statistical helpers ─────────────────────────────────────────────────────

def _wilcoxon_safe(x: list[float], y: list[float]) -> tuple[float, float]:
    try:
        stat, p = wilcoxon(x, y, alternative="two_sided", zero_method="zsplit")
        return float(stat), float(p)
    except Exception:
        return float("nan"), 1.0


# ── Core computation per round ──────────────────────────────────────────────

def compute_round(
    k: int | str,
    dev_map: dict,
    tokenizer: MarianTokenizer,
    model: MarianMTModel,
    device: str,
    batch_size: int,
) -> list[dict]:
    """Compute back-translation scores for both question and evidence fields."""
    round_path = DEV_ROUNDS_DIR / f"round_{k}" / "translations.json"
    if not round_path.exists():
        print(f"[bt] Round {k} translations not found: {round_path}")
        return []

    translations = json.loads(round_path.read_text(encoding="utf-8"))
    print(f"[bt] Round {k}: {len(translations)} items")

    # Prepare texts for back-translation (question and evidence separately)
    items_q = []
    items_e = []
    for trans in translations:
        item_id = trans["id"]
        original = dev_map.get(item_id)
        if not original:
            continue
        
        question_vi = trans.get("question_vi", "")
        evidence_vi = trans.get("evidence_vi", "")
        
        items_q.append({
            "id": item_id,
            "question": original["question"],
            "evidence": original["evidence"],
            "question_vi": question_vi,
            "evidence_vi": evidence_vi,
        })
        items_e.append({
            "id": item_id,
            "evidence": original["evidence"],
            "evidence_vi": evidence_vi,
        })

    # Back-translate questions
    print(f"[bt] Back-translating {len(items_q)} questions...")
    questions_vi = [it["question_vi"] for it in items_q]
    questions_bt = batch_backtranslate(questions_vi, tokenizer, model, device, batch_size)
    
    # Back-translate evidence (skip empty ones)
    print(f"[bt] Back-translating evidence...")
    evidence_vi_list = []
    evidence_indices = []
    for i, it in enumerate(items_e):
        if it["evidence_vi"].strip():  # Only translate non-empty evidence
            evidence_vi_list.append(it["evidence_vi"])
            evidence_indices.append(i)
    
    evidence_bt_partial = batch_backtranslate(evidence_vi_list, tokenizer, model, device, batch_size) if evidence_vi_list else []
    
    # Reconstruct full evidence back-translations (empty → empty string)
    evidence_bt = [""] * len(items_e)
    for idx, bt in zip(evidence_indices, evidence_bt_partial):
        evidence_bt[idx] = bt

    # Compute similarities
    print(f"[bt] Computing e5 similarities...")
    questions_orig = [it["question"] for it in items_q]
    evidence_orig = [it["evidence"] for it in items_q]
    
    sims_q = compute_similarities_batch(questions_orig, questions_bt)
    
    # Evidence similarity: 1.0 for empty-empty pairs, computed otherwise
    sims_e = []
    for i, (orig_ev, bt_ev) in enumerate(zip(evidence_orig, evidence_bt)):
        if not orig_ev.strip() and not bt_ev.strip():
            sims_e.append(1.0)  # Perfect match for empty evidence
        elif not orig_ev.strip() or not bt_ev.strip():
            sims_e.append(0.0)  # Mismatch (one empty, one not)
        else:
            sim = compute_similarities_batch([orig_ev], [bt_ev])[0]
            sims_e.append(float(sim))

    # Build results with combined score
    results = []
    for i, it in enumerate(items_q):
        bt_q_sim = float(sims_q[i])
        bt_e_sim = sims_e[i]
        combined = min(bt_q_sim, bt_e_sim)  # Conservative: both must pass
        
        results.append({
            "id": it["id"],
            "round": str(k),
            "question": it["question"],
            "evidence": it["evidence"],
            "question_vi": it["question_vi"],
            "evidence_vi": it["evidence_vi"],
            "bt_question": questions_bt[i],
            "bt_evidence": evidence_bt[i],
            "bt_e5_sim_question": round(bt_q_sim, 4),
            "bt_e5_sim_evidence": round(bt_e_sim, 4),
            "bt_e5_sim": round(combined, 4),
        })

    return results


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="BIRD Phase 3: Dual-field back-translation analysis"
    )
    parser.add_argument(
        "--rounds", "-r", type=int, nargs="+", default=ROUNDS,
        help=f"Round numbers to analyze (default: {ROUNDS})",
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for back-translation (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite existing backtrans_items.json",
    )
    parser.add_argument(
        "--cpu", action="store_true",
        help="Force CPU for back-translation (default: auto-detect GPU)",
    )
    args = parser.parse_args()

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    print(f"[bt] Device: {device}")

    # Load dev set
    raw_dev = json.loads(DEV_EXTRACTED.read_text(encoding="utf-8"))
    dev_map = {
        it.get("id", f"bird-dev-{i:05d}"): {
            "id": it.get("id", f"bird-dev-{i:05d}"),
            "question": it["question"],
            "evidence": it.get("evidence", ""),
        }
        for i, it in enumerate(raw_dev)
    }
    print(f"[bt] Loaded {len(dev_map)} dev items")

    # Load back-translation model
    tokenizer, model = load_backtrans_model(device)

    # Compute per round
    items_path = OUT_DIR / "backtrans_items.json"
    if items_path.exists() and not args.force:
        print(f"[bt] Loading cached results: {items_path}")
        all_results = json.loads(items_path.read_text(encoding="utf-8"))
    else:
        all_results = []
        for k in args.rounds:
            results = compute_round(k, dev_map, tokenizer, model, device, args.batch_size)
            all_results.extend(results)
        
        items_path.write_text(
            json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[bt] Saved {len(all_results)} results → {items_path}")

    # Aggregate statistics per round
    print(f"\n[bt] Computing aggregate statistics...")
    by_round = {}
    for item in all_results:
        rnd = item["round"]
        if rnd not in by_round:
            by_round[rnd] = []
        by_round[rnd].append(item)

    report = {}
    for rnd, items in sorted(by_round.items()):
        q_sims = [it["bt_e5_sim_question"] for it in items]
        e_sims = [it["bt_e5_sim_evidence"] for it in items]
        combined_sims = [it["bt_e5_sim"] for it in items]
        
        report[rnd] = {
            "n": len(items),
            "bt_e5_sim_question": {
                "mean": round(float(np.mean(q_sims)), 4),
                "median": round(float(np.median(q_sims)), 4),
                "std": round(float(np.std(q_sims)), 4),
                "pct_90": round(100 * sum(1 for s in q_sims if s >= 0.90) / len(q_sims), 2),
            },
            "bt_e5_sim_evidence": {
                "mean": round(float(np.mean(e_sims)), 4),
                "median": round(float(np.median(e_sims)), 4),
                "std": round(float(np.std(e_sims)), 4),
                "pct_90": round(100 * sum(1 for s in e_sims if s >= 0.90) / len(e_sims), 2),
            },
            "bt_e5_sim_combined": {
                "mean": round(float(np.mean(combined_sims)), 4),
                "median": round(float(np.median(combined_sims)), 4),
                "std": round(float(np.std(combined_sims)), 4),
                "pct_90": round(100 * sum(1 for s in combined_sims if s >= 0.90) / len(combined_sims), 2),
            },
        }

    # Statistical tests vs R1
    if "1" in by_round:
        r1_items = {it["id"]: it for it in by_round["1"]}
        tests = {}
        
        for rnd, items in sorted(by_round.items()):
            if rnd == "1":
                continue
            
            # Match items by ID
            matched_r1_q = []
            matched_rk_q = []
            matched_r1_e = []
            matched_rk_e = []
            matched_r1_c = []
            matched_rk_c = []
            
            for item in items:
                iid = item["id"]
                if iid in r1_items:
                    matched_r1_q.append(r1_items[iid]["bt_e5_sim_question"])
                    matched_rk_q.append(item["bt_e5_sim_question"])
                    matched_r1_e.append(r1_items[iid]["bt_e5_sim_evidence"])
                    matched_rk_e.append(item["bt_e5_sim_evidence"])
                    matched_r1_c.append(r1_items[iid]["bt_e5_sim"])
                    matched_rk_c.append(item["bt_e5_sim"])
            
            if len(matched_r1_q) > 10:
                stat_q, p_q = _wilcoxon_safe(matched_r1_q, matched_rk_q)
                stat_e, p_e = _wilcoxon_safe(matched_r1_e, matched_rk_e)
                stat_c, p_c = _wilcoxon_safe(matched_r1_c, matched_rk_c)
                
                tests[f"r1_vs_r{rnd}"] = {
                    "n_matched": len(matched_r1_q),
                    "question": {
                        "mean_diff": round(float(np.mean(matched_rk_q)) - float(np.mean(matched_r1_q)), 4),
                        "wilcoxon_stat": stat_q,
                        "p_value": p_q,
                    },
                    "evidence": {
                        "mean_diff": round(float(np.mean(matched_rk_e)) - float(np.mean(matched_r1_e)), 4),
                        "wilcoxon_stat": stat_e,
                        "p_value": p_e,
                    },
                    "combined": {
                        "mean_diff": round(float(np.mean(matched_rk_c)) - float(np.mean(matched_r1_c)), 4),
                        "wilcoxon_stat": stat_c,
                        "p_value": p_c,
                    },
                }
        
        report["statistical_tests"] = _to_py(tests)

    report_path = OUT_DIR / "backtrans_report.json"
    report_path.write_text(
        json.dumps(_to_py(report), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[bt] Report saved → {report_path}")

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY: Back-translation Fidelity (bt_e5_sim)")
    print(f"{'='*60}")
    for rnd in sorted(by_round.keys(), key=lambda x: int(x) if x.isdigit() else 999):
        r = report[rnd]
        print(f"Round {rnd}:")
        print(f"  Question:  {r['bt_e5_sim_question']['mean']:.4f} ± {r['bt_e5_sim_question']['std']:.4f} "
              f"({r['bt_e5_sim_question']['pct_90']:.1f}% ≥0.90)")
        print(f"  Evidence:  {r['bt_e5_sim_evidence']['mean']:.4f} ± {r['bt_e5_sim_evidence']['std']:.4f} "
              f"({r['bt_e5_sim_evidence']['pct_90']:.1f}% ≥0.90)")
        print(f"  Combined:  {r['bt_e5_sim_combined']['mean']:.4f} ± {r['bt_e5_sim_combined']['std']:.4f} "
              f"({r['bt_e5_sim_combined']['pct_90']:.1f}% ≥0.90)")
    print()


if __name__ == "__main__":
    main()
