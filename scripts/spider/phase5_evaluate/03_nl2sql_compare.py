"""
Phase 5c — Spider: Hybrid vs Full-GPT NL2SQL TOST Comparison

Compares downstream NL2SQL quality:
  Run A (hybrid):   fine-tuned model from Phase 5b on hybrid VI dev
                    (15% human L3 + 25% GPT25 + 60% OSS corpus)
  Run B (full-GPT): Phase 3 Round-5 zero-shot NL2SQL on GPT-R5-translated dev
                    (100% GPT translation, no human seeds)

TOST equivalence test (ε = 3pp) on paired EX scores.

Claim: HITL hybrid corpus strategy is statistically equivalent to
full-GPT translation for downstream NL2SQL utility.

Inputs:
  data/spider/phase5/nl2sql_vi_items.json   (from 02_nl2sql_finetune.py, run=vi_hybrid)
  data/spider/gpt/eval/ea_items.json        (from Phase 3, round=r5)

Output:
  data/spider/phase5/nl2sql_compare.json

Usage:
  python scripts/spider/phase5_evaluate/03_nl2sql_compare.py
  python scripts/spider/phase5_evaluate/03_nl2sql_compare.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Paths ──────────────────────────────────────────────────────────────────────
PHASE5_ITEMS_PATH  = ROOT / "data/spider/phase5/nl2sql_vi_items.json"
PHASE3_ITEMS_PATH  = ROOT / "data/spider/gpt/eval/ea_items.json"
PHASE5_DIR         = ROOT / "data/spider/phase5"
COMPARE_PATH       = PHASE5_DIR / "nl2sql_compare.json"

# Phase 3 EA baseline constants (from ea_summary.json)
PHASE3_R5_EA       = 0.7427
EQUIV_MARGIN       = 0.03   # 3pp TOST margin


# ── Stats helpers ──────────────────────────────────────────────────────────────

def _tost_wilcoxon(a_vec: list[int], b_vec: list[int], margin: float = EQUIV_MARGIN):
    """TOST Wilcoxon signed-rank test.  Returns (equiv_p, p_lower, p_upper)."""
    diff = np.array(b_vec, dtype=float) - np.array(a_vec, dtype=float)
    try:
        sl = diff + margin
        _, p_lower = wilcoxon(sl, alternative="greater") if any(sl != 0) else (0.0, 0.0)
    except Exception:
        p_lower = 1.0
    try:
        su = diff - margin
        _, p_upper = wilcoxon(su, alternative="less") if any(su != 0) else (0.0, 0.0)
    except Exception:
        p_upper = 1.0
    return max(p_lower, p_upper), p_lower, p_upper


def _bootstrap_ci(vec: list[int], n: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    a   = np.array(vec, dtype=float)
    means = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n)]
    return {
        "mean":     round(float(a.mean()), 4),
        "ci_lower": round(float(np.percentile(means, 2.5)), 4),
        "ci_upper": round(float(np.percentile(means, 97.5)), 4),
    }


def _per_class_ea(items: list[dict]) -> dict:
    from collections import defaultdict
    per: dict[str, list[int]] = defaultdict(list)
    for r in items:
        per[r.get("sql_class", "unknown")].append(r["ea"])
    return {
        cls: {"n": len(v), "ea": round(float(np.mean(v)), 4)}
        for cls, v in sorted(per.items())
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Print plan and expected inputs, then exit.")
    args = parser.parse_args()

    if args.dry_run:
        print("[dry-run] Phase 5c — Hybrid vs Full-GPT TOST Comparison")
        print(f"  Run A source: {PHASE5_ITEMS_PATH}")
        print(f"  Run B source: {PHASE3_ITEMS_PATH}  (round='r5')")
        print(f"  Output:       {COMPARE_PATH}")
        print(f"  TOST margin:  {EQUIV_MARGIN} (3pp)")
        if not PHASE5_ITEMS_PATH.exists():
            print("[warn] Phase 5b items not yet generated — run 02_nl2sql_finetune.py first")
        return

    # ── Load Run A (hybrid fine-tuned model) ──────────────────────────────────
    if not PHASE5_ITEMS_PATH.exists():
        raise FileNotFoundError(
            f"Phase 5b items not found: {PHASE5_ITEMS_PATH}\n"
            "Run 02_nl2sql_finetune.py first."
        )
    p5_items = json.loads(PHASE5_ITEMS_PATH.read_text())
    run_a_items = [r for r in p5_items if r["run"] == "vi_hybrid"]
    if not run_a_items:
        raise ValueError("No 'vi_hybrid' run found in nl2sql_vi_items.json")

    run_a_map = {r["id"]: r for r in run_a_items}
    print(f"[A] Hybrid NL2SQL: {len(run_a_map)} items, EA={float(np.mean([r['ea'] for r in run_a_items])):.4f}")

    # ── Load Run B (Phase 3 GPT R5 zero-shot) ────────────────────────────────
    p3_items = json.loads(PHASE3_ITEMS_PATH.read_text())
    run_b_items = [r for r in p3_items if r["round"] == "r5"]
    if not run_b_items:
        raise ValueError("No 'r5' round found in ea_items.json")

    run_b_map = {r["id"]: r for r in run_b_items}
    print(f"[B] GPT R5 zero-shot: {len(run_b_map)} items, EA={float(np.mean([r['ea'] for r in run_b_items])):.4f}")

    # ── Align ─────────────────────────────────────────────────────────────────
    common_ids = sorted(set(run_a_map) & set(run_b_map))
    if len(common_ids) < 10:
        raise ValueError(f"Too few aligned items: {len(common_ids)}")
    print(f"[align] Aligned by ID: {len(common_ids)} pairs")

    a_vec = [run_a_map[i]["ea"] for i in common_ids]
    b_vec = [run_b_map[i]["ea"] for i in common_ids]

    # ── Stats ─────────────────────────────────────────────────────────────────
    ea_a = float(np.mean(a_vec))
    ea_b = float(np.mean(b_vec))
    equiv_p, p_lo, p_hi = _tost_wilcoxon(a_vec, b_vec)
    ci_a = _bootstrap_ci(a_vec)
    ci_b = _bootstrap_ci(b_vec)

    # Per-class EA (only for Run A which has sql_class)
    per_class_a = _per_class_ea(run_a_items)

    report = {
        "run_a": {
            "label":       "vi_hybrid_finetuned",
            "description": "Qwen2.5-Coder-7B fine-tuned on L3+GPT25+OSS VI corpus (8,659 items)",
            "n":           len(run_a_items),
            "ea":          ci_a,
            "per_sql_class": per_class_a,
        },
        "run_b": {
            "label":       "gpt_r5_zeroshot",
            "description": "Qwen2.5-Coder-7B zero-shot on Phase 3 GPT-R5 VI dev (seed=15%)",
            "n":           len(run_b_items),
            "ea":          ci_b,
        },
        "comparison": {
            "n_aligned":         len(common_ids),
            "gap_a_minus_b":     round(ea_a - ea_b, 4),
            "tost": {
                "margin":          EQUIV_MARGIN,
                "p_tost":          round(equiv_p, 6),
                "p_lower":         round(p_lo, 6),
                "p_upper":         round(p_hi, 6),
                "equivalent_at_05": bool(equiv_p < 0.05),
            },
        },
        "phase3_summary": {
            "gpt_r5_ea_reference": PHASE3_R5_EA,
            "note": "Phase 3 used zero-shot Qwen on GPT-only dev; "
                    "Phase 5b fine-tunes on full hybrid VI train corpus.",
        },
    }

    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    COMPARE_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    equiv_str = "EQUIVALENT ✓" if equiv_p < 0.05 else "NOT equivalent"
    print(f"""
─── Phase 5c: Hybrid vs Full-GPT TOST (n_aligned={len(common_ids)}) ───

  Run A (hybrid fine-tuned):   EA={ea_a:.4f}  [{ci_a['ci_lower']:.4f}, {ci_a['ci_upper']:.4f}]
  Run B (GPT R5 zero-shot):    EA={ea_b:.4f}  [{ci_b['ci_lower']:.4f}, {ci_b['ci_upper']:.4f}]
  Gap (A − B):                 {ea_a - ea_b:+.4f}

  TOST ε={EQUIV_MARGIN}:
    p_tost = {equiv_p:.4f} → {equiv_str}

  Report → {COMPARE_PATH}
""")


if __name__ == "__main__":
    main()
