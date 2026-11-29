"""
Phase 5c — Spider: Hybrid vs Full-GPT NL2SQL paired comparison

Compares downstream NL2SQL quality:
  Run A (hybrid):   zero-shot Qwen2.5-Coder-7B on hybrid OSS VI dev (Phase 5b)
                    (15% human L3 + 25% GPT25 + 60% OSS corpus)
  Run B (full-GPT): Phase 3 Round-5 zero-shot NL2SQL on GPT-R5-translated dev
                    (100% GPT translation, no human seeds)

Paired EX difference (A − B) with Newcombe/bootstrap/Wald CIs and McNemar.

Inputs:
  data/spider/phase5/nl2sql_vi_items.json   (from 02_nl2sql_eval.py, run=vi_hybrid)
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import align, paired_binary  # noqa: E402

# ── Paths ──────────────────────────────────────────────────────────────────────
PHASE5_ITEMS_PATH  = ROOT / "data/spider/phase5/nl2sql_vi_items.json"
PHASE3_ITEMS_PATH  = ROOT / "data/spider/gpt/eval/ea_items.json"
PHASE5_DIR         = ROOT / "data/spider/phase5"
COMPARE_PATH       = PHASE5_DIR / "nl2sql_compare.json"

# Phase 3 EA baseline constants (from ea_summary.json)
PHASE3_R5_EA       = 0.7427
OSS_DEV_PATH       = ROOT / "data/spider/oss/oss_dev.json"
R5_TRANS_PATH      = ROOT / "data/spider/gpt/dev_rounds/round_5/translations.json"


# ── Stats helpers ──────────────────────────────────────────────────────────────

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
        print("[dry-run] Phase 5c — Hybrid vs Full-GPT paired comparison")
        print(f"  Run A source: {PHASE5_ITEMS_PATH}")
        print(f"  Run B source: {PHASE3_ITEMS_PATH}  (round='r5')")
        print(f"  Output:       {COMPARE_PATH}")
        if not PHASE5_ITEMS_PATH.exists():
            print("[warn] Phase 5b items not yet generated — run 02_nl2sql_eval.py first")
        return

    # ── Load Run A (hybrid OSS, zero-shot NL2SQL) ──────────────────────────────────
    if not PHASE5_ITEMS_PATH.exists():
        raise FileNotFoundError(
            f"Phase 5b items not found: {PHASE5_ITEMS_PATH}\n"
            "Run 02_nl2sql_eval.py first."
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

    # ── Align by id, verified by EN question text ─────────────────────────────
    q_oss = {r["id"]: r["question"] for r in json.loads(OSS_DEV_PATH.read_text())}
    q_r5  = {r["id"]: r["question"] for r in json.loads(R5_TRANS_PATH.read_text())}
    a_q = [{**r, "question": q_oss[r["id"]]} for r in run_a_items if r["id"] in q_oss]
    b_q = [{**r, "question": q_r5[r["id"]]} for r in run_b_items if r["id"] in q_r5]
    pairs = align(a_q, b_q, key=lambda r: r["id"], check=lambda r: r["question"])
    if len(pairs) < 10:
        raise ValueError(f"Too few aligned items: {len(pairs)}")
    print(f"[align] Aligned by ID (question-checked): {len(pairs)} pairs")

    a_vec = [int(x["ea"]) for x, _ in pairs]
    b_vec = [int(y["ea"]) for _, y in pairs]

    # ── Stats ─────────────────────────────────────────────────────────────────
    ea_a = float(np.mean(a_vec))
    ea_b = float(np.mean(b_vec))
    paired = paired_binary(a_vec, b_vec)   # diff = A - B
    ci_a = _bootstrap_ci(a_vec)
    ci_b = _bootstrap_ci(b_vec)

    # Per-class EA (only for Run A which has sql_class)
    per_class_a = _per_class_ea(run_a_items)

    report = {
        "run_a": {
            "label":       "vi_hybrid_oss",
            "description": "Zero-shot Qwen2.5-Coder-7B on hybrid OSS VI dev (L3+GPT25 fine-tuned translator)",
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
            "n_aligned": len(pairs),
            "alignment": "id, checked against EN question text",
            "paired_a_minus_b": paired,
        },
        "phase3_summary": {
            "gpt_r5_ea_reference": PHASE3_R5_EA,
            "note": "Both systems use zero-shot Qwen2.5-Coder-7B; only translation source differs.",
        },
    }

    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    COMPARE_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print(f"""
─── Phase 5c: Hybrid vs Full-GPT (n_aligned={len(pairs)}) ───

  Run A (hybrid OSS):         EA={ea_a:.4f}  [{ci_a['ci_lower']:.4f}, {ci_a['ci_upper']:.4f}]
  Run B (GPT R5 zero-shot):    EA={ea_b:.4f}  [{ci_b['ci_lower']:.4f}, {ci_b['ci_upper']:.4f}]
  Gap (A − B):                 {ea_a - ea_b:+.4f}

  Paired A − B: diff={paired['diff']:+.4f}  95% CI (Newcombe) {paired['ci']['95']['newcombe']}  90% {paired['ci']['90']['newcombe']}  McNemar p={paired['mcnemar']['p']:.4g}

  Report → {COMPARE_PATH}
""")


if __name__ == "__main__":
    main()
