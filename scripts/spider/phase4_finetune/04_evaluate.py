"""
Phase 4 — Spider: Quality Evaluation on Held-Out Gold

Evaluates OSS translations against human gold (L5_vi \ L3_vi, 866 items)
using bt_sim (multilingual-e5-large cosine similarity).

Metrics:
  - mean_bt_sim (OSS vs human gold)
  - paired t-test: OSS vs human gold sims
  - Cohen's d effect size
  - TOST equivalence test (ε = 0.01, i.e. within 1pp)

Output: data/spider/oss/quality_report.json

Usage:
  python scripts/spider/phase4_finetune/04_evaluate.py
  python scripts/spider/phase4_finetune/04_evaluate.py --epsilon 0.02
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.similarity import compute_similarities_batch  # noqa: E402

# ── Paths ──────────────────────────────────────────────────────────────────────
L5_PATH      = ROOT / "data/spider/manual/L5_greedy_vi.json"
L3_PATH      = ROOT / "data/spider/manual/L3_greedy_vi.json"
OSS_TRAIN    = ROOT / "data/spider/oss/oss_train_remaining.json"
REPORT_OUT   = ROOT / "data/spider/oss/quality_report.json"

DEFAULT_EPS  = 0.01   # TOST equivalence margin (1 pp)


# ── Stats helpers ──────────────────────────────────────────────────────────────

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Paired Cohen's d (difference scores)."""
    diff = a - b
    return float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0


def tost(a: np.ndarray, b: np.ndarray, eps: float) -> dict:
    """
    Two One-Sided t-Tests for equivalence.
    H0: |mean(a) - mean(b)| >= eps
    Reject H0 (conclude equivalence) when both p-values < alpha=0.05.
    """
    diff = a - b
    n = len(diff)
    mean_d = diff.mean()
    se = diff.std(ddof=1) / np.sqrt(n)

    # Lower bound: diff > -eps
    t_lower = (mean_d + eps) / se
    p_lower = float(stats.t.sf(t_lower, df=n - 1))   # one-tailed upper

    # Upper bound: diff < +eps
    t_upper = (mean_d - eps) / se
    p_upper = float(stats.t.cdf(t_upper, df=n - 1))  # one-tailed lower

    p_tost = max(p_lower, p_upper)
    return {
        "t_lower": float(t_lower),
        "p_lower": float(p_lower),
        "t_upper": float(t_upper),
        "p_upper": float(p_upper),
        "p_tost":  p_tost,
        "equivalent_at_05": bool(p_tost < 0.05),
        "epsilon": eps,
    }


def paired_ttest(a: np.ndarray, b: np.ndarray) -> dict:
    t, p = stats.ttest_rel(a, b)
    return {"t": float(t), "p": float(p), "significant_at_05": bool(p < 0.05)}


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epsilon", type=float, default=DEFAULT_EPS,
                        help="TOST equivalence margin (default: 0.01 = 1pp)")
    args = parser.parse_args()

    # ── Load data ───────────────────────────────────────────────────────────
    print("[load] Loading data …")
    l5_items = json.loads(L5_PATH.read_text())
    l3_ids   = {x["id"] for x in json.loads(L3_PATH.read_text())}
    oss_map  = {x["id"]: x for x in json.loads(OSS_TRAIN.read_text())}

    # Held-out gold: L5 \ L3
    gold_items = [x for x in l5_items if x["id"] not in l3_ids]
    print(f"[data] Gold held-out (L5 \\ L3):  {len(gold_items)}")

    # Match with OSS translations
    matched = []
    missing = 0
    for g in gold_items:
        if g["id"] in oss_map:
            matched.append((g, oss_map[g["id"]]))
        else:
            missing += 1
    print(f"[data] Matched to OSS:            {len(matched)}  (missing: {missing})")

    if not matched:
        print("[error] No matched items — cannot evaluate.")
        sys.exit(1)

    en_texts   = [g["question"]    for g, _ in matched]
    gold_vi    = [g["question_vi"] for g, _ in matched]
    oss_vi     = [o["question_vi"] for _, o in matched]

    # ── Compute bt_sim ──────────────────────────────────────────────────────
    print("[sim] Computing bt_sim for gold translations …")
    gold_sims = np.array(compute_similarities_batch(en_texts, gold_vi))

    print("[sim] Computing bt_sim for OSS translations …")
    oss_sims  = np.array(compute_similarities_batch(en_texts, oss_vi))

    # ── Stats ────────────────────────────────────────────────────────────────
    gold_mean = float(gold_sims.mean())
    oss_mean  = float(oss_sims.mean())
    gap       = oss_mean - gold_mean

    tt   = paired_ttest(oss_sims, gold_sims)
    tost_result = tost(oss_sims, gold_sims, eps=args.epsilon)
    d    = cohens_d(oss_sims, gold_sims)

    report = {
        "n_items": len(matched),
        "gold": {
            "mean_bt_sim": gold_mean,
            "std":  float(gold_sims.std()),
            "min":  float(gold_sims.min()),
            "max":  float(gold_sims.max()),
        },
        "oss": {
            "mean_bt_sim": oss_mean,
            "std":  float(oss_sims.std()),
            "min":  float(oss_sims.min()),
            "max":  float(oss_sims.max()),
        },
        "gap_oss_minus_gold": gap,
        "paired_ttest":  tt,
        "tost":          tost_result,
        "cohens_d":      d,
        "verdict": (
            "EQUIVALENT"
            if tost_result["equivalent_at_05"]
            else ("OSS_BETTER" if gap > 0 else "OSS_WORSE")
        ),
    }

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    # ── Print summary ────────────────────────────────────────────────────────
    print(f"""
─── Phase 4 Quality Report (held-out gold, n={len(matched)}) ───
  Human gold  bt_sim : {gold_mean:.4f}
  OSS         bt_sim : {oss_mean:.4f}
  Gap (OSS-gold)     : {gap:+.4f}

  Paired t-test      : t={tt['t']:.3f}, p={tt['p']:.4f}  {'*' if tt['significant_at_05'] else 'n.s.'}
  Cohen's d          : {d:.3f}
  TOST (ε={args.epsilon})    : p={tost_result['p_tost']:.4f}  → {'EQUIVALENT ✓' if tost_result['equivalent_at_05'] else 'NOT equivalent'}

  Verdict : {report['verdict']}
  Report  : {REPORT_OUT}
""")


if __name__ == "__main__":
    main()
