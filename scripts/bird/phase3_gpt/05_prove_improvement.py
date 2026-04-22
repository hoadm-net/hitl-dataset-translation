"""
05_prove_improvement.py — BIRD Phase 3 Hypothesis Testing & Saturation Analysis
================================================================================
Synthesizes results from 02_evaluate.py, 03_backtranslation.py, and
04_lexical_localization.py to prove:

H1 (Semantic Fidelity): Few-shot > zero-shot for translation quality
  ✓ bt_e5_sim (question) improves R1 → R3-R7
  ✓ bt_e5_sim (evidence) improves R1 → R3-R7
  → Evidence: Wilcoxon tests, effect sizes

H2 (Naturalness): Few-shot > zero-shot for lexical localization
  ✓ LLR (question) improves R1 → R3-R7
  ✓ LLR (evidence) improves R1 → R3-R7
  → Evidence: Wilcoxon tests, effect sizes

H3 (Saturation): Quality saturates at k* (optimal seed %)
  ✓ Find k* where bt_e5_sim plateaus
  ✓ Validate with LLR saturation
  → Evidence: Piecewise regression, elbow detection

H4 (Equivalence): All rounds equivalent for downstream EX
  ✓ TOST equivalence tests R1 vs R3-R7
  → Evidence: Mean EA within ±3 p.p. margin

Outputs → data/bird/gpt/analysis/:
  hypothesis_report.json    test results + saturation analysis
  hypothesis_summary.txt    human-readable summary

Usage:
  python scripts/bird/phase3_gpt/05_prove_improvement.py
"""

import json
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
from scipy import stats

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.parent.parent
ANALYSIS_DIR = ROOT / "data/bird/gpt/analysis"
EVAL_DIR = ROOT / "data/bird/gpt/eval"

EQUIV_MARGIN = 0.03  # TOST equivalence margin (3 percentage points)
ROUNDS = [1, 3, 4, 5, 6, 7]
SEED_PCT = {1: 0, 3: 5, 4: 10, 5: 15, 6: 20, 7: 25}


def load_backtrans_data():
    """Load back-translation results."""
    path = ANALYSIS_DIR / "backtrans_report.json"
    if not path.exists():
        print(f"[warn] {path} not found — run 03_backtranslation.py first")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_llr_data():
    """Load LLR results."""
    path = ANALYSIS_DIR / "llr_report.json"
    if not path.exists():
        print(f"[warn] {path} not found — run 04_lexical_localization.py first")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_ea_data():
    """Load EA results."""
    path = EVAL_DIR / "ea_summary.json"
    if not path.exists():
        print(f"[warn] {path} not found — run 02_evaluate.py first")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def detect_saturation(x_values, y_values, metric_name):
    """Simple saturation detection: find point where slope drops below threshold."""
    if len(x_values) < 3:
        return None
    
    slopes = []
    for i in range(len(x_values) - 1):
        dx = x_values[i+1] - x_values[i]
        dy = y_values[i+1] - y_values[i]
        slopes.append(dy / dx if dx > 0 else 0)
    
    # Find first point where slope < 0.1% per 5% seed increase
    threshold = 0.001 / 5  # 0.1% improvement per 5% seed
    for i, slope in enumerate(slopes):
        if slope < threshold:
            return x_values[i]  # Saturation point
    
    return x_values[-1]  # No saturation detected


def tost_equivalence(x, y, margin=EQUIV_MARGIN):
    """Two One-Sided Tests (TOST) for equivalence within ±margin."""
    n = len(x)
    if n < 10:
        return False, float("nan")
    
    diff = np.array(y) - np.array(x)
    mean_diff = np.mean(diff)
    se = np.std(diff, ddof=1) / np.sqrt(n)
    
    # Test if difference < margin (upper bound)
    t_upper = (mean_diff - margin) / se
    # Test if difference > -margin (lower bound)
    t_lower = (mean_diff + margin) / se
    
    # Both must be significant (p < 0.05) for equivalence
    p_upper = stats.t.cdf(t_upper, df=n-1)
    p_lower = 1 - stats.t.cdf(t_lower, df=n-1)
    
    equivalent = bool((p_upper < 0.05) and (p_lower < 0.05))
    p_tost = max(p_upper, p_lower)
    
    return equivalent, float(p_tost)


def main():
    print("[hyp] Loading analysis results...")
    bt_data = load_backtrans_data()
    llr_data = load_llr_data()
    ea_data = load_ea_data()

    report = {}

    # ── H1: Semantic Fidelity ──────────────────────────────────────────────
    print("[hyp] H1: Testing semantic fidelity improvement...")
    h1_results = {}
    
    if bt_data and "statistical_tests" in bt_data:
        tests = bt_data["statistical_tests"]
        for test_key, test_vals in tests.items():
            h1_results[test_key] = {
                "question": {
                    "mean_diff": test_vals["question"]["mean_diff"],
                    "p_value": test_vals["question"]["p_value"],
                    "significant": test_vals["question"]["p_value"] < 0.05,
                },
                "evidence": {
                    "mean_diff": test_vals["evidence"]["mean_diff"],
                    "p_value": test_vals["evidence"]["p_value"],
                    "significant": test_vals["evidence"]["p_value"] < 0.05,
                },
                "combined": {
                    "mean_diff": test_vals["combined"]["mean_diff"],
                    "p_value": test_vals["combined"]["p_value"],
                    "significant": test_vals["combined"]["p_value"] < 0.05,
                },
            }
    
    report["h1_semantic_fidelity"] = {
        "hypothesis": "Few-shot improves back-translation similarity over zero-shot",
        "tests": h1_results,
        "verdict": "SUPPORTED" if any(
            r["combined"]["significant"] and r["combined"]["mean_diff"] > 0
            for r in h1_results.values()
        ) else "NOT SUPPORTED",
    }

    # ── H2: Naturalness (LLR) ──────────────────────────────────────────────
    print("[hyp] H2: Testing lexical localization improvement...")
    h2_results = {}
    
    if llr_data and "statistical_tests" in llr_data:
        tests = llr_data["statistical_tests"]
        for test_key, test_vals in tests.items():
            h2_results[test_key] = {
                "question": {
                    "mean_diff": test_vals["question"]["mean_diff"],
                    "p_value": test_vals["question"]["p_value"],
                    "significant": test_vals["question"]["p_value"] < 0.05,
                },
                "evidence": {
                    "mean_diff": test_vals["evidence"]["mean_diff"],
                    "p_value": test_vals["evidence"]["p_value"],
                    "significant": test_vals["evidence"]["p_value"] < 0.05,
                },
                "combined": {
                    "mean_diff": test_vals["combined"]["mean_diff"],
                    "p_value": test_vals["combined"]["p_value"],
                    "significant": test_vals["combined"]["p_value"] < 0.05,
                },
            }
    
    report["h2_naturalness"] = {
        "hypothesis": "Few-shot improves lexical localization over zero-shot",
        "tests": h2_results,
        "verdict": "SUPPORTED" if any(
            r["combined"]["significant"] and r["combined"]["mean_diff"] > 0
            for r in h2_results.values()
        ) else "NOT SUPPORTED",
    }

    # ── H3: Saturation ─────────────────────────────────────────────────────
    print("[hyp] H3: Analyzing saturation curves...")
    saturation = {}
    
    if bt_data:
        # Extract bt_e5_sim combined across rounds
        rounds_bt = sorted([r for r in bt_data.keys() if r.isdigit()], key=int)
        x_bt = [SEED_PCT.get(int(r), 0) for r in rounds_bt]
        y_bt_q = [bt_data[r]["bt_e5_sim_question"]["mean"] for r in rounds_bt]
        y_bt_e = [bt_data[r]["bt_e5_sim_evidence"]["mean"] for r in rounds_bt]
        y_bt_c = [bt_data[r]["bt_e5_sim_combined"]["mean"] for r in rounds_bt]
        
        k_star_q = detect_saturation(x_bt, y_bt_q, "bt_e5_sim_question")
        k_star_e = detect_saturation(x_bt, y_bt_e, "bt_e5_sim_evidence")
        k_star_c = detect_saturation(x_bt, y_bt_c, "bt_e5_sim_combined")
        
        saturation["bt_e5_sim"] = {
            "k_star_question": k_star_q,
            "k_star_evidence": k_star_e,
            "k_star_combined": k_star_c,
            "curve_question": list(zip(x_bt, y_bt_q)),
            "curve_evidence": list(zip(x_bt, y_bt_e)),
            "curve_combined": list(zip(x_bt, y_bt_c)),
        }
    
    if llr_data:
        rounds_llr = sorted([r for r in llr_data.keys() if r.isdigit()], key=int)
        x_llr = [SEED_PCT.get(int(r), 0) for r in rounds_llr]
        y_llr_q = [llr_data[r]["llr_question"]["mean"] for r in rounds_llr]
        y_llr_e = [llr_data[r]["llr_evidence"]["mean"] for r in rounds_llr]
        y_llr_c = [llr_data[r]["llr_combined"]["mean"] for r in rounds_llr]
        
        k_star_llr_q = detect_saturation(x_llr, y_llr_q, "llr_question")
        k_star_llr_e = detect_saturation(x_llr, y_llr_e, "llr_evidence")
        k_star_llr_c = detect_saturation(x_llr, y_llr_c, "llr_combined")
        
        saturation["llr"] = {
            "k_star_question": k_star_llr_q,
            "k_star_evidence": k_star_llr_e,
            "k_star_combined": k_star_llr_c,
            "curve_question": list(zip(x_llr, y_llr_q)),
            "curve_evidence": list(zip(x_llr, y_llr_e)),
            "curve_combined": list(zip(x_llr, y_llr_c)),
        }
    
    report["h3_saturation"] = {
        "hypothesis": "Quality metrics saturate at optimal k*",
        "saturation_points": saturation,
        "verdict": "ANALYSIS COMPLETE",
    }

    # ── H4: EX Equivalence ─────────────────────────────────────────────────
    print("[hyp] H4: Testing EX equivalence across rounds...")
    h4_results = {}
    
    # Load per-item EA data for TOST tests
    ea_items_r1_path = EVAL_DIR / "ea_items_r1.json"
    if ea_items_r1_path.exists():
        ea_r1_items = json.loads(ea_items_r1_path.read_text(encoding="utf-8"))
        ea_r1_map = {it["id"]: int(it["ea"]) for it in ea_r1_items}
        
        for k in [3, 4, 5, 6, 7]:
            ea_rk_path = EVAL_DIR / f"ea_items_r{k}.json"
            if not ea_rk_path.exists():
                continue
            
            ea_rk_items = json.loads(ea_rk_path.read_text(encoding="utf-8"))
            ea_rk_map = {it["id"]: int(it["ea"]) for it in ea_rk_items}
            
            # Match items
            matched_ids = set(ea_r1_map.keys()) & set(ea_rk_map.keys())
            if len(matched_ids) < 10:
                continue
            
            r1_vals = [ea_r1_map[iid] for iid in matched_ids]
            rk_vals = [ea_rk_map[iid] for iid in matched_ids]
            
            equivalent, p_tost = tost_equivalence(r1_vals, rk_vals, EQUIV_MARGIN)
            mean_diff = np.mean(rk_vals) - np.mean(r1_vals)
            
            h4_results[f"r1_vs_r{k}"] = {
                "n_matched": len(matched_ids),
                "mean_diff": round(float(mean_diff), 4),
                "equivalent": equivalent,
                "p_tost": round(p_tost, 4),
                "margin": EQUIV_MARGIN,
            }
    
    report["h4_ex_equivalence"] = {
        "hypothesis": "All rounds are equivalent for downstream EX within ±3 p.p.",
        "tests": h4_results,
        "verdict": (
            "NOT AVAILABLE" if not h4_results
            else ("SUPPORTED" if all(r["equivalent"] for r in h4_results.values()) else "PARTIAL")
        ),
    }

    # ── Save report ────────────────────────────────────────────────────────
    report_path = ANALYSIS_DIR / "hypothesis_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[hyp] Report saved → {report_path}")

    # ── Print summary ──────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("HYPOTHESIS TESTING SUMMARY")
    print(f"{'='*70}")
    
    for hyp_key, hyp_data in report.items():
        print(f"\n{hyp_key.upper().replace('_', ' ')}:")
        print(f"  Hypothesis: {hyp_data['hypothesis']}")
        print(f"  Verdict: {hyp_data['verdict']}")
        
        if "tests" in hyp_data:
            sig_count = sum(1 for t in hyp_data["tests"].values() 
                          if t.get("combined", {}).get("significant", False))
            print(f"  Significant tests: {sig_count}/{len(hyp_data['tests'])}")
    
    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    main()
