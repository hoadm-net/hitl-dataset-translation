"""
Phase 2 — BIRD: Analyze Human Translation Quality

Goal: demonstrate that the human-translated Vietnamese questions + evidence
are of sufficient quality for research use — semantically accurate, natural,
and reliable as a Vietnamese NL2SQL dataset.

BIRD differs from Spider:
  - Both `question` and `evidence` fields must be translated
  - Quality is measured separately for each field, then combined
  - Combined score = min(question_score, evidence_score) — strictest criterion

Metrics:

  e5_sim_question / e5_sim_evidence  — cross-lingual semantic alignment
  e5_sim (combined)                   — min of the two above

  bt_e5_sim_question / bt_e5_sim_evidence  — back-translation fidelity
  bt_e5_sim (combined)                      — min of the two above

Analysis outputs:
  - Overall distributional statistics for all metrics
  - Length-stratified e5_sim (short / medium / long) for questions
  - Per sql_class and per difficulty breakdown
  - Quality verdict: passes research-use threshold or not

Input:
    data/bird/manual/annotations_with_scores.json

Output:
    data/bird/manual/quality_report.json   — full statistics (JSON)
    data/bird/manual/analysis_summary.txt  — human-readable summary
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH   = ROOT / "data/bird/manual/annotations_with_scores.json"
REPORT_PATH  = ROOT / "data/bird/manual/quality_report.json"
SUMMARY_PATH = ROOT / "data/bird/manual/analysis_summary.txt"

BANDS = [">=0.90", "0.85-0.90", "0.75-0.85", "<0.75"]

SHORT_THRESHOLD  = 8   # words in EN question
LONG_THRESHOLD   = 15


def band(score: float) -> str:
    if score >= 0.90:
        return ">=0.90"
    elif score >= 0.85:
        return "0.85-0.90"
    elif score >= 0.75:
        return "0.75-0.85"
    else:
        return "<0.75"


def metric_stats(scores: list[float]) -> dict:
    n = len(scores)
    if n == 0:
        return {}
    sorted_s = sorted(scores)
    p25 = sorted_s[int(0.25 * n)]
    p50 = sorted_s[int(0.50 * n)]
    p75 = sorted_s[int(0.75 * n)]
    return {
        "n":    n,
        "mean": round(sum(scores) / n, 4),
        "min":  round(min(scores), 4),
        "max":  round(max(scores), 4),
        "p25":  round(p25, 4),
        "p50":  round(p50, 4),
        "p75":  round(p75, 4),
        "pct_above_085": round(100 * sum(1 for s in scores if s >= 0.85) / n, 1),
        "pct_above_090": round(100 * sum(1 for s in scores if s >= 0.90) / n, 1),
    }


def group_stats(records: list[dict], key: str) -> dict:
    scores = [r[key] for r in records if key in r]
    if not scores:
        return {}
    n = len(scores)
    return {
        "n":    n,
        "mean": round(sum(scores) / n, 4),
        "min":  round(min(scores), 4),
        "max":  round(max(scores), 4),
    }


def distribution(scores: list[float]) -> dict[str, int]:
    dist = {b: 0 for b in BANDS}
    for s in scores:
        dist[band(s)] += 1
    return dist


def length_tier(question: str) -> str:
    n = len(question.split())
    if n <= SHORT_THRESHOLD:
        return f"short (≤{SHORT_THRESHOLD} words)"
    elif n >= LONG_THRESHOLD:
        return f"long (≥{LONG_THRESHOLD} words)"
    else:
        return f"medium ({SHORT_THRESHOLD+1}–{LONG_THRESHOLD-1} words)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Phase 2 BIRD human translation quality."
    )
    parser.add_argument("--input",   type=Path, default=INPUT_PATH)
    parser.add_argument("--report",  type=Path, default=REPORT_PATH)
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    with open(args.input, encoding="utf-8") as f:
        records = json.load(f)

    has_bt = all("bt_e5_sim" in r for r in records)
    has_e5 = all("e5_sim" in r for r in records)

    if not has_e5:
        print("ERROR: e5_sim not found. Run 02_compute_embeddings.py first.", file=sys.stderr)
        sys.exit(1)

    # Extract scores
    e5_q = [r["e5_sim_question"] for r in records]
    e5_e = [r["e5_sim_evidence"] for r in records]
    e5_c = [r["e5_sim"] for r in records]

    bt_q = [r["bt_e5_sim_question"] for r in records] if has_bt else []
    bt_e = [r["bt_e5_sim_evidence"] for r in records] if has_bt else []
    bt_c = [r["bt_e5_sim"] for r in records] if has_bt else []

    # Length stratification (by question length)
    by_length: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_length[length_tier(r["question"])].append(r)

    # Per-class and per-difficulty
    by_class: dict[str, list[dict]] = defaultdict(list)
    by_difficulty: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_class[r.get("sql_class", "unknown")].append(r)
        diff = r.get("difficulty") or r.get("hardness", "unknown")
        by_difficulty[str(diff)].append(r)

    # VI/EN length ratios
    q_ratios = [len(r["question_vi"].split()) / max(len(r["question"].split()), 1)
                for r in records]
    e_ratios = [len(r["evidence_vi"].split()) / max(len(r["evidence"].split()), 1)
                for r in records if r["evidence"].strip()]
    
    mean_q_ratio = sum(q_ratios) / len(q_ratios)
    mean_e_ratio = sum(e_ratios) / len(e_ratios) if e_ratios else 0.0
    
    q_ratio_normal = sum(1 for r in q_ratios if 0.8 <= r <= 2.0)
    e_ratio_normal = sum(1 for r in e_ratios if 0.8 <= r <= 2.0) if e_ratios else 0

    # Assemble report
    report: dict = {
        "total": len(records),
        "metrics": {
            "e5_sim_question": {
                "description": "cross-lingual semantic alignment: question EN↔VI",
                "overall": metric_stats(e5_q),
                "distribution": distribution(e5_q),
                "by_length": {
                    tier: {
                        "stats": metric_stats([r["e5_sim_question"] for r in recs]),
                    }
                    for tier, recs in sorted(by_length.items())
                },
            },
            "e5_sim_evidence": {
                "description": "cross-lingual semantic alignment: evidence EN↔VI",
                "overall": metric_stats(e5_e),
                "distribution": distribution(e5_e),
            },
            "e5_sim_combined": {
                "description": "combined = min(question, evidence) — strictest criterion",
                "overall": metric_stats(e5_c),
                "distribution": distribution(e5_c),
            },
        },
        "length_ratio": {
            "question": {
                "description": "VI word count / EN word count for questions",
                "mean": round(mean_q_ratio, 3),
                "pct_in_normal_range": round(100 * q_ratio_normal / len(q_ratios), 1),
            },
            "evidence": {
                "description": "VI word count / EN word count for evidence (non-empty only)",
                "mean": round(mean_e_ratio, 3),
                "pct_in_normal_range": round(100 * e_ratio_normal / len(e_ratios), 1) if e_ratios else 0.0,
                "n_non_empty": len(e_ratios),
            },
        },
        "by_sql_class": {
            c: {
                "e5_question_mean": group_stats(recs, "e5_sim_question")["mean"],
                "e5_evidence_mean": group_stats(recs, "e5_sim_evidence")["mean"],
                "e5_combined_mean": group_stats(recs, "e5_sim")["mean"],
                "n": len(recs),
            }
            for c, recs in sorted(by_class.items())
        },
        "by_difficulty": {
            d: {
                "e5_question_mean": group_stats(recs, "e5_sim_question")["mean"],
                "e5_evidence_mean": group_stats(recs, "e5_sim_evidence")["mean"],
                "e5_combined_mean": group_stats(recs, "e5_sim")["mean"],
                "n": len(recs),
            }
            for d, recs in sorted(by_difficulty.items())
        },
    }

    if has_bt:
        report["metrics"]["bt_e5_sim_question"] = {
            "description": "back-translation fidelity: question VI→EN",
            "overall": metric_stats(bt_q),
            "distribution": distribution(bt_q),
        }
        report["metrics"]["bt_e5_sim_evidence"] = {
            "description": "back-translation fidelity: evidence VI→EN",
            "overall": metric_stats(bt_e),
            "distribution": distribution(bt_e),
        }
        report["metrics"]["bt_e5_sim_combined"] = {
            "description": "bt combined = min(question, evidence)",
            "overall": metric_stats(bt_c),
            "distribution": distribution(bt_c),
        }
        
        for c, recs in sorted(by_class.items()):
            report["by_sql_class"][c]["bt_question_mean"] = group_stats(recs, "bt_e5_sim_question")["mean"]
            report["by_sql_class"][c]["bt_evidence_mean"] = group_stats(recs, "bt_e5_sim_evidence")["mean"]
            report["by_sql_class"][c]["bt_combined_mean"] = group_stats(recs, "bt_e5_sim")["mean"]

    # Quality verdict
    crit_a = e5_c and (sum(e5_c) / len(e5_c)) >= 0.88
    crit_b = bt_c and (sum(bt_c) / len(bt_c)) >= 0.92
    crit_c = not e5_c or min(e5_c) >= 0.70
    passed = crit_a and (crit_b if has_bt else True) and crit_c
    
    report["quality_verdict"] = {
        "research_use_approved": passed,
        "criteria": {
            "A_e5_combined_mean_ge_0.88": crit_a,
            "B_bt_combined_mean_ge_0.92": crit_b if has_bt else "n/a",
            "C_no_catastrophic_below_0.70": crit_c,
        },
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Human-readable summary
    lines: list[str] = []
    W = 72
    sep = "=" * W

    lines += [sep, "Phase 2 — BIRD: Human Translation Quality Analysis", sep, ""]
    lines += [f"  Total annotations : {len(records)}"]
    lines += [f"  Back-translation  : {'yes' if has_bt else 'no'}"]
    lines += [""]

    # e5_sim metrics
    lines += ["── (1a) Cross-lingual semantic alignment — QUESTION ──"]
    s = report["metrics"]["e5_sim_question"]["overall"]
    lines += [f"  Mean : {s['mean']}   p50={s['p50']}   [p25={s['p25']} – p75={s['p75']}]"]
    lines += [f"  Range: {s['min']} – {s['max']}"]
    lines += [f"  ≥ 0.90 : {s['pct_above_090']:5.1f}%   ≥ 0.85 : {s['pct_above_085']:5.1f}%"]
    lines += [""]

    lines += ["── (1b) Cross-lingual semantic alignment — EVIDENCE ──"]
    s = report["metrics"]["e5_sim_evidence"]["overall"]
    lines += [f"  Mean : {s['mean']}   p50={s['p50']}   [p25={s['p25']} – p75={s['p75']}]"]
    lines += [f"  Range: {s['min']} – {s['max']}"]
    lines += [f"  ≥ 0.90 : {s['pct_above_090']:5.1f}%   ≥ 0.85 : {s['pct_above_085']:5.1f}%"]
    lines += [""]

    lines += ["── (1c) Combined e5_sim = min(question, evidence) ──"]
    s = report["metrics"]["e5_sim_combined"]["overall"]
    lines += [f"  Mean : {s['mean']}   p50={s['p50']}   [p25={s['p25']} – p75={s['p75']}]"]
    lines += [f"  Range: {s['min']} – {s['max']}"]
    lines += [f"  ≥ 0.90 : {s['pct_above_090']:5.1f}%   ≥ 0.85 : {s['pct_above_085']:5.1f}%"]
    lines += ["  Distribution:"]
    for b, cnt in report["metrics"]["e5_sim_combined"]["distribution"].items():
        bar = "█" * int(cnt / len(records) * 40)
        pct = 100 * cnt / len(records)
        lines += [f"    {b:12s}  {cnt:5d}  ({pct:5.1f}%)  {bar}"]
    lines += [""]

    # Length-stratified for questions
    lines += ["  Length-stratified (question only, controls for short-sentence bias):"]
    for tier in sorted(report["metrics"]["e5_sim_question"]["by_length"]):
        st = report["metrics"]["e5_sim_question"]["by_length"][tier]["stats"]
        lines += [f"    {tier:35s}  n={st['n']:4}  mean={st['mean']}"]
    lines += [""]

    # bt_e5_sim
    if has_bt:
        lines += ["── (2a) Back-translation fidelity — QUESTION ──"]
        s = report["metrics"]["bt_e5_sim_question"]["overall"]
        lines += [f"  Mean : {s['mean']}   p50={s['p50']}   [p25={s['p25']} – p75={s['p75']}]"]
        lines += [f"  ≥ 0.90 : {s['pct_above_090']:5.1f}%   ≥ 0.85 : {s['pct_above_085']:5.1f}%"]
        lines += [""]

        lines += ["── (2b) Back-translation fidelity — EVIDENCE ──"]
        s = report["metrics"]["bt_e5_sim_evidence"]["overall"]
        lines += [f"  Mean : {s['mean']}   p50={s['p50']}   [p25={s['p25']} – p75={s['p75']}]"]
        lines += [f"  ≥ 0.90 : {s['pct_above_090']:5.1f}%   ≥ 0.85 : {s['pct_above_085']:5.1f}%"]
        lines += [""]

        lines += ["── (2c) Combined bt_e5_sim = min(question, evidence) ──"]
        s = report["metrics"]["bt_e5_sim_combined"]["overall"]
        lines += [f"  Mean : {s['mean']}   p50={s['p50']}   [p25={s['p25']} – p75={s['p75']}]"]
        lines += [f"  ≥ 0.90 : {s['pct_above_090']:5.1f}%   ≥ 0.85 : {s['pct_above_085']:5.1f}%"]
        lines += [""]

    # Length ratio
    lines += ["── (3) Translation length ratio ──"]
    qr = report["length_ratio"]["question"]
    lines += [f"  Question: mean={qr['mean']}  (normal range: {qr['pct_in_normal_range']}%)"]
    er = report["length_ratio"]["evidence"]
    lines += [f"  Evidence: mean={er['mean']}  (normal range: {er['pct_in_normal_range']}%)  [n_non_empty={er['n_non_empty']}]"]
    lines += [""]

    # Per sql_class
    lines += ["── (4) By sql_class ──"]
    hdr = f"  {'Class':22s}  {'n':>4}  {'Q':>6}  {'E':>6}  {'Combined':>8}"
    if has_bt:
        hdr += f"  {'bt_Q':>6}  {'bt_E':>6}  {'bt_Comb':>8}"
    lines += [hdr]
    for c, st in report["by_sql_class"].items():
        row = f"  {c:22s}  {st['n']:4}  {st['e5_question_mean']:6.4f}  {st['e5_evidence_mean']:6.4f}  {st['e5_combined_mean']:8.4f}"
        if has_bt:
            row += f"  {st.get('bt_question_mean', 0):6.4f}  {st.get('bt_evidence_mean', 0):6.4f}  {st.get('bt_combined_mean', 0):8.4f}"
        lines += [row]
    lines += [""]

    # Per difficulty
    lines += ["── (5) By difficulty ──"]
    hdr = f"  {'Difficulty':12s}  {'n':>4}  {'Q':>6}  {'E':>6}  {'Combined':>8}"
    lines += [hdr]
    for d, st in report["by_difficulty"].items():
        row = f"  {d:12s}  {st['n']:4}  {st['e5_question_mean']:6.4f}  {st['e5_evidence_mean']:6.4f}  {st['e5_combined_mean']:8.4f}"
        lines += [row]
    lines += [""]

    # Quality verdict
    lines += ["── (6) Quality Verdict ──"]
    verdict = report["quality_verdict"]
    status = "✅ APPROVED" if verdict["research_use_approved"] else "❌ NEEDS REVIEW"
    lines += [f"  Research use: {status}"]
    lines += ["  Criteria:"]
    for k, v in verdict["criteria"].items():
        check = "✓" if v is True else ("✗" if v is False else "–")
        lines += [f"    [{check}] {k}"]
    lines += [""]
    lines += [sep]

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nQuality analysis complete:")
    print(f"  Report  → {args.report}")
    print(f"  Summary → {args.summary}")
    print(f"\n{status}")


if __name__ == "__main__":
    main()
"""
Phase 2 — BIRD: Analyze Translation Quality
Input:  data/bird/manual/annotations_with_scores.json
Output: data/bird/manual/quality_report.json
        data/bird/manual/low_quality.json
"""
# TODO: Implement after embeddings are computed.
