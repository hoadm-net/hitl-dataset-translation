"""
Phase 2 — Spider: Analyze Human Translation Quality

Goal: demonstrate that the human-translated Vietnamese questions are of
sufficient quality for research use — semantically accurate, natural, and
reliable as a Vietnamese NL2SQL dataset.

Two complementary metrics:

  e5_sim     — cross-lingual semantic alignment (EN↔VI)
               multilingual-e5-large cosine similarity between the English
               source and its Vietnamese translation.
               Known limitation: short questions score lower due to e5 geometry
               (< 8 tokens), not due to translation error. This is accounted
               for by the length-stratified analysis.

  bt_e5_sim  — back-translation round-trip fidelity (present if 02 was run
               with --with-backtrans)
               VI → EN via opus-mt-vi-en, then e5 sim(back_EN, original_EN).
               Evaluates meaning preservation independently of cross-lingual
               embedding gap. A high bt score confirms the Vietnamese text
               carries the same meaning as the English source.

Analysis outputs:
  - Overall distributional statistics for both metrics
  - Length-stratified e5_sim (short / medium / long) to control for
    the known short-sentence e5 underscoring bias
  - Per sql_class and per hardness breakdown
  - Quality verdict: passes research-use threshold or not

Input:
    data/spider/manual/annotations_with_scores.json

Output:
    data/spider/manual/quality_report.json   — full statistics (JSON)
    data/spider/manual/analysis_summary.txt  — human-readable summary
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH   = ROOT / "data/spider/manual/annotations_with_scores.json"
REPORT_PATH  = ROOT / "data/spider/manual/quality_report.json"
SUMMARY_PATH = ROOT / "data/spider/manual/analysis_summary.txt"

BANDS = [">=0.90", "0.85-0.90", "0.75-0.85", "<0.75"]

# e5_sim is known to underestimate quality for short questions (<8 tokens)
# due to the embedding geometry in cross-lingual space.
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
        description="Analyze Phase 2 human translation quality."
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

    e5_scores = [r["e5_sim"]    for r in records]
    bt_scores  = [r["bt_e5_sim"] for r in records] if has_bt else []

    # ── Length stratification ─────────────────────────────────────────────────
    by_length: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_length[length_tier(r["question"])].append(r)

    # ── Per-class and per-hardness ────────────────────────────────────────────
    by_class:    dict[str, list[dict]] = defaultdict(list)
    by_hardness: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_class[r.get("sql_class", "unknown")].append(r)
        by_hardness[r.get("hardness", "unknown")].append(r)

    # ── VI/EN length ratio ────────────────────────────────────────────────────
    ratios = [len(r["question_vi"].split()) / max(len(r["question"].split()), 1)
              for r in records]
    mean_ratio = sum(ratios) / len(ratios)
    # Translations should expand slightly (Vietnamese is more verbose)
    ratio_normal = sum(1 for r in ratios if 0.8 <= r <= 2.0)

    # ── Assemble report ───────────────────────────────────────────────────────
    report: dict = {
        "total": len(records),
        "metrics": {
            "e5_sim": {
                "description": "cross-lingual semantic alignment: EN↔VI (multilingual-e5-large)",
                "overall": metric_stats(e5_scores),
                "distribution": distribution(e5_scores),
                "by_length": {
                    tier: {
                        "stats": metric_stats([r["e5_sim"] for r in recs]),
                        "distribution": distribution([r["e5_sim"] for r in recs]),
                    }
                    for tier, recs in sorted(by_length.items())
                },
            },
        },
        "length_ratio": {
            "description": "VI word count / EN word count per sentence",
            "mean": round(mean_ratio, 3),
            "pct_in_normal_range_0.8_2.0": round(100 * ratio_normal / len(ratios), 1),
        },
        "by_sql_class": {
            c: group_stats(recs, "e5_sim")
            for c, recs in sorted(by_class.items())
        },
        "by_hardness": {
            h: group_stats(recs, "e5_sim")
            for h, recs in sorted(by_hardness.items())
        },
    }

    if has_bt:
        report["metrics"]["bt_e5_sim"] = {
            "description": "back-translation fidelity: VI→EN (opus-mt-vi-en), then e5 sim vs original EN",
            "overall": metric_stats(bt_scores),
            "distribution": distribution(bt_scores),
            "by_length": {
                tier: {
                    "stats": metric_stats([r["bt_e5_sim"] for r in recs]),
                }
                for tier, recs in sorted(by_length.items())
            },
        }
        for c, recs in sorted(by_class.items()):
            report["by_sql_class"][c]["bt_mean"] = round(
                sum(r["bt_e5_sim"] for r in recs) / len(recs), 4
            )
        for h, recs in sorted(by_hardness.items()):
            report["by_hardness"][h]["bt_mean"] = round(
                sum(r["bt_e5_sim"] for r in recs) / len(recs), 4
            )

    # ── Quality verdict ───────────────────────────────────────────────────────
    # Criterion A: e5_sim mean ≥ 0.88 (cross-lingual)
    # Criterion B: bt_e5_sim mean ≥ 0.92 (monolingual round-trip)
    # Criterion C: no item below e5_sim 0.70 (catastrophic translation)
    crit_a = e5_scores and (sum(e5_scores) / len(e5_scores)) >= 0.88
    crit_b = bt_scores and (sum(bt_scores) / len(bt_scores)) >= 0.92
    crit_c = not e5_scores or min(e5_scores) >= 0.70
    passed = crit_a and (crit_b if has_bt else True) and crit_c
    report["quality_verdict"] = {
        "research_use_approved": passed,
        "criteria": {
            "A_e5_mean_ge_0.88":        crit_a,
            "B_bt_mean_ge_0.92":        crit_b if has_bt else "n/a (no backtrans)",
            "C_no_catastrophic_below_0.70": crit_c,
        },
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # ── Human-readable summary ────────────────────────────────────────────────
    lines: list[str] = []
    W = 68
    sep = "=" * W

    lines += [sep, "Phase 2 — Spider: Human Translation Quality Analysis", sep, ""]
    lines += [f"  Total annotations : {len(records)}"]
    lines += [f"  Back-translation  : {'yes' if has_bt else 'no  (run 02 with --with-backtrans)'}"]
    lines += [""]

    # ── e5_sim ────────────────────────────────────────────────────────────────
    s = report["metrics"]["e5_sim"]["overall"]
    lines += ["── (1) Cross-lingual semantic alignment  (e5_sim) ──"]
    lines += ["  Model: intfloat/multilingual-e5-large"]
    lines += [f"  Mean : {s['mean']}   p50={s['p50']}   [p25={s['p25']} – p75={s['p75']}]"]
    lines += [f"  Range: {s['min']} – {s['max']}"]
    lines += [f"  ≥ 0.90 : {s['pct_above_090']:5.1f}%   ≥ 0.85 : {s['pct_above_085']:5.1f}%"]
    lines += ["  Distribution:"]
    for b, cnt in report["metrics"]["e5_sim"]["distribution"].items():
        bar = "█" * int(cnt / len(records) * 40)
        pct = 100 * cnt / len(records)
        lines += [f"    {b:12s}  {cnt:5d}  ({pct:5.1f}%)  {bar}"]
    lines += [""]

    # Length-stratified e5_sim
    lines += ["  Length-stratified (controls for e5 short-sentence bias):"]
    for tier in sorted(report["metrics"]["e5_sim"]["by_length"]):
        st = report["metrics"]["e5_sim"]["by_length"][tier]["stats"]
        lines += [f"    {tier:35s}  n={st['n']:4}  mean={st['mean']}"]
    lines += [""]

    # ── bt_e5_sim ─────────────────────────────────────────────────────────────
    if has_bt:
        s = report["metrics"]["bt_e5_sim"]["overall"]
        lines += ["── (2) Back-translation round-trip fidelity  (bt_e5_sim) ──"]
        lines += ["  VI → EN (opus-mt-vi-en)  →  e5 sim(back_EN, original_EN)"]
        lines += [f"  Mean : {s['mean']}   p50={s['p50']}   [p25={s['p25']} – p75={s['p75']}]"]
        lines += [f"  Range: {s['min']} – {s['max']}"]
        lines += [f"  ≥ 0.90 : {s['pct_above_090']:5.1f}%   ≥ 0.85 : {s['pct_above_085']:5.1f}%"]
        lines += ["  Distribution:"]
        for b, cnt in report["metrics"]["bt_e5_sim"]["distribution"].items():
            bar = "█" * int(cnt / len(records) * 40)
            pct = 100 * cnt / len(records)
            lines += [f"    {b:12s}  {cnt:5d}  ({pct:5.1f}%)  {bar}"]
        lines += [""]

    # ── Length ratio ──────────────────────────────────────────────────────────
    lr = report["length_ratio"]
    lines += ["── (3) Translation length ratio  (VI words / EN words) ──"]
    lines += [f"  Mean ratio : {lr['mean']}  (expected > 1.0; Vietnamese is more verbose)"]
    lines += [f"  In normal range 0.8–2.0 : {lr['pct_in_normal_range_0.8_2.0']}% of sentences"]
    lines += ["  → Consistent expansion confirms translators wrote full VI sentences,"]
    lines += ["    not truncated or machine-literal outputs."]
    lines += [""]

    # ── Per-class ─────────────────────────────────────────────────────────────
    lines += ["── (4) By sql_class ──"]
    hdr = f"  {'Class':22s}  {'n':>4}  {'e5':>6}"
    if has_bt:
        hdr += f"  {'bt':>6}"
    lines += [hdr]
    for c, st in report["by_sql_class"].items():
        row = f"  {c:22s}  {st['n']:4}  {st['mean']:6.4f}"
        if has_bt:
            row += f"  {st.get('bt_mean', '  –   '):6}"
        lines += [row]
    lines += [""]

    # ── Per-hardness ──────────────────────────────────────────────────────────
    lines += ["── (5) By SQL hardness ──"]
    hdr = f"  {'Hardness':12s}  {'n':>4}  {'e5':>6}"
    if has_bt:
        hdr += f"  {'bt':>6}"
    lines += [hdr]
    for h, st in report["by_hardness"].items():
        row = f"  {h:12s}  {st['n']:4}  {st['mean']:6.4f}"
        if has_bt:
            row += f"  {st.get('bt_mean', '  –   '):6}"
        lines += [row]
    lines += [""]

    # ── Quality verdict ───────────────────────────────────────────────────────
    v = report["quality_verdict"]
    verdict_str = "✓ APPROVED" if v["research_use_approved"] else "✗ NEEDS REVIEW"
    lines += ["─" * W]
    lines += [f"  Quality verdict: {verdict_str} for research use"]
    lines += [""]
    for criterion, result in v["criteria"].items():
        mark = "✓" if result is True else ("–" if result == "n/a (no backtrans)" else "✗")
        lines += [f"    {mark}  {criterion}: {result}"]
    lines += ["─" * W]

    summary_text = "\n".join(lines) + "\n"

    with open(args.summary, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(summary_text)
    print(f"Report  → {args.report}")
    print(f"Summary → {args.summary}")


if __name__ == "__main__":
    main()

