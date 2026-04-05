"""
Phase 2 — Spider: Analyze Translation Quality

Prints LaBSE score statistics and flags samples below the acceptance threshold
(0.85 for manual translations) for researcher review.

Note on thresholds:
    0.85 is used here (manual translations) vs 0.75 in Phase 3/4 (automated).
    Human translators work on full-length questions with full context; a higher
    bar is appropriate. The 0.75 threshold accommodates LaBSE's known
    underscoring of very short questions in automated pipelines.

Input:
    data/spider/manual/annotations_with_scores.json

Output:
    data/spider/manual/quality_report.json   — score statistics per sql_class + overall
    data/spider/manual/flagged.json          — samples with labse_score < THRESHOLD
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = ROOT / "data/spider/manual/annotations_with_scores.json"
REPORT_PATH = ROOT / "data/spider/manual/quality_report.json"
FLAGGED_PATH = ROOT / "data/spider/manual/flagged.json"

THRESHOLD = 0.85


def bucket(score: float) -> str:
    if score >= 0.90:
        return ">=0.90"
    elif score >= 0.85:
        return "0.85-0.90"
    elif score >= 0.75:
        return "0.75-0.85"
    else:
        return "<0.75"


def class_stats(records: list[dict]) -> dict:
    scores = [r["labse_score"] for r in records]
    flagged = [r for r in records if r["labse_score"] < THRESHOLD]
    return {
        "count": len(records),
        "mean": round(sum(scores) / len(scores), 4),
        "min": round(min(scores), 4),
        "max": round(max(scores), 4),
        "flagged_count": len(flagged),
        "flagged_pct": round(100 * len(flagged) / len(records), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase 2 annotation quality.")
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--flagged", type=Path, default=FLAGGED_PATH)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    with open(args.input, encoding="utf-8") as f:
        records = json.load(f)

    scores = [r["labse_score"] for r in records]
    flagged = [r for r in records if r["labse_score"] < args.threshold]

    # Per-class stats
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_class[r["sql_class"]].append(r)

    report = {
        "total": len(records),
        "threshold": args.threshold,
        "overall": {
            "mean": round(sum(scores) / len(scores), 4),
            "min": round(min(scores), 4),
            "max": round(max(scores), 4),
            "flagged_count": len(flagged),
            "flagged_pct": round(100 * len(flagged) / len(records), 1),
            "distribution": {b: 0 for b in [">=0.90", "0.85-0.90", "0.75-0.85", "<0.75"]},
        },
        "by_sql_class": {cls: class_stats(recs) for cls, recs in sorted(by_class.items())},
    }

    for r in records:
        report["overall"]["distribution"][bucket(r["labse_score"])] += 1

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    with open(args.flagged, "w", encoding="utf-8") as f:
        json.dump(flagged, f, ensure_ascii=False, indent=2)

    # Print summary
    print("=" * 60)
    print(f"Quality Report — Spider Phase 2 (threshold={args.threshold})")
    print("=" * 60)
    overall = report["overall"]
    print(f"Total samples : {report['total']}")
    print(f"Mean LaBSE    : {overall['mean']}")
    print(f"Min/Max       : {overall['min']} / {overall['max']}")
    print(f"Flagged (<{args.threshold}): {overall['flagged_count']} ({overall['flagged_pct']}%)")
    print()
    print("Distribution:")
    for band, count in overall["distribution"].items():
        pct = 100 * count / len(records)
        print(f"  {band:12s}  {count:5d}  ({pct:.1f}%)")
    print()
    print("By sql_class:")
    for cls, stats in report["by_sql_class"].items():
        print(f"  {cls:20s}  n={stats['count']:4d}  mean={stats['mean']:.3f}  flagged={stats['flagged_count']}")
    print()
    print(f"Report  → {args.report}")
    print(f"Flagged → {args.flagged}  ({len(flagged)} samples for researcher review)")


if __name__ == "__main__":
    main()

