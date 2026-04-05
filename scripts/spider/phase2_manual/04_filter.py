"""
Phase 2 — Spider: Filter and Export Gold Seed

Produces the final L5_vi.json used as few-shot context in Phase 3.

Filtering logic:
    - Samples with labse_score >= THRESHOLD (0.85) are always included.
    - Samples below the threshold are flagged. By default they are EXCLUDED
      and written to flagged_for_review.json for researcher inspection.
    - Use --include-flagged to include all samples regardless of score
      (e.g. after researcher has manually reviewed the flagged set).

After this script, run filter_level.py to derive L1–L4 subsets:
    python scripts/utils/filter_level.py --dataset spider \\
        --input data/spider/manual/L5_vi.json \\
        --all-levels --output-dir data/spider/manual/

Input:
    data/spider/manual/annotations_with_scores.json

Output:
    data/spider/manual/L5_vi.json              — gold seed (passes threshold)
    data/spider/manual/flagged_for_review.json — below threshold (researcher review)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = ROOT / "data/spider/manual/annotations_with_scores.json"
OUTPUT_PATH = ROOT / "data/spider/manual/L5_vi.json"
FLAGGED_PATH = ROOT / "data/spider/manual/flagged_for_review.json"

THRESHOLD = 0.85

# Fields to keep in the final gold seed (omit labse_score from seed itself)
SEED_FIELDS = ["id", "db_id", "question", "query", "sql_patterns", "sql_class", "source", "hardness", "question_vi"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter Phase 2 annotations into final L5_vi.json gold seed.")
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--flagged-output", type=Path, default=FLAGGED_PATH)
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help="LaBSE score threshold (default: 0.85).")
    parser.add_argument("--include-flagged", action="store_true",
                        help="Include all samples regardless of score (after manual review).")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    with open(args.input, encoding="utf-8") as f:
        records = json.load(f)

    passed = [r for r in records if r["labse_score"] >= args.threshold]
    flagged = [r for r in records if r["labse_score"] < args.threshold]

    if args.include_flagged:
        seed = records
        print(f"--include-flagged: all {len(seed)} samples included.")
    else:
        seed = passed

    # Strip labse_score from seed output
    seed_clean = [{k: r[k] for k in SEED_FIELDS if k in r} for r in seed]
    flagged_clean = [{k: r[k] for k in SEED_FIELDS + ["labse_score"] if k in r} for r in flagged]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(seed_clean, f, ensure_ascii=False, indent=2)

    with open(args.flagged_output, "w", encoding="utf-8") as f:
        json.dump(flagged_clean, f, ensure_ascii=False, indent=2)

    print(f"Gold seed (L5_vi)  : {len(seed_clean)} samples → {args.output}")
    print(f"Flagged for review : {len(flagged_clean)} samples → {args.flagged_output}")
    if flagged and not args.include_flagged:
        print()
        print("Next steps for flagged samples:")
        print("  1. Review flagged_for_review.json manually.")
        print("  2. Re-run with --include-flagged to include all, OR")
        print("     re-annotate flagged items in Label Studio and re-run the full pipeline.")
    print()
    print("Next step (derive L1–L4 subsets):")
    print(f"  python scripts/utils/filter_level.py --dataset spider \\")
    print(f"      --input {args.output} \\")
    print(f"      --all-levels --output-dir data/spider/manual/")


if __name__ == "__main__":
    main()

