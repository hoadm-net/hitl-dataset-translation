"""
Phase 2 — Spider: Compute LaBSE Embeddings for Quality Assessment

Computes LaBSE cosine similarity between each English source question and its
human-translated Vietnamese counterpart.

Input:
    data/spider/manual/raw_annotations.json

Output:
    data/spider/manual/annotations_with_scores.json
    (same records + labse_score field added to each item)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.similarity import compute_similarities_batch  # noqa: E402

INPUT_PATH = ROOT / "data/spider/manual/raw_annotations.json"
OUTPUT_PATH = ROOT / "data/spider/manual/annotations_with_scores.json"

BATCH_SIZE = 64


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute LaBSE scores for Spider Phase 2 annotations.")
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    with open(args.input, encoding="utf-8") as f:
        records = json.load(f)

    en_texts = [r["question"] for r in records]
    vi_texts = [r["question_vi"] for r in records]

    print(f"Computing LaBSE scores for {len(records)} pairs...")
    scores = compute_similarities_batch(en_texts, vi_texts, batch_size=args.batch_size)

    for record, score in zip(records, scores):
        record["labse_score"] = round(score, 6)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    avg = sum(scores) / len(scores)
    below_85 = sum(1 for s in scores if s < 0.85)
    below_75 = sum(1 for s in scores if s < 0.75)
    print(f"Done.")
    print(f"  Average LaBSE score : {avg:.4f}")
    print(f"  Below 0.85          : {below_85} ({100 * below_85 / len(scores):.1f}%)")
    print(f"  Below 0.75          : {below_75} ({100 * below_75 / len(scores):.1f}%)")
    print(f"  Output              : {args.output}")


if __name__ == "__main__":
    main()

