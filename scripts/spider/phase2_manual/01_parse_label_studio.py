"""
Phase 2 — Spider: Parse Label Studio Annotations

Reads exported annotation JSON from Label Studio and converts it into the
internal format (same fields as L5_greedy.json, plus question_vi).

Export format (Label Studio JSON):
    Each task has:
      - data.*           : original task fields (id, db_id, question, query, ...)
      - annotations[0].result[from_name='question_vi_edit'].value.text[0]
                         : the human translator's final Vietnamese translation

Translator's 'question_vi_edit' textarea is always the authoritative source.
data.question_vi (pre-filled suggestion) is used only as fallback when the
annotation result is missing.

Phase 2 does NOT filter annotations. All parsed items are kept.
L5_vi.json (used by Phase 3) is written directly from this parse step.

Input:
    --input    Label Studio export JSON  (default: data/spider/manual/project-10-at-2026-04-05-14-26-789abeb0.json)

Output:
    data/spider/manual/raw_annotations.json  — full records with all fields + question_vi
    data/spider/manual/L5_vi.json            — same content, canonical seed for Phase 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "data/spider/manual/project-10-at-2026-04-05-14-26-789abeb0.json"
OUTPUT_PATH   = ROOT / "data/spider/manual/raw_annotations.json"
L5_VI_PATH    = ROOT / "data/spider/manual/L5_vi.json"


def _extract_vi_text(item: dict) -> str | None:
    """Return the human translator's final Vietnamese text for a task."""
    for ann in item.get("annotations", []):
        if ann.get("was_cancelled"):
            continue
        for result in ann.get("result", []):
            if result.get("from_name") == "question_vi_edit":
                texts = result.get("value", {}).get("text", [])
                if texts and texts[0].strip():
                    return texts[0].strip()
    # Fallback: pre-filled suggestion stored in data
    fallback = item.get("data", {}).get("question_vi", "")
    return fallback.strip() if fallback.strip() else None


def parse(input_path: Path) -> list[dict]:
    with open(input_path, encoding="utf-8") as f:
        raw = json.load(f)

    results: list[dict] = []
    skipped = 0

    for item in raw:
        vi_text = _extract_vi_text(item)
        if vi_text is None:
            skipped += 1
            continue

        data = item["data"]
        record = {
            "id": data["id"],
            "db_id": data["db_id"],
            "question": data["question"],
            "query": data["query"],
            "sql_patterns": data.get("sql_patterns", []),
            "sql_class": data.get("sql_class", ""),
            "source": data.get("source", "spider"),
            "hardness": data.get("hardness", ""),
            "question_vi": vi_text,
        }
        results.append(record)

    print(f"Parsed  : {len(results)} records")
    if skipped:
        print(f"Skipped : {skipped} tasks (no usable annotation)")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse Label Studio export for Spider Phase 2.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to Label Studio JSON export.")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="Path for raw_annotations.json output.")
    parser.add_argument("--l5-output", type=Path, default=L5_VI_PATH, help="Path for L5_vi.json seed output.")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    records = parse(args.input)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"raw_annotations → {args.output}")

    # L5_vi.json: canonical seed for Phase 3 (no filtering — Phase 2 keeps all)
    args.l5_output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.l5_output, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"L5_vi.json      → {args.l5_output}  ({len(records)} items, all annotations included)")


if __name__ == "__main__":
    main()

