"""
Phase 2 — BIRD: Parse Label Studio Annotations

Reads exported annotation JSON from Label Studio and converts it into the
internal format (same fields as L5_greedy.json, plus question_vi/evidence_vi).

Export format (Label Studio JSON):
    Each task has:
      - data.*           : original task fields (id, db_id, question, evidence, SQL, ...)
      - annotations[0].result[from_name='question_vi_edit'].value.text[0]
      - annotations[0].result[from_name='evidence_vi_edit'].value.text[0]

Annotated textarea outputs are authoritative. `data.question_vi` and
`data.evidence_vi` are used as fallback when annotation result is missing.

IMPORTANT: BIRD has 149 items with empty evidence (""). For these items,
evidence_vi can be None/empty and will be normalized to empty string.
Only question_vi is mandatory for all items.

Phase 2 does NOT filter annotations. All parsed items are kept if question_vi
is present.

Input:
    --input    Label Studio export JSON
               (default: data/bird/manual/project-11-at-2026-04-21-06-47-2a9b7cc5.json)

Output:
    data/bird/manual/raw_annotations.json
    data/bird/manual/L5_vi.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "data/bird/manual/project-11-at-2026-04-21-06-47-2a9b7cc5.json"
OUTPUT_PATH = ROOT / "data/bird/manual/raw_annotations.json"
L5_VI_PATH = ROOT / "data/bird/manual/L5_vi.json"


def _extract_text(item: dict, from_name: str, fallback_key: str) -> str | None:
    """Extract final translator text for a field, using data fallback if needed."""
    for ann in item.get("annotations", []):
        if ann.get("was_cancelled"):
            continue
        for result in ann.get("result", []):
            if result.get("from_name") != from_name:
                continue
            texts = result.get("value", {}).get("text", [])
            if texts:
                text = texts[0].strip()
                if text:
                    return text

    fallback = item.get("data", {}).get(fallback_key, "")
    fallback = fallback.strip() if isinstance(fallback, str) else ""
    return fallback or None


def parse(input_path: Path) -> tuple[list[dict], int]:
    with open(input_path, encoding="utf-8") as f:
        raw = json.load(f)

    records: list[dict] = []
    skipped = 0

    for item in raw:
        question_vi = _extract_text(item, "question_vi_edit", "question_vi")
        evidence_vi = _extract_text(item, "evidence_vi_edit", "evidence_vi")

        # question_vi is mandatory
        if question_vi is None:
            skipped += 1
            continue

        # evidence_vi can be None if original evidence is empty
        # Check original evidence from data
        data = item.get("data", {})
        orig_evidence = data.get("evidence", "")
        
        # If original evidence is empty, allow evidence_vi to be None/empty
        # Otherwise, evidence_vi must be present
        if orig_evidence.strip() and evidence_vi is None:
            skipped += 1
            continue
        
        #  Normalize: if evidence_vi is None but orig is empty, set to empty string
        if evidence_vi is None:
            evidence_vi = ""

        record = {
            "id": data.get("id", ""),
            "db_id": data.get("db_id", ""),
            "question": data.get("question", ""),
            "evidence": orig_evidence,
            "SQL": data.get("SQL", data.get("query", "")),
            "sql_patterns": data.get("sql_patterns", []),
            "sql_class": data.get("sql_class", ""),
            "difficulty": data.get("difficulty"),
            "hardness": data.get("hardness", ""),
            "source": data.get("source", "bird"),
            "question_vi": question_vi,
            "evidence_vi": evidence_vi,
        }
        records.append(record)

    return records, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse Label Studio export for BIRD Phase 2.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to Label Studio JSON export.")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="Path for raw_annotations.json output.")
    parser.add_argument("--l5-output", type=Path, default=L5_VI_PATH, help="Path for L5_vi.json seed output.")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    records, skipped = parse(args.input)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    args.l5_output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.l5_output, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"Parsed  : {len(records)} records")
    if skipped:
        print(f"Skipped : {skipped} tasks (missing question_vi/evidence_vi)")
    print(f"raw_annotations -> {args.output}")
    print(f"L5_vi.json      -> {args.l5_output}")


if __name__ == "__main__":
    main()
