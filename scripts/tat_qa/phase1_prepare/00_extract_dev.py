"""
Extract TAT-QA dev questions from raw tatqa_dataset_dev.json to flat question-level
records at data/tat_qa/extracted/dev.json (same schema as extracted/train.json).

Usage:
  python scripts/tat_qa/phase1_prepare/00_extract_dev.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

RAW_DEV  = ROOT / "data/tat_qa/tatqa_dataset_dev.json"
OUT_FILE = ROOT / "data/tat_qa/extracted/dev.json"


def _safe_scale(val) -> str:
    if val is None:
        return ""
    return str(val).strip().lower()


def _qa_class(q: dict) -> str:
    at = (q.get("answer_type") or "NA").strip().lower()
    af = (q.get("answer_from") or "NA").strip().lower()
    sc = _safe_scale(q.get("scale"))
    return f"{at}|{af}|{sc}"


def main():
    raw_docs: list[dict] = json.loads(RAW_DEV.read_text(encoding="utf-8"))
    print(f"[load] {len(raw_docs)} documents from {RAW_DEV}")

    rows: list[dict] = []
    idx = 1
    for d in raw_docs:
        table     = d.get("table", {})
        table_uid = table.get("uid", "")
        table_grid = table.get("table", [])
        paragraphs = d.get("paragraphs", [])
        for q in d.get("questions", []):
            rec = {
                "id":            f"tatqa-dev-{idx:05d}",
                "doc_uid":       table_uid,
                "question_uid":  q.get("uid", ""),
                "question":      q.get("question", ""),
                "answer":        q.get("answer"),
                "answer_type":   q.get("answer_type", "NA"),
                "answer_from":   q.get("answer_from", "NA"),
                "scale":         q.get("scale", ""),
                "derivation":    q.get("derivation", ""),
                "rel_paragraphs": q.get("rel_paragraphs", []),
                "req_comparison": q.get("req_comparison"),
                "qa_class":      _qa_class(q),
                "table":         table_grid,
                "paragraphs":    paragraphs,
            }
            rows.append(rec)
            idx += 1

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {len(rows)} questions → {OUT_FILE}")

    # Sanity check
    from collections import Counter
    top_classes = Counter(r["qa_class"] for r in rows).most_common(5)
    print("[qa_class top 5]:")
    for cls, cnt in top_classes:
        print(f"  {cls}: {cnt}")


if __name__ == "__main__":
    main()
