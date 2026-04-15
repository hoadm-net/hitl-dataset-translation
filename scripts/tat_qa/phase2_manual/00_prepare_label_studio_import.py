"""
Phase 2 — TAT-QA: Prepare Label Studio Import (Question-Only)

Builds nested seed subsets L1..L5 from TAT-QA train questions and exports
Label Studio import tasks for L5 annotation.

Design aligned with Spider/BIRD pipeline:
  - L1..L5 are nested cumulative seeds at 5/10/15/20/25%
  - Primary stratification on TAT-QA metadata (answer_type, answer_from, scale)
  - Annotation target is question only (question_vi_edit)
  - table + paragraphs stay EN and are attached as context

Input:
  data/tat_qa/tatqa_dataset_train.json

Outputs:
  data/tat_qa/extracted/train.json
  data/tat_qa/extracted/seeds/L{1..5}_greedy.json
  data/tat_qa/extracted/seeds/remaining.json
  data/tat_qa/extracted/seeds/sampling_stats.json
  data/tat_qa/manual/label_studio_import_l5.json

Usage:
  python scripts/tat_qa/phase2_manual/00_prepare_label_studio_import.py
  python scripts/tat_qa/phase2_manual/00_prepare_label_studio_import.py --sample-ratio 0.25 --seed 42
"""

from __future__ import annotations

import argparse
import html
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW_TRAIN = ROOT / "data/tat_qa/tatqa_dataset_train.json"
EXTRACTED_DIR = ROOT / "data/tat_qa/extracted"
SEEDS_DIR = EXTRACTED_DIR / "seeds"
MANUAL_DIR = ROOT / "data/tat_qa/manual"

SEED_RATIOS = [0.05, 0.10, 0.15, 0.20, 0.25]


def _cell_to_text(cell: object) -> str:
    if cell is None:
        return ""
    if isinstance(cell, (int, float, bool)):
        return str(cell)
    return str(cell).replace("\n", " ").strip()


def _table_to_plain_text(table: list[list[object]]) -> str:
    if not table:
        return "(empty table)"
    lines = []
    for i, row in enumerate(table):
        cells = [_cell_to_text(c) for c in row]
        prefix = "H" if i == 0 else f"R{i}"
        lines.append(f"{prefix}: " + " | ".join(cells))
    return "\n".join(lines)


def _table_to_markdown(table: list[list[object]]) -> str:
    if not table:
        return "*(empty table)*"

    # TAT-QA tables are generally regular. If a row is shorter, pad with "".
    width = max(len(r) for r in table)
    norm = []
    for row in table:
        rr = [_cell_to_text(c) for c in row]
        rr.extend([""] * (width - len(rr)))
        norm.append(rr)

    header = norm[0]
    sep = ["---"] * width
    body = norm[1:] if len(norm) > 1 else []

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _table_to_html(table: list[list[object]]) -> str:
    if not table:
        return '<div style="font-style:italic;color:#666;">(empty table)</div>'

    width = max(len(r) for r in table)
    norm = []
    for row in table:
        rr = [_cell_to_text(c) for c in row]
        rr.extend([""] * (width - len(rr)))
        norm.append(rr)

    header = norm[0]
    body = norm[1:] if len(norm) > 1 else []

    parts = [
        '<div style="overflow-x:auto;">',
        '<table style="border-collapse:collapse;font-size:13px;line-height:1.4;min-width:640px;">',
        '<thead><tr>',
    ]
    for c in header:
        parts.append(
            f'<th style="border:1px solid #ddd;padding:6px 8px;background:#f6f8fa;text-align:left;">{html.escape(c)}</th>'
        )
    parts.append('</tr></thead><tbody>')

    for row in body:
        parts.append('<tr>')
        for c in row:
            parts.append(
                f'<td style="border:1px solid #ddd;padding:6px 8px;vertical-align:top;">{html.escape(c)}</td>'
            )
        parts.append('</tr>')

    parts.append('</tbody></table></div>')
    return ''.join(parts)


def _paragraphs_to_plain_text(paragraphs: list[dict]) -> str:
    if not paragraphs:
        return "(no paragraphs)"
    ordered = sorted(paragraphs, key=lambda p: p.get("order", 10**9))
    lines = []
    for p in ordered:
        ordv = p.get("order", "?")
        text = str(p.get("text", "")).strip()
        lines.append(f"P{ordv}: {text}")
    return "\n\n".join(lines)


def _paragraphs_to_markdown(paragraphs: list[dict]) -> str:
    if not paragraphs:
        return "*(no paragraphs)*"
    ordered = sorted(paragraphs, key=lambda p: p.get("order", 10**9))
    lines = []
    for p in ordered:
        ordv = p.get("order", "?")
        text = str(p.get("text", "")).strip()
        lines.append(f"**P{ordv}.** {text}")
    return "\n\n".join(lines)


def _paragraphs_to_html(paragraphs: list[dict]) -> str:
    if not paragraphs:
        return '<div style="font-style:italic;color:#666;">(no paragraphs)</div>'
    ordered = sorted(paragraphs, key=lambda p: p.get("order", 10**9))
    parts = []
    for p in ordered:
        ordv = p.get("order", "?")
        text = html.escape(str(p.get("text", "")).strip())
        parts.append(
            f'<div style="margin-bottom:10px;"><b>P{ordv}.</b> {text}</div>'
        )
    return ''.join(parts)


def _answer_to_text(answer: object) -> str:
    if answer is None:
        return ""
    if isinstance(answer, list):
        return "; ".join(_cell_to_text(x) for x in answer)
    return _cell_to_text(answer)


def _rel_paragraphs_text(rel_paragraphs: object) -> str:
    if not isinstance(rel_paragraphs, list) or not rel_paragraphs:
        return ""
    return ", ".join(str(x) for x in rel_paragraphs)


def _safe_scale(scale: str | None) -> str:
    s = (scale or "").strip().lower()
    return s if s else "none"


def _qa_class(q: dict) -> str:
    at = (q.get("answer_type") or "NA").strip().lower()
    af = (q.get("answer_from") or "NA").strip().lower()
    sc = _safe_scale(q.get("scale"))
    return f"{at}|{af}|{sc}"


def _flatten_train(raw_docs: list[dict]) -> list[dict]:
    """Flatten TAT-QA train from doc-level to question-level records."""
    rows: list[dict] = []
    idx = 1
    for d in raw_docs:
        table = d.get("table", {})
        table_uid = table.get("uid", "")
        table_grid = table.get("table", [])
        paragraphs = d.get("paragraphs", [])
        for q in d.get("questions", []):
            rec = {
                "id": f"tatqa-train-{idx:05d}",
                "doc_uid": table_uid,
                "question_uid": q.get("uid", ""),
                "question": q.get("question", ""),
                "answer": q.get("answer"),
                "answer_type": q.get("answer_type", "NA"),
                "answer_from": q.get("answer_from", "NA"),
                "scale": q.get("scale", ""),
                "derivation": q.get("derivation", ""),
                "rel_paragraphs": q.get("rel_paragraphs", []),
                "req_comparison": q.get("req_comparison"),
                "qa_class": _qa_class(q),
                # Context is kept EN by design; attached for annotation convenience.
                "table": table_grid,
                "paragraphs": paragraphs,
            }
            rows.append(rec)
            idx += 1
    return rows


def _stratified_nested_levels(
    samples: list[dict],
    level_sizes: list[int],
    rng: random.Random,
) -> list[list[dict]]:
    """
    Build nested L1..L5 by stratified expansion over qa_class.

    Strategy:
      1) shuffle once for deterministic tie-breaking
      2) for each level target, repeatedly pick from class with highest deficit
         relative to full-train class proportions
    """
    shuffled = list(samples)
    rng.shuffle(shuffled)

    all_by_class: dict[str, list[dict]] = defaultdict(list)
    for s in shuffled:
        all_by_class[s["qa_class"]].append(s)

    total_n = len(samples)
    total_by_class = {k: len(v) for k, v in all_by_class.items()}

    selected_ids: set[str] = set()
    levels: list[list[dict]] = []

    selected_by_class: Counter[str] = Counter()

    # Pointer per class for O(1) pop-next
    ptr: dict[str, int] = {k: 0 for k in all_by_class}

    def _take_next_from_class(cls: str) -> dict | None:
        arr = all_by_class[cls]
        i = ptr[cls]
        while i < len(arr) and arr[i]["id"] in selected_ids:
            i += 1
        ptr[cls] = i
        if i >= len(arr):
            return None
        rec = arr[i]
        ptr[cls] += 1
        return rec

    all_classes = list(all_by_class.keys())

    for target in level_sizes:
        while len(selected_ids) < target:
            # Class deficit: target proportion - current proportion
            best_cls = None
            best_def = -1e9
            current_n = max(len(selected_ids), 1)

            for cls in all_classes:
                cls_total = total_by_class[cls]
                expected = target * (cls_total / total_n)
                deficit = expected - selected_by_class[cls]
                if deficit > best_def and selected_by_class[cls] < cls_total:
                    best_def = deficit
                    best_cls = cls

            if best_cls is None:
                break

            pick = _take_next_from_class(best_cls)
            if pick is None:
                # Fallback: any remaining class with available samples
                found = None
                for cls in all_classes:
                    found = _take_next_from_class(cls)
                    if found is not None:
                        break
                if found is None:
                    break
                pick = found

            selected_ids.add(pick["id"])
            selected_by_class[pick["qa_class"]] += 1

        lvl = [s for s in shuffled if s["id"] in selected_ids]
        levels.append(lvl)

    return levels


def _to_label_studio_tasks(samples: list[dict], include_hints: bool = False) -> list[dict]:
    tasks = []
    for s in samples:
        table_raw = s["table"]
        paragraphs_raw = s["paragraphs"]

        data = {
            "id": s["id"],
            "doc_uid": s["doc_uid"],
            "question_uid": s["question_uid"],
            "question": s["question"],
            "question_vi": "",  # optional prefill slot; final text is question_vi_edit
            "answer_type": s["answer_type"],
            "answer_from": s["answer_from"],
            "scale": s["scale"],
            "qa_class": s["qa_class"],
            # Raw context kept for parsing/traceability.
            "table": table_raw,
            "paragraphs": paragraphs_raw,
            # Human-readable context for Label Studio rendering.
            "table_text": _table_to_plain_text(table_raw),
            "table_md": _table_to_markdown(table_raw),
            "table_html": _table_to_html(table_raw),
            "paragraphs_text": _paragraphs_to_plain_text(paragraphs_raw),
            "paragraphs_md": _paragraphs_to_markdown(paragraphs_raw),
            "paragraphs_html": _paragraphs_to_html(paragraphs_raw),
        }

        # Optional assistance mode: show gold answer / derivation hints.
        # Keep disabled by default to avoid biasing translation content.
        if include_hints:
            data.update(
                {
                    "answer": s["answer"],
                    "answer_text": _answer_to_text(s["answer"]),
                    "derivation": s["derivation"],
                    "rel_paragraphs": s["rel_paragraphs"],
                    "rel_paragraphs_text": _rel_paragraphs_text(s["rel_paragraphs"]),
                    "req_comparison": s["req_comparison"],
                }
            )

        tasks.append(
            {
                "data": data
            }
        )
    return tasks


def _save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _build_partition(
    train_rows: list[dict],
    levels: list[list[dict]],
    remaining: list[dict],
) -> dict:
    """
    Build source-of-truth partition mapping.

    partition:
      - seed      (in L5): includes seed_level = first level where sample appears
      - remaining (not in L5)
    """
    id_to_level: dict[str, int] = {}
    seen: set[str] = set()
    for k, level in enumerate(levels, start=1):
        for s in level:
            sid = s["id"]
            if sid not in seen:
                id_to_level[sid] = k
                seen.add(sid)

    remaining_ids = {s["id"] for s in remaining}

    partition: dict[str, dict] = {}
    for s in train_rows:
        sid = s["id"]
        if sid in id_to_level:
            partition[sid] = {"partition": "seed", "seed_level": id_to_level[sid]}
        elif sid in remaining_ids:
            partition[sid] = {"partition": "remaining"}
        else:
            # Should never happen when union(seed, remaining) == train
            partition[sid] = {"partition": "unknown"}
    return partition


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TAT-QA Label Studio import (L5 question-only).")
    parser.add_argument("--input", type=Path, default=RAW_TRAIN, help="Path to tatqa_dataset_train.json")
    parser.add_argument("--sample-ratio", type=float, default=0.25, help="L5 ratio over train questions")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic tie-break")
    parser.add_argument(
        "--include-hints",
        action="store_true",
        help="Include answer/derivation/evidence hint fields in Label Studio tasks (default: off)",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    raw_docs = json.load(open(args.input, encoding="utf-8"))
    train_rows = _flatten_train(raw_docs)
    n = len(train_rows)
    if n == 0:
        print("ERROR: No train questions found.", file=sys.stderr)
        sys.exit(1)

    level_sizes = [math.ceil(n * r) for r in SEED_RATIOS]
    l5_size = math.ceil(n * args.sample_ratio)
    if l5_size != level_sizes[-1]:
        # Keep pipeline convention: L5 is 25%. If user overrides, sync all levels.
        step = l5_size / 5
        level_sizes = [math.ceil(step * i) for i in range(1, 6)]

    rng = random.Random(args.seed)
    levels = _stratified_nested_levels(train_rows, level_sizes, rng)

    l1, l2, l3, l4, l5 = levels
    l5_ids = {s["id"] for s in l5}
    remaining = [s for s in train_rows if s["id"] not in l5_ids]

    # Integrity checks: nested levels + disjoint(seed, remaining) + full coverage
    level_sets = [{s["id"] for s in lv} for lv in levels]
    nested_ok = all(level_sets[i].issubset(level_sets[i + 1]) for i in range(4))
    if not nested_ok:
        print("ERROR: Seed levels are not nested (Lk ⊄ Lk+1).", file=sys.stderr)
        sys.exit(2)

    rem_ids = {s["id"] for s in remaining}
    if level_sets[-1] & rem_ids:
        print("ERROR: Overlap detected between L5 and remaining.", file=sys.stderr)
        sys.exit(3)

    train_ids = {s["id"] for s in train_rows}
    if (level_sets[-1] | rem_ids) != train_ids:
        print("ERROR: L5 ∪ remaining does not cover full train set.", file=sys.stderr)
        sys.exit(4)

    partition = _build_partition(train_rows, levels, remaining)

    # Outputs for pipeline continuity
    _save_json(EXTRACTED_DIR / "train.json", train_rows)
    _save_json(SEEDS_DIR / "L1_greedy.json", l1)
    _save_json(SEEDS_DIR / "L2_greedy.json", l2)
    _save_json(SEEDS_DIR / "L3_greedy.json", l3)
    _save_json(SEEDS_DIR / "L4_greedy.json", l4)
    _save_json(SEEDS_DIR / "L5_greedy.json", l5)
    _save_json(SEEDS_DIR / "remaining.json", remaining)
    _save_json(SEEDS_DIR / "partition.json", partition)

    tasks = _to_label_studio_tasks(l5, include_hints=args.include_hints)
    _save_json(MANUAL_DIR / "label_studio_import_l5.json", tasks)

    stats = {
        "input": str(args.input.relative_to(ROOT)),
        "train_questions": n,
        "seed_sizes": {
            "L1": len(l1),
            "L2": len(l2),
            "L3": len(l3),
            "L4": len(l4),
            "L5": len(l5),
            "remaining": len(remaining),
        },
        "integrity_checks": {
            "nested_levels": nested_ok,
            "l5_remaining_overlap": 0,
            "full_coverage": True,
        },
        "stratify_fields": ["answer_type", "answer_from", "scale"],
        "qa_class_top20": Counter(s["qa_class"] for s in train_rows).most_common(20),
        "question_only_translation": True,
        "include_hints": bool(args.include_hints),
    }
    _save_json(SEEDS_DIR / "sampling_stats.json", stats)

    print("=" * 64)
    print("TAT-QA Label Studio import package ready")
    print("=" * 64)
    print(f"Train questions: {n}")
    print(f"L5 size: {len(l5)}")
    print(f"Remaining: {len(remaining)}")
    print(f"LS import: data/tat_qa/manual/label_studio_import_l5.json ({len(tasks)} tasks)")


if __name__ == "__main__":
    main()
