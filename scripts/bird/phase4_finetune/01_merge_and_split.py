"""
Phase 4 — BIRD: Merge L3_greedy_vi (human) + gpt_train_25pct (GPT) → fine-tune corpus

Inputs:
  data/bird/manual/L3_greedy_vi.json      — 1,415 human-annotated items (question_vi + evidence_vi)
  data/bird/gpt/gpt_train_25pct.json      — ~2,357 GPT-translated items

Output:
  data/bird/merged/finetune_corpus.json      — merged items (deduped, human gold priority)
  data/bird/merged/finetune_corpus_stats.json — class/source breakdown

Merge policy: human gold always overrides GPT on ID conflicts.

Usage:
  python scripts/bird/phase4_finetune/01_merge_and_split.py
  python scripts/bird/phase4_finetune/01_merge_and_split.py --dry-run
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT       = Path(__file__).resolve().parents[3]
L3_FILE    = ROOT / "data/bird/manual/L3_greedy_vi.json"
GPT_FILE   = ROOT / "data/bird/gpt/gpt_train_25pct.json"
OUT_DIR    = ROOT / "data/bird/merged"
OUT_FILE   = OUT_DIR / "finetune_corpus.json"
STATS_FILE = OUT_DIR / "finetune_corpus_stats.json"

SQL_CLASS_ORDER = [
    "SET_OP", "NESTED", "GROUP_HAVING", "GROUP_BY", "JOIN_ORDER",
    "JOIN", "ORDER_LIMIT", "AGG_ONLY", "SELECT_WHERE", "SIMPLE",
]


def _normalise_human(it: dict) -> dict:
    """Normalise L3_greedy_vi record to match GPT output schema."""
    return {
        "id":                    it["id"],
        "db_id":                 it["db_id"],
        "question":              it["question"],
        "evidence":              it.get("evidence", ""),
        "SQL":                   it.get("SQL", ""),
        "sql_class":             it.get("sql_class", ""),
        "difficulty":            it.get("difficulty"),
        "source":                it.get("source", "bird"),
        "question_vi":           it.get("question_vi", ""),
        "evidence_vi":           it.get("evidence_vi", ""),
        "similarity_score":      float(it.get("bt_e5_sim", it.get("e5_sim", 1.0))),
        "flagged":               False,
        "num_exemplars":         0,
        "exemplar_mean_quality": 1.0,
        "phase":                 "2-human",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4 BIRD: merge L3_greedy_vi + GPT_25pct into fine-tune corpus."
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Print stats without writing output files.")
    args = parser.parse_args()

    # ── Load ────────────────────────────────────────────────────────────────
    if not L3_FILE.exists():
        raise FileNotFoundError(f"L3 seed not found: {L3_FILE}")
    if not GPT_FILE.exists():
        raise FileNotFoundError(
            f"GPT train not found: {GPT_FILE}\n"
            "  Run 00_gpt_translate.py first."
        )

    l3_items  = json.loads(L3_FILE.read_text(encoding="utf-8"))
    gpt_items = json.loads(GPT_FILE.read_text(encoding="utf-8"))
    print(f"[load] L3_greedy_vi:    {len(l3_items):5d} items (human)")
    print(f"[load] gpt_train_25pct: {len(gpt_items):5d} items (GPT)")

    # Sanity-check: all items must have both question_vi and evidence_vi
    l3_missing_ev = sum(1 for it in l3_items if not it.get("evidence_vi") and it.get("evidence"))
    gpt_missing_ev = sum(1 for it in gpt_items if not it.get("evidence_vi") and it.get("evidence"))
    if l3_missing_ev:
        print(f"[warn] {l3_missing_ev} L3 items have non-empty evidence but empty evidence_vi")
    if gpt_missing_ev:
        print(f"[warn] {gpt_missing_ev} GPT items have non-empty evidence but empty evidence_vi")

    # ── Normalise L3 records ──────────────────────────────────────────────
    l3_normalised = [_normalise_human(it) for it in l3_items]

    # ── Merge: human gold takes priority on ID conflicts ──────────────────
    merged: dict[str, dict] = {}

    for it in gpt_items:
        merged[it["id"]] = it

    for it in l3_normalised:
        merged[it["id"]] = it

    l3_ids  = {it["id"] for it in l3_normalised}
    gpt_ids = {it["id"] for it in gpt_items}
    overlap = l3_ids & gpt_ids

    corpus = list(merged.values())

    # ── Stats ─────────────────────────────────────────────────────────────
    by_phase   = Counter(it["phase"] for it in corpus)
    by_class   = Counter(it.get("sql_class", "?") for it in corpus)
    flagged    = [it for it in corpus if it.get("flagged")]
    mean_sim   = sum(it.get("similarity_score", 1.0) for it in corpus) / len(corpus)
    n_empty_ev = sum(1 for it in corpus if not it.get("evidence", "").strip())

    print(f"\n{'─'*52}")
    print(f"Fine-tune corpus: {len(corpus)} items")
    print(f"  human (phase 2) : {by_phase.get('2-human', 0)}")
    print(f"  gpt   (phase 4) : {by_phase.get('4-gpt', 0)}")
    print(f"  ID overlap (human overrides GPT): {len(overlap)}")
    print(f"  mean similarity : {mean_sim:.4f}")
    print(f"  flagged         : {len(flagged)}")
    print(f"  empty evidence  : {n_empty_ev} ({100*n_empty_ev/max(len(corpus),1):.1f}%)")
    print(f"\n  sql_class distribution:")
    for cls in SQL_CLASS_ORDER:
        print(f"    {cls:<18} {by_class.get(cls, 0):4d}")
    print(f"{'─'*52}\n")

    if args.dry_run:
        print("[dry-run] No files written.")
        return

    # ── Write ─────────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(
        json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[output] Corpus → {OUT_FILE}")

    stats = {
        "total":             len(corpus),
        "by_phase":          dict(by_phase),
        "by_class":          dict(by_class),
        "id_overlap":        len(overlap),
        "mean_similarity":   round(mean_sim, 4),
        "flagged":           len(flagged),
        "n_empty_evidence":  n_empty_ev,
    }
    STATS_FILE.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[output] Stats  → {STATS_FILE}")
    print(f"\nNext step: python scripts/bird/phase4_finetune/02_finetune.py")


if __name__ == "__main__":
    main()
