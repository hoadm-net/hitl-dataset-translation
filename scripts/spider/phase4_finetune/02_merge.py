"""
Phase 4 — Spider: Merge L3_vi (human) + gpt_train_25pct (GPT) → fine-tune corpus

Inputs:
  data/spider/manual/L3_greedy_vi.json         — 1,299 human-annotated items
  data/spider/gpt/gpt_train_25pct.json         — 2,165 GPT-translated items

Output:
  data/spider/merged/finetune_corpus.json      — 3,464 items (deduped, human gold priority)
  data/spider/merged/finetune_corpus_stats.json — class/source breakdown

Usage:
  python scripts/spider/phase4_finetune/02_merge.py
  python scripts/spider/phase4_finetune/02_merge.py --dry-run
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT       = Path(__file__).resolve().parents[3]
L3_FILE    = ROOT / "data/spider/manual/L3_greedy_vi.json"
GPT_FILE   = ROOT / "data/spider/gpt/gpt_train_25pct.json"
OUT_DIR    = ROOT / "data/spider/merged"
OUT_FILE   = OUT_DIR / "finetune_corpus.json"
STATS_FILE = OUT_DIR / "finetune_corpus_stats.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4 Spider: merge L3_vi + GPT_25pct into fine-tune corpus."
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
            "  Run 01_gpt_translate.py first."
        )

    l3_items  = json.loads(L3_FILE.read_text(encoding="utf-8"))
    gpt_items = json.loads(GPT_FILE.read_text(encoding="utf-8"))
    print(f"[load] L3_vi:        {len(l3_items):5d} items")
    print(f"[load] gpt_train_25: {len(gpt_items):5d} items")

    # ── Normalise L3 records ─────────────────────────────────────────────
    # L3_greedy_vi.json uses the human annotation schema; ensure fields match
    # the GPT output schema for a uniform fine-tune corpus.
    def _normalise_human(it: dict) -> dict:
        return {
            "id":              it["id"],
            "db_id":           it["db_id"],
            "question":        it["question"],
            "query":           it.get("query", it.get("SQL", "")),
            "sql_class":       it.get("sql_class", ""),
            "source":          it.get("source", "spider"),
            "question_vi":     it.get("question_vi_edit", it.get("question_vi", "")),
            "similarity_score": float(it.get("bt_e5_sim", it.get("e5_sim", it.get("similarity_score", 1.0)))),
            "flagged":         False,
            "num_exemplars":   0,
            "exemplar_mean_quality": 1.0,
            "phase":           "2-human",
        }

    l3_normalised = [_normalise_human(it) for it in l3_items]

    # ── Merge: human gold takes priority on ID conflicts ─────────────────
    merged: dict[str, dict] = {}

    # Insert GPT first (lower priority)
    for it in gpt_items:
        merged[it["id"]] = it

    # Overwrite with human gold (higher priority)
    for it in l3_normalised:
        merged[it["id"]] = it

    # Count how many GPT items were overridden
    l3_ids  = {it["id"] for it in l3_normalised}
    gpt_ids = {it["id"] for it in gpt_items}
    overlap = l3_ids & gpt_ids

    corpus = list(merged.values())

    # ── Stats ────────────────────────────────────────────────────────────
    by_phase = Counter(it["phase"] for it in corpus)
    by_class = Counter(it["sql_class"] for it in corpus)
    flagged  = [it for it in corpus if it.get("flagged")]
    mean_sim = sum(it.get("similarity_score", 1.0) for it in corpus) / len(corpus)

    print(f"\n{'─'*50}")
    print(f"Fine-tune corpus: {len(corpus)} items")
    print(f"  human (phase 2) : {by_phase.get('2-human', 0)}")
    print(f"  gpt   (phase 4) : {by_phase.get('4-gpt', 0)}")
    print(f"  ID overlap (human overrides GPT): {len(overlap)}")
    print(f"  mean similarity : {mean_sim:.4f}")
    print(f"  flagged         : {len(flagged)}")
    print(f"\n  sql_class distribution:")
    for cls in ["SET_OP","NESTED","GROUP_HAVING","GROUP_BY","JOIN_ORDER",
                "JOIN","ORDER_LIMIT","AGG_ONLY","SELECT_WHERE","SIMPLE"]:
        print(f"    {cls:<18} {by_class.get(cls, 0):4d}")
    print(f"{'─'*50}\n")

    if args.dry_run:
        print("[dry-run] No files written.")
        return

    # ── Write ────────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(
        json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[output] Corpus   → {OUT_FILE}")

    stats = {
        "total": len(corpus),
        "by_phase": dict(by_phase),
        "by_class": dict(by_class),
        "id_overlap": len(overlap),
        "mean_similarity": round(mean_sim, 4),
        "flagged": len(flagged),
    }
    STATS_FILE.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[output] Stats    → {STATS_FILE}")
    print(f"\nNext step: python scripts/spider/phase4_finetune/03_finetune.py")


if __name__ == "__main__":
    main()
