"""
Phase 4b — TAT-QA: Merge finetune corpus

Merges L3 human translations + GPT 25% sample into a single finetune corpus.

  L3 human  : data/tat_qa/manual/L3_greedy_vi.json   (1,983 items)
  GPT 25%   : data/tat_qa/gpt/gpt_train_25pct.json   (3,304 items, 6 missing VI)
  Total     : ~5,281 items with valid question_vi

Output: data/tat_qa/merged/finetune_corpus.json

Usage:
  python scripts/tat_qa/phase4_finetune/01_merge_corpus.py
  python scripts/tat_qa/phase4_finetune/01_merge_corpus.py --dry-run
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

L3_PATH   = ROOT / "data/tat_qa/manual/L3_greedy_vi.json"
GPT25_PATH = ROOT / "data/tat_qa/gpt/gpt_train_25pct.json"
OUT_DIR   = ROOT / "data/tat_qa/merged"
OUT_FILE  = OUT_DIR / "finetune_corpus.json"


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # ── Load sources ─────────────────────────────────────────────────────────
    l3: list[dict] = json.loads(L3_PATH.read_text(encoding="utf-8"))
    gpt25: list[dict] = json.loads(GPT25_PATH.read_text(encoding="utf-8"))

    print(f"[load] L3 human : {len(l3)} items")
    print(f"[load] GPT 25%  : {len(gpt25)} items")

    # ── Deduplicate by id (L3 human takes priority) ──────────────────────────
    seen_ids: set[str] = set()
    corpus: list[dict] = []

    for item in l3:
        if not item.get("question_vi"):
            continue
        seen_ids.add(item["id"])
        corpus.append({**item, "source": "human-l3"})

    skipped_gpt = 0
    for item in gpt25:
        if item["id"] in seen_ids:
            continue  # L3 human already covers this item
        if not item.get("question_vi"):
            skipped_gpt += 1
            continue
        seen_ids.add(item["id"])
        corpus.append({**item, "source": "gpt-25pct"})

    print(f"\n[merge] Total corpus: {len(corpus)} items")
    print(f"  - human-l3 : {sum(1 for x in corpus if x['source'] == 'human-l3')}")
    print(f"  - gpt-25pct: {sum(1 for x in corpus if x['source'] == 'gpt-25pct')}")
    print(f"  - skipped (empty VI): {skipped_gpt}")

    if args.dry_run:
        print("\n[dry-run] qa_class top 10:")
        for cls, cnt in Counter(x["qa_class"] for x in corpus).most_common(10):
            print(f"  {cls}: {cnt}")
        print("\nSample (human-l3):")
        ex = next(x for x in corpus if x["source"] == "human-l3")
        print(f"  EN: {ex['question']}")
        print(f"  VI: {ex['question_vi']}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] → {OUT_FILE}")


if __name__ == "__main__":
    main()
