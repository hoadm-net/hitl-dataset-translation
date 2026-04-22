"""
Build ViBIRD — Vietnamese BIRD Benchmark

Combines all translated BIRD data into two canonical files:

  data/vibird/vibird_train.json   9,428 train items (EN + VI dual-field)
  data/vibird/vibird_dev.json     1,534 dev   items (EN + VI dual-field)

Translation provenance per item (field: `translation_method`):
  human      — Phase 2 human annotation (L3 gold, highest quality)
  gpt        — Phase 3/4 GPT-5-series with few-shot exemplars
  oss        — Phase 4 fine-tuned Qwen2.5-7B BIRD translator

Each item schema:
  id                  str   "bird-train-XXXXX" / "bird-dev-XXXXX"
  db_id               str   database identifier
  question            str   original English question
  evidence            str   original English evidence
  SQL                 str   gold SQL query
  sql_class           str   SQL complexity class
  difficulty          str   simple / moderate / challenging (dev only)
  question_vi         str   Vietnamese question translation
  evidence_vi         str   Vietnamese evidence translation
  translation_method  str   human | gpt | oss

Usage:
  python scripts/bird/build_vibird.py
  python scripts/bird/build_vibird.py --out-dir path/to/output
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CORPUS_PATH    = ROOT / "data/bird/merged/finetune_corpus.json"
OSS_TRAIN_PATH = ROOT / "data/bird/oss/oss_train_remaining.json"
OSS_DEV_PATH   = ROOT / "data/bird/oss/oss_dev.json"
DEFAULT_OUT    = ROOT / "data/vibird"

# Phase label → translation_method
_PHASE_MAP = {
    "2-human": "human",
    "4-gpt":   "gpt",
    "4-oss":   "oss",
}


def _clean(item: dict, split: str) -> dict:
    method = _PHASE_MAP.get(item.get("phase", ""), "oss")
    return {
        "id":                 item["id"],
        "db_id":              item["db_id"],
        "question":           item.get("question", ""),
        "evidence":           item.get("evidence", ""),
        "SQL":                item.get("SQL", item.get("query", "")),
        "sql_class":          item.get("sql_class", ""),
        "difficulty":         item.get("difficulty", ""),
        "question_vi":        item.get("question_vi", ""),
        "evidence_vi":        item.get("evidence_vi", ""),
        "translation_method": method,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT),
                        help="Output directory (default: data/vibird/)")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Train ──────────────────────────────────────────────────────────────────
    print("[load] Merging train sources …")
    corpus    = json.loads(CORPUS_PATH.read_text())     # 1,415 human + 2,357 GPT
    oss_train = json.loads(OSS_TRAIN_PATH.read_text())  # 5,656 OSS

    train_items = [_clean(x, "train") for x in corpus + oss_train]
    train_items.sort(key=lambda x: x["id"])

    by_method: dict[str, int] = {}
    for x in train_items:
        m = x["translation_method"]
        by_method[m] = by_method.get(m, 0) + 1

    train_path = out_dir / "vibird_train.json"
    train_path.write_text(json.dumps(train_items, ensure_ascii=False, indent=2))
    print(f"[train] {len(train_items)} items → {train_path}")
    for m, n in sorted(by_method.items()):
        print(f"         {m:8s}: {n}")

    # ── Dev ────────────────────────────────────────────────────────────────────
    print("\n[load] Processing dev …")
    oss_dev   = json.loads(OSS_DEV_PATH.read_text())    # 1,534 OSS

    dev_items = [_clean(x, "dev") for x in oss_dev]
    dev_items.sort(key=lambda x: x["id"])

    dev_path = out_dir / "vibird_dev.json"
    dev_path.write_text(json.dumps(dev_items, ensure_ascii=False, indent=2))
    print(f"[dev]   {len(dev_items)} items → {dev_path}")

    # ── Stats ──────────────────────────────────────────────────────────────────
    total = len(train_items) + len(dev_items)
    print(f"""
── ViBIRD build complete ──────────────────────────────────────────────────

  Train : {len(train_items):,} items
  Dev   : {len(dev_items):,} items
  Total : {total:,} items

  Train translation breakdown:
    human : {by_method.get('human', 0):,}  (Phase 2 L3 gold)
    gpt   : {by_method.get('gpt', 0):,}  (Phase 3/4 GPT few-shot)
    oss   : {by_method.get('oss', 0):,}  (Phase 4 fine-tuned translator)

  Output : {out_dir}/
""")


if __name__ == "__main__":
    main()
