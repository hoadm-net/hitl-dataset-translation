"""
Build ViSpider — Vietnamese Spider Benchmark

Combines all translated Spider data into three canonical files:

  data/vispider/vispider_train.json   8,659 train items (EN + VI)
  data/vispider/vispider_dev.json     1,034 dev   items (EN + VI)
  data/vispider/vispider_test.json    2,147 test  items (EN + VI)

Translation provenance per item (field: `translation_method`):
  human — Phase 2 human annotation (L3 gold, highest quality)
  gpt   — Phase 3/4 GPT-5-series with few-shot exemplars
  oss   — Phase 4 fine-tuned Qwen2.5-7B Spider translator

Each item schema:
  id                  str   "spider-train-XXXXX" / "spider-dev-XXXXX" / "spider-test-XXXXX"
  db_id               str   database identifier
  question            str   original English question
  query               str   gold SQL query
  sql_class           str   SQL complexity class
  question_vi         str   Vietnamese question translation
  translation_method  str   human | gpt | oss

Usage:
  python scripts/spider/build_vispider.py
  python scripts/spider/build_vispider.py --out-dir path/to/output
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CORPUS_PATH    = ROOT / "data/spider/merged/finetune_corpus.json"
OSS_TRAIN_PATH = ROOT / "data/spider/oss/oss_train_remaining.json"
OSS_DEV_PATH   = ROOT / "data/spider/oss/oss_dev.json"
OSS_TEST_PATH  = ROOT / "data/spider/oss/oss_test.json"
DEFAULT_OUT    = ROOT / "data/vispider"

_PHASE_MAP = {
    "2-human": "human",
    "4-gpt":   "gpt",
    "4-oss":   "oss",
}


def _clean(item: dict) -> dict:
    method = _PHASE_MAP.get(item.get("phase", ""), "oss")
    return {
        "id":                 item["id"],
        "db_id":              item["db_id"],
        "question":           item.get("question", ""),
        "query":              item.get("query", ""),
        "sql_class":          item.get("sql_class", ""),
        "question_vi":        item.get("question_vi", ""),
        "translation_method": method,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Train ──────────────────────────────────────────────────────────────────
    print("[load] Merging train sources …")
    corpus    = json.loads(CORPUS_PATH.read_text())     # 1,299 human + 2,165 GPT
    oss_train = json.loads(OSS_TRAIN_PATH.read_text())  # 5,195 OSS

    train_items = [_clean(x) for x in corpus + oss_train]
    train_items.sort(key=lambda x: x["id"])

    by_method: dict[str, int] = {}
    for x in train_items:
        m = x["translation_method"]
        by_method[m] = by_method.get(m, 0) + 1

    train_path = out_dir / "vispider_train.json"
    train_path.write_text(json.dumps(train_items, ensure_ascii=False, indent=2))
    print(f"[train] {len(train_items)} items → {train_path}")
    for m, n in sorted(by_method.items()):
        print(f"         {m:8s}: {n}")

    # ── Dev ────────────────────────────────────────────────────────────────────
    print("\n[load] Processing dev …")
    oss_dev   = json.loads(OSS_DEV_PATH.read_text())

    dev_items = [_clean(x) for x in oss_dev]
    dev_items.sort(key=lambda x: x["id"])

    dev_path = out_dir / "vispider_dev.json"
    dev_path.write_text(json.dumps(dev_items, ensure_ascii=False, indent=2))
    print(f"[dev]   {len(dev_items)} items → {dev_path}")

    # ── Test ───────────────────────────────────────────────────────────────────
    print("\n[load] Processing test …")
    oss_test  = json.loads(OSS_TEST_PATH.read_text())

    test_items = [_clean(x) for x in oss_test]
    test_items.sort(key=lambda x: x["id"])

    test_path = out_dir / "vispider_test.json"
    test_path.write_text(json.dumps(test_items, ensure_ascii=False, indent=2))
    print(f"[test]  {len(test_items)} items → {test_path}")

    # ── Stats ──────────────────────────────────────────────────────────────────
    total = len(train_items) + len(dev_items) + len(test_items)
    print(f"""
── ViSpider build complete ────────────────────────────────────────────────

  Train : {len(train_items):,} items
  Dev   : {len(dev_items):,} items
  Test  : {len(test_items):,} items
  Total : {total:,} items

  Train translation breakdown:
    human : {by_method.get('human', 0):,}  (Phase 2 L3 gold)
    gpt   : {by_method.get('gpt', 0):,}  (Phase 3/4 GPT few-shot)
    oss   : {by_method.get('oss', 0):,}  (Phase 4 fine-tuned translator)

  Output : {out_dir}/
""")


if __name__ == "__main__":
    main()
