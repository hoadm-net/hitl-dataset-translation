"""
Phase 4 — Spider: Build ViSpider Dataset (Step 6)

Assembles the complete ViSpider dataset from all translated splits and
mirrors the Spider folder structure so existing NL2SQL evaluation tools
work without modification.

Translation sources (train):
    data/spider/manual/L3_greedy_vi.json        1,299 items  (human gold, greedy k*)
    data/spider/gpt/gpt_train_25pct.json        2,165 items  (GPT@R5 with L3 exemplars)
    data/spider/oss/oss_train_remaining.json    5,195 items  (OSS fine-tuned translator)
    Total train:                                8,659 items

Translation sources (dev / test):
    data/spider/oss/oss_dev.json                1,034 items  (OSS fine-tuned translator)
    data/spider/oss/oss_test.json               2,147 items  (OSS fine-tuned translator)

Original Spider files threaded in for full compatibility:
    data/spider/train_spider.json + train_others.json  → train original fields
    data/spider/dev.json                               → dev original fields
    data/spider/test.json                              → test original fields

Output structure:
    data/vispider/
    ├── README.md
    ├── train.json              (8,659 items — Spider fields + question_vi)
    ├── dev.json                (1,034 items — Spider fields + question_vi)
    ├── test.json               (2,147 items — Spider fields + question_vi)
    ├── train_gold.sql          (symlink → ../spider/train_gold.sql)
    ├── dev_gold.sql            (symlink → ../spider/dev_gold.sql)
    ├── test_gold.sql           (symlink → ../spider/test_gold.sql)
    ├── tables.json             (symlink → ../spider/tables.json)
    ├── test_tables.json        (symlink → ../spider/test_tables.json)
    ├── database/               (symlink → ../spider/databases/spider_data/database)
    └── test_database/          (symlink → ../spider/databases/spider_data/test_database)

Usage:
    python scripts/spider/phase4_finetune/05_build_vispider.py
    python scripts/spider/phase4_finetune/05_build_vispider.py --dry-run
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

# ── Source paths ───────────────────────────────────────────────────────────────
SPIDER_DIR   = ROOT / "data/spider"
L3_VI_PATH   = SPIDER_DIR / "manual/L3_greedy_vi.json"
GPT25_PATH   = SPIDER_DIR / "gpt/gpt_train_25pct.json"
OSS_TRAIN    = SPIDER_DIR / "oss/oss_train_remaining.json"
OSS_DEV      = SPIDER_DIR / "oss/oss_dev.json"
OSS_TEST     = SPIDER_DIR / "oss/oss_test.json"

# Original Spider (for all fields: query_toks, sql, etc.)
TRAIN_SPIDER = SPIDER_DIR / "train_spider.json"
TRAIN_OTHERS = SPIDER_DIR / "train_others.json"
DEV_RAW      = SPIDER_DIR / "dev.json"
TEST_RAW     = SPIDER_DIR / "test.json"

# ── Output paths ───────────────────────────────────────────────────────────────
VISPIDER_DIR = ROOT / "data/vispider"

# Spider original files to symlink into vispider
_SYMLINKS = {
    "train_gold.sql":   SPIDER_DIR / "train_gold.sql",
    "dev_gold.sql":     SPIDER_DIR / "dev_gold.sql",
    "test_gold.sql":    SPIDER_DIR / "test_gold.sql",
    "tables.json":      SPIDER_DIR / "tables.json",
    "test_tables.json": SPIDER_DIR / "test_tables.json",
    "database":         SPIDER_DIR / "databases/spider_data/database",
    "test_database":    SPIDER_DIR / "databases/spider_data/test_database",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_vi_map(*sources: Path) -> dict:
    """Return {id → question_vi} from one or more translation source files."""
    vi_map = {}
    for src in sources:
        items = json.loads(src.read_text())
        for x in items:
            vi_map[x["id"]] = x["question_vi"]
    return vi_map


def build_train_items(vi_map: dict, dry_run: bool) -> list:
    """
    Combine all 8,659 original Spider train items with their VI translations.
    IDs were assigned in 01_extract.py as:
        spider-train-00001..08659  →  (train_spider + train_others)[0..8658]
    """
    raw = json.loads(TRAIN_SPIDER.read_text()) + json.loads(TRAIN_OTHERS.read_text())
    items = []
    missing = 0
    for i, orig in enumerate(raw, start=1):
        item_id = f"spider-train-{i:05d}"
        question_vi = vi_map.get(item_id)
        if question_vi is None:
            missing += 1
            if dry_run:
                question_vi = ""  # placeholder in dry-run
            else:
                raise ValueError(
                    f"No translation found for {item_id} — "
                    "ensure all three translation sources are complete."
                )
        item = dict(orig)
        item["question_vi"] = question_vi
        items.append(item)
    if missing:
        print(f"[warn] {missing} train items have no translation (dry-run placeholders)")
    return items


def build_split_items(raw_path: Path, oss_path: Path, split: str) -> list:
    """
    Merge one split (dev or test) with its OSS translations.
    IDs: spider-{split}-00001..N  →  raw[0..N-1]
    """
    raw = json.loads(raw_path.read_text())
    oss = json.loads(oss_path.read_text())
    vi_map = {x["id"]: x["question_vi"] for x in oss}

    items = []
    missing = 0
    for i, orig in enumerate(raw, start=1):
        item_id = f"spider-{split}-{i:05d}"
        question_vi = vi_map.get(item_id, "")
        if not question_vi:
            missing += 1
        item = dict(orig)
        item["question_vi"] = question_vi
        items.append(item)
    if missing:
        print(f"[warn] {split}: {missing} items have no translation")
    return items


def make_symlink(link_path: Path, target_path: Path):
    """Create a relative symlink from link_path to target_path."""
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    # Use relative path so the dataset is portable
    rel_target = os.path.relpath(target_path, link_path.parent)
    link_path.symlink_to(rel_target)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Assemble ViSpider dataset from translated splits"
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Load and validate data without writing output")
    args = parser.parse_args()

    # ── Verify required inputs ─────────────────────────────────────────────────
    required = [L3_VI_PATH, GPT25_PATH, OSS_TRAIN, OSS_DEV, OSS_TEST,
                TRAIN_SPIDER, TRAIN_OTHERS, DEV_RAW, TEST_RAW]
    for p in required:
        if not p.exists():
            print(f"[error] Required file missing: {p}")
            sys.exit(1)

    # ── Build VI maps ──────────────────────────────────────────────────────────
    print("[load] Loading train translations …")
    train_vi_map = load_vi_map(L3_VI_PATH, GPT25_PATH, OSS_TRAIN)
    print(f"[load] Train VI map: {len(train_vi_map):,} entries")

    # ── Build dataset splits ───────────────────────────────────────────────────
    print("[build] Building train.json …")
    train_items = build_train_items(train_vi_map, args.dry_run)

    print("[build] Building dev.json …")
    dev_items = build_split_items(DEV_RAW, OSS_DEV, "dev")

    print("[build] Building test.json …")
    test_items = build_split_items(TEST_RAW, OSS_TEST, "test")

    print(f"\n[stats] train={len(train_items):,}  dev={len(dev_items):,}  "
          f"test={len(test_items):,}")

    if args.dry_run:
        print("\n[dry-run] Sample train item (first):")
        sample = train_items[0]
        print(json.dumps({k: sample[k] for k in
                          ["db_id", "question", "question_vi", "query"]},
                         ensure_ascii=False, indent=2))
        print("\n[dry-run] Sample test item (first):")
        s = test_items[0]
        print(json.dumps({k: s[k] for k in
                          ["db_id", "question", "question_vi", "query"]},
                         ensure_ascii=False, indent=2))
        print("\n[dry-run] No files written.")
        return

    # ── Write output ───────────────────────────────────────────────────────────
    VISPIDER_DIR.mkdir(parents=True, exist_ok=True)

    for fname, data in [("train.json", train_items),
                         ("dev.json",   dev_items),
                         ("test.json",  test_items)]:
        out = VISPIDER_DIR / fname
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        print(f"[write] {out}  ({len(data):,} items)")

    # ── Symlink SQL + schema + databases ───────────────────────────────────────
    print("\n[symlink] Creating symlinks …")
    for link_name, target in _SYMLINKS.items():
        if not target.exists():
            print(f"[warn] Symlink target missing, skipping: {target}")
            continue
        link_path = VISPIDER_DIR / link_name
        make_symlink(link_path, target)
        print(f"  {link_name} → {os.path.relpath(target, VISPIDER_DIR)}")

    print(f"\n[done] ViSpider assembled at {VISPIDER_DIR}")
    print("\nDirectory structure:")
    for p in sorted(VISPIDER_DIR.iterdir()):
        tag = "→ " + str(os.readlink(p)) if p.is_symlink() else ""
        print(f"  {p.name:<25} {tag}")


if __name__ == "__main__":
    main()
