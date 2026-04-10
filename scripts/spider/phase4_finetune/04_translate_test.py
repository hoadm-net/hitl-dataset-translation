"""
Phase 4 — Spider: OSS Translation of Test Split (Step 5)

Reuses the model-loading and translate_items logic from 03_translate_oss.py.
Only differences vs the dev/train run:
  - Input:  test.json (2,147 items, no pre-assigned IDs)
  - Schema: test_tables.json (206 DBs, 40 of which are test-only)
  - Output: data/spider/oss/oss_test.json

Usage:
    python scripts/spider/phase4_finetune/04_translate_test.py
    python scripts/spider/phase4_finetune/04_translate_test.py --batch-size 8
    python scripts/spider/phase4_finetune/04_translate_test.py --dry-run
    python scripts/spider/phase4_finetune/04_translate_test.py --force
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Reuse all shared helpers from 03_translate_oss ────────────────────────────
_spec = importlib.util.spec_from_file_location(
    "translate_oss",
    ROOT / "scripts/spider/phase4_finetune/03_translate_oss.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

translate_items = _mod.translate_items
_build_prompt   = _mod._build_prompt
MERGED_MODEL    = _mod.MERGED_MODEL
BATCH_SIZE      = _mod.BATCH_SIZE

# ── Test-specific paths ───────────────────────────────────────────────────────
TEST_PATH        = ROOT / "data/spider/test.json"
TEST_TABLES_PATH = ROOT / "data/spider/test_tables.json"
OSS_DIR          = ROOT / "data/spider/oss"
OUT_TEST_PATH    = OSS_DIR / "oss_test.json"
CKPT_TEST_PATH   = OSS_DIR / "oss_test_ckpt.json"


def _load_test_items(raw: list) -> list:
    """Assign stable IDs to raw test.json entries (originals have none)."""
    return [
        {
            "id":       f"spider-test-{i:05d}",
            "db_id":    r["db_id"],
            "question": r["question"],
            "query":    r["query"],
            "source":   "spider",
        }
        for i, r in enumerate(raw, start=1)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--dry-run",    action="store_true")
    parser.add_argument("--force",      action="store_true",
                        help="Ignore checkpoint and re-translate from scratch")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # ── Load data ──────────────────────────────────────────────────────────────
    print("[load] Loading test data ...")
    test_items = _load_test_items(json.loads(TEST_PATH.read_text()))
    tables_map = {t["db_id"]: t for t in json.loads(TEST_TABLES_PATH.read_text())}
    print(f"[data] {len(test_items)} test items, {len(tables_map)} databases")

    if args.dry_run:
        print("\n--- Dry-run prompt sample ---")
        print(_build_prompt(test_items[0], tables_map)[:600])
        print(f"\n[dry-run] Would translate {len(test_items)} items")
        return

    if args.force and CKPT_TEST_PATH.exists():
        CKPT_TEST_PATH.unlink()
        print("[force] Cleared checkpoint")

    # ── Load model ─────────────────────────────────────────────────────────────
    print(f"[model] Loading merged model from {MERGED_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(str(MERGED_MODEL), trust_remote_code=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(MERGED_MODEL), torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    model.eval()

    # ── Translate ──────────────────────────────────────────────────────────────
    OSS_DIR.mkdir(parents=True, exist_ok=True)
    oss_test = translate_items(
        test_items, tables_map, model, tokenizer,
        args.batch_size, CKPT_TEST_PATH, "test"
    )
    OUT_TEST_PATH.write_text(json.dumps(oss_test, ensure_ascii=False, indent=2))
    print(f"\n[done] {len(oss_test)} items -> {OUT_TEST_PATH}")


if __name__ == "__main__":
    main()
