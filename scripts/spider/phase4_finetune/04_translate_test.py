"""
Phase 4 — Spider: OSS Translation of Test Split (Step 5)

Uses the fine-tuned Qwen2.5-7B-Instruct translator to translate the 2,147
Spider test items into Vietnamese. Test items use 40 databases not present
in train/dev, so test_tables.json is used for schema context.

Input:
    data/spider/test.json                           — 2,147 raw test items
    data/spider/test_tables.json                    — schemas for all 206 test DBs
    models/qwen25_spider_translator/merged/         — fine-tuned OSS translator

Output:
    data/spider/oss/oss_test.json                   — 2,147 translated items
    data/spider/oss/oss_test_ckpt.json              — checkpoint (resumable)

Usage:
    python scripts/spider/phase4_finetune/04_translate_test.py
    python scripts/spider/phase4_finetune/04_translate_test.py --batch-size 8
    python scripts/spider/phase4_finetune/04_translate_test.py --dry-run
    python scripts/spider/phase4_finetune/04_translate_test.py --force
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

MERGED_MODEL    = ROOT / "models/qwen25_spider_translator/merged"
TEST_PATH       = ROOT / "data/spider/test.json"
TEST_TABLES_PATH = ROOT / "data/spider/test_tables.json"

OSS_DIR         = ROOT / "data/spider/oss"
OUT_TEST_PATH   = OSS_DIR / "oss_test.json"
CKPT_TEST_PATH  = OSS_DIR / "oss_test_ckpt.json"

BATCH_SIZE = 8
MAX_NEW_TOKENS = 128

SYSTEM_PROMPT = (
    "Bạn là trợ lý dịch thuật chuyên nghiệp. Nhiệm vụ của bạn là dịch câu hỏi "
    "truy vấn cơ sở dữ liệu từ tiếng Anh sang tiếng Việt. Câu dịch phải tự nhiên, "
    "chính xác về nghĩa và giữ nguyên ý nghĩa của câu SQL tương ứng."
)


def _build_schema_snippet(db_id: str, tables_map: dict, max_tables: int = 4) -> str:
    if db_id not in tables_map:
        return ""
    info = tables_map[db_id]
    table_names = info.get("table_names_original", [])
    col_names   = info.get("column_names_original", [])
    lines = []
    for t_idx, tbl in enumerate(table_names[:max_tables]):
        cols = [c for (ti, c) in col_names if ti == t_idx and c != "*"][:6]
        lines.append(f"  {tbl}({', '.join(cols)})")
    if len(table_names) > max_tables:
        lines.append(f"  ... (+{len(table_names) - max_tables} more tables)")
    return "\n".join(lines)


def _build_prompt(item: dict, tables_map: dict) -> str:
    schema = _build_schema_snippet(item["db_id"], tables_map)
    user = (
        f"Database: {item['db_id']}\n"
        f"Schema:\n{schema}\n\n"
        f"SQL: {item['query']}\n\n"
        f"English question: {item['question']}\n\n"
        f"Translate the English question to Vietnamese:"
    )
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _load_checkpoint(ckpt_path: Path) -> dict:
    if ckpt_path.exists():
        return {x["id"]: x for x in json.loads(ckpt_path.read_text())}
    return {}


def _save_checkpoint(results: dict, ckpt_path: Path):
    ckpt_path.write_text(json.dumps(list(results.values()), ensure_ascii=False, indent=2))


def _extract_test_items(raw_items: list) -> list:
    """Assign stable IDs to raw test.json items (no IDs in original Spider test split)."""
    items = []
    for i, raw in enumerate(raw_items, start=1):
        items.append({
            "id":       f"spider-test-{i:05d}",
            "db_id":    raw["db_id"],
            "question": raw["question"],
            "query":    raw["query"],
            "source":   "spider",
        })
    return items


def translate_items(items: list, tables_map: dict, model, tokenizer,
                    batch_size: int, ckpt_path: Path, label: str) -> list:
    import torch
    from tqdm import tqdm

    done = _load_checkpoint(ckpt_path)
    pending = [x for x in items if x["id"] not in done]
    print(f"[{label}] {len(done)} already done, {len(pending)} pending")

    for i in tqdm(range(0, len(pending), batch_size), desc=label):
        batch = pending[i: i + batch_size]
        prompts = [_build_prompt(it, tables_map) for it in batch]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(model.device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
            )

        input_len = inputs["input_ids"].shape[1]
        for j, item in enumerate(batch):
            gen_ids = outputs[j][input_len:]
            question_vi = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            done[item["id"]] = {
                "id":          item["id"],
                "db_id":       item["db_id"],
                "question":    item["question"],
                "query":       item["query"],
                "source":      item.get("source", "spider"),
                "question_vi": question_vi,
                "phase":       "4-oss",
            }

        # Checkpoint every 100 items
        if (i // batch_size + 1) % (100 // batch_size + 1) == 0:
            _save_checkpoint(done, ckpt_path)

    _save_checkpoint(done, ckpt_path)
    return [done[x["id"]] for x in items]


def main():
    parser = argparse.ArgumentParser(
        description="Translate Spider test split with OSS fine-tuned model"
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--dry-run",    action="store_true",
                        help="Print a sample prompt and exit")
    parser.add_argument("--force",      action="store_true",
                        help="Ignore checkpoint and re-translate from scratch")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # ── Load data ──────────────────────────────────────────────────────────────
    print("[load] Loading test data …")
    raw_test = json.loads(TEST_PATH.read_text())
    test_tables = json.loads(TEST_TABLES_PATH.read_text())
    tables_map  = {t["db_id"]: t for t in test_tables}

    test_items = _extract_test_items(raw_test)
    print(f"[data] Test items: {len(test_items)}, databases: {len(tables_map)}")

    if args.dry_run:
        print("\n─── Dry-run prompt sample ───")
        print(_build_prompt(test_items[0], tables_map)[:600])
        print(f"\n[dry-run] Would translate {len(test_items)} test items")
        return

    if args.force and CKPT_TEST_PATH.exists():
        CKPT_TEST_PATH.unlink()
        print("[force] Cleared checkpoint")

    # ── Load model ─────────────────────────────────────────────────────────────
    if not MERGED_MODEL.exists():
        print(f"[error] Merged model not found at {MERGED_MODEL}")
        print("        Run 02_finetune.py first.")
        sys.exit(1)

    print(f"[model] Loading merged model from {MERGED_MODEL} …")
    tokenizer = AutoTokenizer.from_pretrained(str(MERGED_MODEL), trust_remote_code=True)
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        str(MERGED_MODEL),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # ── Translate ──────────────────────────────────────────────────────────────
    OSS_DIR.mkdir(parents=True, exist_ok=True)

    oss_test = translate_items(
        test_items, tables_map, model, tokenizer,
        args.batch_size, CKPT_TEST_PATH, "test"
    )

    OUT_TEST_PATH.write_text(
        json.dumps(oss_test, ensure_ascii=False, indent=2)
    )
    print(f"\n[done] Wrote {len(oss_test)} test translations → {OUT_TEST_PATH}")


if __name__ == "__main__":
    main()
