"""
Phase 4 — Spider: OSS Translation (Step 4)

Uses the fine-tuned Qwen2.5-7B-Instruct translator to translate:
  A) 5,195 remaining train items  → data/spider/oss/oss_train_remaining.json
  B) 1,034 dev items              → data/spider/oss/oss_dev.json

Input breakdown:
  - non-L5 \ GPT_25%:  4,329 items  (not in fine-tune corpus)
  - L5_vi \ L3_vi:       866 items  (human gold held-out — translated for comparison)
  Total train:          5,195 items
  Dev:                  1,034 items

Usage:
  python scripts/spider/phase4_finetune/03_translate_oss.py
  python scripts/spider/phase4_finetune/03_translate_oss.py --batch-size 8
  python scripts/spider/phase4_finetune/03_translate_oss.py --dry-run
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

MERGED_MODEL = ROOT / "models/qwen25_spider_translator/merged"
TABLES_PATH  = ROOT / "data/spider/tables.json"

TRAIN_PATH   = ROOT / "data/spider/extracted/train.json"
DEV_PATH     = ROOT / "data/spider/extracted/dev.json"
L5_PATH      = ROOT / "data/spider/manual/L5_greedy_vi.json"
L3_PATH      = ROOT / "data/spider/manual/L3_greedy_vi.json"
GPT25_PATH   = ROOT / "data/spider/gpt/gpt_train_25pct.json"

OSS_DIR         = ROOT / "data/spider/oss"
OUT_TRAIN_PATH  = OSS_DIR / "oss_train_remaining.json"
OUT_DEV_PATH    = OSS_DIR / "oss_dev.json"
CKPT_TRAIN_PATH = OSS_DIR / "oss_train_remaining_ckpt.json"
CKPT_DEV_PATH   = OSS_DIR / "oss_dev_ckpt.json"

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

        # Decode only the newly generated tokens
        input_len = inputs["input_ids"].shape[1]
        for j, item in enumerate(batch):
            gen_ids = outputs[j][input_len:]
            question_vi = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            done[item["id"]] = {
                "id":          item["id"],
                "db_id":       item["db_id"],
                "question":    item["question"],
                "query":       item["query"],
                "sql_class":   item.get("sql_class", ""),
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--dry-run",    action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # ── Load data ─────────────────────────────────────────────────────────────
    print("[load] Loading data …")
    train_all = json.loads(TRAIN_PATH.read_text())
    dev_all   = json.loads(DEV_PATH.read_text())
    tables    = json.loads(TABLES_PATH.read_text())
    tables_map = {t["db_id"]: t for t in tables}

    l5_ids  = {x["id"] for x in json.loads(L5_PATH.read_text())}
    l3_ids  = {x["id"] for x in json.loads(L3_PATH.read_text())}
    gpt_ids = {x["id"] for x in json.loads(GPT25_PATH.read_text())}

    # OSS train = (non-L5 \ GPT_25%) + (L5 \ L3)
    non_l5_non_gpt = [x for x in train_all
                      if x["id"] not in l5_ids and x["id"] not in gpt_ids]
    l5_minus_l3    = [x for x in train_all
                      if x["id"] in l5_ids and x["id"] not in l3_ids]
    oss_train_items = non_l5_non_gpt + l5_minus_l3

    print(f"[data] OSS train: {len(non_l5_non_gpt)} (remaining) + "
          f"{len(l5_minus_l3)} (held-out gold) = {len(oss_train_items)}")
    print(f"[data] OSS dev:   {len(dev_all)}")

    if args.dry_run:
        print("\n─── Dry-run prompt sample ───")
        print(_build_prompt(oss_train_items[0], tables_map)[:600])
        return

    # ── Load model ─────────────────────────────────────────────────────────────
    print(f"[model] Loading merged model from {MERGED_MODEL} …")
    tokenizer = AutoTokenizer.from_pretrained(str(MERGED_MODEL), trust_remote_code=True)
    tokenizer.padding_side = "left"   # for batch decode, left-pad

    model = AutoModelForCausalLM.from_pretrained(
        str(MERGED_MODEL),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # ── Translate ──────────────────────────────────────────────────────────────
    OSS_DIR.mkdir(parents=True, exist_ok=True)

    oss_train = translate_items(
        oss_train_items, tables_map, model, tokenizer,
        args.batch_size, CKPT_TRAIN_PATH, "oss_train"
    )
    oss_dev = translate_items(
        dev_all, tables_map, model, tokenizer,
        args.batch_size, CKPT_DEV_PATH, "oss_dev"
    )

    # ── Save ───────────────────────────────────────────────────────────────────
    OUT_TRAIN_PATH.write_text(json.dumps(oss_train, ensure_ascii=False, indent=2))
    OUT_DEV_PATH.write_text(json.dumps(oss_dev, ensure_ascii=False, indent=2))

    print(f"\n─── OSS Translation complete ───")
    print(f"  Train: {len(oss_train)} items → {OUT_TRAIN_PATH}")
    print(f"  Dev:   {len(oss_dev)} items → {OUT_DEV_PATH}")
    print(f"  Next step: python scripts/spider/phase4_finetune/04_evaluate_quality.py")


if __name__ == "__main__":
    main()
