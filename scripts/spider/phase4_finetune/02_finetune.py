"""
Phase 4 — Spider: Fine-tune Translation Model (QLoRA)

Fine-tunes Qwen2.5-7B-Instruct with QLoRA (4-bit NF4) on the merged corpus
for the translation task: (EN question + SQL + db_id + schema) → VI question.

Input:  data/spider/merged/finetune_corpus.json   (3464 items)
        data/spider/tables.json                   (schema)
Output: models/qwen25_spider_translator/          (adapter + merged model)

Usage:
  python scripts/spider/phase4_finetune/02_finetune.py
  python scripts/spider/phase4_finetune/02_finetune.py --epochs 3 --batch-size 4
  python scripts/spider/phase4_finetune/02_finetune.py --dry-run
"""

import argparse
import json
import os
import sys
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

CORPUS_PATH  = ROOT / "data/spider/merged/finetune_corpus.json"
TABLES_PATH  = ROOT / "data/spider/tables.json"
OUTPUT_DIR   = ROOT / "models/qwen25_spider_translator"
ADAPTER_DIR  = OUTPUT_DIR / "adapter"
MERGED_DIR   = OUTPUT_DIR / "merged"

BASE_MODEL   = "Qwen/Qwen2.5-7B-Instruct"
VAL_SPLIT    = 0.05   # 5% validation (~173 items)

# ── Prompt template ───────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "Bạn là trợ lý dịch thuật chuyên nghiệp. Nhiệm vụ của bạn là dịch câu hỏi "
    "truy vấn cơ sở dữ liệu từ tiếng Anh sang tiếng Việt. Câu dịch phải tự nhiên, "
    "chính xác về nghĩa và giữ nguyên ý nghĩa của câu SQL tương ứng."
)

def _build_schema_snippet(db_id: str, tables_map: dict, max_tables: int = 4) -> str:
    """Return a compact schema string for the given db_id."""
    if db_id not in tables_map:
        return ""
    info = tables_map[db_id]
    table_names = info.get("table_names_original", [])
    col_names   = info.get("column_names_original", [])   # [(table_idx, col), ...]
    lines = []
    for t_idx, tbl in enumerate(table_names[:max_tables]):
        cols = [c for (ti, c) in col_names if ti == t_idx and c != "*"][:6]
        lines.append(f"  {tbl}({', '.join(cols)})")
    if len(table_names) > max_tables:
        lines.append(f"  ... (+{len(table_names) - max_tables} more tables)")
    return "\n".join(lines)


def _make_prompt(item: dict, tables_map: dict) -> tuple[str, str]:
    """Return (user_message, expected_output)."""
    schema = _build_schema_snippet(item["db_id"], tables_map)
    user = (
        f"Database: {item['db_id']}\n"
        f"Schema:\n{schema}\n\n"
        f"SQL: {item['query']}\n\n"
        f"English question: {item['question']}\n\n"
        f"Translate the English question to Vietnamese:"
    )
    return user, item["question_vi"]


def _format_chatml(system: str, user: str, assistant: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant}<|im_end|>"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",      type=int,   default=3)
    parser.add_argument("--batch-size",  type=int,   default=4)
    parser.add_argument("--grad-accum",  type=int,   default=4)
    parser.add_argument("--lr",          type=float, default=2e-4)
    parser.add_argument("--lora-r",      type=int,   default=16)
    parser.add_argument("--lora-alpha",  type=int,   default=32)
    parser.add_argument("--max-length",  type=int,   default=512)
    parser.add_argument("--dry-run",     action="store_true",
                        help="Build dataset and print a sample, then exit.")
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer

    # ── Load data ─────────────────────────────────────────────────────────────
    print("[load] Loading finetune corpus …")
    corpus = json.loads(CORPUS_PATH.read_text())
    tables = json.loads(TABLES_PATH.read_text())
    tables_map = {t["db_id"]: t for t in tables}

    # Build full-text samples
    samples = []
    for item in corpus:
        user_msg, assistant_msg = _make_prompt(item, tables_map)
        text = _format_chatml(SYSTEM_PROMPT, user_msg, assistant_msg)
        samples.append({"text": text, "id": item["id"]})

    print(f"[data] {len(samples)} samples built.")

    if args.dry_run:
        print("\n─── Dry-run sample ───")
        print(samples[0]["text"][:800])
        print(f"\nMax length check: first sample = {len(samples[0]['text'])} chars")
        return

    # ── Train/val split ───────────────────────────────────────────────────────
    import random
    random.seed(42)
    random.shuffle(samples)
    val_n   = max(1, int(len(samples) * VAL_SPLIT))
    val_s   = samples[:val_n]
    train_s = samples[val_n:]
    print(f"[split] train={len(train_s)}, val={len(val_s)}")

    train_ds = Dataset.from_list(train_s)
    val_ds   = Dataset.from_list(val_s)

    # ── Quantization config (4-bit NF4) ───────────────────────────────────────
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    # ── Load base model + tokenizer ───────────────────────────────────────────
    print(f"[model] Loading {BASE_MODEL} in 4-bit …")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    # ── LoRA config ───────────────────────────────────────────────────────────
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ── Training args ─────────────────────────────────────────────────────────
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(ADAPTER_DIR),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        optim="paged_adamw_8bit",
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        tf32=True,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        dataloader_num_workers=4,
        group_by_length=True,
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        args=training_args,
        max_seq_length=args.max_length,
        dataset_text_field="text",
    )

    print(f"[train] Starting QLoRA fine-tune: {len(train_s)} train, {len(val_s)} val …")
    trainer.train()

    # ── Save adapter ─────────────────────────────────────────────────────────
    trainer.model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    print(f"[save] Adapter saved → {ADAPTER_DIR}")

    # ── Merge + save full model ───────────────────────────────────────────────
    print("[merge] Merging LoRA weights into base model …")
    from peft import PeftModel
    import gc, torch

    del model
    gc.collect()
    torch.cuda.empty_cache()

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    merged_model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    merged_model = merged_model.merge_and_unload()

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(MERGED_DIR), safe_serialization=True)
    tokenizer.save_pretrained(str(MERGED_DIR))
    print(f"[save] Merged model → {MERGED_DIR}")

    print("\n─── Fine-tune complete ───")
    print(f"  Adapter : {ADAPTER_DIR}")
    print(f"  Merged  : {MERGED_DIR}")
    print(f"  Next step: python scripts/spider/phase4_finetune/03_evaluate.py")


if __name__ == "__main__":
    main()
