"""
Phase 4 — BIRD: Fine-tune Translation Model (QLoRA)

Fine-tunes Qwen2.5-7B-Instruct with QLoRA (4-bit NF4) on the merged BIRD corpus
for dual-field translation: (EN question + EN evidence + SQL + schema) → (VI question + VI evidence).

Output format (assistant turn):
  Question VI: <vietnamese_question>
  Evidence VI: <vietnamese_evidence>

Empty evidence items use "(no evidence)" as both input and output placeholder.

Input:  data/bird/merged/finetune_corpus.json
Output: models/qwen25_bird_translator/  (adapter + merged model)

Usage:
  python scripts/bird/phase4_finetune/02_finetune.py
  python scripts/bird/phase4_finetune/02_finetune.py --epochs 3 --batch-size 4
  python scripts/bird/phase4_finetune/02_finetune.py --dry-run
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

CORPUS_PATH = ROOT / "data/bird/merged/finetune_corpus.json"
TABLES_PATH = ROOT / "data/bird/train/train_tables.json"
OUTPUT_DIR  = ROOT / "models/qwen25_bird_translator"
ADAPTER_DIR = OUTPUT_DIR / "adapter"
MERGED_DIR  = OUTPUT_DIR / "merged"

BASE_MODEL  = "Qwen/Qwen2.5-7B-Instruct"
VAL_SPLIT   = 0.05   # 5% validation

SYSTEM_PROMPT = (
    "Bạn là trợ lý dịch thuật chuyên nghiệp. Nhiệm vụ của bạn là dịch câu hỏi "
    "và thông tin bằng chứng truy vấn cơ sở dữ liệu từ tiếng Anh sang tiếng Việt. "
    "Câu dịch phải tự nhiên, chính xác về nghĩa và nhất quán về thuật ngữ giữa "
    "câu hỏi và bằng chứng."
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


def _format_evidence(ev: str) -> str:
    return ev.strip() if ev.strip() else "(no evidence)"


def _make_prompt(item: dict, tables_map: dict) -> tuple[str, str]:
    """Return (user_message, expected_assistant_output)."""
    schema   = _build_schema_snippet(item["db_id"], tables_map)
    evidence = _format_evidence(item.get("evidence", ""))

    user = (
        f"Database: {item['db_id']}\n"
        f"Schema:\n{schema}\n\n"
        f"SQL: {item.get('SQL', item.get('query', ''))}\n\n"
        f"English question: {item['question']}\n"
        f"English evidence: {evidence}\n\n"
        f"Translate both fields to Vietnamese:"
    )

    evidence_vi = item.get("evidence_vi", "")
    if not evidence_vi and not item.get("evidence", "").strip():
        evidence_vi = "(no evidence)"

    assistant = (
        f"Question VI: {item.get('question_vi', '')}\n"
        f"Evidence VI: {evidence_vi}"
    )
    return user, assistant


def _format_chatml(system: str, user: str, assistant: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant}<|im_end|>"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=3)
    parser.add_argument("--batch-size", type=int,   default=4)
    parser.add_argument("--grad-accum", type=int,   default=4)
    parser.add_argument("--lr",         type=float, default=2e-4)
    parser.add_argument("--lora-r",     type=int,   default=16)
    parser.add_argument("--lora-alpha", type=int,   default=32)
    parser.add_argument("--max-length", type=int,   default=640)
    parser.add_argument("--dry-run",    action="store_true",
                        help="Build dataset and print a sample, then exit.")
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig

    # ── Load data ─────────────────────────────────────────────────────────
    print("[load] Loading finetune corpus …")
    if not CORPUS_PATH.exists():
        sys.exit(f"[error] Corpus not found: {CORPUS_PATH}\n  Run 01_merge_and_split.py first.")
    corpus = json.loads(CORPUS_PATH.read_text())
    tables = json.loads(TABLES_PATH.read_text())
    tables_map = {t["db_id"]: t for t in tables}

    skipped = 0
    samples = []
    for item in corpus:
        if not item.get("question_vi"):
            skipped += 1
            continue
        user_msg, assistant_msg = _make_prompt(item, tables_map)
        text = _format_chatml(SYSTEM_PROMPT, user_msg, assistant_msg)
        samples.append({"text": text, "id": item["id"]})

    print(f"[data] {len(samples)} samples built ({skipped} skipped — missing question_vi).")

    if args.dry_run:
        print("\n─── Dry-run sample ───")
        print(samples[0]["text"][:1000])
        print(f"\nSample char length: {len(samples[0]['text'])}")
        return

    # ── Train/val split ───────────────────────────────────────────────────
    import random
    random.seed(42)
    random.shuffle(samples)
    val_n   = max(1, int(len(samples) * VAL_SPLIT))
    val_s   = samples[:val_n]
    train_s = samples[val_n:]
    print(f"[split] train={len(train_s)}, val={len(val_s)}")

    train_ds = Dataset.from_list(train_s)
    val_ds   = Dataset.from_list(val_s)

    # ── Quantization config (4-bit NF4) ───────────────────────────────────
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    # ── Load base model + tokenizer ───────────────────────────────────────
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

    # ── LoRA config ───────────────────────────────────────────────────────
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # ── SFTConfig ─────────────────────────────────────────────────────────
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    sft_cfg = SFTConfig(
        output_dir=str(ADAPTER_DIR),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        optim="paged_adamw_8bit",
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        bf16=True,
        tf32=True,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        dataloader_num_workers=4,
        dataset_text_field="text",
        max_length=args.max_length,
        eos_token="<|im_end|>",
    )

    # ── Trainer ───────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        args=sft_cfg,
        peft_config=lora_cfg,
    )

    print(f"[train] Starting QLoRA fine-tune: {len(train_s)} train, {len(val_s)} val …")
    trainer.train()

    trainer.save_model(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    print(f"[save] Adapter → {ADAPTER_DIR}")

    # ── Merge LoRA into base model ────────────────────────────────────────
    print("[merge] Merging LoRA weights into base model …")
    from peft import AutoPeftModelForCausalLM
    import gc

    del model
    gc.collect()
    torch.cuda.empty_cache()

    merged_model = AutoPeftModelForCausalLM.from_pretrained(
        str(ADAPTER_DIR),
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    merged_model = merged_model.merge_and_unload()
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(MERGED_DIR), safe_serialization=True)
    tokenizer.save_pretrained(str(MERGED_DIR))
    print(f"[save] Merged model → {MERGED_DIR}")

    print("\n─── Fine-tune complete ───")
    print(f"  Adapter : {ADAPTER_DIR}")
    print(f"  Merged  : {MERGED_DIR}")
    print(f"  Next step: python scripts/bird/phase4_finetune/03_translate_oss.py")


if __name__ == "__main__":
    main()
