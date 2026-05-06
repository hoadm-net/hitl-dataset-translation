"""
Phase 4c — TAT-QA: OSS Translation (dev set)

Uses the fine-tuned Qwen2.5-7B-Instruct translator to translate the 1,668-item
TAT-QA dev set. Output is used as the "OSS Hybrid" condition in Phase 5 QA eval.

Input:  data/tat_qa/extracted/dev.json  (1,668 items)
Output: data/tat_qa/oss/oss_dev.json

Usage:
  python scripts/tat_qa/phase4_finetune/03_translate_oss.py
  python scripts/tat_qa/phase4_finetune/03_translate_oss.py --batch-size 8
  python scripts/tat_qa/phase4_finetune/03_translate_oss.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

MERGED_MODEL = ROOT / "models/qwen25_tatqa_translator/merged"
DEV_PATH     = ROOT / "data/tat_qa/extracted/dev.json"
OSS_DIR      = ROOT / "data/tat_qa/oss"
OUT_DEV_PATH = OSS_DIR / "oss_dev.json"
CKPT_PATH    = OSS_DIR / "oss_dev_ckpt.json"

BATCH_SIZE     = 4
MAX_NEW_TOKENS = 128

SYSTEM_PROMPT = (
    "Bạn là trợ lý dịch thuật chuyên nghiệp chuyên về phân tích tài chính. "
    "Nhiệm vụ của bạn là dịch câu hỏi phân tích tài chính từ tiếng Anh sang tiếng Việt. "
    "Câu dịch phải tự nhiên, chính xác về nghĩa, và giữ nguyên các thuật ngữ tài chính, "
    "tên công ty, đơn vị tiền tệ và các từ viết tắt bằng tiếng Anh."
)


def _build_prompt(item: dict) -> str:
    user = (
        f"Answer type: {item.get('answer_type', 'NA')}\n\n"
        f"English question: {item['question']}\n\n"
        f"Translate to Vietnamese:"
    )
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _parse_output(text: str) -> str:
    """Extract question_vi from model output 'Question VI: ...'"""
    for line in text.strip().split("\n"):
        line = line.strip()
        if re.match(r"^Question\s+VI\s*:", line, re.IGNORECASE):
            return re.sub(r"^Question\s+VI\s*:\s*", "", line, flags=re.IGNORECASE).strip()
    # Fallback: first non-empty line
    non_empty = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return non_empty[0] if non_empty else text.strip()


def _load_checkpoint(path: Path) -> dict[str, dict]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("completed", {})
    return {}


def _save_checkpoint(path: Path, completed: dict[str, dict], total: int) -> None:
    payload = {
        "total": total,
        "done": len(completed),
        "last_saved": datetime.now(timezone.utc).isoformat(),
        "completed": completed,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--force",    action="store_true")
    parser.add_argument("--dry-run",  action="store_true",
                        help="Print one sample prompt and exit.")
    args = parser.parse_args()

    # ── Load dev items ────────────────────────────────────────────────────────
    dev_items: list[dict] = json.loads(DEV_PATH.read_text(encoding="utf-8"))
    print(f"[load] dev: {len(dev_items)} items")

    if args.dry_run:
        print("\n─── Sample prompt ───")
        print(_build_prompt(dev_items[0]))
        return

    if not MERGED_MODEL.exists():
        sys.exit(f"[error] Merged model not found: {MERGED_MODEL}\n  Run 02_finetune.py first.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"[model] Loading {MERGED_MODEL} …")
    tokenizer = AutoTokenizer.from_pretrained(str(MERGED_MODEL), trust_remote_code=True)
    tokenizer.padding_side = "left"  # required for decoder-only batch generation
    model = AutoModelForCausalLM.from_pretrained(
        str(MERGED_MODEL),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"[model] Loaded. device={next(model.parameters()).device}")

    # ── Checkpoint/resume ─────────────────────────────────────────────────────
    OSS_DIR.mkdir(parents=True, exist_ok=True)
    completed = {} if args.force else _load_checkpoint(CKPT_PATH)
    if completed:
        print(f"[resume] {len(completed)}/{len(dev_items)} already done.")

    pending = [it for it in dev_items if it["id"] not in completed]
    CHECKPOINT_EVERY = 50

    # ── Translate in batches ──────────────────────────────────────────────────
    with tqdm(total=len(dev_items), initial=len(completed),
              unit="item", desc="oss_dev") as pbar:
        for batch_start in range(0, len(pending), args.batch_size):
            batch = pending[batch_start : batch_start + args.batch_size]
            prompts = [_build_prompt(it) for it in batch]

            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )
            input_ids      = inputs["input_ids"].to(model.device)
            attention_mask = inputs["attention_mask"].to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

            # Decode only newly generated tokens
            gen_tokens = outputs[:, input_ids.shape[1]:]
            decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

            for item, raw_output in zip(batch, decoded):
                question_vi = _parse_output(raw_output)
                record = {
                    "id":             item["id"],
                    "doc_uid":        item["doc_uid"],
                    "question_uid":   item["question_uid"],
                    "question":       item["question"],
                    "answer":         item["answer"],
                    "answer_type":    item["answer_type"],
                    "answer_from":    item["answer_from"],
                    "scale":          item["scale"],
                    "derivation":     item.get("derivation", ""),
                    "rel_paragraphs": item.get("rel_paragraphs", []),
                    "req_comparison": item.get("req_comparison"),
                    "qa_class":       item.get("qa_class", ""),
                    "question_vi":    question_vi,
                    "phase":          "oss-qwen25-tatqa",
                }
                completed[item["id"]] = record
                pbar.update(1)

            if len(completed) % CHECKPOINT_EVERY == 0:
                _save_checkpoint(CKPT_PATH, completed, len(dev_items))

    _save_checkpoint(CKPT_PATH, completed, len(dev_items))

    # ── Write output in original order ────────────────────────────────────────
    ordered = [completed[it["id"]] for it in dev_items if it["id"] in completed]
    OUT_DEV_PATH.write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[done] {len(ordered)} items → {OUT_DEV_PATH}")
    vi_count = sum(1 for r in ordered if r.get("question_vi"))
    print(f"[check] question_vi present: {vi_count}/{len(ordered)}")

    if ordered:
        sample = ordered[0]
        print(f"\nSample EN: {sample['question']}")
        print(f"Sample VI: {sample['question_vi']}")


if __name__ == "__main__":
    main()
