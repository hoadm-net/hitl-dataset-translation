"""
Phase 4 — BIRD: OSS Translation (dual-field)

Uses the fine-tuned Qwen2.5-7B-Instruct translator to translate:
  A) remaining train items  → data/bird/oss/oss_train_remaining.json
  B) 1,534 dev items        → data/bird/oss/oss_dev.json

"Remaining train" = all train items not already in the fine-tune corpus:
  - non-L5 \ GPT_25%  (not in finetune corpus)
  - L5_vi \ L3_vi     (human gold held-out — translated here for quality comparison)

Each output item carries both question_vi and evidence_vi fields.
Empty evidence items are handled gracefully (output "(no evidence)").

Usage:
  python scripts/bird/phase4_finetune/03_translate_oss.py
  python scripts/bird/phase4_finetune/03_translate_oss.py --batch-size 4
  python scripts/bird/phase4_finetune/03_translate_oss.py --dry-run
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

MERGED_MODEL = ROOT / "models/qwen25_bird_translator/merged"

TRAIN_PATH  = ROOT / "data/bird/extracted/train.json"
DEV_PATH    = ROOT / "data/bird/extracted/dev.json"
L5_PATH     = ROOT / "data/bird/manual/L5_vi.json"
L3_PATH     = ROOT / "data/bird/manual/L3_greedy_vi.json"
GPT25_PATH  = ROOT / "data/bird/gpt/gpt_train_25pct.json"

TRAIN_TABLES_PATH = ROOT / "data/bird/train/train_tables.json"
DEV_TABLES_PATH   = ROOT / "data/bird/dev/dev_tables.json"

OSS_DIR          = ROOT / "data/bird/oss"
OUT_TRAIN_PATH   = OSS_DIR / "oss_train_remaining.json"
OUT_DEV_PATH     = OSS_DIR / "oss_dev.json"
CKPT_TRAIN_PATH  = OSS_DIR / "oss_train_remaining_ckpt.json"
CKPT_DEV_PATH    = OSS_DIR / "oss_dev_ckpt.json"

BATCH_SIZE     = 4
MAX_NEW_TOKENS = 256   # longer than Spider — need to output two fields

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


def _build_prompt(item: dict, tables_map: dict) -> str:
    """Build ChatML prompt for OSS inference (no few-shot)."""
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
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _parse_dual_field(text: str) -> tuple[str, str]:
    """Parse 'Question VI: ...\nEvidence VI: ...' from model output."""
    question_vi = ""
    evidence_vi = ""
    for line in text.strip().split("\n"):
        line = line.strip()
        if re.match(r"^Question\s+VI\s*:", line, re.IGNORECASE):
            question_vi = re.sub(r"^Question\s+VI\s*:\s*", "", line,
                                 flags=re.IGNORECASE).strip()
        elif re.match(r"^Evidence\s+VI\s*:", line, re.IGNORECASE):
            evidence_vi = re.sub(r"^Evidence\s+VI\s*:\s*", "", line,
                                 flags=re.IGNORECASE).strip()
    if not question_vi:
        non_empty = [ln.strip() for ln in text.strip().split("\n") if ln.strip()]
        if non_empty:
            question_vi = non_empty[0]
        if len(non_empty) >= 2:
            evidence_vi = non_empty[1]
    return question_vi, evidence_vi


def _load_checkpoint(ckpt_path: Path) -> dict:
    if ckpt_path.exists():
        return {x["id"]: x for x in json.loads(ckpt_path.read_text())}
    return {}


def _save_checkpoint(results: dict, ckpt_path: Path) -> None:
    ckpt_path.write_text(
        json.dumps(list(results.values()), ensure_ascii=False, indent=2)
    )


def translate_items(
    items: list,
    tables_map: dict,
    model,
    tokenizer,
    batch_size: int,
    ckpt_path: Path,
    label: str,
) -> list:
    import torch
    from tqdm import tqdm

    done    = _load_checkpoint(ckpt_path)
    pending = [x for x in items if x["id"] not in done]
    print(f"[{label}] {len(done)} already done, {len(pending)} pending")

    for i in tqdm(range(0, len(pending), batch_size), desc=label):
        batch   = pending[i: i + batch_size]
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
            gen_ids     = outputs[j][input_len:]
            raw_text    = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            question_vi, evidence_vi = _parse_dual_field(raw_text)

            done[item["id"]] = {
                "id":          item["id"],
                "db_id":       item["db_id"],
                "question":    item["question"],
                "evidence":    item.get("evidence", ""),
                "SQL":         item.get("SQL", item.get("query", "")),
                "sql_class":   item.get("sql_class", ""),
                "difficulty":  item.get("difficulty"),
                "source":      item.get("source", "bird"),
                "question_vi": question_vi,
                "evidence_vi": evidence_vi,
                "phase":       "4-oss",
            }

        if (i // batch_size + 1) % max(1, 100 // batch_size) == 0:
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

    if not MERGED_MODEL.exists():
        sys.exit(
            f"[error] Merged model not found: {MERGED_MODEL}\n"
            "  Run 02_finetune.py first."
        )

    # ── Load data ─────────────────────────────────────────────────────────
    print("[load] Loading data …")
    train_all = json.loads(TRAIN_PATH.read_text())
    dev_all   = json.loads(DEV_PATH.read_text())

    train_tables = {t["db_id"]: t for t in json.loads(TRAIN_TABLES_PATH.read_text())}
    dev_tables   = {t["db_id"]: t for t in json.loads(DEV_TABLES_PATH.read_text())}

    l5_ids  = {x["id"] for x in json.loads(L5_PATH.read_text())}
    l3_ids  = {x["id"] for x in json.loads(L3_PATH.read_text())}
    gpt_ids = {x["id"] for x in json.loads(GPT25_PATH.read_text())}

    # OSS train = (non-L5 \ GPT_25%) + (L5 \ L3)
    non_l5_non_gpt = [x for x in train_all
                      if x["id"] not in l5_ids and x["id"] not in gpt_ids]
    l5_minus_l3    = [x for x in train_all
                      if x["id"] in l5_ids and x["id"] not in l3_ids]
    oss_train_items = non_l5_non_gpt + l5_minus_l3

    print(f"[data] OSS train: {len(non_l5_non_gpt)} (remaining non-GPT) + "
          f"{len(l5_minus_l3)} (L5\\L3 held-out) = {len(oss_train_items)}")
    print(f"[data] OSS dev:   {len(dev_all)}")

    if args.dry_run:
        print("\n─── Dry-run prompt sample (train) ───")
        print(_build_prompt(oss_train_items[0], train_tables)[:600])
        print("\n─── Dry-run prompt sample (dev) ───")
        print(_build_prompt(dev_all[0], dev_tables)[:600])
        return

    # ── Load model ────────────────────────────────────────────────────────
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

    # ── Translate ─────────────────────────────────────────────────────────
    OSS_DIR.mkdir(parents=True, exist_ok=True)

    oss_train = translate_items(
        oss_train_items, train_tables, model, tokenizer,
        args.batch_size, CKPT_TRAIN_PATH, "oss_train"
    )
    oss_dev = translate_items(
        dev_all, dev_tables, model, tokenizer,
        args.batch_size, CKPT_DEV_PATH, "oss_dev"
    )

    # ── Save ──────────────────────────────────────────────────────────────
    OUT_TRAIN_PATH.write_text(json.dumps(oss_train, ensure_ascii=False, indent=2))
    OUT_DEV_PATH.write_text(json.dumps(oss_dev, ensure_ascii=False, indent=2))

    print(f"\n─── OSS Translation complete ───")
    print(f"  Train : {len(oss_train)} items → {OUT_TRAIN_PATH}")
    print(f"  Dev   : {len(oss_dev)} items → {OUT_DEV_PATH}")
    print(f"  Next step: python scripts/bird/phase4_finetune/03_evaluate.py")


if __name__ == "__main__":
    main()
