"""
MADLAD-400-3B-MT Baseline: Translate dev sets to Vietnamese.

Uses google/madlad400-3b-mt (seq2seq MT model) with the <2vi> target-language
prefix to translate Spider / BIRD dev questions (and BIRD evidence) to
Vietnamese.  Output format is identical to data/{dataset}/oss/oss_dev.json
so that downstream quality + NL2SQL eval scripts can consume it directly.

Output:
  data/spider/baselines/madlad_dev.json   (1,034 items)
  data/bird/baselines/madlad_dev.json     (1,534 items)
  data/tat_qa/baselines/madlad_dev.json   (1,668 items)

Usage:
  python scripts/baselines/01_translate_madlad.py --dataset spider
  python scripts/baselines/01_translate_madlad.py --dataset bird
  python scripts/baselines/01_translate_madlad.py --dataset tat_qa
  python scripts/baselines/01_translate_madlad.py --dataset spider --batch-size 32
  python scripts/baselines/01_translate_madlad.py --dataset spider --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

# NOTE: requires transformers<=4.47 — in 5.x the tied-weights handling changed
# and breaks MADLAD generation (see: https://huggingface.co/google/madlad400-3b-mt)
MODEL_NAME    = "google/madlad400-3b-mt"
VI_PREFIX     = "<2vi> "
MAX_NEW_Q     = 256    # questions are short
MAX_NEW_EV    = 384    # evidence can be longer
NUM_BEAMS     = 4
CHECKPOINT_N  = 50     # save checkpoint every N items

# ── Paths ──────────────────────────────────────────────────────────────────────

def _paths(dataset: str) -> tuple[Path, Path, Path]:
    if dataset == "spider":
        src  = ROOT / "data/spider/oss/oss_dev.json"
        out  = ROOT / "data/spider/baselines/madlad_dev.json"
        ckpt = ROOT / "data/spider/baselines/madlad_checkpoint.json"
    elif dataset == "tat_qa":
        src  = ROOT / "data/tat_qa/extracted/dev.json"
        out  = ROOT / "data/tat_qa/baselines/madlad_dev.json"
        ckpt = ROOT / "data/tat_qa/baselines/madlad_checkpoint.json"
    else:
        src  = ROOT / "data/bird/oss/oss_dev.json"
        out  = ROOT / "data/bird/baselines/madlad_dev.json"
        ckpt = ROOT / "data/bird/baselines/madlad_checkpoint.json"
    return src, out, ckpt


# ── Model ──────────────────────────────────────────────────────────────────────

def load_model(fp16: bool = False):
    # Load float32 by default for correct tied-weights handling.
    # Use --fp16 on GPUs with <12 GB VRAM (saves ~6 GB, negligible quality loss).
    dtype = torch.float16 if fp16 else torch.float32
    print(f"[model] Loading {MODEL_NAME} (dtype={dtype}) …")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME, torch_dtype=dtype, device_map="auto"
    )
    model.eval()
    print(f"[model] Loaded. dtype={next(model.parameters()).dtype}  device={next(model.parameters()).device}")
    return tokenizer, model


# ── Batch translation ──────────────────────────────────────────────────────────

def translate_batch(
    tokenizer,
    model,
    texts: list[str],
    max_new_tokens: int,
    batch_size: int,
    desc: str = "translating",
) -> list[str]:
    """Translate a list of English texts to Vietnamese in mini-batches."""
    results: list[str] = []
    batches = range(0, len(texts), batch_size)
    for i in tqdm(batches, total=len(batches), unit="batch", desc=desc, leave=False):
        chunk = texts[i : i + batch_size]
        prefixed = [VI_PREFIX + t for t in chunk]
        inputs = tokenizer(
            prefixed,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        # Move only input_ids to device (avoid moving padding-mask issues)
        input_ids = inputs["input_ids"].to(model.device)
        attention_mask = inputs["attention_mask"].to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_beams=NUM_BEAMS,
                max_new_tokens=max_new_tokens,
                early_stopping=True,
            )
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        results.extend(decoded)
    return results


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["spider", "bird", "tat_qa"], required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true",
                        help="Translate first 10 items only (smoke test)")
    parser.add_argument("--fp16", action="store_true",
                        help="Load model in float16 (required for GPUs with <12 GB VRAM)")
    args = parser.parse_args()

    src_path, out_path, ckpt_path = _paths(args.dataset)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[load] {src_path}")
    items = json.loads(src_path.read_text())

    if args.dry_run:
        items = items[:10]
        print(f"[dry-run] Translating first {len(items)} items only.")

    # Resume from checkpoint
    done_ids: dict[str, dict] = {}
    if ckpt_path.exists() and not args.dry_run:
        done_ids = {x["id"]: x for x in json.loads(ckpt_path.read_text())}
        print(f"[resume] Checkpoint has {len(done_ids)} items already done.")

    todo = [it for it in items if it["id"] not in done_ids]
    print(f"[data] Total: {len(items)}, todo: {len(todo)}")

    if not todo:
        print("[done] All items already translated. Writing final output …")
        _finalize(items, done_ids, out_path, args.dataset)
        return

    tokenizer, model = load_model(fp16=args.fp16)

    # ── Translate questions ────────────────────────────────────────────────────
    print(f"\n[translate] Translating {len(todo)} questions …")
    questions_en = [it["question"] for it in todo]
    questions_vi = translate_batch(
        tokenizer, model, questions_en,
        max_new_tokens=MAX_NEW_Q,
        batch_size=args.batch_size,
        desc="questions",
    )

    # ── Translate BIRD evidence ────────────────────────────────────────────────
    evidence_vi_map: dict[int, str] = {}
    if args.dataset == "bird":
        evidence_texts = [it.get("evidence", "") or "" for it in todo]
        non_empty_idx  = [i for i, e in enumerate(evidence_texts) if e.strip()]

        if non_empty_idx:
            print(f"[translate] Translating {len(non_empty_idx)} non-empty evidence fields …")
            non_empty_texts = [evidence_texts[i] for i in non_empty_idx]
            translated_ev   = translate_batch(
                tokenizer, model, non_empty_texts,
                max_new_tokens=MAX_NEW_EV,
                batch_size=args.batch_size,
                desc="evidence",
            )
            for idx, vi in zip(non_empty_idx, translated_ev):
                evidence_vi_map[idx] = vi

    # ── Build translated items ─────────────────────────────────────────────────
    print("[build] Assembling translated items …")
    for i, (item, q_vi) in enumerate(
        tqdm(zip(todo, questions_vi), total=len(todo), desc="Building")
    ):
        out_item = {k: v for k, v in item.items()}
        out_item["question_vi"] = q_vi
        out_item["phase"]       = "baseline-madlad"

        if args.dataset == "bird":
            ev_vi = evidence_vi_map.get(i, "")
            out_item["evidence_vi"] = ev_vi

        done_ids[item["id"]] = out_item

        if (i + 1) % CHECKPOINT_N == 0 and not args.dry_run:
            ckpt_path.write_text(
                json.dumps(list(done_ids.values()), ensure_ascii=False, indent=2)
            )
            print(f"  [checkpoint] {i + 1} / {len(todo)} saved.")

    # ── Finalize ──────────────────────────────────────────────────────────────
    _finalize(items, done_ids, out_path, args.dataset)

    if not args.dry_run:
        ckpt_path.unlink(missing_ok=True)
        print(f"[cleanup] Checkpoint removed.")


def _finalize(items, done_ids, out_path, dataset):
    ordered = []
    for it in items:
        if it["id"] in done_ids:
            ordered.append(done_ids[it["id"]])
        else:
            ordered.append(it)

    out_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2))
    print(f"\n[done] {len(ordered)} items → {out_path}")

    # Quick sanity check
    vi_count = sum(1 for x in ordered if x.get("question_vi"))
    print(f"[check] question_vi present: {vi_count}/{len(ordered)}")
    if dataset == "bird":
        ev_count = sum(
            1 for x in ordered
            if x.get("evidence") and x.get("evidence_vi")
        )
        print(f"[check] evidence_vi present (of non-empty): {ev_count}")

    print("\nSample:")
    sample = next((x for x in ordered if x.get("question_vi")), ordered[0])
    print(f"  EN: {sample['question']}")
    print(f"  VI: {sample['question_vi']}")
    if dataset == "bird" and sample.get("evidence"):
        print(f"  EV_EN: {sample['evidence']}")
        print(f"  EV_VI: {sample.get('evidence_vi', '(missing)')}")


if __name__ == "__main__":
    main()
