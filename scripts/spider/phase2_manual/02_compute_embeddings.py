"""
Phase 2 — Spider: Score Human Translations

Computes two quality metrics for each (EN question, VI translation) pair:

  1. e5_sim   — direct cross-lingual similarity
                multilingual-e5-large cosine similarity between the
                English source and its Vietnamese translation.
                Reflects semantic alignment across languages.

  2. bt_e5_sim — back-translation fidelity  (requires --with-backtrans)
                VI → EN via opus-mt-vi-en, then e5 sim(back_EN, original_EN).
                Measures meaning preservation through the translation round-trip.
                Same metric used in Phase 3 to evaluate GPT translations.

Phase 2 does NOT filter. Both scores are purely for quality analysis.

Input:
    data/spider/manual/raw_annotations.json

Output:
    data/spider/manual/annotations_with_scores.json
    (same records + e5_sim field; bt_e5_sim + bt_text added if --with-backtrans)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import MarianMTModel, MarianTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.similarity import compute_similarities_batch  # noqa: E402

INPUT_PATH  = ROOT / "data/spider/manual/raw_annotations.json"
OUTPUT_PATH = ROOT / "data/spider/manual/annotations_with_scores.json"

VI_EN_MODEL  = "Helsinki-NLP/opus-mt-vi-en"
BATCH_SIZE   = 64
BT_BATCH     = 32


# ── Back-translation helpers ──────────────────────────────────────────────────

def load_bt_model(device: str) -> tuple:
    print(f"Loading back-translation model: {VI_EN_MODEL} ...")
    tokenizer = MarianTokenizer.from_pretrained(VI_EN_MODEL)
    model = MarianMTModel.from_pretrained(VI_EN_MODEL).to(device)
    model.eval()
    return tokenizer, model


def batch_backtranslate(
    texts: list[str],
    tokenizer: MarianTokenizer,
    model: MarianMTModel,
    device: str,
    batch_size: int = BT_BATCH,
) -> list[str]:
    results: list[str] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=128).to(device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=128, num_beams=4)
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        results.extend(decoded)
    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score Phase 2 human translations (e5_sim + optional bt_e5_sim)."
    )
    parser.add_argument("--input",  type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--with-backtrans", action="store_true",
        help=(
            "Also compute back-translation fidelity (bt_e5_sim). "
            "Loads opus-mt-vi-en and runs VI→EN translation for all items."
        ),
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    with open(args.input, encoding="utf-8") as f:
        records = json.load(f)

    en_texts = [r["question"]    for r in records]
    vi_texts = [r["question_vi"] for r in records]

    # ── Metric 1: direct EN↔VI cross-lingual similarity ──────────────────────
    print(f"Computing e5_sim for {len(records)} pairs (multilingual-e5-large)...")
    e5_scores = compute_similarities_batch(en_texts, vi_texts, batch_size=args.batch_size)

    for record, score in zip(records, e5_scores):
        record["e5_sim"] = round(score, 6)

    avg_e5 = sum(e5_scores) / len(e5_scores)
    print(f"  e5_sim mean : {avg_e5:.4f}")

    # ── Metric 2: back-translation fidelity (optional) ────────────────────────
    if args.with_backtrans:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\nBack-translation device: {device}")
        tokenizer, bt_model = load_bt_model(device)

        print(f"Back-translating {len(vi_texts)} VI→EN items (batch={BT_BATCH})...")
        back_en = batch_backtranslate(vi_texts, tokenizer, bt_model, device, BT_BATCH)

        print("Computing bt_e5_sim (back_EN ↔ original_EN)...")
        bt_scores = compute_similarities_batch(en_texts, back_en, batch_size=args.batch_size)

        for record, bt_score, bt_text in zip(records, bt_scores, back_en):
            record["bt_e5_sim"] = round(bt_score, 6)
            record["bt_text"]   = bt_text

        avg_bt = sum(bt_scores) / len(bt_scores)
        print(f"  bt_e5_sim mean : {avg_bt:.4f}")

    # ── Write output ──────────────────────────────────────────────────────────
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"\nOutput → {args.output}")
    print("Next: python 03_analyze_quality.py")


if __name__ == "__main__":
    main()

