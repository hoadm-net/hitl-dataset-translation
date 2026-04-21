"""
Phase 2 — BIRD: Compute Similarity Scores

Computes similarity for both (question → vi_question) and
(evidence → vi_evidence) pairs and reports combined quality scores.

Input:  data/bird/manual/raw_annotations.json
Output: data/bird/manual/annotations_with_scores.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.similarity import compute_similarities_batch  # noqa: E402

INPUT_PATH = ROOT / "data/bird/manual/raw_annotations.json"
OUTPUT_PATH = ROOT / "data/bird/manual/annotations_with_scores.json"

VI_EN_MODEL = "Helsinki-NLP/opus-mt-vi-en"
BATCH_SIZE = 128  # Increased for GPU
BT_BATCH = 128    # Increased for 16GB GPU


def _is_empty(text: str) -> bool:
	return not text.strip()


def _pair_similarity(en_text: str, vi_text: str) -> float:
	"""Score one (EN, VI) pair, treating empty-empty as perfect match."""
	if _is_empty(en_text) and _is_empty(vi_text):
		return 1.0
	if _is_empty(en_text) != _is_empty(vi_text):
		return 0.0
	return compute_similarities_batch([en_text], [vi_text], batch_size=1)[0]


def load_bt_model(device: str) -> tuple[Any, Any]:
	print(f"Loading back-translation model: {VI_EN_MODEL} ...")
	try:
		from transformers import MarianMTModel, MarianTokenizer
	except ModuleNotFoundError as exc:
		raise ModuleNotFoundError(
			"transformers is required for --with-backtrans. "
			"Install dependencies from requirements.txt first."
		) from exc
	tokenizer = MarianTokenizer.from_pretrained(VI_EN_MODEL)
	model = MarianMTModel.from_pretrained(VI_EN_MODEL)
	
	# Optimize for GPU if available
	if device == "cuda":
		model = model.half()  # Use FP16 for faster inference on GPU
		torch.backends.cudnn.benchmark = True
	
	model = model.to(device)
	model.eval()
	return tokenizer, model


def batch_backtranslate(
	texts: list[str],
	tokenizer: Any,
	model: Any,
	device: str,
	batch_size: int = BT_BATCH,
) -> list[str]:
	results: list[str] = []
	for i in range(0, len(texts), batch_size):
		batch = texts[i : i + batch_size]
		inputs = tokenizer(
			batch,
			return_tensors="pt",
			padding=True,
			truncation=True,
			max_length=192,
		).to(device)
		with torch.no_grad():
			# Override max_length to avoid conflict with max_new_tokens
			generated = model.generate(
				**inputs,
				max_new_tokens=192,
				max_length=None,
				num_beams=4,
				early_stopping=True,
			)
		decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
		results.extend(decoded)
	return results


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Score BIRD Phase 2 human translations (question + evidence)."
	)
	parser.add_argument("--input", type=Path, default=INPUT_PATH)
	parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
	parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
	parser.add_argument(
		"--with-backtrans",
		action="store_true",
		help="Also compute VI->EN back-translation fidelity scores.",
	)
	args = parser.parse_args()

	if not args.input.exists():
		print(f"ERROR: Input not found: {args.input}", file=sys.stderr)
		sys.exit(1)

	with open(args.input, encoding="utf-8") as f:
		records = json.load(f)

	q_en = [r.get("question", "") for r in records]
	q_vi = [r.get("question_vi", "") for r in records]
	e_en = [r.get("evidence", "") for r in records]
	e_vi = [r.get("evidence_vi", "") for r in records]

	print(f"Computing direct e5 scores for {len(records)} BIRD records...")

	q_scores = compute_similarities_batch(q_en, q_vi, batch_size=args.batch_size)

	e_scores: list[float] = []
	non_empty_en = []
	non_empty_vi = []
	non_empty_idx = []

	for idx, (en, vi) in enumerate(zip(e_en, e_vi)):
		if _is_empty(en) and _is_empty(vi):
			e_scores.append(1.0)
		elif _is_empty(en) != _is_empty(vi):
			e_scores.append(0.0)
		else:
			e_scores.append(-1.0)
			non_empty_idx.append(idx)
			non_empty_en.append(en)
			non_empty_vi.append(vi)

	if non_empty_idx:
		calc_scores = compute_similarities_batch(non_empty_en, non_empty_vi, batch_size=args.batch_size)
		for i, score in zip(non_empty_idx, calc_scores):
			e_scores[i] = score

	for rec, q_s, e_s in zip(records, q_scores, e_scores):
		rec["e5_sim_question"] = round(q_s, 6)
		rec["e5_sim_evidence"] = round(e_s, 6)
		rec["e5_sim"] = round(min(q_s, e_s), 6)

	avg_q = sum(q_scores) / len(q_scores)
	avg_e = sum(e_scores) / len(e_scores)
	avg_c = sum(r["e5_sim"] for r in records) / len(records)
	print(f"  e5_sim_question mean : {avg_q:.4f}")
	print(f"  e5_sim_evidence mean : {avg_e:.4f}")
	print(f"  e5_sim_combined mean : {avg_c:.4f}")

	if args.with_backtrans:
		device = "cuda" if torch.cuda.is_available() else "cpu"
		print(f"\nBack-translation device: {device}")
		tokenizer, bt_model = load_bt_model(device)

		print(f"Back-translating question_vi ({len(q_vi)} items)...")
		q_bt_en = batch_backtranslate(q_vi, tokenizer, bt_model, device, BT_BATCH)
		q_bt_scores = compute_similarities_batch(q_en, q_bt_en, batch_size=args.batch_size)

		e_bt_en = [""] * len(records)
		e_bt_scores = [1.0] * len(records)

		e_bt_src = []
		e_bt_tgt = []
		e_bt_idx = []
		for idx, (en, vi) in enumerate(zip(e_en, e_vi)):
			if _is_empty(en) and _is_empty(vi):
				e_bt_en[idx] = ""
				e_bt_scores[idx] = 1.0
			elif _is_empty(en) != _is_empty(vi):
				e_bt_en[idx] = ""
				e_bt_scores[idx] = 0.0
			else:
				e_bt_idx.append(idx)
				e_bt_src.append(vi)
				e_bt_tgt.append(en)

		if e_bt_idx:
			print(f"Back-translating evidence_vi ({len(e_bt_idx)} non-empty items)...")
			e_bt_non_empty = batch_backtranslate(e_bt_src, tokenizer, bt_model, device, BT_BATCH)
			e_bt_non_empty_scores = compute_similarities_batch(
				e_bt_tgt, e_bt_non_empty, batch_size=args.batch_size
			)
			for idx, bt_text, bt_score in zip(e_bt_idx, e_bt_non_empty, e_bt_non_empty_scores):
				e_bt_en[idx] = bt_text
				e_bt_scores[idx] = bt_score

		for rec, q_bt_s, e_bt_s, q_bt_t, e_bt_t in zip(records, q_bt_scores, e_bt_scores, q_bt_en, e_bt_en):
			rec["bt_e5_sim_question"] = round(q_bt_s, 6)
			rec["bt_e5_sim_evidence"] = round(e_bt_s, 6)
			rec["bt_e5_sim"] = round(min(q_bt_s, e_bt_s), 6)
			rec["bt_question_text"] = q_bt_t
			rec["bt_evidence_text"] = e_bt_t

		avg_bt_q = sum(q_bt_scores) / len(q_bt_scores)
		avg_bt_e = sum(e_bt_scores) / len(e_bt_scores)
		avg_bt_c = sum(r["bt_e5_sim"] for r in records) / len(records)
		print(f"  bt_e5_sim_question mean : {avg_bt_q:.4f}")
		print(f"  bt_e5_sim_evidence mean : {avg_bt_e:.4f}")
		print(f"  bt_e5_sim_combined mean : {avg_bt_c:.4f}")

	args.output.parent.mkdir(parents=True, exist_ok=True)
	with open(args.output, "w", encoding="utf-8") as f:
		json.dump(records, f, ensure_ascii=False, indent=2)

	print(f"\nOutput -> {args.output}")


if __name__ == "__main__":
	main()
