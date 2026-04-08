"""
One-off migration: recompute similarity_score for all Phase 3 Spider translation
outputs using intfloat/multilingual-e5-large (replacing historical similarity scores).

Strategy: deduplicate all unique EN/VI texts across rounds, encode once,
map back to each item — avoids redundant computation on shared pool items.

Rewrites:
    data/spider/gpt/round_{k}/translations.json   (similarity_score + flagged)
    data/spider/gpt/round_{k}/flagged.json         (regenerated from updated scores)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

THRESHOLD = 0.75
ROUNDS = [1, 3, 4, 5, 6, 7]  # R1=zero-shot, R3-R7=human few-shot (archived pool)
ROOT = Path(__file__).resolve().parents[3]
GPT_DIR = ROOT / "data/spider/gpt"
MODEL_NAME = "intfloat/multilingual-e5-large"
PREFIX = "query: "
BATCH_SIZE = 64


def main() -> None:
    # ── Load all translation files ─────────────────────────────────────────
    round_data: dict[int, list[dict]] = {}
    for k in ROUNDS:
        path = GPT_DIR / f"round_{k}/translations.json"
        round_data[k] = json.loads(path.read_text(encoding="utf-8"))
        print(f"[load] round_{k}: {len(round_data[k])} items")

    # ── Collect unique texts (deduplicate for efficiency) ──────────────────
    unique_en: list[str] = list({it["question"] for items in round_data.values() for it in items})
    unique_vi: list[str] = list({it["question_vi"] for items in round_data.values() for it in items})
    all_unique = unique_en + unique_vi

    print(f"\n[encode] {len(unique_en)} unique EN + {len(unique_vi)} unique VI = "
          f"{len(all_unique)} texts (from {sum(len(v) for v in round_data.values())*2} total)")
    print(f"[encode] Loading {MODEL_NAME} ...")

    model = SentenceTransformer(MODEL_NAME)
    prefixed = [PREFIX + t for t in all_unique]

    print(f"[encode] Encoding {len(prefixed)} texts with batch_size={BATCH_SIZE} ...")
    embeddings = model.encode(
        prefixed,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Build lookup: text → embedding
    text_to_emb: dict[str, np.ndarray] = {
        text: embeddings[i] for i, text in enumerate(all_unique)
    }
    print("[encode] Done.\n")

    # ── Recompute scores per round ─────────────────────────────────────────
    for k in ROUNDS:
        items = round_data[k]
        updated = []
        for it in items:
            en_emb = text_to_emb[it["question"]]
            vi_emb = text_to_emb[it["question_vi"]]
            score = float(np.dot(en_emb, vi_emb))
            it["similarity_score"] = round(score, 4)
            it["flagged"] = score < THRESHOLD
            updated.append(it)

        flagged = [it for it in updated if it["flagged"]]
        old_flagged_count = sum(1 for it in updated if it.get("flagged"))

        out_dir = GPT_DIR / f"round_{k}"
        (out_dir / "translations.json").write_text(
            json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "flagged.json").write_text(
            json.dumps(flagged, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        mean_score = sum(it["similarity_score"] for it in updated) / len(updated)
        print(f"[round_{k}] {len(updated)} items — "
              f"flagged: {len(flagged)} ({100*len(flagged)/len(updated):.1f}%), "
              f"mean similarity: {mean_score:.4f}")

    print("\n[done] All rounds updated.")


if __name__ == "__main__":
    main()
