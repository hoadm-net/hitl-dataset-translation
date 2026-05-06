"""
GPT Translation — TAT-QA train 25% (Phase 4a).

Translates a stratified 25% sample (3,304 items) from the non-L5 pool
(data/tat_qa/extracted/seeds/remaining.json, 9,911 items) using GPT with
L3 human exemplars (BKD-Select / QF-BKD).

The translated items, combined with L3 human-translated seeds (1,983 items),
form the LoRA fine-tuning corpus (5,287 items total) for Phase 4b.

Output:
  data/tat_qa/gpt/gpt_train_25pct.json       (3,304 items)
  data/tat_qa/gpt/gpt_train_25pct_ckpt.json  (checkpoint)

Usage:
  python scripts/tat_qa/phase4_finetune/00_gpt_translate.py
  python scripts/tat_qa/phase4_finetune/00_gpt_translate.py --dry-run
  python scripts/tat_qa/phase4_finetune/00_gpt_translate.py --force
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.gpt_client import responses_completion

# ── Paths ────────────────────────────────────────────────────────────────────

REMAINING_PATH   = ROOT / "data/tat_qa/extracted/seeds/remaining.json"
SEED_L3_PATH     = ROOT / "data/tat_qa/manual/L3_greedy_vi.json"
ANNOTATIONS_PATH = ROOT / "data/tat_qa/manual/annotations_with_scores.json"
SEED_EMB_CACHE   = ROOT / "data/tat_qa/manual/seed_embeddings_e5.npz"
REMAINING_EMB_CACHE = ROOT / "data/tat_qa/extracted/remaining_embeddings_e5.npz"
OUT_FILE         = ROOT / "data/tat_qa/gpt/gpt_train_25pct.json"
CKPT_FILE        = ROOT / "data/tat_qa/gpt/gpt_train_25pct_ckpt.json"
PROMPTS_DIR      = ROOT / "scripts/tat_qa/phase3_gpt/prompts"

# ── Hyperparameters ───────────────────────────────────────────────────────────

SAMPLE_FRACTION  = 3304 / 9911  # 25% of total 13,215 train ≈ 3,304 from non-L5 pool
RANDOM_SEED      = 42
FEW_SHOT_K       = 3
QUALITY_THRESHOLD = 0.85
MMR_ALPHA        = 0.7
MMR_BETA         = 0.3
CHECKPOINT_EVERY = 20


# ── Sampling ──────────────────────────────────────────────────────────────────

def _stratified_sample(items: list[dict], fraction: float, rng: random.Random) -> list[dict]:
    """Stratified sample by qa_class, total ≈ len(items) * fraction."""
    by_class: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_class[it.get("qa_class", "NA")].append(it)

    target_n = round(len(items) * fraction)
    selected: list[dict] = []

    # Proportional allocation
    class_counts = {cls: len(lst) for cls, lst in by_class.items()}
    total = sum(class_counts.values())
    alloc: dict[str, int] = {}
    remainder: dict[str, float] = {}

    for cls, cnt in class_counts.items():
        exact = target_n * cnt / total
        alloc[cls] = int(exact)
        remainder[cls] = exact - int(exact)

    # Distribute leftover slots by largest remainders
    leftover = target_n - sum(alloc.values())
    for cls in sorted(remainder, key=remainder.get, reverse=True)[:leftover]:
        alloc[cls] += 1

    for cls, n in alloc.items():
        pool = by_class[cls]
        rng.shuffle(pool)
        selected.extend(pool[:n])

    rng.shuffle(selected)
    return selected


# ── Quality / Embeddings (shared with phase3) ─────────────────────────────────

def _load_quality_scores() -> dict[str, float]:
    if not ANNOTATIONS_PATH.exists():
        return {}
    records = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    return {r["id"]: float(r.get("e5_sim", QUALITY_THRESHOLD)) for r in records}


def _text_for_embedding(question: str) -> str:
    return f"query: {question}"


def _load_or_compute_embeddings(
    items: list[dict],
    cache_path: Path,
    desc: str = "items",
) -> dict[str, np.ndarray]:
    id_to_emb: dict[str, np.ndarray] = {}

    if cache_path.exists():
        cache = np.load(cache_path, allow_pickle=False)
        for cid, emb in zip(cache["ids"].tolist(), cache["embeddings"]):
            id_to_emb[str(cid)] = emb

    missing = [it for it in items if it["id"] not in id_to_emb]

    if missing:
        print(f"[embed] Computing e5-large for {len(missing)} {desc} …")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("intfloat/multilingual-e5-large")
        texts = [_text_for_embedding(it["question"]) for it in missing]
        new_embs = model.encode(
            texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True,
        )
        for it, emb in zip(missing, new_embs):
            id_to_emb[it["id"]] = emb

        all_ids  = list(id_to_emb.keys())
        all_embs = np.stack([id_to_emb[i] for i in all_ids])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(cache_path), ids=np.array(all_ids), embeddings=all_embs)
        print(f"[embed] Saved → {cache_path} ({len(all_ids)} items)")

    return id_to_emb


# ── BKD-Select ────────────────────────────────────────────────────────────────

def select_bkd(
    target: dict,
    target_emb: np.ndarray,
    seed_by_class: dict[str, list[dict]],
    seed_id_to_emb: dict[str, np.ndarray],
    quality_scores: dict[str, float],
) -> list[dict]:
    if not seed_by_class:
        return []

    target_class = target.get("qa_class", "")
    same_class   = seed_by_class.get(target_class, [])

    quality_same = [c for c in same_class if quality_scores.get(c["id"], 0.0) >= QUALITY_THRESHOLD]

    if len(quality_same) >= FEW_SHOT_K:
        candidates = quality_same
    elif len(same_class) >= FEW_SHOT_K:
        candidates = same_class
    else:
        candidates = list(same_class)
        target_at  = target_class.split("|")[0] if "|" in target_class else target_class
        other_classes = sorted(
            (c for c in seed_by_class if c != target_class),
            key=lambda c: (0 if c.startswith(target_at) else 1, c),
        )
        for cls in other_classes:
            quality_other = [c for c in seed_by_class[cls]
                             if quality_scores.get(c["id"], 0.0) >= QUALITY_THRESHOLD]
            candidates.extend(quality_other or seed_by_class[cls])
            if len(candidates) >= FEW_SHOT_K * 3:
                break

    if not candidates:
        return []

    cands = [c for c in candidates if c["id"] in seed_id_to_emb]
    if not cands:
        return candidates[:FEW_SHOT_K]
    if len(cands) <= FEW_SHOT_K:
        return cands

    cand_embs    = np.stack([seed_id_to_emb[c["id"]] for c in cands])
    sim_to_query = cand_embs @ target_emb
    sim_matrix   = cand_embs @ cand_embs.T

    selected_idx: list[int] = []
    remaining = list(range(len(cands)))

    while len(selected_idx) < FEW_SHOT_K and remaining:
        best_score = -float("inf")
        best_i = remaining[0]
        for i in remaining:
            q = quality_scores.get(cands[i]["id"], QUALITY_THRESHOLD)
            quality_w = max(0.7, min(1.2, q / QUALITY_THRESHOLD))
            rel   = MMR_ALPHA * float(sim_to_query[i]) * quality_w
            div   = MMR_BETA  * float(sim_matrix[i, selected_idx].max()) if selected_idx else 0.0
            score = rel - div
            if score > best_score:
                best_score = score
                best_i = i
        selected_idx.append(best_i)
        remaining.remove(best_i)

    return [cands[i] for i in selected_idx]


# ── Prompt helpers ────────────────────────────────────────────────────────────

def _load_templates() -> dict[str, str]:
    return {
        "system_fs":     (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8"),
        "user_fs":       (PROMPTS_DIR / "user.txt").read_text(encoding="utf-8"),
        "example_block": (PROMPTS_DIR / "example_block.txt").read_text(encoding="utf-8"),
    }


def _build_prompt(item: dict, tmpls: dict[str, str]) -> tuple[str, str]:
    few_shot = item.get("few_shot_examples", [])
    answer_type = item.get("answer_type", "NA")
    blocks = []
    for ex in few_shot:
        blocks.append(
            tmpls["example_block"].format(
                answer_type=ex.get("answer_type", "NA"),
                english_question=ex["question"],
                vietnamese_question=ex["question_vi"],
            )
        )
    examples_section = "EXAMPLES:\n\n" + "\n".join(blocks) + "\n"
    user_prompt = tmpls["user_fs"].format(
        examples_section=examples_section,
        answer_type=answer_type,
        english_question=item["question"],
    )
    return tmpls["system_fs"], user_prompt


def _parse_response(response: str) -> str:
    lines = response.strip().split("\n")
    for line in lines:
        line_clean = line.strip()
        if not line_clean:
            continue
        if re.match(r"^Question\s+VI\s*:", line_clean, re.IGNORECASE):
            return re.sub(r"^Question\s+VI\s*:\s*", "", line_clean, flags=re.IGNORECASE).strip()
    non_empty = [l.strip() for l in lines if l.strip()]
    return non_empty[0] if non_empty else ""


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _load_checkpoint(path: Path) -> dict[str, dict]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("completed", {})
    return {}


def _save_checkpoint(path: Path, completed: dict[str, dict], total: int) -> None:
    payload = {
        "total":      total,
        "done":       len(completed),
        "last_saved": datetime.now(timezone.utc).isoformat(),
        "completed":  completed,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Sample + report stats without calling GPT")
    parser.add_argument("--force", action="store_true",
                        help="Ignore checkpoint and restart from scratch")
    args = parser.parse_args()

    # ── Load remaining non-L5 pool ───────────────────────────────────────────
    remaining: list[dict] = json.loads(REMAINING_PATH.read_text(encoding="utf-8"))
    print(f"[load] remaining (non-L5): {len(remaining)} items")

    # ── Stratified 25% sample ────────────────────────────────────────────────
    rng = random.Random(RANDOM_SEED)
    sample = _stratified_sample(remaining, SAMPLE_FRACTION, rng)
    print(f"[sample] 25% stratified: {len(sample)} items  (seed={RANDOM_SEED})")

    if args.dry_run:
        from collections import Counter
        print("[dry-run] qa_class distribution (top 10):")
        for cls, cnt in Counter(s["qa_class"] for s in sample).most_common(10):
            print(f"  {cls}: {cnt}")
        return

    # ── Load L3 seed + quality ───────────────────────────────────────────────
    seed: list[dict] = json.loads(SEED_L3_PATH.read_text(encoding="utf-8"))
    print(f"[load] L3 seed: {len(seed)} items")

    quality_scores = _load_quality_scores()
    seed_id_to_emb = _load_or_compute_embeddings(seed, SEED_EMB_CACHE, "L3 seed")
    seed_by_class: dict[str, list[dict]] = defaultdict(list)
    for item in seed:
        seed_by_class[item.get("qa_class", "")].append(item)

    # ── Compute embeddings for sample ────────────────────────────────────────
    sample_id_to_emb = _load_or_compute_embeddings(sample, REMAINING_EMB_CACHE, "remaining sample")

    # ── Translate with checkpoint/resume ─────────────────────────────────────
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    completed = {} if args.force else _load_checkpoint(CKPT_FILE)
    if completed:
        print(f"[resume] {len(completed)}/{len(sample)} already done.")

    pending = [it for it in sample if it["id"] not in completed]
    tmpls   = _load_templates()

    with tqdm(total=len(sample), initial=len(completed),
              unit="item", desc="gpt_train_25pct") as pbar:
        for item in pending:
            target_emb = sample_id_to_emb[item["id"]]
            few_shot   = select_bkd(item, target_emb, seed_by_class,
                                    seed_id_to_emb, quality_scores)

            item_with_fs = {**item, "few_shot_examples": [
                {
                    "id":          ex["id"],
                    "question":    ex["question"],
                    "question_vi": ex["question_vi"],
                    "answer_type": ex.get("answer_type", "NA"),
                    "qa_class":    ex.get("qa_class", ""),
                }
                for ex in few_shot
            ]}

            system_p, user_p = _build_prompt(item_with_fs, tmpls)
            response    = responses_completion(system_p, user_p)
            question_vi = _parse_response(response)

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
                "num_exemplars":  len(few_shot),
                "phase":          "gpt-train-25pct",
            }
            completed[item["id"]] = record
            pbar.update(1)

            if len(completed) % CHECKPOINT_EVERY == 0:
                _save_checkpoint(CKPT_FILE, completed, len(sample))

    _save_checkpoint(CKPT_FILE, completed, len(sample))

    all_records = list(completed.values())
    OUT_FILE.write_text(json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] {len(all_records)} items → {OUT_FILE}")
    vi_count = sum(1 for r in all_records if r.get("question_vi"))
    print(f"[check] question_vi present: {vi_count}/{len(all_records)}")


if __name__ == "__main__":
    main()
