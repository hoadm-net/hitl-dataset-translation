"""
Phase 3 — Spider: Select Samples and Assemble Few-Shot Context

For each round k (0-5):
  - to_translate = Pool \\ L_k  (pool items NOT yet in the human-annotated seed)
  - few_shot source = L_k_vi   (human-vetted translations; empty for Round 0)

Few-shot strategy — Intra-Class Diversity Selection:
  1. Keep only seed items with the same sql_class as the target
  2. Among those, greedily pick FEW_SHOT_K = 5 examples that maximise
     pairwise cosine distance in multilingual-e5-large embedding space (greedy max-min)
  3. If fewer than FEW_SHOT_K same-class items exist, fall back to items from
     adjacent classes ordered by complexity distance

Embeddings for the full L5 seed are computed once and cached at:
    data/spider/manual/seed_embeddings_e5.npz

Usage:
    python 01_select_samples.py --round 0          # zero-shot (no seed)
    python 01_select_samples.py --round 1          # L1 seed
    python 01_select_samples.py --round 3          # L3 seed

Output:
    data/spider/gpt/round_{k}/samples_with_fewshot.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# ── Repo root on the Python path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.similarity import compute_similarities_batch  # noqa: E402 — path set above

# ── Constants ────────────────────────────────────────────────────────────────
POOL_PATH = ROOT / "data/spider/extracted/seeds/pool_greedy.json"
SEED_DIR = ROOT / "data/spider/manual"
EMB_CACHE = ROOT / "data/spider/manual/seed_embeddings_e5.npz"
OUT_DIR = ROOT / "data/spider/gpt"

FEW_SHOT_K = 5

# Complexity ranking (lower index = higher complexity) used for cross-class fallback
SQL_CLASS_COMPLEXITY = [
    "SET_OP", "NESTED", "GROUP_HAVING", "GROUP_BY", "JOIN_ORDER",
    "JOIN", "ORDER_LIMIT", "AGG_ONLY", "SELECT_WHERE", "SIMPLE",
]


# ── Embedding helpers ────────────────────────────────────────────────────────

def _complexity_distance(cls_a: str, cls_b: str) -> int:
    """Return the absolute difference in complexity rank between two sql_classes."""
    rank_a = SQL_CLASS_COMPLEXITY.index(cls_a) if cls_a in SQL_CLASS_COMPLEXITY else 999
    rank_b = SQL_CLASS_COMPLEXITY.index(cls_b) if cls_b in SQL_CLASS_COMPLEXITY else 999
    return abs(rank_a - rank_b)


def load_or_compute_embeddings(seed_items: list[dict]) -> dict[str, np.ndarray]:
    """
    Return a dict {item_id: embedding_vector} for each seed item.

    Loads from EMB_CACHE if available and covers all requested IDs;
    otherwise computes the missing embeddings via multilingual-e5-large and persists the cache.
    """
    id_to_emb: dict[str, np.ndarray] = {}

    if EMB_CACHE.exists():
        cache = np.load(EMB_CACHE, allow_pickle=False)
        cached_ids: list[str] = cache["ids"].tolist()
        cached_embs: np.ndarray = cache["embeddings"]
        id_to_emb = {cid: cached_embs[i] for i, cid in enumerate(cached_ids)}

    missing = [item for item in seed_items if item["id"] not in id_to_emb]

    if missing:
        print(f"[embed] Computing multilingual-e5-large for {len(missing)} new seed items …")
        questions = [it["question"] for it in missing]

        # compute_similarities_batch expects pairs; use a trick: compute self-similarity
        # to get embeddings. Instead, use the model directly.
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("intfloat/multilingual-e5-large")
        new_embs = model.encode(
            ["query: " + q for q in questions],
            batch_size=64, show_progress_bar=True,
            normalize_embeddings=True,
        )
        for item, emb in zip(missing, new_embs):
            id_to_emb[item["id"]] = emb

        # Persist updated cache
        all_ids = list(id_to_emb.keys())
        all_embs = np.stack([id_to_emb[i] for i in all_ids])
        EMB_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(EMB_CACHE), ids=np.array(all_ids), embeddings=all_embs)
        print(f"[embed] Cache saved → {EMB_CACHE} ({len(all_ids)} items)")

    return id_to_emb


# ── Diversity selection ──────────────────────────────────────────────────────

def select_diverse_few_shot(
    target: dict,
    seed_by_class: dict[str, list[dict]],
    id_to_emb: dict[str, np.ndarray],
    k: int = FEW_SHOT_K,
) -> list[dict]:
    """
    Select up to k diverse few-shot examples for *target* using Intra-Class
    Diversity Selection (greedy max-min cosine distance).

    Returns an empty list when no seed items exist (Round 0 / zero-shot).
    """
    if not seed_by_class:
        return []

    target_class = target["sql_class"]

    # 1. Same-class candidates (primary source)
    same_class = seed_by_class.get(target_class, [])

    if len(same_class) >= k:
        candidates = same_class
    else:
        # Cross-class fallback ordered by complexity distance
        candidates = list(same_class)
        other_classes = sorted(
            (c for c in seed_by_class if c != target_class),
            key=lambda c: _complexity_distance(target_class, c),
        )
        for cls in other_classes:
            candidates.extend(seed_by_class[cls])
            if len(candidates) >= k * 3:
                break  # enough pool to sample from

    if not candidates:
        return []
    if len(candidates) <= k:
        return candidates

    # 2. Greedy max-min diversity on multilingual-e5-large embeddings
    cand_ids = [c["id"] for c in candidates]
    # Only keep candidates whose embeddings are available
    cand_ids = [cid for cid in cand_ids if cid in id_to_emb]
    if not cand_ids:
        return candidates[:k]

    cand_embs = np.stack([id_to_emb[cid] for cid in cand_ids])  # (N, D)

    # Pre-compute pairwise cosine distance matrix (embs already normalised)
    sim = cand_embs @ cand_embs.T
    dist = 1.0 - sim  # cosine distance ∈ [0, 2]

    # Start with the item that is most "central" (min avg distance)
    # to give a stable starting point regardless of list ordering
    avg_dist = dist.mean(axis=1)
    start = int(np.argmax(avg_dist))

    selected = [start]
    id_set = {start}
    remaining = list(range(len(cand_ids)))
    remaining.remove(start)

    while len(selected) < k and remaining:
        sel_arr = np.array(selected)
        # For each remaining candidate: min dist to the already-selected set
        min_dists = dist[remaining][:, sel_arr].min(axis=1)
        best_local = int(np.argmax(min_dists))
        chosen = remaining[best_local]
        selected.append(chosen)
        id_set.add(chosen)
        remaining.remove(chosen)

    # Rebuild item list preserving original order of candidates
    id_lookup = {c["id"]: c for c in candidates}
    return [id_lookup[cand_ids[i]] for i in selected]


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build per-round samples_with_fewshot.json for Spider Phase 3."
    )
    parser.add_argument(
        "--round", "-r", type=int, required=True, choices=range(0, 6),
        metavar="K",
        help="Round number (0 = zero-shot, 1-5 = use L{K}_greedy_vi.json as seed)",
    )
    args = parser.parse_args()
    k = args.round

    # ── Load pool ──────────────────────────────────────────────────────────
    pool: list[dict] = json.load(POOL_PATH.open(encoding="utf-8"))
    print(f"[select] Pool size: {len(pool)}")

    # ── Load seed (L_k human translations) ────────────────────────────────
    seed: list[dict] = []
    if k > 0:
        seed_path = SEED_DIR / f"L{k}_greedy_vi.json"
        if not seed_path.exists():
            sys.exit(f"Seed file not found: {seed_path}")
        seed = json.load(seed_path.open(encoding="utf-8"))
        print(f"[select] Seed (L{k}) size: {len(seed)}")

    # ── Determine which pool items need translation (Pool \ L_k) ──────────
    seed_ids = {item["id"] for item in seed}
    to_translate = [item for item in pool if item["id"] not in seed_ids]
    print(f"[select] Items to translate: {len(to_translate)}")

    # ── Build seed embeddings + group by sql_class ─────────────────────────
    id_to_emb: dict[str, np.ndarray] = {}
    seed_by_class: dict[str, list[dict]] = {}

    if seed:
        id_to_emb = load_or_compute_embeddings(seed)
        for item in seed:
            seed_by_class.setdefault(item["sql_class"], []).append(item)

    # ── Assemble few-shot for each target item ─────────────────────────────
    results: list[dict] = []
    for item in to_translate:
        few_shot = select_diverse_few_shot(item, seed_by_class, id_to_emb)
        results.append({
            **item,
            "few_shot_examples": [
                {
                    "id": ex["id"],
                    "db_id": ex["db_id"],
                    "question": ex["question"],
                    "query": ex["query"],
                    "question_vi": ex["question_vi"],
                }
                for ex in few_shot
            ],
        })

    # ── Save output ────────────────────────────────────────────────────────
    out_dir = OUT_DIR / f"round_{k}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "samples_with_fewshot.json"

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[select] Saved {len(results)} items → {out_path}")


if __name__ == "__main__":
    main()
