"""
02_compute_e5sim.py — Compute cross-lingual e5_sim (EN↔VI) for all methods.

Computes direct cross-lingual E5 cosine similarity between each English source
question and its Vietnamese translation, for every translation method on the
Spider dev set (n=1,034).

This fills the "Embedding Sim" column of the paper comparison table (Table 1).
Unlike bt_sim (which back-translates VI→EN then scores against EN), e5_sim
directly projects both EN and VI sentences into the shared multilingual-e5-large
embedding space and computes cosine similarity.

Translation files loaded per method:
  madlad — data/spider/baselines/madlad_dev.json
  r1     — data/spider/gpt/dev_rounds/round_1/translations.json
  r2     — data/spider/gpt/dev_rounds/round_2/translations.json
  r5     — data/spider/gpt/dev_rounds/round_5/translations.json
  oss    — data/spider/oss/oss_dev.json

EN embeddings are loaded from the pre-computed cache to avoid redundant work:
  data/spider/extracted/dev_embeddings_e5.npz  (keys: ids, embeddings)

Output:
  data/spider/paper/e5sim_by_method.json

  {
    "madlad": {"n": 1034, "mean": 0.XXXX, "std": 0.XXXX, "items": [...]},
    "r1":     {...},
    ...
  }

Usage:
    python scripts/spider/paper/02_compute_e5sim.py [--methods madlad r1 r5]
    python scripts/spider/paper/02_compute_e5sim.py          # all methods
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Paths ────────────────────────────────────────────────────────────────────

EN_EMB_CACHE = ROOT / "data/spider/extracted/dev_embeddings_e5.npz"
OUT_PATH     = ROOT / "data/spider/paper/e5sim_by_method.json"

METHOD_FILES: dict[str, Path] = {
    "madlad": ROOT / "data/spider/baselines/madlad_dev.json",
    "r1":     ROOT / "data/spider/gpt/dev_rounds/round_1/translations.json",
    "r2":     ROOT / "data/spider/gpt/dev_rounds/round_2/translations.json",
    "r3":     ROOT / "data/spider/gpt/dev_rounds/round_3/translations.json",
    "r4":     ROOT / "data/spider/gpt/dev_rounds/round_4/translations.json",
    "r5":     ROOT / "data/spider/gpt/dev_rounds/round_5/translations.json",
    "r6":     ROOT / "data/spider/gpt/dev_rounds/round_6/translations.json",
    "r7":     ROOT / "data/spider/gpt/dev_rounds/round_7/translations.json",
    "oss":    ROOT / "data/spider/oss/oss_dev.json",
}

BATCH_SIZE = 64
E5_MODEL   = "intfloat/multilingual-e5-large"


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_en_embeddings(cache: Path) -> dict[str, np.ndarray]:
    """Load pre-computed EN question embeddings from .npz cache."""
    if not cache.exists():
        raise FileNotFoundError(
            f"EN embedding cache not found: {cache}\n"
            "Run scripts/spider/phase3_gpt/01_translate_dev.py first to create it."
        )
    data = np.load(cache, allow_pickle=False)
    return {str(id_): emb for id_, emb in zip(data["ids"].tolist(), data["embeddings"])}


def load_translations(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def encode_vi(texts: list[str], model) -> np.ndarray:
    """Encode Vietnamese texts with multilingual-e5-large (query prefix)."""
    return model.encode(
        ["query: " + t for t in texts],
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )


def cosine_sim_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between row-paired arrays. Both must be L2-normalised."""
    return (a * b).sum(axis=1)


# ── Core computation ──────────────────────────────────────────────────────────

def compute_e5sim_for_method(
    method: str,
    translations: list[dict],
    en_embs: dict[str, np.ndarray],
    model,
) -> dict:
    """Compute per-item e5_sim and return aggregate stats."""
    items_with_en = [it for it in translations if it["id"] in en_embs]
    missing = len(translations) - len(items_with_en)
    if missing:
        print(f"[warn] {method}: {missing} items missing from EN cache — skipped.")

    ids    = [it["id"]          for it in items_with_en]
    vi_q   = [it["question_vi"] for it in items_with_en]
    en_mat = np.stack([en_embs[i] for i in ids])

    print(f"[{method}] Encoding {len(vi_q)} VI questions …")
    vi_mat = encode_vi(vi_q, model)

    sims = cosine_sim_batch(en_mat, vi_mat)

    item_results = [
        {"id": id_, "e5_sim": float(s)}
        for id_, s in zip(ids, sims)
    ]

    return {
        "method":  method,
        "n":       len(item_results),
        "mean":    float(sims.mean()),
        "std":     float(sims.std()),
        "min":     float(sims.min()),
        "max":     float(sims.max()),
        "items":   item_results,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods", nargs="+", default=list(METHOD_FILES.keys()),
        choices=list(METHOD_FILES.keys()),
        help="Which methods to compute (default: all).",
    )
    args = parser.parse_args()

    # Load existing output to allow incremental runs (skip already-computed methods)
    results: dict = {}
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            results = json.load(f)
        print(f"[load] Existing results: {list(results.keys())}")

    methods_to_run = [m for m in args.methods if m not in results]
    if not methods_to_run:
        print("[info] All requested methods already computed. Delete output file to recompute.")
        return

    print("[load] Loading EN embeddings cache …")
    en_embs = load_en_embeddings(EN_EMB_CACHE)
    print(f"       {len(en_embs)} EN items loaded.")

    print(f"[load] Loading E5 model: {E5_MODEL} …")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(E5_MODEL)

    for method in methods_to_run:
        path = METHOD_FILES[method]
        if not path.exists():
            print(f"[skip] {method}: file not found ({path})")
            continue

        print(f"\n── {method} ──")
        translations = load_translations(path)
        result = compute_e5sim_for_method(method, translations, en_embs, model)
        results[method] = result
        print(f"       mean e5_sim = {result['mean']:.4f} ± {result['std']:.4f}")

        # Save incrementally after each method
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT_PATH, "w") as f:
            json.dump({k: {kk: vv for kk, vv in v.items() if kk != "items"}
                       for k, v in results.items()}, f, indent=2)

    # Final save with full item-level data
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[out] Saved → {OUT_PATH}")

    # Summary table
    print("\n── e5_sim summary ─────────────────────────────────────────────")
    for m, r in results.items():
        print(f"  {m:<10} n={r['n']:4d}  mean={r['mean']:.4f}  std={r['std']:.4f}")


if __name__ == "__main__":
    main()
