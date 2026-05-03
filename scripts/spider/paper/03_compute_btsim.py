"""
03_compute_btsim.py — Compute real back-translation fidelity for MADLAD and OSS.

Phase 3 already computed bt_sim (VI→EN via opus-mt-vi-en, then e5_sim vs original EN)
for GPT rounds 1–7, stored in data/spider/gpt/analysis/backtrans_report.json.

However, data/spider/baselines/quality_eval.json mislabels direct cross-lingual
e5_sim as "bt_sim". This script fills the gap by computing genuine back-translation
fidelity for MADLAD and OSS using the same pipeline as Phase 3.

Method (identical to phase3_gpt/03_backtranslation.py):
  1. VI translation → back-translate to EN via Helsinki-NLP/opus-mt-vi-en
  2. e5_sim(back_EN, original_EN) using intfloat/multilingual-e5-large

Inputs:
  data/spider/baselines/madlad_dev.json
  data/spider/oss/oss_dev.json
  data/spider/extracted/dev_embeddings_e5.npz  (pre-computed EN embeddings)

Output:
  data/spider/paper/btsim_by_method.json
  {
    "madlad": {"n": 1034, "mean": ..., "std": ..., "items": [...]},
    "oss":    {"n": 1034, "mean": ..., "std": ..., "items": [...]},
    "r1":     {...},   # copied from backtrans_report.json
    "r2":     {...},
    "r5":     {...},
  }

Usage:
    python scripts/spider/paper/03_compute_btsim.py [--methods madlad oss]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import MarianMTModel, MarianTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Paths ────────────────────────────────────────────────────────────────────

EN_EMB_CACHE    = ROOT / "data/spider/extracted/dev_embeddings_e5.npz"
BACKTRANS_REPORT = ROOT / "data/spider/gpt/analysis/backtrans_report.json"
OUT_PATH        = ROOT / "data/spider/paper/btsim_by_method.json"

METHOD_FILES: dict[str, Path] = {
    "madlad": ROOT / "data/spider/baselines/madlad_dev.json",
    "oss":    ROOT / "data/spider/oss/oss_dev.json",
}

VI_EN_MODEL = "Helsinki-NLP/opus-mt-vi-en"
E5_MODEL    = "intfloat/multilingual-e5-large"
BT_BATCH    = 32
E5_BATCH    = 64


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_en_embeddings(cache: Path) -> dict[str, np.ndarray]:
    data = np.load(cache, allow_pickle=False)
    return {str(id_): emb for id_, emb in zip(data["ids"].tolist(), data["embeddings"])}


def load_translations(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def load_bt_model(device: str):
    print(f"[load] Back-translation model: {VI_EN_MODEL} …")
    tokenizer = MarianTokenizer.from_pretrained(VI_EN_MODEL)
    model = MarianMTModel.from_pretrained(VI_EN_MODEL).to(device)
    model.eval()
    return tokenizer, model


def backtranslate(texts: list[str], tokenizer, model, device: str) -> list[str]:
    results: list[str] = []
    for i in range(0, len(texts), BT_BATCH):
        batch = texts[i: i + BT_BATCH]
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=128).to(device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=128, num_beams=4)
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        results.extend(decoded)
    return results


def compute_btsim(
    method: str,
    translations: list[dict],
    en_embs: dict[str, np.ndarray],
    bt_tokenizer,
    bt_model,
    e5_model,
    device: str,
) -> dict:
    items_ok = [it for it in translations if it["id"] in en_embs]
    ids    = [it["id"]          for it in items_ok]
    vi_q   = [it["question_vi"] for it in items_ok]
    en_mat = np.stack([en_embs[i] for i in ids])

    print(f"[{method}] Back-translating {len(vi_q)} VI questions …")
    back_en = backtranslate(vi_q, bt_tokenizer, bt_model, device)

    print(f"[{method}] Encoding back-translated EN …")
    back_embs = e5_model.encode(
        ["query: " + t for t in back_en],
        batch_size=E5_BATCH,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    sims = (en_mat * back_embs).sum(axis=1)

    item_results = [
        {"id": id_, "bt_sim": float(s), "back_en": be}
        for id_, s, be in zip(ids, sims, back_en)
    ]

    return {
        "method": method,
        "n":      len(item_results),
        "mean":   float(sims.mean()),
        "std":    float(sims.std()),
        "min":    float(sims.min()),
        "max":    float(sims.max()),
        "items":  item_results,
    }


# ── Copy GPT rounds from backtrans_report ─────────────────────────────────────

def copy_gpt_rounds(results: dict) -> dict:
    if not BACKTRANS_REPORT.exists():
        print(f"[warn] {BACKTRANS_REPORT} not found — skipping GPT round copy.")
        return results
    with open(BACKTRANS_REPORT) as f:
        bt = json.load(f)
    by_round = bt.get("aggregate_by_round", {})
    round_map = {"r1": "round_1", "r2": "round_2", "r5": "round_5"}
    for key, rk in round_map.items():
        if key not in results and rk in by_round:
            r = by_round[rk]
            results[key] = {
                "method": key,
                "n":    r.get("n", 1034),
                "mean": r["bt_e5_sim_mean"],
                "std":  r.get("bt_e5_sim_std", None),
                "source": "backtrans_report.json",
            }
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods", nargs="+", default=list(METHOD_FILES.keys()),
        choices=list(METHOD_FILES.keys()),
        help="Which methods to compute (default: madlad oss).",
    )
    args = parser.parse_args()

    # Load existing results for incremental runs
    results: dict = {}
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            results = json.load(f)
        print(f"[load] Existing results: {list(results.keys())}")

    # Always refresh GPT round values from backtrans_report
    results = copy_gpt_rounds(results)

    methods_to_run = [m for m in args.methods if m not in results]
    if not methods_to_run:
        print("[info] All requested methods already computed.")
        _summarize(results)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    print("[load] Loading EN embeddings cache …")
    en_embs = load_en_embeddings(EN_EMB_CACHE)
    print(f"       {len(en_embs)} EN items loaded.")

    bt_tokenizer, bt_model = load_bt_model(device)

    print(f"[load] Loading E5 model: {E5_MODEL} …")
    from sentence_transformers import SentenceTransformer
    e5_model = SentenceTransformer(E5_MODEL)

    for method in methods_to_run:
        path = METHOD_FILES[method]
        if not path.exists():
            print(f"[skip] {method}: file not found ({path})")
            continue

        print(f"\n── {method} ──")
        translations = load_translations(path)
        result = compute_btsim(method, translations, en_embs,
                                bt_tokenizer, bt_model, e5_model, device)
        results[method] = result
        print(f"       mean bt_sim = {result['mean']:.4f} ± {result['std']:.4f}")

        # Save incrementally (without items for compactness)
        _save(results)

    _save(results, with_items=True)
    _summarize(results)


def _save(results: dict, with_items: bool = False) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    to_save = {}
    for k, v in results.items():
        to_save[k] = {kk: vv for kk, vv in v.items() if with_items or kk != "items"}
    with open(OUT_PATH, "w") as f:
        json.dump(to_save, f, indent=2, ensure_ascii=False)


def _summarize(results: dict) -> None:
    print("\n── bt_sim summary (real back-translation fidelity) ─────────────")
    order = ["madlad", "r1", "r2", "r5", "oss"]
    for m in order + [k for k in results if k not in order]:
        r = results.get(m)
        if not r:
            continue
        std_str = f"  std={r['std']:.4f}" if r.get("std") else ""
        src = f"  ({r.get('source', 'computed')})"
        print(f"  {m:<10} n={r['n']:4d}  mean={r['mean']:.4f}{std_str}{src}")


if __name__ == "__main__":
    main()
