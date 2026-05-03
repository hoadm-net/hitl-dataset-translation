"""
03_compute_btsim.py — Compute real back-translation fidelity for MADLAD and OSS (BIRD).

Phase 3 already computed bt_sim (VI→EN via opus-mt-vi-en, then e5_sim vs original EN)
for GPT rounds 1–7, stored in data/bird/gpt/analysis/backtrans_report.json.

However, data/bird/baselines/quality_eval.json mislabels direct cross-lingual
e5_sim as "bt_sim". This script fills the gap by computing genuine back-translation
fidelity for MADLAD and OSS using the same pipeline as Phase 3.

BIRD is dual-field: both question and evidence are translated. This script
computes bt_sim for both fields:
  - question bt_sim : VI→EN back-trans + e5_sim vs original EN question
  - evidence bt_sim : VI→EN back-trans + e5_sim vs original EN evidence
  - combined bt_sim : item-level mean(question_sim, evidence_sim)

Items with empty evidence strings are excluded from the evidence average but
still contribute to the question average.

Method (identical to phase3_gpt/03_backtranslation.py):
  1. VI translation → back-translate to EN via Helsinki-NLP/opus-mt-vi-en
  2. e5_sim(back_EN, original_EN) using intfloat/multilingual-e5-large

Inputs:
  data/bird/baselines/madlad_dev.json
  data/bird/oss/oss_dev.json
  data/bird/extracted/dev_embeddings_e5.npz  (pre-computed EN question embeddings)

Output:
  data/bird/paper/btsim_by_method.json
  {
    "madlad": {"n": ..., "mean_q": ..., "std_q": ..., "mean_e": ..., "std_e": ...,
               "mean_comb": ..., "std_comb": ...},
    "oss":    {...},
    "r1":     {"n": 1534, "mean_q": 0.9405, "mean_e": 0.9311, "mean_comb": 0.9082,
               "source": "backtrans_report.json"},
    "r5":     {"n": 1534, "mean_q": 0.9411, "mean_e": 0.9516, "mean_comb": 0.9248,
               "source": "backtrans_report.json"},
  }

Usage:
    python scripts/bird/paper/03_compute_btsim.py [--methods madlad oss]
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

EN_EMB_CACHE     = ROOT / "data/bird/extracted/dev_embeddings_e5.npz"
BACKTRANS_REPORT = ROOT / "data/bird/gpt/analysis/backtrans_report.json"
OUT_PATH         = ROOT / "data/bird/paper/btsim_by_method.json"

METHOD_FILES: dict[str, Path] = {
    "madlad": ROOT / "data/bird/baselines/madlad_dev.json",
    "oss":    ROOT / "data/bird/oss/oss_dev.json",
}

VI_EN_MODEL = "Helsinki-NLP/opus-mt-vi-en"
E5_MODEL    = "intfloat/multilingual-e5-large"
BT_BATCH    = 32
E5_BATCH    = 64


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_en_q_embeddings(cache: Path) -> dict[str, np.ndarray]:
    """Load pre-computed EN question embeddings keyed by item id."""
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


# ── Core computation ──────────────────────────────────────────────────────────

def compute_btsim(
    method: str,
    translations: list[dict],
    en_q_embs: dict[str, np.ndarray],
    bt_tokenizer,
    bt_model,
    e5_model,
    device: str,
) -> dict:
    """Compute per-item bt_sim for question and evidence fields."""
    # Filter items that have a question embedding
    items_ok = [it for it in translations if it["id"] in en_q_embs]
    print(f"[{method}] {len(items_ok)} items with question embeddings")

    ids     = [it["id"]          for it in items_ok]
    vi_q    = [it["question_vi"] for it in items_ok]
    vi_e    = [it.get("evidence_vi", "") for it in items_ok]
    en_q    = [it["question"]    for it in items_ok]
    en_e    = [it.get("evidence", "") for it in items_ok]

    en_q_mat = np.stack([en_q_embs[i] for i in ids])

    # ── Question field ──────────────────────────────────────────────────────
    print(f"[{method}] Back-translating question field ({len(vi_q)} items) …")
    back_en_q = backtranslate(vi_q, bt_tokenizer, bt_model, device)

    print(f"[{method}] Encoding back-translated EN questions …")
    back_q_embs = e5_model.encode(
        ["query: " + t for t in back_en_q],
        batch_size=E5_BATCH,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    q_sims = (en_q_mat * back_q_embs).sum(axis=1)

    # ── Evidence field (skip empty strings) ────────────────────────────────
    evid_mask = [i for i, e in enumerate(vi_e) if e.strip()]
    print(f"[{method}] Evidence: {len(evid_mask)} non-empty items out of {len(vi_e)}")

    e_sims_full = np.full(len(ids), np.nan, dtype=float)
    if evid_mask:
        vi_e_valid  = [vi_e[i]  for i in evid_mask]
        en_e_valid  = [en_e[i]  for i in evid_mask]

        print(f"[{method}] Back-translating evidence field …")
        back_en_e = backtranslate(vi_e_valid, bt_tokenizer, bt_model, device)

        print(f"[{method}] Encoding original EN evidence …")
        orig_e_embs = e5_model.encode(
            ["query: " + t for t in en_e_valid],
            batch_size=E5_BATCH,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        print(f"[{method}] Encoding back-translated EN evidence …")
        back_e_embs = e5_model.encode(
            ["query: " + t for t in back_en_e],
            batch_size=E5_BATCH,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        e_sims_valid = (orig_e_embs * back_e_embs).sum(axis=1)
        for idx, sim in zip(evid_mask, e_sims_valid):
            e_sims_full[idx] = float(sim)

    # ── Combined (item-level mean of q + e) ────────────────────────────────
    comb_sims = np.where(np.isnan(e_sims_full), q_sims, (q_sims + e_sims_full) / 2.0)

    # Per-item results
    item_results = []
    for idx, id_ in enumerate(ids):
        item_results.append({
            "id":     id_,
            "bt_sim_q": float(q_sims[idx]),
            "bt_sim_e": None if np.isnan(e_sims_full[idx]) else float(e_sims_full[idx]),
            "bt_sim_comb": float(comb_sims[idx]),
        })

    e_valid_arr = e_sims_full[~np.isnan(e_sims_full)]
    return {
        "method":    method,
        "n":         len(item_results),
        # question
        "mean_q":    float(q_sims.mean()),
        "std_q":     float(q_sims.std()),
        # evidence (non-empty only)
        "n_e":       int(len(e_valid_arr)),
        "mean_e":    float(e_valid_arr.mean()) if len(e_valid_arr) else None,
        "std_e":     float(e_valid_arr.std())  if len(e_valid_arr) else None,
        # combined (item-level mean)
        "mean_comb": float(comb_sims.mean()),
        "std_comb":  float(comb_sims.std()),
        "items":     item_results,
    }


# ── Copy GPT rounds from backtrans_report ─────────────────────────────────────

def copy_gpt_rounds(results: dict) -> dict:
    """Copy R1 and R5 bt_sim stats from Phase 3 backtrans_report.json.

    BIRD backtrans_report uses integer string keys ('1', '5', ...) and
    separate fields for question / evidence / combined.
    """
    if not BACKTRANS_REPORT.exists():
        print(f"[warn] {BACKTRANS_REPORT} not found — skipping GPT round copy.")
        return results

    with open(BACKTRANS_REPORT) as f:
        bt = json.load(f)

    round_map = {"r1": "1", "r5": "5"}
    for key, rk in round_map.items():
        if key not in results and rk in bt:
            r = bt[rk]
            results[key] = {
                "method":    key,
                "n":         r.get("n", 1534),
                "mean_q":    r.get("bt_e5_sim_question", {}).get("mean"),
                "std_q":     r.get("bt_e5_sim_question", {}).get("std"),
                "mean_e":    r.get("bt_e5_sim_evidence", {}).get("mean"),
                "std_e":     r.get("bt_e5_sim_evidence", {}).get("std"),
                "mean_comb": r.get("bt_e5_sim_combined", {}).get("mean"),
                "std_comb":  r.get("bt_e5_sim_combined", {}).get("std"),
                "source":    "backtrans_report.json",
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

    print("[load] Loading EN question embeddings cache …")
    en_q_embs = load_en_q_embeddings(EN_EMB_CACHE)
    print(f"       {len(en_q_embs)} EN items loaded.")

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
        result = compute_btsim(method, translations, en_q_embs,
                                bt_tokenizer, bt_model, e5_model, device)
        results[method] = result
        print(f"       mean bt_sim Q={result['mean_q']:.4f}±{result['std_q']:.4f}"
              f"  E={result.get('mean_e', 'N/A')}  Comb={result['mean_comb']:.4f}")

        # Save incrementally (without items for compactness)
        _save(results, with_items=False)

    _save(results, with_items=True)
    _summarize(results)


def _save(results: dict, with_items: bool = False) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    to_save = {}
    for k, v in results.items():
        to_save[k] = {kk: vv for kk, vv in v.items() if with_items or kk != "items"}
    with open(OUT_PATH, "w") as f:
        json.dump(to_save, f, indent=2, ensure_ascii=False)
    print(f"[save] → {OUT_PATH}")


def _summarize(results: dict) -> None:
    print("\n── bt_sim summary (real back-translation fidelity) ─────────────")
    order = ["madlad", "r1", "r5", "oss"]
    for m in order + [k for k in results if k not in order]:
        r = results.get(m)
        if not r:
            continue
        mean_q = r.get("mean_q")
        mean_e = r.get("mean_e")
        mean_c = r.get("mean_comb")
        src = f"  ({r.get('source', 'computed')})"
        q_str = f"{mean_q:.4f}" if mean_q is not None else "N/A"
        e_str = f"{mean_e:.4f}" if mean_e is not None else "N/A"
        c_str = f"{mean_c:.4f}" if mean_c is not None else "N/A"
        print(f"  {m:<10} n={r['n']:4d}  Q={q_str}  E={e_str}  Comb={c_str}{src}")


if __name__ == "__main__":
    main()
