"""
Phase 5a — BIRD: Full Dev Translation Quality Check

Compare OSS-translated dev (oss_dev.json, 1,534 items) against
Phase 3 GPT R5 baseline on the same items.

Dual-field evaluation (question + evidence):
  1. bt_sim_question — back-translation fidelity: VI → Helsinki-NLP/opus-mt-vi-en → EN_back,
                       then multilingual-e5-large cosine similarity(EN_orig, EN_back).
                       Consistent with Phase 3 03_backtranslation.py methodology.
  2. bt_sim_evidence — same method, evidence field (non-empty items only)
  3. LLR             — Lexical Localization Rate (question field)

Output: data/bird/phase5/quality_check.json

Usage:
  python scripts/bird/phase5_evaluate/01_quality_check.py
  python scripts/bird/phase5_evaluate/01_quality_check.py --batch-size 64 --cpu
  python scripts/bird/phase5_evaluate/01_quality_check.py --force
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from tqdm import tqdm
from transformers import MarianMTModel, MarianTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.similarity import compute_similarities_batch  # noqa: E402

# ── Paths ─────────────────────────────────────────────────────────────────────
OSS_DEV_PATH = ROOT / "data/bird/oss/oss_dev.json"
GPT_R5_PATH  = ROOT / "data/bird/gpt/dev_rounds/round_5/translations.json"
OUT_DIR      = ROOT / "data/bird/phase5"
OUT_PATH     = OUT_DIR / "quality_check.json"
BT_CACHE_PATH = OUT_DIR / "quality_check_bt_cache.json"

VI_EN_MODEL        = "Helsinki-NLP/opus-mt-vi-en"
DEFAULT_BATCH_SIZE = 128


# ── Back-translation ──────────────────────────────────────────────────────────

def _load_backtrans_model(device: str) -> tuple:
    print(f"[bt] Loading {VI_EN_MODEL} on {device} …")
    tokenizer = MarianTokenizer.from_pretrained(VI_EN_MODEL)
    model     = MarianMTModel.from_pretrained(VI_EN_MODEL).to(device)
    model.eval()
    return tokenizer, model


def _batch_backtranslate(
    texts: list[str],
    tokenizer: MarianTokenizer,
    model: MarianMTModel,
    device: str,
    batch_size: int,
    desc: str = "back-translating",
) -> list[str]:
    results: list[str] = []
    for start in tqdm(range(0, len(texts), batch_size), desc=f"  {desc}", leave=False):
        batch  = texts[start : start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=128, num_beams=4)
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        results.extend(decoded)
    return results


def _backtranslate_field(
    vi_texts: list[str],
    tokenizer: MarianTokenizer,
    model: MarianMTModel,
    device: str,
    batch_size: int,
    desc: str,
) -> list[str]:
    """Back-translate a list of VI texts to EN; empty strings pass through."""
    non_empty_idx  = [i for i, t in enumerate(vi_texts) if t.strip()]
    non_empty_vi   = [vi_texts[i] for i in non_empty_idx]

    bt_partial = (
        _batch_backtranslate(non_empty_vi, tokenizer, model, device, batch_size, desc)
        if non_empty_vi else []
    )

    bt_all = [""] * len(vi_texts)
    for idx, bt in zip(non_empty_idx, bt_partial):
        bt_all[idx] = bt
    return bt_all


# ── bt_sim computation ────────────────────────────────────────────────────────

def _compute_bt_sims_question(
    en_orig: list[str],
    bt_texts: list[str],
) -> np.ndarray:
    """e5 similarity between EN original and back-translated EN."""
    return np.array(compute_similarities_batch(en_orig, bt_texts))


def _compute_bt_sims_evidence(
    en_orig: list[str],
    bt_texts: list[str],
) -> tuple[np.ndarray, list[int]]:
    """
    e5 similarity for evidence pairs where both EN original and BT result are non-empty.
    Returns (sims_array, valid_indices).
    """
    valid_idx = [
        i for i, (en, bt) in enumerate(zip(en_orig, bt_texts))
        if en.strip() and bt.strip()
    ]
    if not valid_idx:
        return np.array([]), valid_idx
    sims = compute_similarities_batch(
        [en_orig[i] for i in valid_idx],
        [bt_texts[i] for i in valid_idx],
    )
    return np.array(sims), valid_idx


# ── LLR helpers ───────────────────────────────────────────────────────────────

LOCALIZABLE: dict[str, str] = {
    "name": "tên", "names": "tên", "age": "tuổi", "gender": "giới tính",
    "sex": "giới tính", "salary": "lương", "weight": "cân nặng/trọng lượng",
    "height": "chiều cao", "birth": "sinh", "first": "tên đầu", "last": "họ",
    "country": "quốc gia", "countries": "quốc gia", "city": "thành phố",
    "cities": "thành phố", "state": "bang/tỉnh", "language": "ngôn ngữ",
    "languages": "ngôn ngữ", "year": "năm", "years": "năm", "date": "ngày",
    "dates": "ngày", "email": "email/thư điện tử", "address": "địa chỉ",
    "phone": "điện thoại", "department": "phòng ban", "position": "chức vụ",
    "title": "tiêu đề/chức danh", "budget": "ngân sách", "rank": "xếp hạng",
    "score": "điểm", "scores": "điểm", "singer": "ca sĩ", "singers": "ca sĩ",
    "student": "học sinh/sinh viên", "students": "học sinh/sinh viên",
    "teacher": "giáo viên", "teachers": "giáo viên", "school": "trường",
    "county": "quận/huyện", "district": "quận/huyện/khu vực",
    "population": "dân số", "income": "thu nhập", "rate": "tỷ lệ",
}
SKIP_IF_QUOTED = {"state", "title", "date"}
SQL_NOISE = re.compile(
    r'\b(SELECT|FROM|WHERE|JOIN|GROUP|HAVING|ORDER|LIMIT|AND|OR|NOT|IN|AS)\b',
    re.IGNORECASE,
)
DIRTY_TOKENS = frozenset(["Bảng:", "Table:", "SQL:", "CSDL:", "Database:"])


def _tokens(text: str) -> set[str]:
    return set(re.findall(r'\b([a-z]{3,})\b', SQL_NOISE.sub(" ", text).lower()))


def _is_dirty(text: str) -> bool:
    return any(tok in text for tok in DIRTY_TOKENS)


def _localizable_in_en(en_q: str) -> set[str]:
    en_tok = _tokens(en_q)
    result = set()
    for term in LOCALIZABLE:
        if term not in en_tok:
            continue
        if term in SKIP_IF_QUOTED:
            stripped = re.sub(r"'[^']*'|\"[^\"]*\"", " ", en_q)
            if term not in _tokens(stripped):
                continue
        result.add(term)
    return result


def compute_llr_scores(en_texts: list, vi_texts: list) -> list[float]:
    scores = []
    for en_q, vi_q in zip(en_texts, vi_texts):
        if _is_dirty(vi_q):
            scores.append(float("nan"))
            continue
        en_terms = _localizable_in_en(en_q)
        if not en_terms:
            scores.append(float("nan"))
            continue
        retained = en_terms & _tokens(vi_q)
        scores.append(1.0 - len(retained) / len(en_terms))
    return scores


# ── Stats helpers ─────────────────────────────────────────────────────────────

def _metric_stats(vals: np.ndarray) -> dict:
    return {
        "n":      int(len(vals)),
        "mean":   float(vals.mean()),
        "std":    float(vals.std()),
        "median": float(np.median(vals)),
        "min":    float(vals.min()),
        "max":    float(vals.max()),
    }


def _wilcoxon(a: list[float], b: list[float]) -> dict:
    pairs = [(x, y) for x, y in zip(a, b) if not math.isnan(x) and not math.isnan(y)]
    if len(pairs) < 10:
        return {"n": len(pairs), "p": None, "significant_at_05": False}
    a2 = [p[0] for p in pairs]
    b2 = [p[1] for p in pairs]
    diffs = [x - y for x, y in zip(a2, b2)]
    if all(d == 0 for d in diffs):
        return {"n": len(pairs), "p": 1.0, "significant_at_05": False}
    _, p = stats.wilcoxon(a2, b2)
    return {"n": len(pairs), "p": float(p), "significant_at_05": bool(p < 0.05)}


def _tost_paired(a: np.ndarray, b: np.ndarray, eps: float = 0.01) -> dict:
    diff   = a - b
    n      = len(diff)
    mean_d = diff.mean()
    se     = diff.std(ddof=1) / np.sqrt(n)
    t_lo   = (mean_d + eps) / se
    t_hi   = (mean_d - eps) / se
    p_lo   = float(stats.t.sf(t_lo, df=n - 1))
    p_hi   = float(stats.t.cdf(t_hi, df=n - 1))
    p      = max(p_lo, p_hi)
    return {"p_tost": float(p), "equivalent_at_05": bool(p < 0.05), "epsilon": eps}


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="BIRD Phase 5a: Translation quality check (OSS vs GPT R5)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for back-translation (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--cpu", action="store_true",
        help="Force CPU for back-translation (default: auto-detect GPU)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Ignore cached back-translations and recompute from scratch",
    )
    args = parser.parse_args()

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"

    # ── Load translations ────────────────────────────────────────────────────
    print("[load] Loading data …")
    oss_dev = json.loads(OSS_DEV_PATH.read_text(encoding="utf-8"))
    gpt_r5  = json.loads(GPT_R5_PATH.read_text(encoding="utf-8"))

    # NOTE: oss_dev item IDs are offset by 1 relative to gpt_r5 IDs (oss_dev starts
    # at bird-dev-00001 while gpt_r5 starts at bird-dev-00000 for the same question).
    # Match on English question text to guarantee correct alignment.
    gpt_map = {x["question"].strip(): x for x in gpt_r5}
    pairs   = [(o, gpt_map[o["question"].strip()]) for o in oss_dev
               if o["question"].strip() in gpt_map]
    print(f"[data] Aligned pairs: {len(pairs)} / {len(oss_dev)}")

    en_q_texts  = [p[0]["question"]              for p in pairs]
    oss_q_vi    = [p[0]["question_vi"]            for p in pairs]
    gpt_q_vi    = [p[1]["question_vi"]            for p in pairs]
    oss_ev_vi   = [p[0].get("evidence_vi", "") or "" for p in pairs]
    gpt_ev_vi   = [p[1].get("evidence_vi", "") or "" for p in pairs]
    en_ev_texts = [p[0].get("evidence",    "") or "" for p in pairs]

    # ── Back-translation (with cache) ────────────────────────────────────────
    cache: dict = {}
    if BT_CACHE_PATH.exists() and not args.force:
        cache = json.loads(BT_CACHE_PATH.read_text(encoding="utf-8"))
        print(f"[bt] Loaded back-translation cache ({len(cache)} keys) from {BT_CACHE_PATH}")

    need_bt = not all(k in cache for k in (
        "oss_q_bt", "gpt_q_bt", "oss_ev_bt", "gpt_ev_bt"
    ))

    if need_bt:
        tokenizer, bt_model = _load_backtrans_model(device)

        print("[bt] Back-translating OSS questions …")
        cache["oss_q_bt"]  = _backtranslate_field(oss_q_vi,  tokenizer, bt_model, device, args.batch_size, "OSS  q")
        print("[bt] Back-translating GPT R5 questions …")
        cache["gpt_q_bt"]  = _backtranslate_field(gpt_q_vi,  tokenizer, bt_model, device, args.batch_size, "GPT  q")
        print("[bt] Back-translating OSS evidence …")
        cache["oss_ev_bt"] = _backtranslate_field(oss_ev_vi, tokenizer, bt_model, device, args.batch_size, "OSS  e")
        print("[bt] Back-translating GPT R5 evidence …")
        cache["gpt_ev_bt"] = _backtranslate_field(gpt_ev_vi, tokenizer, bt_model, device, args.batch_size, "GPT  e")

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        BT_CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[bt] Cache saved → {BT_CACHE_PATH}")

        del bt_model  # free VRAM before loading e5

    oss_q_bt  = cache["oss_q_bt"]
    gpt_q_bt  = cache["gpt_q_bt"]
    oss_ev_bt = cache["oss_ev_bt"]
    gpt_ev_bt = cache["gpt_ev_bt"]

    # ── bt_sim: question ─────────────────────────────────────────────────────
    print("[sim] bt_sim question — OSS …")
    oss_q_sims = _compute_bt_sims_question(en_q_texts, oss_q_bt)
    print("[sim] bt_sim question — GPT R5 …")
    gpt_q_sims = _compute_bt_sims_question(en_q_texts, gpt_q_bt)

    # ── bt_sim: evidence (non-empty EN original only) ─────────────────────────
    print("[sim] bt_sim evidence — OSS …")
    oss_ev_sims, oss_ev_valid_idx = _compute_bt_sims_evidence(en_ev_texts, oss_ev_bt)
    print("[sim] bt_sim evidence — GPT R5 …")
    gpt_ev_sims, gpt_ev_valid_idx = _compute_bt_sims_evidence(en_ev_texts, gpt_ev_bt)

    # Use intersection of valid indices for paired evidence comparison
    ev_valid_set = set(oss_ev_valid_idx) & set(gpt_ev_valid_idx)
    ev_valid_list = sorted(ev_valid_set)

    oss_ev_sims_paired: np.ndarray | None = None
    gpt_ev_sims_paired: np.ndarray | None = None
    if ev_valid_list:
        oss_idx_map = {idx: pos for pos, idx in enumerate(oss_ev_valid_idx)}
        gpt_idx_map = {idx: pos for pos, idx in enumerate(gpt_ev_valid_idx)}
        oss_ev_sims_paired = np.array([oss_ev_sims[oss_idx_map[i]] for i in ev_valid_list])
        gpt_ev_sims_paired = np.array([gpt_ev_sims[gpt_idx_map[i]] for i in ev_valid_list])

    # ── LLR ──────────────────────────────────────────────────────────────────
    print("[llr] Computing LLR (question field) …")
    oss_llr_raw = compute_llr_scores(en_q_texts, oss_q_vi)
    gpt_llr_raw = compute_llr_scores(en_q_texts, gpt_q_vi)
    oss_llr_v   = np.array([s for s in oss_llr_raw if not math.isnan(s)])
    gpt_llr_v   = np.array([s for s in gpt_llr_raw if not math.isnan(s)])

    # ── Build report ──────────────────────────────────────────────────────────
    q_gap   = float(oss_q_sims.mean() - gpt_q_sims.mean())
    llr_gap = (
        float(oss_llr_v.mean() - gpt_llr_v.mean())
        if len(oss_llr_v) and len(gpt_llr_v) else None
    )

    ev_report: dict = {}
    if oss_ev_sims_paired is not None and len(oss_ev_sims_paired) > 0:
        ev_gap = float(oss_ev_sims_paired.mean() - gpt_ev_sims_paired.mean())
        ev_report = {
            "n":                  len(ev_valid_list),
            "oss":                _metric_stats(oss_ev_sims_paired),
            "gpt_r5":             _metric_stats(gpt_ev_sims_paired),
            "gap_oss_minus_gpt":  ev_gap,
            "tost_eps0.01":       _tost_paired(oss_ev_sims_paired, gpt_ev_sims_paired),
            "wilcoxon":           _wilcoxon(
                oss_ev_sims_paired.tolist(), gpt_ev_sims_paired.tolist()
            ),
        }

    report = {
        "n_pairs": len(pairs),
        "method":  "back-translation (Helsinki-NLP/opus-mt-vi-en) + multilingual-e5-large",
        "bt_sim_question": {
            "oss":               _metric_stats(oss_q_sims),
            "gpt_r5":            _metric_stats(gpt_q_sims),
            "gap_oss_minus_gpt": q_gap,
            "wilcoxon":          _wilcoxon(oss_q_sims.tolist(), gpt_q_sims.tolist()),
            "tost_eps0.01":      _tost_paired(oss_q_sims, gpt_q_sims),
        },
        "bt_sim_evidence": ev_report,
        "llr_question": {
            "oss":               {"n_valid": int(len(oss_llr_v)), "mean": float(oss_llr_v.mean()) if len(oss_llr_v) else None},
            "gpt_r5":            {"n_valid": int(len(gpt_llr_v)), "mean": float(gpt_llr_v.mean()) if len(gpt_llr_v) else None},
            "gap_oss_minus_gpt": llr_gap,
            "wilcoxon":          _wilcoxon(oss_llr_raw, gpt_llr_raw),
        },
        "phase3_gpt_r5_reference": {
            "ea":           0.3488,
            "seed_percent": 15,
            "note":         "from data/bird/gpt/eval/ea_summary.json round=r5",
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── Print summary ─────────────────────────────────────────────────────────
    tost_q  = report["bt_sim_question"]["tost_eps0.01"]
    equiv_q = "EQUIVALENT ✓" if tost_q["equivalent_at_05"] else "NOT equivalent"

    ev_line = ""
    if ev_report:
        tost_ev  = ev_report["tost_eps0.01"]
        equiv_ev = "EQUIVALENT ✓" if tost_ev["equivalent_at_05"] else "NOT equivalent"
        ev_line = (
            f"\n  bt_sim evidence  (n={ev_report['n']})\n"
            f"    OSS   : {oss_ev_sims_paired.mean():.4f} ± {oss_ev_sims_paired.std():.4f}\n"
            f"    GPT R5: {gpt_ev_sims_paired.mean():.4f} ± {gpt_ev_sims_paired.std():.4f}\n"
            f"    Gap   : {ev_report['gap_oss_minus_gpt']:+.4f}\n"
            f"    TOST ε=0.01: p={tost_ev['p_tost']:.4f} → {equiv_ev}"
        )

    oss_llr_str = f"{oss_llr_v.mean():.4f}" if len(oss_llr_v) else "n/a"
    gpt_llr_str = f"{gpt_llr_v.mean():.4f}" if len(gpt_llr_v) else "n/a"
    llr_gap_str = f"{llr_gap:+.4f}"         if llr_gap is not None else "n/a"

    print(f"""
─── Phase 5a Quality Check — BIRD (dev, n={len(pairs)}) ───
  Method: back-translation (opus-mt-vi-en) + e5-large

  bt_sim question  (primary, n={len(oss_q_sims)})
    OSS   : {oss_q_sims.mean():.4f} ± {oss_q_sims.std():.4f}
    GPT R5: {gpt_q_sims.mean():.4f} ± {gpt_q_sims.std():.4f}
    Gap   : {q_gap:+.4f}
    TOST ε=0.01: p={tost_q['p_tost']:.4f} → {equiv_q}
{ev_line}

  LLR question  (n_valid oss={len(oss_llr_v)}, gpt={len(gpt_llr_v)})
    OSS   : {oss_llr_str}
    GPT R5: {gpt_llr_str}
    Gap   : {llr_gap_str}

  Report → {OUT_PATH}
""")


if __name__ == "__main__":
    main()
