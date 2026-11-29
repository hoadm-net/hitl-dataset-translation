"""
MADLAD Baseline: Translation Quality Evaluation (bt_sim + LLR)

Compares MADLAD-400-3B-MT translations against GPT R5 (Phase 3 gold baseline)
and OSS Hybrid (Phase 5, our pipeline) on the same dev items.

Metrics:
  1. bt_sim — multilingual-e5-large cross-lingual cosine similarity
  2. LLR    — Lexical Localization Rate (naturalness, higher = more localized)
  3. Wilcoxon signed-rank test (MADLAD vs GPT R5)
  4. TOST equivalence test, ε=0.01 for bt_sim

For BIRD: evaluates both question and evidence fields separately.

Output:
  data/spider/baselines/quality_eval.json
  data/bird/baselines/quality_eval.json

Usage:
  python scripts/baselines/02_quality_eval.py --dataset spider
  python scripts/baselines/02_quality_eval.py --dataset bird
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.similarity import compute_similarities_batch  # noqa: E402

# ── LLR helpers (shared with phase5 quality_check scripts) ────────────────────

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


def compute_llr_scores(en_texts: list[str], vi_texts: list[str]) -> list[float]:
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


# ── Stats helpers ──────────────────────────────────────────────────────────────

def _metric_stats(vals: np.ndarray) -> dict:
    if len(vals) == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "min": None, "max": None}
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
    a2, b2 = [p[0] for p in pairs], [p[1] for p in pairs]
    diffs = [x - y for x, y in zip(a2, b2)]
    if all(d == 0 for d in diffs):
        return {"n": len(pairs), "p": 1.0, "significant_at_05": False}
    _, p = stats.wilcoxon(a2, b2)
    return {"n": len(pairs), "p": float(p), "significant_at_05": bool(p < 0.05)}


def _tost(a: np.ndarray, b: np.ndarray, eps: float = 0.01) -> dict:
    diff = a - b
    n = len(diff)
    if n < 2:
        return {"p_tost": None, "equivalent_at_05": False, "epsilon": eps}
    mean_d, se = diff.mean(), diff.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return {"p_tost": 0.0, "equivalent_at_05": True, "epsilon": eps}
    t_lo = (mean_d + eps) / se
    t_hi = (mean_d - eps) / se
    p = max(float(stats.t.sf(t_lo, df=n - 1)), float(stats.t.cdf(t_hi, df=n - 1)))
    return {"p_tost": float(p), "equivalent_at_05": bool(p < 0.05), "epsilon": eps}


def _llr_stats(valid: np.ndarray) -> dict:
    return {
        "n_valid": int(len(valid)),
        "mean":    float(valid.mean()) if len(valid) else None,
        "median":  float(np.median(valid)) if len(valid) else None,
    }


# ── Paths ──────────────────────────────────────────────────────────────────────

def _get_paths(dataset: str) -> dict[str, Path]:
    if dataset == "spider":
        return {
            "madlad":  ROOT / "data/spider/baselines/madlad_dev.json",
            "oss":     ROOT / "data/spider/oss/oss_dev.json",
            "gpt_r5":  ROOT / "data/spider/gpt/dev_rounds/round_5/translations.json",
            "out":     ROOT / "data/spider/baselines/quality_eval.json",
        }
    else:
        return {
            "madlad":  ROOT / "data/bird/baselines/madlad_dev.json",
            "oss":     ROOT / "data/bird/oss/oss_dev.json",
            "gpt_r5":  ROOT / "data/bird/gpt/dev_rounds/round_5/translations.json",
            "out":     ROOT / "data/bird/baselines/quality_eval.json",
        }


# ── Evaluation per run ─────────────────────────────────────────────────────────

def _eval_question_field(
    label: str,
    en_texts: list[str],
    vi_texts: list[str],
) -> tuple[np.ndarray, list[float]]:
    print(f"  [bt_sim] {label} …")
    sims = np.array(compute_similarities_batch(en_texts, vi_texts))
    print(f"  [llr]    {label} …")
    llr_raw = compute_llr_scores(en_texts, vi_texts)
    return sims, llr_raw


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["spider", "bird"], required=True)
    args = parser.parse_args()

    paths = _get_paths(args.dataset)

    print(f"[load] Loading data for {args.dataset} …")
    madlad = json.loads(paths["madlad"].read_text())
    oss    = json.loads(paths["oss"].read_text())
    gpt_r5 = json.loads(paths["gpt_r5"].read_text())

    # Align by id for MADLAD/OSS (same scheme); GPT files may use a different id
    # scheme (BIRD GPT rounds are 0-indexed) → re-key GPT by EN question text.
    oss_map   = {x["id"]: x for x in oss}
    _gpt_by_q = {(x["question"].strip(), (x.get("evidence") or "").strip()): x for x in gpt_r5}
    gpt_map   = {}
    for i, o in oss_map.items():
        g = _gpt_by_q.get((o["question"].strip(), (o.get("evidence") or "").strip()))
        if g is not None:
            gpt_map[i] = g
    common_ids = [x["id"] for x in madlad if x["id"] in gpt_map and x["id"] in oss_map
                  and x["question"].strip() == oss_map[x["id"]]["question"].strip()]
    print(f"[data] Aligned (question-checked): {len(common_ids)} / {len(madlad)}")

    en_q    = [oss_map[i]["question"]    for i in common_ids]
    mad_q   = [next(x for x in madlad if x["id"] == i)["question_vi"] for i in common_ids]
    oss_q   = [oss_map[i]["question_vi"] for i in common_ids]
    gpt_q   = [gpt_map[i]["question_vi"] for i in common_ids]

    # Build indexed maps for MADLAD
    madlad_map = {x["id"]: x for x in madlad}

    print("\n── Question field ────────────────────────────────────────────────────")
    mad_sims,  mad_llr  = _eval_question_field("MADLAD", en_q, mad_q)
    gpt_sims,  gpt_llr  = _eval_question_field("GPT-R5", en_q, gpt_q)
    oss_sims,  oss_llr  = _eval_question_field("OSS-Hybrid", en_q, oss_q)

    mad_llr_valid = np.array([s for s in mad_llr if not math.isnan(s)])
    gpt_llr_valid = np.array([s for s in gpt_llr if not math.isnan(s)])
    oss_llr_valid = np.array([s for s in oss_llr if not math.isnan(s)])

    report: dict = {
        "dataset":  args.dataset,
        "n_pairs":  len(common_ids),
        "question": {
            "bt_sim": {
                "madlad":        _metric_stats(mad_sims),
                "gpt_r5":        _metric_stats(gpt_sims),
                "oss_hybrid":    _metric_stats(oss_sims),
                "gap_mad_minus_gpt": float(mad_sims.mean() - gpt_sims.mean()),
                "gap_mad_minus_oss": float(mad_sims.mean() - oss_sims.mean()),
                "wilcoxon_mad_vs_gpt": _wilcoxon(mad_sims.tolist(), gpt_sims.tolist()),
                "tost_mad_vs_gpt_eps0.01": _tost(mad_sims, gpt_sims),
            },
            "llr": {
                "madlad":        _llr_stats(mad_llr_valid),
                "gpt_r5":        _llr_stats(gpt_llr_valid),
                "oss_hybrid":    _llr_stats(oss_llr_valid),
                "gap_mad_minus_gpt": (
                    float(mad_llr_valid.mean() - gpt_llr_valid.mean())
                    if len(mad_llr_valid) and len(gpt_llr_valid) else None
                ),
                "gap_mad_minus_oss": (
                    float(mad_llr_valid.mean() - oss_llr_valid.mean())
                    if len(mad_llr_valid) and len(oss_llr_valid) else None
                ),
                "wilcoxon_mad_vs_gpt": _wilcoxon(mad_llr, gpt_llr),
            },
        },
    }

    # ── BIRD: evidence field ───────────────────────────────────────────────────
    if args.dataset == "bird":
        ev_triples = [
            (i, oss_map[i].get("evidence", "") or "")
            for i in common_ids
        ]
        ev_ids    = [i for i, ev in ev_triples if ev.strip()]
        ev_en     = [oss_map[i].get("evidence", "") for i in ev_ids]
        ev_mad    = [madlad_map[i].get("evidence_vi", "") for i in ev_ids]
        ev_gpt    = [gpt_map[i].get("evidence_vi", "")   for i in ev_ids]
        ev_oss    = [oss_map[i].get("evidence_vi", "")   for i in ev_ids]

        if ev_ids:
            print(f"\n── Evidence field ({len(ev_ids)} non-empty) ──────────────────────────────")
            ev_mad_sims = np.array(compute_similarities_batch(ev_en, ev_mad))
            ev_gpt_sims = np.array(compute_similarities_batch(ev_en, ev_gpt))
            ev_oss_sims = np.array(compute_similarities_batch(ev_en, ev_oss))

            report["evidence"] = {
                "n_pairs": len(ev_ids),
                "bt_sim": {
                    "madlad":        _metric_stats(ev_mad_sims),
                    "gpt_r5":        _metric_stats(ev_gpt_sims),
                    "oss_hybrid":    _metric_stats(ev_oss_sims),
                    "gap_mad_minus_gpt": float(ev_mad_sims.mean() - ev_gpt_sims.mean()),
                    "gap_mad_minus_oss": float(ev_mad_sims.mean() - ev_oss_sims.mean()),
                    "wilcoxon_mad_vs_gpt": _wilcoxon(ev_mad_sims.tolist(), ev_gpt_sims.tolist()),
                    "tost_mad_vs_gpt_eps0.01": _tost(ev_mad_sims, ev_gpt_sims),
                },
            }

    # ── Write report ──────────────────────────────────────────────────────────
    paths["out"].parent.mkdir(parents=True, exist_ok=True)
    paths["out"].write_text(json.dumps(report, ensure_ascii=False, indent=2))

    # ── Summary print ─────────────────────────────────────────────────────────
    q   = report["question"]
    bt  = q["bt_sim"]
    llr = q["llr"]

    tost_bt = bt["tost_mad_vs_gpt_eps0.01"]
    eq_str  = "EQUIVALENT ✓" if tost_bt["equivalent_at_05"] else "NOT equivalent"

    mad_llr_str = f"{llr['madlad']['mean']:.4f}"  if llr["madlad"]["mean"]    is not None else "n/a"
    gpt_llr_str = f"{llr['gpt_r5']['mean']:.4f}"  if llr["gpt_r5"]["mean"]    is not None else "n/a"
    oss_llr_str = f"{llr['oss_hybrid']['mean']:.4f}" if llr["oss_hybrid"]["mean"] is not None else "n/a"

    print(f"""
═══ MADLAD Quality Eval — {args.dataset.upper()} (n={len(common_ids)}) ═══

  ── bt_sim (question) ──────────────────────────
  MADLAD   : {bt['madlad']['mean']:.4f}
  GPT R5   : {bt['gpt_r5']['mean']:.4f}   (Δ = {bt['gap_mad_minus_gpt']:+.4f})
  OSS Hyb  : {bt['oss_hybrid']['mean']:.4f}   (Δ = {bt['gap_mad_minus_oss']:+.4f})
  TOST ε=0.01: p={tost_bt['p_tost']:.4f} → {eq_str}

  ── LLR (question, higher = more natural VI) ──
  MADLAD   : {mad_llr_str}
  GPT R5   : {gpt_llr_str}   (Δ = {llr['gap_mad_minus_gpt']:+.4f} vs GPT)
  OSS Hyb  : {oss_llr_str}   (Δ = {llr['gap_mad_minus_oss']:+.4f} vs OSS)
""")

    if args.dataset == "bird" and "evidence" in report:
        ev_bt = report["evidence"]["bt_sim"]
        print(f"  ── bt_sim (evidence, n={report['evidence']['n_pairs']}) ────────────────")
        print(f"  MADLAD   : {ev_bt['madlad']['mean']:.4f}")
        print(f"  GPT R5   : {ev_bt['gpt_r5']['mean']:.4f}   (Δ = {ev_bt['gap_mad_minus_gpt']:+.4f})")
        print(f"  OSS Hyb  : {ev_bt['oss_hybrid']['mean']:.4f}   (Δ = {ev_bt['gap_mad_minus_oss']:+.4f})")
        print()

    print(f"  Report → {paths['out']}")


if __name__ == "__main__":
    main()
