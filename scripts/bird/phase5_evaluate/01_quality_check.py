"""
Phase 5a — BIRD: Full Dev Translation Quality Check

Compare OSS-translated dev (oss_dev.json, 1,534 items) against
Phase 3 GPT R5 baseline on the same items.

Dual-field evaluation (question + evidence):
  1. bt_sim_question — multilingual-e5-large, primary metric
  2. bt_sim_evidence — supplementary (evidence field quality)
  3. LLR            — Lexical Localization Rate (question field)

Output: data/bird/phase5/quality_check.json

Usage:
  python scripts/bird/phase5_evaluate/01_quality_check.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.similarity import compute_similarities_batch  # noqa: E402

# ── Paths ───────────────────────────────────────────────────────────────────────
OSS_DEV_PATH = ROOT / "data/bird/oss/oss_dev.json"
GPT_R5_PATH  = ROOT / "data/bird/gpt/dev_rounds/round_5/translations.json"
OUT_DIR      = ROOT / "data/bird/phase5"
OUT_PATH     = OUT_DIR / "quality_check.json"

# ── LLR helpers ─────────────────────────────────────────────────────────────────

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


# ── Stats helpers ────────────────────────────────────────────────────────────────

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
    diff = a - b
    n    = len(diff)
    mean_d, se = diff.mean(), diff.std(ddof=1) / np.sqrt(n)
    t_lo = (mean_d + eps) / se
    t_hi = (mean_d - eps) / se
    p_lo = float(stats.t.sf(t_lo, df=n - 1))
    p_hi = float(stats.t.cdf(t_hi, df=n - 1))
    p    = max(p_lo, p_hi)
    return {"p_tost": float(p), "equivalent_at_05": bool(p < 0.05), "epsilon": eps}


# ── Main ─────────────────────────────────────────────────────────────────────────

def main():
    print("[load] Loading data …")
    oss_dev = json.loads(OSS_DEV_PATH.read_text())
    gpt_r5  = json.loads(GPT_R5_PATH.read_text())

    # Align by id
    gpt_map = {x["id"]: x for x in gpt_r5}
    pairs   = [(o, gpt_map[o["id"]]) for o in oss_dev if o["id"] in gpt_map]
    print(f"[data] Aligned pairs: {len(pairs)} / {len(oss_dev)}")

    en_q_texts  = [p[0]["question"]    for p in pairs]
    oss_q_vi    = [p[0]["question_vi"] for p in pairs]
    gpt_q_vi    = [p[1]["question_vi"] for p in pairs]
    oss_ev_vi   = [p[0].get("evidence_vi", "") or "" for p in pairs]
    gpt_ev_vi   = [p[1].get("evidence_vi", "") or "" for p in pairs]
    en_ev_texts = [p[0].get("evidence",    "") or "" for p in pairs]

    # ── bt_sim question ────────────────────────────────────────────────────────
    print("[sim] bt_sim question — OSS …")
    oss_q_sims = np.array(compute_similarities_batch(en_q_texts, oss_q_vi))
    print("[sim] bt_sim question — GPT R5 …")
    gpt_q_sims = np.array(compute_similarities_batch(en_q_texts, gpt_q_vi))

    # ── bt_sim evidence (non-empty only) ──────────────────────────────────────
    ev_mask   = [i for i, ev in enumerate(en_ev_texts) if ev.strip()]
    en_ev_sub = [en_ev_texts[i] for i in ev_mask]
    oss_ev_sub = [oss_ev_vi[i]  for i in ev_mask]
    gpt_ev_sub = [gpt_ev_vi[i]  for i in ev_mask]

    oss_ev_sims = gpt_ev_sims = None
    if en_ev_sub:
        print(f"[sim] bt_sim evidence (n={len(en_ev_sub)}) — OSS …")
        oss_ev_sims = np.array(compute_similarities_batch(en_ev_sub, oss_ev_sub))
        print(f"[sim] bt_sim evidence (n={len(en_ev_sub)}) — GPT R5 …")
        gpt_ev_sims = np.array(compute_similarities_batch(en_ev_sub, gpt_ev_sub))

    # ── LLR ───────────────────────────────────────────────────────────────────
    print("[llr] Computing LLR (question field) …")
    oss_llr_raw = compute_llr_scores(en_q_texts, oss_q_vi)
    gpt_llr_raw = compute_llr_scores(en_q_texts, gpt_q_vi)
    oss_llr_v   = np.array([s for s in oss_llr_raw if not math.isnan(s)])
    gpt_llr_v   = np.array([s for s in gpt_llr_raw if not math.isnan(s)])

    # ── Build report ──────────────────────────────────────────────────────────
    q_gap  = float(oss_q_sims.mean() - gpt_q_sims.mean())
    llr_gap = float(oss_llr_v.mean() - gpt_llr_v.mean()) if len(oss_llr_v) and len(gpt_llr_v) else None

    ev_report = {}
    if oss_ev_sims is not None:
        ev_gap = float(oss_ev_sims.mean() - gpt_ev_sims.mean())
        ev_report = {
            "n":              len(en_ev_sub),
            "oss":            _metric_stats(oss_ev_sims),
            "gpt_r5":         _metric_stats(gpt_ev_sims),
            "gap_oss_minus_gpt": ev_gap,
            "tost_eps0.01":   _tost_paired(oss_ev_sims, gpt_ev_sims),
        }

    report = {
        "n_pairs": len(pairs),
        "bt_sim_question": {
            "oss":               _metric_stats(oss_q_sims),
            "gpt_r5":            _metric_stats(gpt_q_sims),
            "gap_oss_minus_gpt": q_gap,
            "wilcoxon":          _wilcoxon(oss_q_sims.tolist(), gpt_q_sims.tolist()),
            "tost_eps0.01":      _tost_paired(oss_q_sims, gpt_q_sims),
        },
        "bt_sim_evidence":   ev_report,
        "llr_question": {
            "oss":    {"n_valid": int(len(oss_llr_v)), "mean": float(oss_llr_v.mean()) if len(oss_llr_v) else None},
            "gpt_r5": {"n_valid": int(len(gpt_llr_v)), "mean": float(gpt_llr_v.mean()) if len(gpt_llr_v) else None},
            "gap_oss_minus_gpt": llr_gap,
            "wilcoxon": _wilcoxon(oss_llr_raw, gpt_llr_raw),
        },
        "phase3_gpt_r5_reference": {
            "ea":          0.3488,
            "seed_percent": 15,
            "note": "from data/bird/gpt/eval/ea_summary.json round=r5",
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    tost_q   = report["bt_sim_question"]["tost_eps0.01"]
    equiv_q  = "EQUIVALENT ✓" if tost_q["equivalent_at_05"] else "NOT equivalent"
    ev_line  = ""
    if ev_report:
        tost_ev = ev_report["tost_eps0.01"]
        equiv_ev = "EQUIVALENT ✓" if tost_ev["equivalent_at_05"] else "NOT equivalent"
        ev_line = (
            f"\n  bt_sim evidence (n={ev_report['n']})\n"
            f"    OSS   : {oss_ev_sims.mean():.4f}\n"
            f"    GPT R5: {gpt_ev_sims.mean():.4f}\n"
            f"    Gap   : {ev_report['gap_oss_minus_gpt']:+.4f}\n"
            f"    TOST ε=0.01: p={tost_ev['p_tost']:.4f} → {equiv_ev}"
        )
    oss_llr_str = f"{oss_llr_v.mean():.4f}" if len(oss_llr_v) else "n/a"
    gpt_llr_str = f"{gpt_llr_v.mean():.4f}" if len(gpt_llr_v) else "n/a"
    llr_gap_str = f"{llr_gap:+.4f}" if llr_gap is not None else "n/a"

    print(f"""
─── Phase 5a Quality Check — BIRD (dev, n={len(pairs)}) ───

  bt_sim question (primary)
    OSS   : {oss_q_sims.mean():.4f}
    GPT R5: {gpt_q_sims.mean():.4f}
    Gap   : {q_gap:+.4f}
    TOST ε=0.01: p={tost_q['p_tost']:.4f} → {equiv_q}
{ev_line}

  LLR question (n_valid oss={len(oss_llr_v)}, gpt={len(gpt_llr_v)})
    OSS   : {oss_llr_str}
    GPT R5: {gpt_llr_str}
    Gap   : {llr_gap_str}

  Report → {OUT_PATH}
""")


if __name__ == "__main__":
    main()
