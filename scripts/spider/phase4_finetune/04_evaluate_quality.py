"""
Phase 4 — Spider: Quality Evaluation on Held-Out Gold

Evaluates OSS translations against human gold (L5_vi \ L3_vi, 866 items)
using bt_sim and LLR (Lexical Localization Rate).

Metrics:
  - mean_bt_sim (OSS vs human gold) + TOST equivalence (ε=0.01)
  - mean_LLR    (OSS vs human gold) + Wilcoxon signed-rank test
  - Cohen's d effect size (bt_sim)

LLR = 1 - retained/total, where:
  - total    = localizable English terms in the EN question
  - retained = those terms still present as English tokens in the VI translation
  Higher LLR → better localization (fewer EN words leaked into VI)

Output: data/spider/oss/quality_report.json

Usage:
  python scripts/spider/phase4_finetune/04_evaluate_quality.py
  python scripts/spider/phase4_finetune/04_evaluate_quality.py --epsilon 0.02
"""

import argparse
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

# ── Paths ──────────────────────────────────────────────────────────────────────
L5_PATH      = ROOT / "data/spider/manual/L5_greedy_vi.json"
L3_PATH      = ROOT / "data/spider/manual/L3_greedy_vi.json"
OSS_TRAIN    = ROOT / "data/spider/oss/oss_train_remaining.json"
REPORT_OUT   = ROOT / "data/spider/oss/quality_report.json"

DEFAULT_EPS  = 0.01   # TOST equivalence margin (1 pp)


# ── LLR helpers (ported from phase3_gpt/04_lexical_localization.py) ─────────────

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
    "teacher": "giáo viên", "teachers": "giáo viên",
}

SKIP_IF_QUOTED = {"state", "title", "date"}
SQL_NOISE = re.compile(
    r'\b(SELECT|FROM|WHERE|JOIN|GROUP|HAVING|ORDER|LIMIT|AND|OR|NOT|IN|AS)\b',
    re.IGNORECASE,
)
DIRTY_TOKENS = frozenset(["Bảng:", "Table:", "SQL:", "CSDL:", "Database:"])


def _tokens(text: str) -> set[str]:
    clean = SQL_NOISE.sub(" ", text)
    return set(re.findall(r'\b([a-z]{3,})\b', clean.lower()))


def _is_dirty(text: str) -> bool:
    return any(tok in text for tok in DIRTY_TOKENS)


def _localizable_in_en(en_question: str) -> set[str]:
    en_tok = _tokens(en_question)
    result = set()
    for term in LOCALIZABLE:
        if term not in en_tok:
            continue
        if term in SKIP_IF_QUOTED:
            stripped = re.sub(r"'[^']*'|\"[^\"]*\"", " ", en_question)
            if term not in _tokens(stripped):
                continue
        result.add(term)
    return result


def _compute_llr(retained: int, total: int) -> float:
    """LLR = 1 - retained/total. NaN if total == 0."""
    if total == 0:
        return float("nan")
    return 1.0 - retained / total


def compute_llr_scores(en_texts: list, vi_texts: list) -> list[float]:
    """Compute per-item LLR for a list of (EN, VI) pairs."""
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
        scores.append(_compute_llr(len(retained), len(en_terms)))
    return scores


def llr_stats(scores: list[float]) -> dict:
    valid = [s for s in scores if not math.isnan(s)]
    if not valid:
        return {"n_valid": 0, "mean": None, "median": None}
    arr = np.array(valid)
    return {
        "n_valid": len(valid),
        "mean":   float(arr.mean()),
        "median": float(np.median(arr)),
        "std":    float(arr.std()),
    }


# ── Stats helpers ──────────────────────────────────────────────────────────────

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Paired Cohen's d (difference scores)."""
    diff = a - b
    return float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0


def tost(a: np.ndarray, b: np.ndarray, eps: float) -> dict:
    """
    Two One-Sided t-Tests for equivalence.
    H0: |mean(a) - mean(b)| >= eps
    Reject H0 (conclude equivalence) when both p-values < alpha=0.05.
    """
    diff = a - b
    n = len(diff)
    mean_d = diff.mean()
    se = diff.std(ddof=1) / np.sqrt(n)

    # Lower bound: diff > -eps
    t_lower = (mean_d + eps) / se
    p_lower = float(stats.t.sf(t_lower, df=n - 1))   # one-tailed upper

    # Upper bound: diff < +eps
    t_upper = (mean_d - eps) / se
    p_upper = float(stats.t.cdf(t_upper, df=n - 1))  # one-tailed lower

    p_tost = max(p_lower, p_upper)
    return {
        "t_lower": float(t_lower),
        "p_lower": float(p_lower),
        "t_upper": float(t_upper),
        "p_upper": float(p_upper),
        "p_tost":  p_tost,
        "equivalent_at_05": bool(p_tost < 0.05),
        "epsilon": eps,
    }


def paired_ttest(a: np.ndarray, b: np.ndarray) -> dict:
    t, p = stats.ttest_rel(a, b)
    return {"t": float(t), "p": float(p), "significant_at_05": bool(p < 0.05)}


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epsilon", type=float, default=DEFAULT_EPS,
                        help="TOST equivalence margin (default: 0.01 = 1pp)")
    args = parser.parse_args()

    # ── Load data ───────────────────────────────────────────────────────────
    print("[load] Loading data …")
    l5_items = json.loads(L5_PATH.read_text())
    l3_ids   = {x["id"] for x in json.loads(L3_PATH.read_text())}
    oss_map  = {x["id"]: x for x in json.loads(OSS_TRAIN.read_text())}

    # Held-out gold: L5 \ L3
    gold_items = [x for x in l5_items if x["id"] not in l3_ids]
    print(f"[data] Gold held-out (L5 \\ L3):  {len(gold_items)}")

    # Match with OSS translations
    matched = []
    missing = 0
    for g in gold_items:
        if g["id"] in oss_map:
            matched.append((g, oss_map[g["id"]]))
        else:
            missing += 1
    print(f"[data] Matched to OSS:            {len(matched)}  (missing: {missing})")

    if not matched:
        print("[error] No matched items — cannot evaluate.")
        sys.exit(1)

    en_texts   = [g["question"]    for g, _ in matched]
    gold_vi    = [g["question_vi"] for g, _ in matched]
    oss_vi     = [o["question_vi"] for _, o in matched]

    # ── Compute bt_sim ──────────────────────────────────────────────────────
    print("[sim] Computing bt_sim for gold translations …")
    gold_sims = np.array(compute_similarities_batch(en_texts, gold_vi))

    print("[sim] Computing bt_sim for OSS translations …")
    oss_sims  = np.array(compute_similarities_batch(en_texts, oss_vi))

    # ── Compute LLR ─────────────────────────────────────────────────────────
    print("[llr] Computing LLR for gold translations …")
    gold_llr_raw = compute_llr_scores(en_texts, gold_vi)
    print("[llr] Computing LLR for OSS translations …")
    oss_llr_raw  = compute_llr_scores(en_texts, oss_vi)

    gold_llr_st = llr_stats(gold_llr_raw)
    oss_llr_st  = llr_stats(oss_llr_raw)

    # Wilcoxon on valid pairs only
    llr_pairs = [(g, o) for g, o in zip(gold_llr_raw, oss_llr_raw)
                 if not math.isnan(g) and not math.isnan(o)]
    if llr_pairs and len(llr_pairs) >= 10:
        g_vals = [p[0] for p in llr_pairs]
        o_vals = [p[1] for p in llr_pairs]
        diffs  = [o - g for g, o in llr_pairs]
        if all(d == 0 for d in diffs):
            llr_wilcoxon = {"n": len(llr_pairs), "p": 1.0, "significant_at_05": False}
        else:
            _, wp = stats.wilcoxon(o_vals, g_vals)
            llr_wilcoxon = {
                "n": len(llr_pairs),
                "p": float(wp),
                "significant_at_05": bool(wp < 0.05),
            }
    else:
        llr_wilcoxon = {"n": len(llr_pairs), "p": None, "significant_at_05": False}

    llr_gap = (
        (oss_llr_st["mean"] - gold_llr_st["mean"])
        if oss_llr_st["mean"] is not None and gold_llr_st["mean"] is not None
        else None
    )

    # ── bt_sim Stats ─────────────────────────────────────────────────────────
    gold_mean = float(gold_sims.mean())
    oss_mean  = float(oss_sims.mean())
    gap       = oss_mean - gold_mean

    tt   = paired_ttest(oss_sims, gold_sims)
    tost_result = tost(oss_sims, gold_sims, eps=args.epsilon)
    d    = cohens_d(oss_sims, gold_sims)

    report = {
        "n_items": len(matched),
        "bt_sim": {
            "gold": {
                "mean": gold_mean,
                "std":  float(gold_sims.std()),
                "min":  float(gold_sims.min()),
                "max":  float(gold_sims.max()),
            },
            "oss": {
                "mean": oss_mean,
                "std":  float(oss_sims.std()),
                "min":  float(oss_sims.min()),
                "max":  float(oss_sims.max()),
            },
            "gap_oss_minus_gold": gap,
            "paired_ttest":  tt,
            "tost":          tost_result,
            "cohens_d":      d,
        },
        "llr": {
            "gold": gold_llr_st,
            "oss":  oss_llr_st,
            "gap_oss_minus_gold": llr_gap,
            "wilcoxon": llr_wilcoxon,
        },
        "verdict": (
            "EQUIVALENT"
            if tost_result["equivalent_at_05"]
            else ("OSS_BETTER" if gap > 0 else "OSS_WORSE")
        ),
    }

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    # ── Print summary ────────────────────────────────────────────────────────
    llr_g = gold_llr_st['mean']
    llr_o = oss_llr_st['mean']
    llr_g_str = f"{llr_g:.4f} (n={gold_llr_st['n_valid']})" if llr_g is not None else "n/a"
    llr_o_str = f"{llr_o:.4f} (n={oss_llr_st['n_valid']})" if llr_o is not None else "n/a"
    llr_gap_str = f"{llr_gap:+.4f}" if llr_gap is not None else "n/a"
    llr_w = llr_wilcoxon
    llr_w_str = (
        f"p={llr_w['p']:.4f}  {'*' if llr_w['significant_at_05'] else 'n.s.'}"
        if llr_w['p'] is not None else "n/a"
    )
    print(f"""
─── Phase 4 Quality Report (held-out gold, n={len(matched)}) ───

  bt_sim (multilingual-e5-large)
    Human gold  : {gold_mean:.4f}
    OSS         : {oss_mean:.4f}
    Gap         : {gap:+.4f}
    Paired t    : t={tt['t']:.3f}, p={tt['p']:.4f}  {'*' if tt['significant_at_05'] else 'n.s.'}
    Cohen's d   : {d:.3f}
    TOST ε={args.epsilon}  : p={tost_result['p_tost']:.4f}  → {'EQUIVALENT ✓' if tost_result['equivalent_at_05'] else 'NOT equivalent'}

  LLR (Lexical Localization Rate)
    Human gold  : {llr_g_str}
    OSS         : {llr_o_str}
    Gap         : {llr_gap_str}
    Wilcoxon    : {llr_w_str}

  Verdict : {report['verdict']}
  Report  : {REPORT_OUT}
""")


if __name__ == "__main__":
    main()
