"""
Phase 4 — BIRD: Quality Evaluation on Held-Out Gold (dual-field)

Evaluates OSS translations against human gold (L5_vi \ L3_greedy_vi) using
bt_sim and LLR on both question and evidence fields.

Held-out gold: L5_vi items whose IDs are NOT in L3_greedy_vi (≈ 942 items).
OSS source: oss_train_remaining.json (contains both question_vi and evidence_vi).

Metrics:
  - bt_sim_question  : back-translation similarity on question field (primary)
  - bt_sim_evidence  : back-translation similarity on evidence field
  - bt_sim_combined  : mean(bt_sim_question, bt_sim_evidence) per item
  - LLR_question     : lexical localization rate on question field
  TOST ε=0.01 on bt_sim_question (mirrors Spider RQ3 equivalence criterion).

Output: data/bird/oss/quality_report.json

Usage:
  python scripts/bird/phase4_finetune/03_evaluate.py
  python scripts/bird/phase4_finetune/03_evaluate.py --epsilon 0.02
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
L5_PATH      = ROOT / "data/bird/manual/L5_greedy_vi.json"
L3_PATH      = ROOT / "data/bird/manual/L3_greedy_vi.json"
OSS_TRAIN    = ROOT / "data/bird/oss/oss_train_remaining.json"
REPORT_OUT   = ROOT / "data/bird/oss/quality_report.json"

DEFAULT_EPS  = 0.01


# ── LLR helpers (question field only — evidence LLR is domain-specific) ────────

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
    "score": "điểm", "scores": "điểm", "student": "học sinh/sinh viên",
    "students": "học sinh/sinh viên", "teacher": "giáo viên",
    "teachers": "giáo viên",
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


def llr_stats(scores: list[float]) -> dict:
    valid = [s for s in scores if not math.isnan(s)]
    if not valid:
        return {"n_valid": 0, "mean": None, "median": None, "std": None}
    arr = np.array(valid)
    return {
        "n_valid": len(valid),
        "mean":    float(arr.mean()),
        "median":  float(np.median(arr)),
        "std":     float(arr.std()),
    }


# ── Stats helpers ──────────────────────────────────────────────────────────────

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    return float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0


def tost(a: np.ndarray, b: np.ndarray, eps: float) -> dict:
    diff  = a - b
    n     = len(diff)
    mean_d = diff.mean()
    se    = diff.std(ddof=1) / np.sqrt(n)

    t_lower = (mean_d + eps) / se
    p_lower = float(stats.t.sf(t_lower, df=n - 1))

    t_upper = (mean_d - eps) / se
    p_upper = float(stats.t.cdf(t_upper, df=n - 1))

    p_tost = max(p_lower, p_upper)
    return {
        "t_lower": float(t_lower), "p_lower": float(p_lower),
        "t_upper": float(t_upper), "p_upper": float(p_upper),
        "p_tost":  p_tost,
        "equivalent_at_05": bool(p_tost < 0.05),
        "epsilon": eps,
    }


def paired_ttest(a: np.ndarray, b: np.ndarray) -> dict:
    t, p = stats.ttest_rel(a, b)
    return {"t": float(t), "p": float(p), "significant_at_05": bool(p < 0.05)}


def wilcoxon_test(a: list[float], b: list[float]) -> dict:
    pairs = [(g, o) for g, o in zip(a, b)
             if not math.isnan(g) and not math.isnan(o)]
    if len(pairs) < 10:
        return {"n": len(pairs), "p": None, "significant_at_05": False}
    g_vals = [p[0] for p in pairs]
    o_vals = [p[1] for p in pairs]
    diffs  = [o - g for g, o in pairs]
    if all(d == 0 for d in diffs):
        return {"n": len(pairs), "p": 1.0, "significant_at_05": False}
    _, wp = stats.wilcoxon(o_vals, g_vals)
    return {"n": len(pairs), "p": float(wp), "significant_at_05": bool(wp < 0.05)}


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epsilon", type=float, default=DEFAULT_EPS,
                        help="TOST equivalence margin on bt_sim_question (default: 0.01)")
    args = parser.parse_args()

    # ── Load data ───────────────────────────────────────────────────────────
    print("[load] Loading data …")
    if not OSS_TRAIN.exists():
        sys.exit(
            f"[error] OSS train not found: {OSS_TRAIN}\n"
            "  Run 03_translate_oss.py first."
        )

    l5_items = json.loads(L5_PATH.read_text())
    l3_ids   = {x["id"] for x in json.loads(L3_PATH.read_text())}
    oss_map  = {x["id"]: x for x in json.loads(OSS_TRAIN.read_text())}

    # Held-out gold = L5 \ L3
    gold_items = [x for x in l5_items if x["id"] not in l3_ids]
    print(f"[data] Gold held-out (L5 \\ L3):  {len(gold_items)}")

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

    en_questions  = [g["question"]          for g, _ in matched]
    gold_q_vi     = [g.get("question_vi", "") for g, _ in matched]
    oss_q_vi      = [o.get("question_vi", "") for _, o in matched]

    en_evidences  = [g.get("evidence", "")   for g, _ in matched]
    gold_ev_vi    = [g.get("evidence_vi", "") for g, _ in matched]
    oss_ev_vi     = [o.get("evidence_vi", "") for _, o in matched]

    # ── bt_sim: question field ───────────────────────────────────────────────
    print("[sim] bt_sim for gold questions …")
    gold_q_sims = np.array(compute_similarities_batch(en_questions, gold_q_vi))
    print("[sim] bt_sim for OSS questions …")
    oss_q_sims  = np.array(compute_similarities_batch(en_questions, oss_q_vi))

    # ── bt_sim: evidence field (skip empty) ──────────────────────────────────
    ev_pairs = [
        (g_ev, g_ev_vi, o_ev_vi)
        for g_ev, g_ev_vi, o_ev_vi in zip(en_evidences, gold_ev_vi, oss_ev_vi)
        if g_ev.strip()
    ]
    print(f"[sim] bt_sim for evidence field ({len(ev_pairs)} non-empty items) …")
    if ev_pairs:
        ev_en  = [p[0] for p in ev_pairs]
        ev_g   = [p[1] for p in ev_pairs]
        ev_o   = [p[2] for p in ev_pairs]
        gold_ev_sims = np.array(compute_similarities_batch(ev_en, ev_g))
        oss_ev_sims  = np.array(compute_similarities_batch(ev_en, ev_o))
    else:
        gold_ev_sims = np.array([])
        oss_ev_sims  = np.array([])

    # ── LLR: question field ──────────────────────────────────────────────────
    print("[llr] LLR for gold questions …")
    gold_llr_raw = compute_llr_scores(en_questions, gold_q_vi)
    print("[llr] LLR for OSS questions …")
    oss_llr_raw  = compute_llr_scores(en_questions, oss_q_vi)

    gold_llr_st = llr_stats(gold_llr_raw)
    oss_llr_st  = llr_stats(oss_llr_raw)
    llr_gap     = (
        (oss_llr_st["mean"] - gold_llr_st["mean"])
        if oss_llr_st["mean"] is not None and gold_llr_st["mean"] is not None
        else None
    )

    # ── Stats: question bt_sim (primary) ────────────────────────────────────
    gold_q_mean = float(gold_q_sims.mean())
    oss_q_mean  = float(oss_q_sims.mean())
    gap_q       = oss_q_mean - gold_q_mean

    tt_q    = paired_ttest(oss_q_sims, gold_q_sims)
    tost_q  = tost(oss_q_sims, gold_q_sims, eps=args.epsilon)
    d_q     = cohens_d(oss_q_sims, gold_q_sims)

    # ── Stats: evidence bt_sim ───────────────────────────────────────────────
    ev_stats: dict = {}
    if len(gold_ev_sims) > 1:
        gap_ev   = float(oss_ev_sims.mean()) - float(gold_ev_sims.mean())
        tost_ev  = tost(oss_ev_sims, gold_ev_sims, eps=args.epsilon)
        ev_stats = {
            "n": len(ev_pairs),
            "gold_mean": float(gold_ev_sims.mean()),
            "oss_mean":  float(oss_ev_sims.mean()),
            "gap":       gap_ev,
            "tost":      tost_ev,
            "cohens_d":  cohens_d(oss_ev_sims, gold_ev_sims),
        }

    # ── Verdict ──────────────────────────────────────────────────────────────
    verdict = (
        "EQUIVALENT" if tost_q["equivalent_at_05"]
        else ("OSS_BETTER" if gap_q > 0 else "OSS_WORSE")
    )

    report = {
        "n_items": len(matched),
        "bt_sim_question": {
            "gold":              {"mean": gold_q_mean, "std": float(gold_q_sims.std())},
            "oss":               {"mean": oss_q_mean,  "std": float(oss_q_sims.std())},
            "gap_oss_minus_gold": gap_q,
            "paired_ttest":      tt_q,
            "tost":              tost_q,
            "cohens_d":          d_q,
        },
        "bt_sim_evidence": ev_stats if ev_stats else {"n": 0, "note": "no non-empty evidence items"},
        "llr_question": {
            "gold":              gold_llr_st,
            "oss":               oss_llr_st,
            "gap_oss_minus_gold": llr_gap,
            "wilcoxon":          wilcoxon_test(gold_llr_raw, oss_llr_raw),
        },
        "verdict": verdict,
    }

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    # ── Print summary ────────────────────────────────────────────────────────
    llr_g = gold_llr_st["mean"]
    llr_o = oss_llr_st["mean"]
    llr_g_str = f"{llr_g:.4f} (n={gold_llr_st['n_valid']})" if llr_g is not None else "n/a"
    llr_o_str = f"{llr_o:.4f} (n={oss_llr_st['n_valid']})"  if llr_o is not None else "n/a"
    llr_gap_str = f"{llr_gap:+.4f}" if llr_gap is not None else "n/a"

    ev_line = ""
    if ev_stats:
        ev_tost = ev_stats["tost"]
        ev_line = (
            f"\n  bt_sim evidence (n={ev_stats['n']})\n"
            f"    Human gold : {ev_stats['gold_mean']:.4f}\n"
            f"    OSS        : {ev_stats['oss_mean']:.4f}\n"
            f"    Gap        : {ev_stats['gap']:+.4f}\n"
            f"    TOST ε={args.epsilon} : p={ev_tost['p_tost']:.4f}  → "
            f"{'EQUIVALENT ✓' if ev_tost['equivalent_at_05'] else 'NOT equivalent'}"
        )

    print(f"""
─── Phase 4 Quality Report — BIRD (held-out gold, n={len(matched)}) ───

  bt_sim question (primary)
    Human gold  : {gold_q_mean:.4f}
    OSS         : {oss_q_mean:.4f}
    Gap         : {gap_q:+.4f}
    Paired t    : t={tt_q['t']:.3f}, p={tt_q['p']:.4f}  {'*' if tt_q['significant_at_05'] else 'n.s.'}
    Cohen's d   : {d_q:.3f}
    TOST ε={args.epsilon}  : p={tost_q['p_tost']:.4f}  → {'EQUIVALENT ✓' if tost_q['equivalent_at_05'] else 'NOT equivalent'}
{ev_line}

  LLR question (lexical localization)
    Human gold  : {llr_g_str}
    OSS         : {llr_o_str}
    Gap         : {llr_gap_str}

  Verdict : {verdict}
  Report  : {REPORT_OUT}
""")


if __name__ == "__main__":
    main()
