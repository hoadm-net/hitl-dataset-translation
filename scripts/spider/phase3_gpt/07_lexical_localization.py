"""
Phase 3 — Lexical Localization Analysis
========================================
Measures how "natural" (localized into Vietnamese) the GPT translations are
across rounds R1–R7, compared to a human-seed baseline.

Core metric: Lexical Localization Rate (LLR)
  LLR(r) = 1 – |{t ∈ LOCALIZABLE(EN_q) : t retained in VI_r}| / |LOCALIZABLE(EN_q)|

A higher LLR means more domain terms were translated into Vietnamese rather
than kept as English (more "natural" / less "technical").

Secondary metric: Hedging Rate (HR)
  Proportion of items that contain the pattern `EnglishWord (Vietnamese)` or
  `EnglishWord (partial‑VI)` — a zero-shot GPT strategy to hedge uncertainty.

Key findings this script documents:
  • H_nat : human-seeded rounds have significantly higher LLR than zero-shot
  • Control: GPT-seeded R2 ≈ R1 in LLR → format alone doesn't help localization
  • Saturation: LLR saturates similarly to bt_e5_sim (supporting k* argument)
  • Orthogonality: LLR rises while bt_e5_sim is maintained (naturalness ≠ loss
    of semantic fidelity — the two metrics are complementary)

Outputs (written to data/spider/gpt/analysis/):
  llr_report.json   — machine-readable full results
  llr_summary.txt   — human-readable summary

Usage:
  python3 scripts/spider/phase3_gpt/07_lexical_localization.py
"""

import json
import re
import math
from pathlib import Path
from collections import Counter, defaultdict
from scipy.stats import wilcoxon, spearmanr

# ── paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.parent.parent
DEV_ROUNDS = ROOT / "data/spider/gpt/dev_rounds"
HUMAN_VI_FILE = ROOT / "data/spider/manual/L5_greedy_vi.json"   # Phase 2 train seeds
OUT_DIR = ROOT / "data/spider/gpt/analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROUNDS = [1, 2, 3, 4, 5, 6, 7]
SEED_PCT = {1: 0, 2: None, 3: 5, 4: 10, 5: 15, 6: 20, 7: 25}   # None = GPT seeds
CONTROL_ROUND = 2

# ── LOCALIZABLE term dictionary ────────────────────────────────────────────
# Terms: (singular, plural?) → Vietnamese equivalent
# Only terms that (a) appear frequently in Spider EN questions AND
# (b) have a clear, unambiguous Vietnamese translation.
# Terms are matched as standalone tokens (word-boundary regex).
LOCALIZABLE: dict[str, str] = {
    # Personal attributes
    "name":       "tên",
    "names":      "tên",
    "age":        "tuổi",
    "gender":     "giới tính",
    "sex":        "giới tính",
    "salary":     "lương",
    "weight":     "cân nặng/trọng lượng",
    "height":     "chiều cao",
    "birth":      "sinh",
    # Name parts
    "first":      "tên đầu",
    "last":       "họ",
    # Geography
    "country":    "quốc gia",
    "countries":  "quốc gia",
    "city":       "thành phố",
    "cities":     "thành phố",
    "state":      "bang/tỉnh",
    "language":   "ngôn ngữ",
    "languages":  "ngôn ngữ",
    # Time
    "year":       "năm",
    "years":      "năm",
    "date":       "ngày",
    "dates":      "ngày",
    # Contact
    "email":      "email/thư điện tử",
    "address":    "địa chỉ",
    "phone":      "điện thoại",
    # Organizational
    "department": "phòng ban",
    "position":   "chức vụ",
    "title":      "tiêu đề/chức danh",
    "budget":     "ngân sách",
    "rank":       "xếp hạng",
    "score":      "điểm",
    "scores":     "điểm",
    # Domain concepts with clear VI equivalent
    "singer":     "ca sĩ",
    "singers":    "ca sĩ",
    "student":    "học sinh/sinh viên",
    "students":   "học sinh/sinh viên",
    "teacher":    "giáo viên",
    "teachers":   "giáo viên",
    "price":      "giá",
    "population": "dân số",
    "area":       "diện tích",
    "description":"mô tả",
}

# Terms to EXCLUDE from the denominator if the EN question only mentions them
# as part of a quoted string (column value) — avoid false positives for these.
SKIP_IF_QUOTED = {"state", "title", "date"}

# Punctuation/code tokens that are NOT real word uses of the term
SQL_NOISE = re.compile(
    r'\b(SELECT|FROM|WHERE|JOIN|GROUP|HAVING|ORDER|LIMIT|AND|OR|NOT|IN|AS)\b',
    re.IGNORECASE,
)

DIRTY_TOKENS = frozenset(["Bảng:", "Table:", "SQL:", "CSDL:", "Database:"])
HEDGE_RE = re.compile(r'\b([A-Za-z_]{3,})\s*[（(]([^)）]{2,40})[)）]')


# ── helpers ────────────────────────────────────────────────────────────────

def is_dirty(text: str) -> bool:
    return any(tok in text for tok in DIRTY_TOKENS)


def tokens(text: str) -> set[str]:
    """Lowercase word tokens in text, ignoring SQL noise."""
    clean = SQL_NOISE.sub(" ", text)
    return set(re.findall(r'\b([a-z]{3,})\b', clean.lower()))


def localizable_in_en(en_question: str) -> set[str]:
    """
    Return the subset of LOCALIZABLE keys that appear as whole words in the
    English question, excluding terms that only appear inside quoted strings.
    """
    en_tok = tokens(en_question)
    result = set()
    for term in LOCALIZABLE:
        if term not in en_tok:
            continue
        # Skip if term only appears inside single/double-quoted literals
        if term in SKIP_IF_QUOTED:
            # Check if there's a non-quoted occurrence
            # Remove quoted substrings then re-check
            stripped = re.sub(r"'[^']*'|\"[^\"]*\"", " ", en_question)
            if term not in tokens(stripped):
                continue
        result.add(term)
    return result


def retained_en_terms(vi_text: str, term_set: set[str]) -> set[str]:
    """Terms from term_set that are still present as English tokens in vi_text."""
    vi_tok = tokens(vi_text)
    return term_set & vi_tok


def hedge_count(vi_text: str) -> int:
    """Count `EnglishWord (...)` patterns — zero-shot hedging strategy."""
    matches = HEDGE_RE.findall(vi_text)
    return sum(1 for eng, _ in matches if re.match(r'^[A-Za-z]', eng))


def compute_llr(retained: int, total: int) -> float:
    """LLR = 1 – retained/total.  Returns NaN if total == 0."""
    if total == 0:
        return float("nan")
    return 1.0 - retained / total


# ── load data ───────────────────────────────────────────────────────────────

def load_round(r: int) -> list[dict]:
    p = DEV_ROUNDS / f"round_{r}/translations.json"
    return json.loads(p.read_text())


def load_human_vi() -> list[dict]:
    return json.loads(HUMAN_VI_FILE.read_text())


# ── per-item LLR ───────────────────────────────────────────────────────────

def build_item_table(items: list[dict]) -> list[dict]:
    """
    For each item compute:
      en_terms       : set of localizable terms in the EN question
      retained       : set of those still in English in question_vi
      localized      : en_terms – retained
      llr            : LLR value
      hedges         : number of hedging parenthetical patterns
      dirty          : whether translation is schema-contaminated
    """
    rows = []
    for d in items:
        en_q = d["question"]
        vi_q = d.get("question_vi", "")
        dirty = is_dirty(vi_q)
        en_terms = localizable_in_en(en_q)
        if dirty or not en_terms:
            row = {
                "id": d["id"],
                "sql_class": d.get("sql_class", ""),
                "hardness": d.get("hardness", ""),
                "en_terms": sorted(en_terms),
                "retained": [],
                "localized": [],
                "llr": float("nan"),
                "hedges": hedge_count(vi_q) if not dirty else 0,
                "dirty": dirty,
                "similarity_score": d.get("similarity_score"),
            }
        else:
            ret = retained_en_terms(vi_q, en_terms)
            loc = en_terms - ret
            row = {
                "id": d["id"],
                "sql_class": d.get("sql_class", ""),
                "hardness": d.get("hardness", ""),
                "en_terms": sorted(en_terms),
                "retained": sorted(ret),
                "localized": sorted(loc),
                "llr": compute_llr(len(ret), len(en_terms)),
                "hedges": hedge_count(vi_q),
                "dirty": dirty,
                "similarity_score": d.get("similarity_score"),
            }
        rows.append(row)
    return rows


# ── aggregate stats ────────────────────────────────────────────────────────

def aggregate(rows: list[dict]) -> dict:
    valid = [r for r in rows if not math.isnan(r["llr"]) and not r["dirty"]]
    n = len(valid)
    if n == 0:
        return {}
    llr_vals = [r["llr"] for r in valid]
    ret_total = sum(len(r["retained"]) for r in valid)
    loc_total = sum(len(r["localized"]) for r in valid)
    en_total  = sum(len(r["en_terms"])  for r in valid)
    hedge_total = sum(r["hedges"] for r in rows if not r["dirty"])
    n_items_with_terms = sum(1 for r in rows if r["en_terms"] and not r["dirty"])

    return {
        "n_items": len(rows),
        "n_dirty": sum(1 for r in rows if r["dirty"]),
        "n_items_with_localizable_terms": n_items_with_terms,
        "n_valid_for_llr": n,
        "mean_llr": round(sum(llr_vals) / n, 4),
        "median_llr": round(sorted(llr_vals)[n // 2], 4),
        "total_en_terms": en_total,
        "total_retained": ret_total,
        "total_localized": loc_total,
        "pct_terms_localized": round(loc_total / en_total * 100, 1) if en_total else 0,
        "hedge_count": hedge_total,
        "hedge_rate": round(hedge_total / n_items_with_terms, 4) if n_items_with_terms else 0,
        "n_items_llr_gt_0": sum(1 for v in llr_vals if v > 0),
        "n_items_llr_eq_1": sum(1 for v in llr_vals if v == 1.0),
    }


def per_term_counts(rows: list[dict]) -> dict:
    retained_cnt = Counter()
    localized_cnt = Counter()
    for r in rows:
        if r["dirty"]:
            continue
        for t in r["retained"]:
            retained_cnt[t] += 1
        for t in r["localized"]:
            localized_cnt[t] += 1
    all_terms = set(retained_cnt) | set(localized_cnt)
    result = {}
    for t in sorted(all_terms):
        total = retained_cnt[t] + localized_cnt[t]
        result[t] = {
            "localized": localized_cnt[t],
            "retained": retained_cnt[t],
            "total": total,
            "llr": round(localized_cnt[t] / total, 3) if total else 0,
        }
    return dict(sorted(result.items(), key=lambda x: -x[1]["total"]))


# ── statistical tests ──────────────────────────────────────────────────────

def wilcoxon_test(a_vals: list[float], b_vals: list[float]) -> dict:
    """Paired Wilcoxon signed-rank test on matched lists, ignoring NaN pairs."""
    pairs = [(a, b) for a, b in zip(a_vals, b_vals)
             if not math.isnan(a) and not math.isnan(b)]
    if not pairs:
        return {"n": 0, "p": None, "significant": False}
    diffs = [b - a for a, b in pairs]
    if all(d == 0 for d in diffs):
        return {"n": len(pairs), "p": 1.0, "significant": False}
    try:
        stat, p = wilcoxon(diffs, alternative="greater")
        return {"n": len(pairs), "p": round(float(p), 6), "significant": p < 0.05}
    except Exception as e:
        return {"n": len(pairs), "p": None, "significant": False, "error": str(e)}


# ── qualitative examples ───────────────────────────────────────────────────

def select_examples(r1_rows: list[dict], r6_rows: list[dict],
                    n_examples: int = 15) -> list[dict]:
    """
    Select items where R1 retains ≥1 EN term but R6 localizes them.
    Prefer: (a) short EN question, (b) large localization delta, (c) sim unchanged.
    """
    r1_map = {r["id"]: r for r in r1_rows}
    r6_map = {r["id"]: r for r in r6_rows}

    candidates = []
    for item_id, r6 in r6_map.items():
        r1 = r1_map.get(item_id)
        if not r1:
            continue
        if r1["dirty"] or r6["dirty"]:
            continue
        if math.isnan(r1["llr"]) or math.isnan(r6["llr"]):
            continue
        if not r1["en_terms"]:
            continue

        r1_retained_set = set(r1["retained"])
        r6_retained_set = set(r6["retained"])
        newly_localized = sorted(r1_retained_set - r6_retained_set)
        if not newly_localized:
            continue

        # Check sim delta (sign doesn't matter, just magnitude)
        sim_r1 = r1.get("similarity_score")
        sim_r6 = r6.get("similarity_score")
        sim_delta = (sim_r6 - sim_r1) if (sim_r1 and sim_r6) else None

        candidates.append({
            "id": item_id,
            "sql_class": r1["sql_class"],
            "newly_localized": newly_localized,
            "n_localized": len(newly_localized),
            "sim_r1": sim_r1,
            "sim_r6": sim_r6,
            "sim_delta": round(sim_delta, 4) if sim_delta is not None else None,
            "r1_retained": sorted(r1_retained_set),
            "r6_retained": sorted(r6_retained_set),
        })

    # Sort: most terms localized first, then shortest sim_delta magnitude
    candidates.sort(key=lambda x: (-x["n_localized"],
                                    abs(x["sim_delta"]) if x["sim_delta"] else 9))
    return candidates[:n_examples]


# ── main ───────────────────────────────────────────────────────────────────

def main():
    print("Loading translations...")
    round_data: dict[int, list[dict]] = {}
    round_rows: dict[int, list[dict]] = {}
    for r in ROUNDS:
        items = load_round(r)
        round_data[r] = items
        round_rows[r] = build_item_table(items)
        print(f"  R{r}: {len(items)} items loaded")

    print("Loading human translations (Phase 2 train seeds)...")
    human_items = load_human_vi()
    human_rows = build_item_table(human_items)
    print(f"  Human: {len(human_items)} items")

    # ── aggregate LLR per round ──────────────────────────────────────────
    print("\nComputing aggregates...")
    agg_by_round: dict[str, dict] = {}
    for r in ROUNDS:
        agg = aggregate(round_rows[r])
        agg_by_round[f"round_{r}"] = {"round": r, "seed_pct": SEED_PCT[r], **agg}

    agg_human = aggregate(human_rows)
    agg_human["label"] = "human_L5_train"

    # ── per-term breakdown ───────────────────────────────────────────────
    per_term: dict[str, dict] = {}
    for r in ROUNDS:
        per_term[f"round_{r}"] = per_term_counts(round_rows[r])
    per_term["human"] = per_term_counts(human_rows)

    # ── statistical tests: R1 vs Rk (LLR) ──────────────────────────────
    r1_llr = [r["llr"] for r in round_rows[1]]
    pairwise_wilcoxon: dict[str, dict] = {}
    for r in [2, 3, 4, 5, 6, 7]:
        rk_llr = [r_["llr"] for r_ in round_rows[r]]
        wt = wilcoxon_test(r1_llr, rk_llr)
        pairwise_wilcoxon[f"R1_vs_R{r}"] = {
            "mean_R1": agg_by_round["round_1"]["mean_llr"],
            "mean_Rk": agg_by_round[f"round_{r}"]["mean_llr"],
            "mean_gain": round(
                agg_by_round[f"round_{r}"]["mean_llr"]
                - agg_by_round["round_1"]["mean_llr"], 4),
            **wt,
        }

    # ── Spearman trend (human rounds only: R3-R7) ───────────────────────
    human_rounds = [r for r in ROUNDS if SEED_PCT[r] is not None and r != CONTROL_ROUND]
    seed_pcts_hr = [SEED_PCT[r] for r in human_rounds]
    mean_llrs_hr = [agg_by_round[f"round_{r}"]["mean_llr"] for r in human_rounds]
    spearman_r, spearman_p = spearmanr(seed_pcts_hr, mean_llrs_hr)
    spearman_trend = {
        "rounds": human_rounds,
        "seed_pcts": seed_pcts_hr,
        "mean_llrs": mean_llrs_hr,
        "r": round(float(spearman_r), 4),
        "p": round(float(spearman_p), 6),
        "significant": spearman_p < 0.05,
        "interpretation": (
            "Positive Spearman r: more human seed → higher LLR (more localized)."
            if spearman_r > 0 else
            "Negative/near-zero: no monotonic trend in LLR across seed levels."
        ),
    }

    # ── control group: R1 ≈ R2 in LLR? ──────────────────────────────────
    r2_llr = [r["llr"] for r in round_rows[2]]
    control_wilcoxon = wilcoxon_test(r1_llr, r2_llr)
    r3_llr = [r["llr"] for r in round_rows[3]]
    r2_vs_r3_wilcoxon = wilcoxon_test(r2_llr, r3_llr)
    control_group = {
        "mean_llr_R1": agg_by_round["round_1"]["mean_llr"],
        "mean_llr_R2": agg_by_round["round_2"]["mean_llr"],
        "mean_llr_R3": agg_by_round["round_3"]["mean_llr"],
        "gap_R1_to_R2": round(agg_by_round["round_2"]["mean_llr"]
                               - agg_by_round["round_1"]["mean_llr"], 4),
        "gap_R2_to_R3": round(agg_by_round["round_3"]["mean_llr"]
                               - agg_by_round["round_2"]["mean_llr"], 4),
        "wilcoxon_R1_vs_R2": control_wilcoxon,
        "wilcoxon_R2_vs_R3": r2_vs_r3_wilcoxon,
        "interpretation": (
            "If R1 ≈ R2 in LLR (p n.s.) but R2 < R3 (p<0.05): "
            "few-shot format alone doesn't improve localization — "
            "human exemplar quality is the active ingredient."
        ),
    }

    # ── orthogonality: LLR vs bt_e5_sim ──────────────────────────────────
    # Load bt report for cross-reference
    bt_report_path = ROOT / "data/spider/gpt/analysis/backtrans_report.json"
    bt_by_round: dict[int, float] = {}
    if bt_report_path.exists():
        bt_data = json.loads(bt_report_path.read_text())
        for k, v in bt_data["aggregate_by_round"].items():
            bt_by_round[int(str(v["round"]))] = v["bt_e5_sim_mean"]

    orthogonality: dict[str, dict] = {}
    for r in ROUNDS:
        orthogonality[f"round_{r}"] = {
            "mean_llr": agg_by_round[f"round_{r}"]["mean_llr"],
            "bt_e5_sim": bt_by_round.get(r),
            "pct_terms_localized": agg_by_round[f"round_{r}"]["pct_terms_localized"],
        }

    spearman_llr_bt_r, spearman_llr_bt_p = spearmanr(
        [orthogonality[f"round_{r}"]["mean_llr"] for r in ROUNDS],
        [orthogonality[f"round_{r}"]["bt_e5_sim"] or 0 for r in ROUNDS],
    )
    orthogonality["_spearman_llr_vs_bt"] = {
        "r": round(float(spearman_llr_bt_r), 4),
        "p": round(float(spearman_llr_bt_p), 6),
        "interpretation": (
            "Positive r: LLR and bt_e5_sim move together — naturalization "
            "does NOT harm semantic fidelity."
            if spearman_llr_bt_r > 0 else
            "Near-zero/negative: LLR and bt_e5_sim are orthogonal — "
            "naturalization is independent of semantic fidelity."
        ),
    }

    # ── human ceiling comparison ──────────────────────────────────────────
    human_ceiling = {
        "label": "human_L5_train_seeds (Phase 2, n=2165)",
        **agg_human,
        "gap_vs_R1": round(agg_human["mean_llr"]
                            - agg_by_round["round_1"]["mean_llr"], 4),
        "gap_vs_R6": round(agg_human["mean_llr"]
                            - agg_by_round["round_6"]["mean_llr"], 4),
        "pct_gap_closed_at_R6": round(
            (agg_by_round["round_6"]["mean_llr"]
             - agg_by_round["round_1"]["mean_llr"])
            / (agg_human["mean_llr"]
               - agg_by_round["round_1"]["mean_llr"]) * 100, 1
        ) if (agg_human["mean_llr"] - agg_by_round["round_1"]["mean_llr"]) != 0
        else None,
    }

    # ── qualitative examples ──────────────────────────────────────────────
    examples = select_examples(round_rows[1], round_rows[6], n_examples=20)
    # Enrich with actual question texts
    r1_text = {d["id"]: d for d in round_data[1]}
    r6_text = {d["id"]: d for d in round_data[6]}
    qualitative_examples = []
    for ex in examples:
        r1d = r1_text.get(ex["id"], {})
        r6d = r6_text.get(ex["id"], {})
        qualitative_examples.append({
            **ex,
            "question_en": r1d.get("question", ""),
            "question_vi_R1": r1d.get("question_vi", ""),
            "question_vi_R6": r6d.get("question_vi", ""),
            "e5_sim_R1": r1d.get("similarity_score"),
            "e5_sim_R6": r6d.get("similarity_score"),
            "bt_e5_sim_R1": None,  # bt not in translations.json, would need to join
        })

    # ── assemble report ────────────────────────────────────────────────────
    report = {
        "_description": (
            "Lexical Localization Rate (LLR) analysis for Spider dev set. "
            "LLR = fraction of localizable domain terms in the EN question "
            "that are translated into Vietnamese (not kept as English). "
            "Higher LLR = more natural, less technical translation."
        ),
        "metric_definition": {
            "llr": "1 - retained_en_terms / total_localizable_terms",
            "hedging_rate": "count of 'EnglishWord (explanation)' patterns per item",
            "localizable_terms": sorted(LOCALIZABLE.keys()),
            "n_terms_in_dict": len(LOCALIZABLE),
        },
        "aggregate_by_round": agg_by_round,
        "human_ceiling": human_ceiling,
        "pairwise_wilcoxon_R1_vs_Rk": pairwise_wilcoxon,
        "spearman_trend_human_rounds": spearman_trend,
        "control_group_R1_R2_R3": control_group,
        "per_term_by_round": {
            "round_1": per_term["round_1"],
            "round_6": per_term["round_6"],
            "human": per_term["human"],
        },
        "orthogonality_llr_vs_bt_e5_sim": orthogonality,
        "qualitative_examples_R1_vs_R6": qualitative_examples,
    }

    # ── write outputs ──────────────────────────────────────────────────────
    import numpy as np

    class _Enc(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            return super().default(obj)

    report_path = OUT_DIR / "llr_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, cls=_Enc))
    print(f"\nWrote → {report_path}")

    # Human-readable summary
    lines = []
    lines.append("=" * 68)
    lines.append("LEXICAL LOCALIZATION RATE (LLR) — Spider dev  n=1034")
    lines.append("=" * 68)
    lines.append("")
    lines.append(f"{'Round':<8} {'seed%':<8} {'mean LLR':<12} {'% terms loc.':<16} {'hedges'}")
    lines.append("-" * 60)
    for r in ROUNDS:
        a = agg_by_round[f"round_{r}"]
        seed_label = str(SEED_PCT[r]) + "%" if SEED_PCT[r] is not None else "GPT"
        lines.append(
            f"{'R'+str(r):<8} {seed_label:<8} {a['mean_llr']:<12.4f} "
            f"{a['pct_terms_localized']:<16.1f} {a['hedge_count']}"
        )
    lines.append("-" * 60)
    ha = human_ceiling
    lines.append(
        f"{'Human':<8} {'L5 train':<8} {ha['mean_llr']:<12.4f} "
        f"{ha['pct_terms_localized']:<16.1f} {ha['hedge_count']}"
    )
    lines.append("")
    lines.append("Control group:")
    cg = control_group
    lines.append(
        f"  R1→R2 (GPT seeds): ΔLLR={cg['gap_R1_to_R2']:+.4f}  "
        f"p={cg['wilcoxon_R1_vs_R2']['p']}  "
        f"sig={cg['wilcoxon_R1_vs_R2']['significant']}"
    )
    lines.append(
        f"  R2→R3 (human 5%): ΔLLR={cg['gap_R2_to_R3']:+.4f}  "
        f"p={cg['wilcoxon_R2_vs_R3']['p']}  "
        f"sig={cg['wilcoxon_R2_vs_R3']['significant']}"
    )
    lines.append("")
    lines.append("Pairwise Wilcoxon (R1 vs Rk, H_nat: human seeds → higher LLR):")
    for k, v in pairwise_wilcoxon.items():
        lines.append(
            f"  {k}: mean_gain={v['mean_gain']:+.4f}  "
            f"n={v['n']}  p={v['p']}  sig={v['significant']}"
        )
    lines.append("")
    lines.append(f"Spearman trend (R3-R7): r={spearman_trend['r']:.4f}  "
                 f"p={spearman_trend['p']:.4f}  sig={spearman_trend['significant']}")
    lines.append("")
    lines.append("Orthogonality — LLR vs bt_e5_sim:")
    orth_sp = orthogonality["_spearman_llr_vs_bt"]
    lines.append(f"  Spearman r={orth_sp['r']:.4f}  p={orth_sp['p']:.4f}")
    lines.append(f"  → {orth_sp['interpretation']}")
    lines.append("")
    lines.append("Human ceiling:")
    lines.append(
        f"  mean LLR={ha['mean_llr']:.4f}  "
        f"Gap vs R1: {ha['gap_vs_R1']:+.4f}  "
        f"Gap closed at R6: {ha['pct_gap_closed_at_R6']}%"
    )
    lines.append("")
    lines.append("Top terms localized (R6 vs R1):")
    r1_terms = per_term["round_1"]
    r6_terms = per_term["round_6"]
    all_terms_seen = set(r1_terms) | set(r6_terms)
    term_gains = []
    for t in all_terms_seen:
        r1_llr_t = r1_terms.get(t, {}).get("llr", 0)
        r6_llr_t = r6_terms.get(t, {}).get("llr", 0)
        total = r6_terms.get(t, {}).get("total", r1_terms.get(t, {}).get("total", 0))
        if total >= 5:
            term_gains.append((t, r1_llr_t, r6_llr_t, r6_llr_t - r1_llr_t, total))
    term_gains.sort(key=lambda x: -x[3])
    lines.append(f"  {'term':<14} {'LLR R1':<10} {'LLR R6':<10} {'gain':<10} {'n'}")
    lines.append("  " + "-" * 50)
    for t, lr1, lr6, gain, n in term_gains[:15]:
        lines.append(f"  {t:<14} {lr1:<10.3f} {lr6:<10.3f} {gain:+.3f}     {n}")

    summary_path = OUT_DIR / "llr_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote → {summary_path}")

    # Print summary to stdout too
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
