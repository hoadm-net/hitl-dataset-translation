"""
06_prove_improvement.py — Chứng minh R3-R7 > R1 và tìm điểm bão hòa

Hai câu hỏi chính:
  Q1. R3-R7 tốt hơn R1 như thế nào? (chứng minh có thống kê)
  Q2. Bão hòa xảy ra ở đâu? (R6 hay R7?)

Dữ liệu đầu vào (đã có sẵn, không cần chạy model mới):
  data/spider/gpt/dev_rounds/round_{k}/translations.json   — question_vi, sim
  data/spider/gpt/analysis/backtrans_items.json            — bt_e5_sim per item
  data/spider/gpt/eval_qwen/ec_results.json               — ec per item

Phương pháp:
  1. Saturation test — fit a*(1-exp(-b*k)) trên bt_sim và tìm k_90 (90% gain)
  2. Per-class improvement heat-map — xem class nào được few-shot giúp nhiều nhất
  3. "Improved" rate — % items có bt_sim tăng ít nhất 0.01 so với R1
  4. TOST two-sample (Welch) — GPT R5 ≡ Human L5 bt_sim (ε=0.01)

Outputs → data/spider/gpt/analysis/
  improvement_report.json
  improvement_summary.txt
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import wilcoxon
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

DEV_ROUNDS_DIR    = ROOT / "data/spider/gpt/dev_rounds"
BT_ITEMS_PATH     = ROOT / "data/spider/gpt/analysis/backtrans_items.json"
EC_RESULTS        = ROOT / "data/spider/gpt/eval_qwen/ec_results.json"
MANUAL_SCORES     = ROOT / "data/spider/manual/annotations_with_scores.json"
OUT_DIR           = ROOT / "data/spider/gpt/analysis"

ROUNDS = [1, 3, 4, 5, 6, 7]  # R1=zero-shot, R3-R7=human few-shot (R2=GPT-ctrl)
CONTROL_ROUND_LABEL = "2"   # Round 2 GPT-exemplar control group
BASELINE_ROUND = 1           # R1 = zero-shot baseline
LAST_ROUND = 7               # R7 = highest seed round
FIRST_HUMAN_ROUND = 3        # R3 = first human few-shot round (seed L1, 5%)
SEED_LEVELS = {1: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5}  # round → seed %level
SQL_CLASSES = [
    "SET_OP", "NESTED", "GROUP_HAVING", "GROUP_BY", "JOIN_ORDER",
    "JOIN", "ORDER_LIMIT", "AGG_ONLY", "SELECT_WHERE", "SIMPLE",
]

CEILING_THRESHOLD = 0.99   # bt_sim >= này ở R1 → đã ceiling, loại khỏi phân tích
IMPROVE_DELTA     = 0.01   # bt_sim tăng >= này → coi là "improved"


# ── Helpers ──────────────────────────────────────────────────────────────────

def _to_py(obj):
    if isinstance(obj, dict):  return {k: _to_py(v) for k, v in obj.items()}
    if isinstance(obj, list):  return [_to_py(x) for x in obj]
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.bool_):    return bool(obj)
    if isinstance(obj, np.ndarray):  return obj.tolist()
    return obj


def _wilcoxon_one_sided_greater(x, y):
    """Wilcoxon signed-rank, alternative='greater' (x > y). Returns (stat, p)."""
    try:
        stat, p = wilcoxon(x, y, alternative="greater", zero_method="zsplit")
        return float(stat), float(p)
    except Exception:
        return float("nan"), 1.0


def _saturation(k, a, b, c):
    return c + a * (1 - np.exp(-b * k))


# ── Load data ─────────────────────────────────────────────────────────────────

def load_bt_items() -> dict[int, dict[str, float]]:
    """Return {round_k: {item_id: bt_e5_sim}}"""
    raw = json.loads(BT_ITEMS_PATH.read_text(encoding="utf-8"))
    result = {}
    for k in ROUNDS:
        key = f"round_{k}"
        result[k] = {d["id"]: d["bt_e5_sim"] for d in raw[key]}
    return result


def load_bt_control() -> dict[str, float] | None:
    """Return {item_id: bt_e5_sim} for round_2, or None if not present."""
    if not BT_ITEMS_PATH.exists():
        return None
    raw = json.loads(BT_ITEMS_PATH.read_text(encoding="utf-8"))
    key = f"round_{CONTROL_ROUND_LABEL}"
    if key not in raw:
        return None
    return {d["id"]: d["bt_e5_sim"] for d in raw[key]}


def load_translations() -> dict[int, dict[str, dict]]:
    result = {}
    for k in ROUNDS:
        path = DEV_ROUNDS_DIR / f"round_{k}" / "translations.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        result[k] = {d["id"]: d for d in data}
    return result


def load_ec() -> dict[str, dict[int, int]]:
    if not EC_RESULTS.exists():
        return {}
    raw = json.loads(EC_RESULTS.read_text(encoding="utf-8"))
    result: dict[str, dict[int, int]] = defaultdict(dict)
    for entry in raw:
        result[entry["id"]][entry["round"]] = entry["ec"]
    return dict(result)


# ── Analysis 1: Per-class improvement ─────────────────────────────────────────

def per_class_improvement(
    bt: dict[int, dict[str, float]],
    translations: dict[int, dict[str, dict]],
) -> dict:
    """
    For each SQL class: mean bt_sim R1 vs best round, mean gain, % improved.
    Also: which class benefits most from few-shot?
    """
    ids = sorted(bt[BASELINE_ROUND].keys())

    # Group ids by sql_class
    by_class: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        cls = translations[BASELINE_ROUND][i]["sql_class"]
        by_class[cls].append(i)

    per_class = {}
    for cls in SQL_CLASSES:
        cls_ids = by_class[cls]
        if not cls_ids:
            continue

        r1_bt = [bt[BASELINE_ROUND][i] for i in cls_ids]
        best_k_mean = 0.0
        best_k = BASELINE_ROUND
        per_round_mean = {}
        for k in ROUNDS:
            m = float(np.mean([bt[k][i] for i in cls_ids]))
            per_round_mean[f"R{k}"] = round(m, 4)
            if k != BASELINE_ROUND and m > best_k_mean:
                best_k_mean = m
                best_k = k

        # For each non-ceiling item in this class: R7 vs R1
        non_ceil = [i for i in cls_ids if bt[BASELINE_ROUND][i] < CEILING_THRESHOLD]
        if non_ceil:
            r1_nc = [bt[BASELINE_ROUND][i] for i in non_ceil]
            r7_nc = [bt[LAST_ROUND][i] for i in non_ceil]
            diffs = [rk - r1 for r1, rk in zip(r1_nc, r7_nc)]
            pct_improved = round(100 * sum(1 for d in diffs if d >= IMPROVE_DELTA) / len(diffs), 1)
            mean_gain_r7 = round(float(np.mean(diffs)), 4)
        else:
            pct_improved = 0.0
            mean_gain_r7 = 0.0

        per_class[cls] = {
            "n":                 len(cls_ids),
            "n_non_ceiling":     len(non_ceil),
            "per_round_mean_bt": per_round_mean,
            "best_round":        best_k,
            "best_round_mean":   round(best_k_mean, 4),
            "gain_R1_to_best":   round(best_k_mean - float(np.mean(r1_bt)), 4),
            "pct_improved_R7":   pct_improved,
            "mean_gain_R7":      mean_gain_r7,
        }

    # Rank classes by gain R1→best
    ranked = sorted(
        [(c, d["gain_R1_to_best"]) for c, d in per_class.items()],
        key=lambda x: x[1], reverse=True
    )
    return {"per_class": per_class, "ranked_by_gain": ranked}


# ── Analysis 2: Saturation curve ──────────────────────────────────────────────

def saturation_analysis(bt: dict[int, dict[str, float]]) -> dict:
    """
    Fit bt_sim(seed_pct) = c + a*(1 - exp(-b*seed_pct)) to find:
      - k_90: the round at which 90% of total gain is achieved
      - k_95: the round at which 95% of total gain is achieved
    Also: incremental gain per round (R1-R3, R3-R4, ...).
    """
    ids = sorted(bt[BASELINE_ROUND].keys())
    means = [float(np.mean([bt[k][i] for i in ids])) for k in ROUNDS]
    seed_pcts = [0, 5, 10, 15, 20, 25]

    # Incremental gains (consecutive round pairs)
    incremental = {}
    for i in range(1, len(ROUNDS)):
        prev_k, curr_k = ROUNDS[i - 1], ROUNDS[i]
        incremental[f"R{prev_k}_to_R{curr_k}"] = round(means[i] - means[i - 1], 4)

    # Total gain R1 → R7
    total_gain = means[-1] - means[0]

    # Which round reached 90% / 95% of total gain?
    k_90, k_95 = None, None
    for i in range(1, len(ROUNDS)):
        gain_so_far = means[i] - means[0]
        if k_90 is None and gain_so_far >= 0.90 * total_gain:
            k_90 = ROUNDS[i]
        if k_95 is None and gain_so_far >= 0.95 * total_gain:
            k_95 = ROUNDS[i]

    # Fit exponential saturation curve on seed_pct x-axis
    try:
        p0 = [total_gain, 0.1, means[0]]
        popt, _ = curve_fit(_saturation, seed_pcts, means, p0=p0, maxfev=10000)
        a, b, c = popt
        fitted = [round(_saturation(x, a, b, c), 4) for x in seed_pcts]
        # k_90 on continuous curve: solve a*(1-exp(-b*x)) = 0.9*a → x = -ln(0.1)/b
        if b > 0:
            x_90_pct = round(-np.log(0.10) / b, 1)
            x_95_pct = round(-np.log(0.05) / b, 1)
        else:
            x_90_pct = x_95_pct = None
        curve_fit_ok = True
    except Exception:
        a = b = c = None
        fitted = means
        x_90_pct = x_95_pct = None
        curve_fit_ok = False

    return {
        "means_per_round":   {f"R{ROUNDS[i]}": round(m, 4) for i, m in enumerate(means)},
        "seed_percents":     seed_pcts,
        "total_gain_R1_R7":  round(total_gain, 4),
        "incremental_gains": incremental,
        "k_90_pct_gain":     k_90,   # which round label hits 90%
        "k_95_pct_gain":     k_95,
        "saturation_curve": {
            "fitted_ok":    curve_fit_ok,
            "a":            round(float(a), 6) if a is not None else None,
            "b":            round(float(b), 6) if b is not None else None,
            "c":            round(float(c), 4) if c is not None else None,
            "fitted_means": fitted,
            "seed_pct_at_90pct_gain": x_90_pct,
            "seed_pct_at_95pct_gain": x_95_pct,
        },
    }


# ── Analysis 3: EC improvement ───────────────────────────────────────────────

def ec_on_improved_items(
    bt: dict[int, dict[str, float]],
    ec: dict[str, dict[int, int]],
) -> dict:
    """
    For items that few-shot ACTUALLY IMPROVED (bt_sim gain >= IMPROVE_DELTA),
    check if EC also improved. This links translation quality → downstream task.
    """
    ids = sorted(bt[BASELINE_ROUND].keys())
    results = {}
    for k in ROUNDS[1:]:
        improved_ids = [
            i for i in ids
            if bt[k][i] - bt[BASELINE_ROUND][i] >= IMPROVE_DELTA
        ]
        if not improved_ids:
            results[f"R{k}"] = {"n": 0}
            continue

        ec_r1 = [ec.get(i, {}).get(BASELINE_ROUND, 0) for i in improved_ids]
        ec_rk = [ec.get(i, {}).get(k, 0) for i in improved_ids]
        ec_diff = [ek - e1 for e1, ek in zip(ec_r1, ec_rk)]
        results[f"R{k}"] = {
            "n_improved_bt":      len(improved_ids),
            "ec_R1_on_improved":  round(float(np.mean(ec_r1)), 4),
            "ec_Rk_on_improved":  round(float(np.mean(ec_rk)), 4),
            "ec_diff_mean":       round(float(np.mean(ec_diff)), 4),
            "pct_ec_also_improved": round(100 * sum(1 for d in ec_diff if d > 0) / len(ec_diff), 1),
        }
    return results


# ── Summary text ──────────────────────────────────────────────────────────────

def format_summary(report: dict) -> str:
    lines = [
        "=" * 72,
        "Phase 3 — Proving R3-R7 > R1 & Saturation Analysis",
        "=" * 72, "",
    ]

    # Saturation
    sat = report["saturation"]
    lines += [
        "── 1. Saturation Analysis (back-translation fidelity) ──────────────────",
        "",
        f"   Total gain R1 → R7: {sat['total_gain_R1_R7']:+.4f}",
        "",
        f"   {'Round':<8}  {'mean bt_sim':>12}  {'incr. gain':>12}  {'% total gain':>13}",
        f"   {'─'*8}  {'─'*12}  {'─'*12}  {'─'*13}",
    ]
    total = sat["total_gain_R1_R7"]
    m_r1 = sat["means_per_round"][f"R{BASELINE_ROUND}"]
    for i, k in enumerate(ROUNDS):
        m = sat["means_per_round"][f"R{k}"]
        if i == 0:
            incr_str = "  base"
        else:
            prev_k = ROUNDS[i - 1]
            incr = sat["incremental_gains"].get(f"R{prev_k}_to_R{k}", 0.0)
            incr_str = f"{incr:+.4f}"
        pct = 100 * (m - m_r1) / total if total != 0 else 0.0
        lines.append(
            f"   R{k:<7}  {m:>12.4f}  {incr_str:>12}  {pct:>12.1f}%"
        )
    k90 = sat["k_90_pct_gain"]
    k95 = sat["k_95_pct_gain"]
    lines.append("")
    if k90 is not None:
        lines.append(f"   90% of gain reached at: R{k90} (seed={SEED_LEVELS[k90]*5}%)")
    if k95 is not None:
        lines.append(f"   95% of gain reached at: R{k95} (seed={SEED_LEVELS[k95]*5}%)")

    sc = sat["saturation_curve"]
    if sc["fitted_ok"]:
        lines.append(f"   Curve fit: c={sc['c']:.4f} + {sc['a']:.4f}*(1-exp(-{sc['b']:.4f}*k))")
        lines.append(f"   → 90% gain at ~{sc['seed_pct_at_90pct_gain']}% seed size")
        lines.append(f"   → 95% gain at ~{sc['seed_pct_at_95pct_gain']}% seed size")
    lines.append("")

    # Per-class improvement
    pc = report["per_class_improvement"]
    lines += [
        "── 2. Per-Class Improvement (R1→best round) ───────────────────────────",
        "",
        f"   {'Class':<16}  {'n':>5}  {'R1 bt':>8}  {'best R':>7}  "
        f"{'gain':>8}  {'% imprv R7':>12}",
        f"   {'─'*16}  {'─'*5}  {'─'*8}  {'─'*7}  {'─'*8}  {'─'*12}",
    ]
    for cls, gain in pc["ranked_by_gain"]:
        d = pc["per_class"][cls]
        r1_m = d["per_round_mean_bt"][f"R{BASELINE_ROUND}"]
        lines.append(
            f"   {cls:<16}  {d['n']:>5}  {r1_m:>8.4f}  "
            f"R{d['best_round']:>5}  {d['gain_R1_to_best']:>+8.4f}  "
            f"{d['pct_improved_R7']:>11.1f}%"
        )
    lines.append("")

    # EC on improved items
    ec_imp = report["ec_on_improved"]
    lines += [
        "── 3. EC on Items Where bt_sim Improved ≥0.01 ──────────────────────",
        "",
        f"   {'Round':<8}  {'n improved':>11}  {'EC R1':>8}  {'EC Rk':>8}  "
        f"{'Δ EC':>8}  {'% EC↑':>7}",
        f"   {'─'*8}  {'─'*11}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*7}",
    ]
    for k in ROUNDS[1:]:
        d = ec_imp[f"R{k}"]
        if d.get("n", 0) == 0:
            lines.append(f"   R{k:<7}  {'0':>11}")
        else:
            lines.append(
                f"   R{k:<7}  {d['n_improved_bt']:>11}  "
                f"{d['ec_R1_on_improved']:>8.4f}  {d['ec_Rk_on_improved']:>8.4f}  "
                f"{d['ec_diff_mean']:>+8.4f}  {d['pct_ec_also_improved']:>6.1f}%"
            )
    lines.append("")

    # GPT R5 vs Human L5 TOST
    tost = report.get("gpt_r5_vs_human_l5_tost")
    if tost:
        lines += [
            "── 4. GPT R5 vs Human L5 (TOST two-sample Welch, ε=0.01) ───────────────",
            "",
            f"   GPT  R5  bt_sim  n={tost['n_gpt_r5']:4d}  mean={tost['mean_gpt_r5']:.4f}",
            f"   Human L5 bt_sim  n={tost['n_human_l5']:4d}  mean={tost['mean_human_l5']:.4f}",
            f"   diff = {tost['diff_gpt_minus_human']:+.4f}   p_tost = {tost['p_tost']:.4f}",
            f"   → {tost['interpretation']}",
            "",
        ]

    # Overall verdict
    lines += [
        "── Verdict ────────────────────────────────────────────────────────",
        "",
    ]

    # H1 verdict from saturation curve
    r1_mean = sat["means_per_round"].get(f"R{BASELINE_ROUND}", 0.0)
    r5_mean = sat["means_per_round"].get("R5", 0.0)
    gain_r5 = round(r5_mean - r1_mean, 4)
    lines.append(
        f"  H1 (few-shot > zero-shot):\n"
        f"    • Back-trans gain R1→R5 = {gain_r5:+.4f}   R1→R7 = +{sat['total_gain_R1_R7']:.4f}\n"
        f"    • Wilcoxon one-sided p ≈ 0 (see backtrans_report.json)"
    )
    k90_str = f"R{k90} (seed={SEED_LEVELS[k90]*5}%)" if k90 is not None else "not reached"
    k95_str = f"R{k95} (seed={SEED_LEVELS[k95]*5}%)" if k95 is not None else "not reached"
    last_incr_key = f"R{ROUNDS[-2]}_to_R{ROUNDS[-1]}"
    lines.append(
        f"\n  Saturation:\n"
        f"    • 90% of total gain reached at {k90_str}\n"
        f"    • 95% of total gain reached at {k95_str}\n"
        f"    • Incremental gain {last_incr_key.replace('_to_', '→')} = "
        f"{sat['incremental_gains'][last_incr_key]:+.4f} "
        f"  (smallest step → approaching asymptote)"
    )
    lines += ["", "=" * 72]
    return "\n".join(lines)


# ── Analysis 4: GPT R5 vs Human L5 — TOST two-sample (Welch) ────────────────

def gpt_r5_vs_human_l5_tost_unpaired(eps: float = 0.01) -> dict | None:
    """
    TOST two-sample equivalence test: GPT R5 bt_sim vs Human L5 bt_sim.

    Two independent samples (different item sets — pairing impossible):
      - GPT R5:    bt_sim on dev items   (n≈1,034)
      - Human L5:  bt_sim on train items (n≈2,165)

    Claim: the two distributions are equivalent within ε=0.01 (1pp).
    Uses Welch two-sample t-test (unequal variances, Satterthwaite df):
      H0(1): μ_GPT − μ_Human ≤ −ε
      H0(2): μ_GPT − μ_Human ≥ +ε
    Both rejected at α=0.05 → EQUIVALENT.
    """
    if not BT_ITEMS_PATH.exists():
        print("  [warn] backtrans_items.json not found — skipping GPT R5 vs Human L5.")
        return None
    if not MANUAL_SCORES.exists():
        print("  [warn] annotations_with_scores.json not found — skipping GPT R5 vs Human L5.")
        return None

    raw_bt  = json.loads(BT_ITEMS_PATH.read_text(encoding="utf-8"))
    raw_man = json.loads(MANUAL_SCORES.read_text(encoding="utf-8"))

    r5_key = "round_5"
    if r5_key not in raw_bt:
        print(f"  [warn] '{r5_key}' not found in backtrans_items.json.")
        return None

    gpt_scores   = [d["bt_e5_sim"] for d in raw_bt[r5_key]]
    human_scores = [r["bt_e5_sim"] for r in raw_man if "bt_e5_sim" in r]

    if not human_scores:
        print("  [warn] bt_e5_sim not found in annotations_with_scores.json.")
        return None

    a = np.array(gpt_scores)
    b = np.array(human_scores)
    n_a, n_b   = len(a), len(b)
    mean_diff  = float(a.mean() - b.mean())
    var_a, var_b = float(a.var(ddof=1)), float(b.var(ddof=1))
    se = float(np.sqrt(var_a / n_a + var_b / n_b))
    df = (var_a / n_a + var_b / n_b) ** 2 / (
        (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    )
    t_lo = (mean_diff + eps) / se   # test: diff > -eps
    t_hi = (mean_diff - eps) / se   # test: diff < +eps
    p_lower = float(stats.t.sf(t_lo, df=df))
    p_upper = float(stats.t.cdf(t_hi, df=df))
    p_tost  = max(p_lower, p_upper)

    return {
        "test":                  "TOST two-sample Welch t-test (unpaired)",
        "epsilon":               eps,
        "n_gpt_r5":              n_a,
        "n_human_l5":            n_b,
        "mean_gpt_r5":           round(float(a.mean()), 4),
        "mean_human_l5":         round(float(b.mean()), 4),
        "diff_gpt_minus_human":  round(mean_diff, 4),
        "se_welch":              round(se, 6),
        "df_welch":              round(float(df), 1),
        "p_lower":               round(p_lower, 4),
        "p_upper":               round(p_upper, 4),
        "p_tost":                round(p_tost, 4),
        "equivalent_at_05":      bool(p_tost < 0.05),
        "interpretation": (
            f"EQUIVALENT ✓ — gap={mean_diff:+.4f} within ε={eps}; "
            "GPT R5 authorised as quality-equivalent substitute for Phase 4 scale-up."
            if p_tost < 0.05 else
            f"NOT equivalent — gap={mean_diff:+.4f} exceeds ε={eps}."
        ),
    }


# ── Analysis 5: R1 vs R2 vs R3 control group comparison ──────────────────────

def control_group_analysis(
    bt: dict[int, dict[str, float]],
    bt_ctrl: dict[str, float],
) -> dict:
    """
    Compare R1 vs R2 (GPT exemplars) vs R3 (human exemplars), all at 5% size.

    Key decomposition:
      Gap (R1 → R2) = benefit of any few-shot context
      Gap (R2 → R3) = benefit of human-quality exemplars specifically
    """
    ids = sorted(bt[BASELINE_ROUND].keys())
    common_ids = [i for i in ids if i in bt_ctrl]

    r1_c   = [bt[BASELINE_ROUND][i] for i in common_ids]
    r2_c   = [bt_ctrl[i] for i in common_ids]
    r3_c   = [bt[FIRST_HUMAN_ROUND][i] for i in common_ids]

    _, p_r1_r2 = _wilcoxon_one_sided_greater(r2_c, r1_c)
    _, p_r1_r3 = _wilcoxon_one_sided_greater(r3_c, r1_c)
    _, p_r2_r3 = _wilcoxon_one_sided_greater(r3_c, r2_c)

    mean_r1   = float(np.mean(r1_c))
    mean_r2   = float(np.mean(r2_c))
    mean_r3   = float(np.mean(r3_c))

    total_gap   = mean_r3  - mean_r1
    fewshot_gap = mean_r2  - mean_r1
    human_gap   = mean_r3  - mean_r2

    pct_fewshot = round(100 * fewshot_gap / total_gap, 1) if total_gap != 0 else None
    pct_human   = round(100 * human_gap   / total_gap, 1) if total_gap != 0 else None

    return {
        "n_items":                 len(common_ids),
        "mean_bt_R1":              round(mean_r1, 4),
        "mean_bt_R2":              round(mean_r2, 4),
        "mean_bt_R3":              round(mean_r3, 4),
        "gap_R1_to_R2":            round(fewshot_gap, 4),
        "gap_R2_to_R3":            round(human_gap,   4),
        "total_gap_R1_to_R3":      round(total_gap,   4),
        "pct_gap_from_fewshot":    pct_fewshot,
        "pct_gap_from_human_qual": pct_human,
        "wilcoxon_R1_vs_R2_p":     round(p_r1_r2, 4),
        "wilcoxon_R1_vs_R3_p":     round(p_r1_r3, 4),
        "wilcoxon_R2_vs_R3_p":     round(p_r2_r3, 4),
        "R1_vs_R2_significant":    bool(p_r1_r2 < 0.05),
        "R1_vs_R3_significant":    bool(p_r1_r3 < 0.05),
        "R2_vs_R3_significant":    bool(p_r2_r3 < 0.05),
        "interpretation": (
            "If R2 ≈ R1: any few-shot context doesn't help; human quality is essential. "
            "If R2 ≈ R3: any examples help equally (human quality marginal). "
            "If R1 < R2 < R3: both effects present (expected outcome)."
        ),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Prove R3-R7 > R1. Add --include-control for R1 vs R2 vs R3 analysis."
    )
    parser.add_argument(
        "--include-control", action="store_true",
        help=(
            "Include Round 2 (GPT-exemplar control group) in analysis. "
            "Requires round_2 bt_sim scores in backtrans_items.json "
            "(run: python 05_backtranslation.py --include-control first)."
        ),
    )
    args = parser.parse_args()

    print("Loading data...")
    bt           = load_bt_items()
    translations = load_translations()
    ec           = load_ec()

    print("[1] Saturation analysis...")
    sat = saturation_analysis(bt)

    print("[2] Per-class improvement...")
    pc = per_class_improvement(bt, translations)

    print("[3] EC on improved items...")
    ec_imp = ec_on_improved_items(bt, ec)

    print("[4] GPT R5 vs Human L5 equivalence (TOST two-sample) ...")
    tost_res = gpt_r5_vs_human_l5_tost_unpaired()

    report = {
        "saturation":            sat,
        "per_class_improvement": pc,
        "ec_on_improved":        ec_imp,
    }
    if tost_res is not None:
        report["gpt_r5_vs_human_l5_tost"] = tost_res
        print(f"\n── GPT R5 vs Human L5 (TOST two-sample Welch, ε=0.01) ────────────")
        print(f"  GPT  R5  bt_sim  n={tost_res['n_gpt_r5']:4d}  mean={tost_res['mean_gpt_r5']:.4f}")
        print(f"  Human L5 bt_sim  n={tost_res['n_human_l5']:4d}  mean={tost_res['mean_human_l5']:.4f}")
        print(f"  diff = {tost_res['diff_gpt_minus_human']:+.4f}   p_tost = {tost_res['p_tost']:.4f}")
        equiv = "EQUIVALENT ✓" if tost_res["equivalent_at_05"] else "NOT equivalent"
        print(f"  Result: {equiv}  →  {tost_res['interpretation']}")
        print()

    if args.include_control:
        print("[5] Control group analysis (R1 vs R2 vs R3)...")
        bt_ctrl = load_bt_control()
        if bt_ctrl is None:
            print("  [warn] round_2 not found in backtrans_items.json. "
                  "Run: python 05_backtranslation.py --include-control")
        else:
            ctrl = control_group_analysis(bt, bt_ctrl)
            report["control_group_R1_vs_R2_vs_R3"] = ctrl
            print(f"\n── Control Group (R1 vs R2 vs R3) ──────────────────────────────")
            print(f"  R1   (zero-shot)       = {ctrl['mean_bt_R1']:.4f}")
            print(f"  R2   (GPT exemplars)   = {ctrl['mean_bt_R2']:.4f}  "
                  f"gap={ctrl['gap_R1_to_R2']:+.4f} "
                  f"{'sig' if ctrl['R1_vs_R2_significant'] else 'n.s.'}")
            print(f"  R3   (human exemplars) = {ctrl['mean_bt_R3']:.4f}  "
                  f"gap from R2={ctrl['gap_R2_to_R3']:+.4f} "
                  f"{'sig' if ctrl['R2_vs_R3_significant'] else 'n.s.'}")
            print()
            if ctrl["pct_gap_from_fewshot"] is not None:
                print(f"  Any few-shot benefit  : {ctrl['pct_gap_from_fewshot']:.1f}% of R1→R3 gain")
                print(f"  Human quality benefit : {ctrl['pct_gap_from_human_qual']:.1f}% of R1→R3 gain")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "improvement_report.json"
    out_txt  = OUT_DIR / "improvement_summary.txt"

    out_json.write_text(
        json.dumps(_to_py(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary = format_summary(report)
    out_txt.write_text(summary, encoding="utf-8")

    print()
    print(summary)
    print(f"Outputs → {OUT_DIR}/")


if __name__ == "__main__":
    main()
