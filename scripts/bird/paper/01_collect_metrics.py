"""
01_collect_metrics.py — Aggregate BIRD dev metrics for paper Table 1.

Reads all existing JSON result files and assembles the comparison table across
five translation methods on the BIRD dev set (n=1,534):

  Methods:
    MT           — MADLAD-400-3B-MT (machine translation baseline)
    Zero-shot    — GPT-4o-nano R1 (zero-shot, no exemplars)
    Few-shot GPT — GPT-4o-nano R2 (GPT-translated exemplars) [bt_sim/LLR = —]
    Few-shot Hum — GPT-4o-nano R5 (15% human seed, saturation)
    Hybrid       — OSS fine-tuned Qwen2.5-7B-Instruct (L3+GPT25+OSS corpus)

  Metrics collected:
    EA           — Execution Accuracy (NL2SQL judge: Qwen2.5-Coder-7B zero-shot)
    Back_Trans_Q — Back-translation BtSim on question field only
    Back_Trans_E — Back-translation BtSim on evidence field only (non-empty)
    LLR_Q        — Lexical Localization Rate (question field)
    Δ EA vs MT   — Execution Accuracy delta relative to MADLAD baseline

  Notes:
    - BIRD is dual-field: question + evidence both translated.
    - R2 bt_sim / LLR not available (GPT round 2 was not analysed separately).
    - bt_sim for MADLAD/OSS comes from btsim_by_method.json (03_compute_btsim.py).
    - bt_sim for R1/R5 comes from data/bird/gpt/analysis/backtrans_report.json.
    - LLR for MADLAD/OSS comes from quality_eval.json (question.llr field).
    - LLR for R1 from llr_report.json (key '1').
    - LLR for R5 from llr_report.json (key '5').
    - backtrans_report.json / llr_report.json use integer string keys ('1', '5', ...).
    - ea_summary.json is a dict keyed by 'r1', 'r2', 'r5', 'en' (not a list).

Outputs:
    data/bird/paper/metrics_table.csv
    data/bird/paper/metrics_table.tex
    data/bird/paper/metrics_table.json

Usage:
    python scripts/bird/paper/01_collect_metrics.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Input paths ──────────────────────────────────────────────────────────────

EA_SUMMARY       = ROOT / "data/bird/gpt/eval/ea_summary.json"
NL2SQL_REPORT    = ROOT / "data/bird/baselines/nl2sql_report.json"   # MADLAD EA
NL2SQL_VI        = ROOT / "data/bird/phase5/nl2sql_vi_report.json"   # OSS EA
BACKTRANS        = ROOT / "data/bird/gpt/analysis/backtrans_report.json"
LLR_REPORT       = ROOT / "data/bird/gpt/analysis/llr_report.json"
QUALITY_EVAL     = ROOT / "data/bird/baselines/quality_eval.json"    # MADLAD/R5/OSS llr
BTSIM_BY_METHOD  = ROOT / "data/bird/paper/btsim_by_method.json"     # from 03_compute_btsim.py

# ── Output paths ─────────────────────────────────────────────────────────────

OUT_DIR  = ROOT / "data/bird/paper"
OUT_CSV  = OUT_DIR / "metrics_table.csv"
OUT_TEX  = OUT_DIR / "metrics_table.tex"
OUT_JSON = OUT_DIR / "metrics_table.json"

NA = "—"


# ── Helpers ───────────────────────────────────────────────────────────────────

def load(path: Path) -> dict | list:
    with open(path) as f:
        return json.load(f)


def fmt(value: float | str, decimals: int = 4) -> str:
    if isinstance(value, str):
        return value
    return f"{value:.{decimals}f}"


def delta(a: float | str, b: float | str, decimals: int = 4) -> str:
    if isinstance(a, str) or isinstance(b, str):
        return NA
    d = a - b
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.{decimals}f}"


# ── Metric collection ─────────────────────────────────────────────────────────

def collect_ea(ea_summary: dict) -> dict[str, float | str]:
    """Return {method_key: ea} for rounds r1, r2, r5.

    BIRD ea_summary is a dict keyed by 'r1', 'r2', 'r5', 'en' etc.
    (not a list like Spider).
    """
    return {
        "r1": ea_summary.get("r1", {}).get("ea", NA),
        "r2": ea_summary.get("r2", {}).get("ea", NA),
        "r5": ea_summary.get("r5", {}).get("ea", NA),
    }


def collect_btsim_q(backtrans: dict, btsim_path: Path) -> dict[str, float | str]:
    """Return question-field back-translation BtSim per method.

    - R1, R5: from backtrans_report.json (keys '1', '5')
    - R2: not available → NA
    - MADLAD, OSS: from btsim_by_method.json (produced by 03_compute_btsim.py)
    """
    if btsim_path.exists():
        btsim_data = load(btsim_path)
        madlad_q = btsim_data.get("madlad", {}).get("mean_q", NA)
        oss_q    = btsim_data.get("oss",    {}).get("mean_q", NA)
    else:
        print(f"[info] {btsim_path.name} not found — run 03_compute_btsim.py first.")
        madlad_q = NA
        oss_q    = NA

    r1_entry = backtrans.get("1", {})
    r5_entry = backtrans.get("5", {})

    return {
        "madlad": madlad_q,
        "r1":     r1_entry.get("bt_e5_sim_question", {}).get("mean", NA),
        "r2":     NA,   # R2 not in backtrans_report for BIRD
        "r5":     r5_entry.get("bt_e5_sim_question", {}).get("mean", NA),
        "oss":    oss_q,
    }


def collect_btsim_e(backtrans: dict, btsim_path: Path) -> dict[str, float | str]:
    """Return evidence-field back-translation BtSim per method."""
    if btsim_path.exists():
        btsim_data = load(btsim_path)
        madlad_e = btsim_data.get("madlad", {}).get("mean_e", NA)
        oss_e    = btsim_data.get("oss",    {}).get("mean_e", NA)
    else:
        madlad_e = NA
        oss_e    = NA

    r1_entry = backtrans.get("1", {})
    r5_entry = backtrans.get("5", {})

    return {
        "madlad": madlad_e,
        "r1":     r1_entry.get("bt_e5_sim_evidence", {}).get("mean", NA),
        "r2":     NA,
        "r5":     r5_entry.get("bt_e5_sim_evidence", {}).get("mean", NA),
        "oss":    oss_e,
    }


def collect_llr_q(llr_report: dict, quality_eval: dict) -> dict[str, float | str]:
    """Return question-field LLR per method.

    - R1, R5: from llr_report.json (keys '1', '5')
    - R2: not available → NA
    - MADLAD, OSS: from quality_eval.json (question.llr field)
    """
    qe_llr = quality_eval.get("question", {}).get("llr", {})

    r1_entry = llr_report.get("1", {})
    r5_entry = llr_report.get("5", {})

    return {
        "madlad": qe_llr.get("madlad",     {}).get("mean", NA),
        "r1":     r1_entry.get("llr_question", {}).get("mean", NA),
        "r2":     NA,   # R2 not in llr_report for BIRD
        "r5":     r5_entry.get("llr_question", {}).get("mean", NA),
        "oss":    qe_llr.get("oss_hybrid", {}).get("mean", NA),
    }


# ── Build rows ────────────────────────────────────────────────────────────────

ROWS = [
    # (display label, method_key, description)
    ("MT",            "madlad", "MADLAD-400-3B (machine translation)"),
    ("Zero-shot",     "r1",     "GPT R1 — zero-shot, no exemplars"),
    ("Few-shot (GPT)","r2",     "GPT R2 — GPT-translated exemplars"),
    ("Few-shot (Hum)","r5",     "GPT R5 — 15% human seed (saturation)"),
    ("Hybrid (Ours)", "oss",    "OSS Qwen2.5-7B fine-tuned on hybrid corpus"),
]


def build_table(
    ea_by_round: dict,
    madlad_ea: float,
    oss_ea: float,
    bt_q: dict,
    bt_e: dict,
    llr_q: dict,
) -> list[dict]:
    ea_map = {
        "madlad": madlad_ea,
        "r1":     ea_by_round["r1"],
        "r2":     ea_by_round["r2"],
        "r5":     ea_by_round["r5"],
        "oss":    oss_ea,
    }
    mt_ea = madlad_ea

    rows = []
    for label, key, desc in ROWS:
        ea_val = ea_map.get(key, NA)
        row = {
            "method":        label,
            "description":   desc,
            "EA":            ea_val,
            "Back_Trans_Q":  bt_q.get(key, NA),
            "Back_Trans_E":  bt_e.get(key, NA),
            "LLR_Q":         llr_q.get(key, NA),
            "Delta_EA_MT":   delta(ea_val, mt_ea) if key != "madlad" else "0.0000",
        }
        rows.append(row)
    return rows


# ── Output writers ────────────────────────────────────────────────────────────

def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["method", "EA", "Back_Trans_Q", "Back_Trans_E", "LLR_Q", "Delta_EA_MT"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                c: fmt(row[c]) if isinstance(row[c], float) else row[c]
                for c in cols
            })
    print(f"[out] CSV  → {path}")


def write_tex(rows: list[dict], path: Path) -> None:
    """Write booktabs LaTeX tabular for direct inclusion in paper."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def cell(v: float | str, d: int = 4) -> str:
        return fmt(v, d) if isinstance(v, float) else v

    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        (
            r"\textbf{Method} & \textbf{EA}"
            r" & \textbf{BtSim-Q} & \textbf{BtSim-E}"
            r" & \textbf{LLR-Q} & \textbf{$\Delta$ EA vs MT} \\"
        ),
        r"\midrule",
    ]
    for row in rows:
        cells = [
            row["method"],
            cell(row["EA"]),
            cell(row["Back_Trans_Q"]),
            cell(row["Back_Trans_E"]),
            cell(row["LLR_Q"]),
            cell(row["Delta_EA_MT"]),
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[out] LaTeX → {path}")


def write_json(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"[out] JSON  → {path}")


# ── Pretty-print ──────────────────────────────────────────────────────────────

def print_table(rows: list[dict]) -> None:
    cols = ["method", "EA", "Back_Trans_Q", "Back_Trans_E", "LLR_Q", "Delta_EA_MT"]
    w = [max(len(c), max(len(fmt(r[c]) if isinstance(r[c], float) else r[c])
             for r in rows)) for c in cols]
    sep = "  ".join("-" * wi for wi in w)
    header = "  ".join(c.ljust(wi) for c, wi in zip(cols, w))
    print(f"\n{header}")
    print(sep)
    for row in rows:
        vals = [fmt(row[c]) if isinstance(row[c], float) else row[c] for c in cols]
        print("  ".join(v.ljust(wi) for v, wi in zip(vals, w)))


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("[load] Reading result files …")

    ea_summary   = load(EA_SUMMARY)
    nl2sql_rep   = load(NL2SQL_REPORT)
    nl2sql_vi    = load(NL2SQL_VI)
    backtrans    = load(BACKTRANS)
    llr_report   = load(LLR_REPORT)
    quality_eval = load(QUALITY_EVAL)

    madlad_ea = nl2sql_rep["ea_overall"]["mean"]   # 0.2712
    oss_ea    = nl2sql_vi["ea"]["mean"]            # 0.3175

    ea_rounds = collect_ea(ea_summary)
    bt_q  = collect_btsim_q(backtrans, BTSIM_BY_METHOD)
    bt_e  = collect_btsim_e(backtrans, BTSIM_BY_METHOD)
    llr_q = collect_llr_q(llr_report, quality_eval)

    rows = build_table(ea_rounds, madlad_ea, oss_ea, bt_q, bt_e, llr_q)

    print_table(rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(rows, OUT_CSV)
    write_tex(rows, OUT_TEX)
    write_json(rows, OUT_JSON)


if __name__ == "__main__":
    main()
