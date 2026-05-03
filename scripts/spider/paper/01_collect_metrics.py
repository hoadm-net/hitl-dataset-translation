"""
01_collect_metrics.py — Aggregate Spider dev metrics for paper Table 1.

Reads all existing JSON result files and assembles the comparison table across
five translation methods on the Spider dev set (n=1,034):

  Methods:
    MT           — MADLAD-400-3B-MT (machine translation baseline)
    Zero-shot    — GPT-4o-nano R1 (zero-shot, no exemplars)
    Few-shot GPT — GPT-4o-nano R2 (GPT-translated exemplars)
    Few-shot Hum — GPT-4o-nano R5 (15% human seed, k* saturation point)
    Hybrid       — OSS fine-tuned Qwen2.5-7B-Instruct (L3+GPT25+OSS corpus)

  Metrics collected:
    EA           — Execution Accuracy (NL2SQL judge: Qwen2.5-Coder-7B zero-shot)

    Embedding Sim — Direct cross-lingual e5_sim EN↔VI (loaded from
                    data/spider/paper/e5sim_by_method.json if produced by
                    02_compute_e5sim.py; otherwise "—")
    Back-Trans   — Back-translation bt_sim (Helsinki opus-mt-vi-en + e5-large)
    LLR          — Lexical Localization Rate (fraction of domain terms translated)
    Δ EA vs MT   — Execution Accuracy delta relative to MADLAD baseline

Outputs:
    data/spider/paper/metrics_table.csv   — machine-readable
    data/spider/paper/metrics_table.tex   — LaTeX tabular (booktabs)
    data/spider/paper/metrics_table.json  — raw dict for downstream scripts

Usage:
    python scripts/spider/paper/01_collect_metrics.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Input paths ──────────────────────────────────────────────────────────────

EA_SUMMARY      = ROOT / "data/spider/gpt/eval/ea_summary.json"
NL2SQL_REPORT   = ROOT / "data/spider/baselines/nl2sql_report.json"   # MADLAD EA
NL2SQL_VI       = ROOT / "data/spider/phase5/nl2sql_vi_report.json"   # OSS EA
BACKTRANS       = ROOT / "data/spider/gpt/analysis/backtrans_report.json"
LLR_REPORT      = ROOT / "data/spider/gpt/analysis/llr_report.json"
QUALITY_EVAL    = ROOT / "data/spider/baselines/quality_eval.json"    # MADLAD/R5/OSS bt_sim + LLR
E5SIM_BY_METHOD  = ROOT / "data/spider/paper/e5sim_by_method.json"    # from 02_compute_e5sim.py
BTSIM_BY_METHOD  = ROOT / "data/spider/paper/btsim_by_method.json"    # from 03_compute_btsim.py

# ── Output paths ─────────────────────────────────────────────────────────────

OUT_DIR = ROOT / "data/spider/paper"
OUT_CSV = OUT_DIR / "metrics_table.csv"
OUT_TEX = OUT_DIR / "metrics_table.tex"
OUT_JSON = OUT_DIR / "metrics_table.json"

NA = "—"


# ── Helpers ──────────────────────────────────────────────────────────────────

def load(path: Path) -> dict | list:
    with open(path) as f:
        return json.load(f)


def fmt(value: float | str, decimals: int = 4) -> str:
    if isinstance(value, str):
        return value
    return f"{value:.{decimals}f}"


def delta(a: float | str, b: float | str, decimals: int = 4) -> str:
    """Return signed difference a - b formatted as string."""
    if isinstance(a, str) or isinstance(b, str):
        return NA
    d = a - b
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.{decimals}f}"


# ── Metric collection ─────────────────────────────────────────────────────────

def collect_ea(ea_summary: list[dict]) -> dict[str, float | str]:
    """Return {round_label: ea} for rounds en, r1, r2, r5."""
    by_round: dict[str, float] = {r["round"]: r["ea"] for r in ea_summary}
    return {
        "en":   by_round.get("en", NA),
        "r1":   by_round.get("r1", NA),
        "r2":   by_round.get("r2", NA),
        "r5":   by_round.get("r5", NA),
    }


def collect_btsim(backtrans: dict, btsim_path: Path) -> dict[str, float | str]:
    """Return real back-translation fidelity per method.

    - R1, R2, R5: backtrans_report.json aggregate_by_round
      (Phase 3 already computed VI→EN→e5_sim for GPT rounds)
    - MADLAD, OSS: btsim_by_method.json (from 03_compute_btsim.py)
      quality_eval.json "bt_sim" field is actually direct e5_sim, NOT back-translation.
    """
    by_round = backtrans.get("aggregate_by_round", {})

    # Load MADLAD/OSS real bt_sim (show NA if 03_compute_btsim.py hasn't been run yet)
    if btsim_path.exists():
        btsim_data = load(btsim_path)
        madlad_bt = btsim_data.get("madlad", {}).get("mean", NA)
        oss_bt    = btsim_data.get("oss",    {}).get("mean", NA)
    else:
        print(f"[info] {btsim_path.name} not found — run 03_compute_btsim.py to fill MADLAD/OSS Back-Trans column.")
        madlad_bt = NA
        oss_bt    = NA

    return {
        "madlad": madlad_bt,
        "r1":     by_round.get("round_1", {}).get("bt_e5_sim_mean", NA),
        "r2":     by_round.get("round_2", {}).get("bt_e5_sim_mean", NA),
        "r5":     by_round.get("round_5", {}).get("bt_e5_sim_mean", NA),
        "oss":    oss_bt,
    }


def collect_llr(llr_report: dict, quality_eval: dict) -> dict[str, float | str]:
    """Return LLR means per method.

    - R1, R2: llr_report.json aggregate_by_round (n_valid basis)
    - MADLAD, R5, OSS: quality_eval.json llr (same n_valid=664 basis for comparability)
    """
    by_round = llr_report.get("aggregate_by_round", {})
    qe_llr = quality_eval.get("question", {}).get("llr", {})
    # Fall back to top-level llr key if question-level is absent
    if not qe_llr:
        qe_llr = quality_eval.get("llr", {})
    return {
        "madlad": qe_llr.get("madlad", {}).get("mean", NA),
        "r1":     by_round.get("round_1", {}).get("mean_llr", NA),
        "r2":     by_round.get("round_2", {}).get("mean_llr", NA),
        "r5":     qe_llr.get("gpt_r5", {}).get("mean", NA),
        "oss":    qe_llr.get("oss_hybrid", {}).get("mean", NA),
    }


def collect_e5sim(path: Path) -> dict[str, float | str]:
    """Load e5_sim per method if file exists, else return NA for all."""
    if not path.exists():
        print(f"[info] {path.name} not found — run 02_compute_e5sim.py to fill Embedding Sim column.")
        return {k: NA for k in ("madlad", "r1", "r2", "r5", "oss")}
    data = load(path)
    return {
        "madlad": data.get("madlad", {}).get("mean", NA),
        "r1":     data.get("r1",     {}).get("mean", NA),
        "r2":     data.get("r2",     {}).get("mean", NA),
        "r5":     data.get("r5",     {}).get("mean", NA),
        "oss":    data.get("oss",    {}).get("mean", NA),
    }


# ── Build rows ────────────────────────────────────────────────────────────────

ROWS = [
    # (label, method_key, description)
    ("MT",            "madlad", "MADLAD-400-3B (machine translation)"),
    ("Zero-shot",     "r1",     "GPT R1 — zero-shot, no exemplars"),
    ("Few-shot (GPT)","r2",     "GPT R2 — GPT-translated exemplars"),
    ("Few-shot (Hum)","r5",     "GPT R5 — 15% human seed (k* saturation)"),
    ("Hybrid (Ours)", "oss",    "OSS Qwen2.5-7B fine-tuned on hybrid corpus"),
]


def build_table(
    ea_by_round: dict,
    madlad_ea: float,
    oss_ea: float,
    bt: dict,
    llr: dict,
    e5: dict,
) -> list[dict]:
    ea_map = {
        "madlad": madlad_ea,
        "r1":     ea_by_round["r1"],
        "r2":     ea_by_round["r2"],
        "r5":     ea_by_round["r5"],
        "oss":    oss_ea,
    }
    mt_ea = madlad_ea  # Δ reference

    rows = []
    for label, key, desc in ROWS:
        ea_val  = ea_map.get(key, NA)
        row = {
            "method":       label,
            "description":  desc,
            "EA":           ea_val,
            "Emb_Sim":      e5.get(key, NA),
            "Back_Trans":   bt.get(key, NA),
            "LLR":          llr.get(key, NA),
            "Delta_EA_MT":  delta(ea_val, mt_ea) if key != "madlad" else "0.0000",
        }
        rows.append(row)
    return rows


# ── Output writers ────────────────────────────────────────────────────────────

def write_csv(rows: list[dict], path: Path) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["method", "EA", "Emb_Sim", "Back_Trans", "LLR", "Delta_EA_MT"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: fmt(row[c]) if isinstance(row[c], float) else row[c] for c in cols})
    print(f"[out] CSV  → {path}")


def write_tex(rows: list[dict], path: Path) -> None:
    """Write booktabs LaTeX tabular suitable for direct inclusion in paper."""
    path.parent.mkdir(parents=True, exist_ok=True)
    col_spec = "l" + "r" * 5  # method + 5 metric columns

    def cell(v: float | str, d: int = 4) -> str:
        return fmt(v, d) if isinstance(v, float) else v

    lines = [
        r"\begin{tabular}{" + col_spec + "}",
        r"\toprule",
        r"\textbf{Method} & \textbf{EA}"
        r"& \textbf{Emb. Sim} & \textbf{Back-Trans} & \textbf{LLR} "
        r"& \textbf{$\Delta$ EA vs MT} \\",
        r"\midrule",
    ]
    for row in rows:
        cells = [
            row["method"],
            cell(row["EA"]),
            cell(row["Emb_Sim"]),
            cell(row["Back_Trans"]),
            cell(row["LLR"]),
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


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("[load] Reading result files …")
    ea_summary   = load(EA_SUMMARY)
    nl2sql_rep   = load(NL2SQL_REPORT)
    nl2sql_vi    = load(NL2SQL_VI)
    backtrans    = load(BACKTRANS)
    llr_report   = load(LLR_REPORT)
    quality_eval = load(QUALITY_EVAL)

    madlad_ea = nl2sql_rep["ea_overall"]["mean"]          # 0.6248
    oss_ea    = nl2sql_vi["ea"]["mean"]                   # 0.7050
    ea_rounds = collect_ea(ea_summary)

    bt  = collect_btsim(backtrans, BTSIM_BY_METHOD)
    llr = collect_llr(llr_report, quality_eval)
    e5  = collect_e5sim(E5SIM_BY_METHOD)

    rows = build_table(ea_rounds, madlad_ea, oss_ea, bt, llr, e5)

    print("\n── Spider Dev Metrics Table ─────────────────────────────────────")
    header = f"{'Method':<18} {'EA':>8} {'EmbSim':>8} {'BtSim':>8} {'LLR':>8} {'ΔEA vs MT':>11}"
    print(header)
    print("─" * len(header))
    for row in rows:
        print(
            f"{row['method']:<18}"
            f" {fmt(row['EA']):>8}"
            f" {fmt(row['Emb_Sim']):>8}"
            f" {fmt(row['Back_Trans']):>8}"
            f" {fmt(row['LLR']):>8}"
            f" {fmt(row['Delta_EA_MT']):>11}"
        )
    print()

    write_csv(rows, OUT_CSV)
    write_tex(rows, OUT_TEX)
    write_json(rows, OUT_JSON)


if __name__ == "__main__":
    main()
