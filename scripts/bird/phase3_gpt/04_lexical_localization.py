"""
04_lexical_localization.py — BIRD Dual-Field Lexical Localization Analysis
===========================================================================
Measures how "natural" (localized into Vietnamese) the translations are across
rounds R1–R7 for BOTH question and evidence fields.

Core metric: Lexical Localization Rate (LLR)
  LLR = 1 – (retained_english_terms / localizable_en_terms)
  
Higher LLR → more terms translated to Vietnamese (more natural/localized)

BIRD-specific:
  - Compute LLR separately for question and evidence
  - Combined LLR = average(LLR_question, LLR_evidence) weighted by text length
  - Empty evidence: LLR_evidence = 1.0 (perfect, no English to retain)

Outputs → data/bird/gpt/analysis/:
  llr_report.json    machine-readable results per round
  llr_summary.txt    human-readable summary

Usage:
  python scripts/bird/phase3_gpt/04_lexical_localization.py
"""

import json
import re
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.parent.parent
DEV_EXTRACTED = ROOT / "data/bird/dev/dev.json"
DEV_ROUNDS = ROOT / "data/bird/gpt/dev_rounds"
OUT_DIR = ROOT / "data/bird/gpt/analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROUNDS = [1, 3, 4, 5, 6, 7]

# ── Localizable terms ──────────────────────────────────────────────────────
LOCALIZABLE = {
    # Personal/demographic
    "name": "tên", "names": "tên", "age": "tuổi", "gender": "giới tính",
    "salary": "lương", "weight": "cân nặng", "height": "chiều cao",
    # Geography
    "country": "quốc gia", "countries": "quốc gia", "city": "thành phố",
    "cities": "thành phố", "state": "bang/tỉnh", "region": "khu vực",
    # Time
    "year": "năm", "years": "năm", "date": "ngày", "month": "tháng",
    # Contact
    "email": "email", "address": "địa chỉ", "phone": "điện thoại",
    # Organization
    "department": "phòng ban", "position": "chức vụ", "budget": "ngân sách",
    # Domain
    "student": "học sinh/sinh viên", "students": "học sinh/sinh viên",
    "teacher": "giáo viên", "price": "giá", "population": "dân số",
    "area": "diện tích", "description": "mô tả", "status": "trạng thái",
    # BIRD-specific
    "account": "tài khoản", "balance": "số dư", "transaction": "giao dịch",
    "customer": "khách hàng", "product": "sản phẩm", "order": "đơn hàng",
    "amount": "số tiền", "total": "tổng", "average": "trung bình",
    "percentage": "tỷ lệ phần trăm", "rate": "tỷ lệ", "count": "số lượng",
}

SQL_NOISE = re.compile(
    r'\b(SELECT|FROM|WHERE|JOIN|GROUP|HAVING|ORDER|LIMIT|AND|OR|NOT|IN|AS|COUNT|SUM|AVG|MAX|MIN)\b',
    re.IGNORECASE
)


def tokens(text: str) -> set[str]:
    """Extract lowercase word tokens, excluding SQL keywords."""
    clean = SQL_NOISE.sub(" ", text)
    return set(re.findall(r'\b([a-z]{3,})\b', clean.lower()))


def localizable_in_text(text: str) -> set[str]:
    """Return localizable terms that appear in text."""
    tok = tokens(text)
    return {term for term in LOCALIZABLE if term in tok}


def compute_llr(en_text: str, vi_text: str) -> float:
    """Compute LLR for a single text pair."""
    if not en_text.strip():
        return 1.0  # No English → perfect localization
    
    localizable = localizable_in_text(en_text)
    if not localizable:
        return 1.0  # No localizable terms → 100% localized
    
    vi_tok = tokens(vi_text)
    retained = sum(1 for term in localizable if term in vi_tok)
    return 1.0 - (retained / len(localizable))


def compute_item_llr(item: dict) -> dict:
    """Compute LLR metrics for both question and evidence."""
    llr_q = compute_llr(item["question"], item.get("question_vi", ""))
    
    # Evidence LLR
    evidence = item.get("evidence", "")
    evidence_vi = item.get("evidence_vi", "")
    if not evidence.strip():
        llr_e = 1.0  # Empty evidence → perfect
    else:
        llr_e = compute_llr(evidence, evidence_vi)
    
    # Combined (simple average for now)
    llr_combined = (llr_q + llr_e) / 2.0
    
    return {
        "llr_question": round(llr_q, 4),
        "llr_evidence": round(llr_e, 4),
        "llr_combined": round(llr_combined, 4),
    }


def main():
    # Load dev set
    raw_dev = json.loads(Path(DEV_EXTRACTED).read_text(encoding="utf-8"))
    dev_map = {
        it.get("id", f"bird-dev-{i:05d}"): {
            "id": it.get("id", f"bird-dev-{i:05d}"),
            "question": it["question"],
            "evidence": it.get("evidence", ""),
        }
        for i, it in enumerate(raw_dev)
    }
    print(f"[llr] Loaded {len(dev_map)} dev items")

    # Process each round
    all_results = []
    for k in ROUNDS:
        round_path = DEV_ROUNDS / f"round_{k}" / "translations.json"
        if not round_path.exists():
            print(f"[llr] Round {k} not found: {round_path}")
            continue

        translations = json.loads(round_path.read_text(encoding="utf-8"))
        print(f"[llr] Round {k}: {len(translations)} items")

        for trans in translations:
            item_id = trans["id"]
            original = dev_map.get(item_id)
            if not original:
                continue

            item = {
                "id": item_id,
                "round": str(k),
                "question": original["question"],
                "evidence": original["evidence"],
                "question_vi": trans.get("question_vi", ""),
                "evidence_vi": trans.get("evidence_vi", ""),
            }
            
            llr_metrics = compute_item_llr(item)
            all_results.append({**item, **llr_metrics})

    # Save per-item results
    items_path = OUT_DIR / "llr_items.json"
    items_path.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[llr] Saved {len(all_results)} items → {items_path}")

    # Aggregate by round
    by_round = defaultdict(list)
    for item in all_results:
        by_round[item["round"]].append(item)

    report = {}
    for rnd, items in sorted(by_round.items()):
        llr_q = [it["llr_question"] for it in items]
        llr_e = [it["llr_evidence"] for it in items]
        llr_c = [it["llr_combined"] for it in items]

        report[rnd] = {
            "n": len(items),
            "llr_question": {
                "mean": round(float(np.mean(llr_q)), 4),
                "median": round(float(np.median(llr_q)), 4),
                "std": round(float(np.std(llr_q)), 4),
            },
            "llr_evidence": {
                "mean": round(float(np.mean(llr_e)), 4),
                "median": round(float(np.median(llr_e)), 4),
                "std": round(float(np.std(llr_e)), 4),
            },
            "llr_combined": {
                "mean": round(float(np.mean(llr_c)), 4),
                "median": round(float(np.median(llr_c)), 4),
                "std": round(float(np.std(llr_c)), 4),
            },
        }

    # Statistical tests vs R1
    if "1" in by_round:
        r1_map = {it["id"]: it for it in by_round["1"]}
        tests = {}

        for rnd, items in sorted(by_round.items()):
            if rnd == "1":
                continue

            matched_r1_q, matched_rk_q = [], []
            matched_r1_e, matched_rk_e = [], []
            matched_r1_c, matched_rk_c = [], []

            for item in items:
                if item["id"] in r1_map:
                    matched_r1_q.append(r1_map[item["id"]]["llr_question"])
                    matched_rk_q.append(item["llr_question"])
                    matched_r1_e.append(r1_map[item["id"]]["llr_evidence"])
                    matched_rk_e.append(item["llr_evidence"])
                    matched_r1_c.append(r1_map[item["id"]]["llr_combined"])
                    matched_rk_c.append(item["llr_combined"])

            if len(matched_r1_q) > 10:
                try:
                    stat_q, p_q = wilcoxon(matched_r1_q, matched_rk_q, alternative="two-sided")
                    stat_e, p_e = wilcoxon(matched_r1_e, matched_rk_e, alternative="two-sided")
                    stat_c, p_c = wilcoxon(matched_r1_c, matched_rk_c, alternative="two-sided")
                except:
                    stat_q, p_q = float("nan"), 1.0
                    stat_e, p_e = float("nan"), 1.0
                    stat_c, p_c = float("nan"), 1.0

                tests[f"r1_vs_r{rnd}"] = {
                    "n_matched": len(matched_r1_q),
                    "question": {
                        "mean_diff": round(float(np.mean(matched_rk_q)) - float(np.mean(matched_r1_q)), 4),
                        "wilcoxon_stat": float(stat_q),
                        "p_value": float(p_q),
                    },
                    "evidence": {
                        "mean_diff": round(float(np.mean(matched_rk_e)) - float(np.mean(matched_r1_e)), 4),
                        "wilcoxon_stat": float(stat_e),
                        "p_value": float(p_e),
                    },
                    "combined": {
                        "mean_diff": round(float(np.mean(matched_rk_c)) - float(np.mean(matched_r1_c)), 4),
                        "wilcoxon_stat": float(stat_c),
                        "p_value": float(p_c),
                    },
                }

        report["statistical_tests"] = tests

    # Save report
    report_path = OUT_DIR / "llr_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[llr] Report saved → {report_path}")

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY: Lexical Localization Rate (LLR)")
    print(f"{'='*60}")
    for rnd in sorted(by_round.keys(), key=lambda x: int(x)):
        r = report[rnd]
        print(f"Round {rnd}:")
        print(f"  Question: {r['llr_question']['mean']:.4f} ± {r['llr_question']['std']:.4f}")
        print(f"  Evidence: {r['llr_evidence']['mean']:.4f} ± {r['llr_evidence']['std']:.4f}")
        print(f"  Combined: {r['llr_combined']['mean']:.4f} ± {r['llr_combined']['std']:.4f}")
    print()


if __name__ == "__main__":
    main()
