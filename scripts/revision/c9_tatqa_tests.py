"""
C9 — TAT-QA paired tests on existing GPT-backbone results (data/tat_qa/phase5/results_gpt.json).

Conditions: mt, zeroshot, gpt_r5, oss. Per item: EM (binary), F1 (continuous).
Comparisons (first − second): oss−gpt_r5, mt−gpt_r5, zeroshot−gpt_r5, oss−mt, oss−zeroshot.
EM → paired_binary (+ non-inferiority at δ = 50% of (gpt_r5 − mt) EM gap);
F1 → paired_continuous. Also overall and by answer_type, and count of items whose
translation was empty (eval script fell back to the English question).

Output: results/revision/C9/tatqa_tests.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import noninferiority, paired_binary, paired_continuous  # noqa: E402

OUT = ROOT / "results/revision/C9"
SRC = {"mt": "data/tat_qa/baselines/madlad_dev.json",
       "zeroshot": "data/tat_qa/gpt/dev_rounds/round_1/translations.json",
       "gpt_r5": "data/tat_qa/gpt/dev_rounds/round_5/translations.json",
       "oss": "data/tat_qa/oss/oss_dev.json"}


def J(p):
    return json.loads((ROOT / p).read_text())


def main():
    res = J("data/tat_qa/phase5/results_gpt.json")
    per = {c: {r["id"]: r for r in items} for c, items in res["per_item"].items()}
    dev = {r["id"]: r for r in J("data/tat_qa/extracted/dev.json")}
    empty = {c: sorted(r["id"] for r in J(p) if not (r.get("question_vi") or "").strip()) for c, p in SRC.items()}
    ids = sorted(set.intersection(*[set(v) for v in per.values()]))
    rep = {"n": len(ids), "backbone": res.get("model"), "empty_translation_fallback_en": empty,
           "means": {c: {"em": round(sum(per[c][i]["em"] for i in ids) / len(ids), 4),
                         "f1": round(sum(per[c][i]["f1"] for i in ids) / len(ids), 4)} for c in per},
           "paired": {}, "by_answer_type": {}}
    delta = (rep["means"]["gpt_r5"]["em"] - rep["means"]["mt"]["em"]) / 2
    rep["noninferiority_delta_em"] = round(delta, 4)
    comps = [("oss", "gpt_r5"), ("mt", "gpt_r5"), ("zeroshot", "gpt_r5"), ("oss", "mt"), ("oss", "zeroshot")]
    for a, b in comps:
        em_a = [int(per[a][i]["em"]) for i in ids]
        em_b = [int(per[b][i]["em"]) for i in ids]
        rep["paired"][f"{a}_vs_{b}"] = {
            "em": paired_binary(em_a, em_b),
            "f1": paired_continuous([per[a][i]["f1"] for i in ids], [per[b][i]["f1"] for i in ids]),
        }
    rep["paired"]["oss_vs_gpt_r5"]["em_noninferiority"] = noninferiority(
        [int(per["oss"][i]["em"]) for i in ids], [int(per["gpt_r5"][i]["em"]) for i in ids], delta)["noninferior"]
    groups = defaultdict(list)
    for i in ids:
        groups[dev.get(i, {}).get("answer_type", "NA")].append(i)
    for g, gi in groups.items():
        rep["by_answer_type"][g] = {
            "n": len(gi),
            "em": {c: round(sum(per[c][i]["em"] for i in gi) / len(gi), 4) for c in per},
            "oss_vs_gpt_r5_em": paired_binary([int(per["oss"][i]["em"]) for i in gi],
                                              [int(per["gpt_r5"][i]["em"]) for i in gi]),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tatqa_tests.json").write_text(json.dumps(rep, indent=1))
    print("n", rep["n"], "backbone", rep["backbone"], "empty", {c: len(v) for c, v in empty.items()})
    print("means", rep["means"])
    for c, r in rep["paired"].items():
        e, f = r["em"], r["f1"]
        print(f"{c:18s} EM {e['diff']:+.4f} 95%N={e['ci']['95']['newcombe']} McN p={e['mcnemar']['p']:.3g} | "
              f"F1 {f['diff']:+.4f} 95%={f['ci']['95']['t']} p={f['wilcoxon_two_sided_p']:.3g}")
    print("NI delta", rep["noninferiority_delta_em"], rep["paired"]["oss_vs_gpt_r5"]["em_noninferiority"])


if __name__ == "__main__":
    main()
