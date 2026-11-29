"""
C7b — prereg H1/H1b round tests on LLR for every language (Spider vi/es/tr, BIRD vi), from
results/revision/C5/llr_registry_items.jsonl. (BtSim versions follow once C19 exists.)

Per language × seed variant × LLR variant: paired Wilcoxon on items with defined LLR
  H1   r3 vs r2 (one-sided greater)      H1b  r2 vs r1 (two-sided)
  rk vs r1, k=3..7 (two-sided + one-sided greater), Holm within the family
Output: results/revision/C7/round_tests_llr_ml.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import holm, paired_continuous  # noqa: E402


def main():
    d = defaultdict(dict)  # (ds, lang, metric) -> system -> {key: llr}
    for l in open(ROOT / "results/revision/C5/llr_registry_items.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["llr"] is None:
            continue
        d[(r["ds"], r["lang"], f"{r['inv']}_{r['schema']}_{r['field']}")].setdefault(r["system"], {})[r["key"]] = r["llr"]

    def cmp(a, b):
        ks = sorted(set(a) & set(b))
        return paired_continuous([a[k] for k in ks], [b[k] for k in ks]) if len(ks) >= 10 else None

    rep = {}
    for (ds, lang, metric), sysm in d.items():
        variants = [v for v in ["_A", "_B"] if f"r5{v}" in sysm] or [""]
        for v in variants:
            res = {}
            if "r1" in sysm and "r2" in sysm:
                res["H1b_r2_vs_r1"] = cmp(sysm["r2"], sysm["r1"])
            if f"r3{v}" in sysm and "r2" in sysm:
                res["H1_r3_vs_r2"] = cmp(sysm[f"r3{v}"], sysm["r2"])
            fam2, famg = {}, {}
            for k in range(3, 8):
                s = f"r{k}{v}"
                if s in sysm and "r1" in sysm:
                    x = cmp(sysm[s], sysm["r1"])
                    res[f"{s}_vs_r1"] = x
                    fam2[s], famg[s] = x["wilcoxon_two_sided_p"], x["wilcoxon_greater_p"]
            res["holm_two_sided"], res["holm_greater"] = holm(fam2), holm(famg)
            res["means"] = {s: round(sum(m.values()) / len(m), 4) for s, m in sorted(sysm.items())
                            if s in ("r1", "r2") or s.startswith(tuple(f"r{k}{v}" for k in range(3, 8)))}
            rep[f"{ds}/{lang}{v}/{metric}"] = res
    out = ROOT / "results/revision/C7/round_tests_llr_ml.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    for k, r in rep.items():
        if "spider42_A_q" in k or "spider42_A_qe" in k:
            h1, h1b = r.get("H1_r3_vs_r2"), r.get("H1b_r2_vs_r1")
            print(f"{k:32s} H1 r3−r2={h1['diff']:+.4f} p>={h1['wilcoxon_greater_p']:.2g} | "
                  f"H1b r2−r1={h1b['diff']:+.4f} p={h1b['wilcoxon_two_sided_p']:.2g}" if h1 and h1b else k)


if __name__ == "__main__":
    main()
