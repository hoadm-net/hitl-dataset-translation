"""
C32 — the prereg-v1 BtSim tests that were still missing for es/tr (vi included for one uniform table),
from the C19 BtSim items (two back-translators: opus-mt, NLLB-200-600M).

Per language × seed variant × back-translator (Spider dev):
  H1   r3 vs r2, Wilcoxon one-sided greater         H1b  r2 vs r1, two-sided
  rk vs r1, k = 3..7, two-sided and one-sided; Holm within the family; ceiling-corrected version
       (items with r1 BtSim < 0.99), as for vi in C7
  TOST hybrid students vs r5 (paired t, ε = 0.01)
Output: results/revision/C7/round_tests_btsim_ml.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import holm, paired_continuous, tost_paired  # noqa: E402

R = ROOT / "results/revision"
CEIL = 0.99
EPS = 0.01


def cmp(a: dict, b: dict, keep=None):
    ks = set(a) & set(b)
    if keep is not None:
        ks &= set(keep)
    ks = sorted(ks)
    return paired_continuous([a[k] for k in ks], [b[k] for k in ks]) if len(ks) >= 10 else None


def main():
    d = defaultdict(dict)  # (lang, bt) -> system -> key -> value
    for f in sorted((R / "C19").glob("btsim_*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r["ds"] == "spider" and r["split"] == "dev" and r["field"] == "q":
                d[(r["lang"], r["backtranslator"])].setdefault(r["system"], {})[r["key"]] = r["bt"]
    rep = {"ceiling": CEIL, "tost_eps": EPS, "source": "results/revision/C19/btsim_*.jsonl"}
    for (lang, bt), sysm in sorted(d.items()):
        variants = ["_A", "_B"] if "r5_A" in sysm else [""]
        for v in variants:
            res = {}
            if "r2" in sysm and "r1" in sysm:
                res["H1b_r2_vs_r1"] = cmp(sysm["r2"], sysm["r1"])
            if f"r3{v}" in sysm and "r2" in sysm:
                res["H1_r3_vs_r2"] = cmp(sysm[f"r3{v}"], sysm["r2"])
            keep = [k for k, x in sysm.get("r1", {}).items() if x < CEIL]
            res["n_ceiling_kept"] = len(keep)
            fam2, famg, fam2c = {}, {}, {}
            for k in range(3, 8):
                s = f"r{k}{v}"
                if s in sysm and "r1" in sysm:
                    x = cmp(sysm[s], sysm["r1"])
                    xc = cmp(sysm[s], sysm["r1"], keep)
                    res[f"{s}_vs_r1"], res[f"{s}_vs_r1_ceiling_corrected"] = x, xc
                    fam2[s], famg[s] = x["wilcoxon_two_sided_p"], x["wilcoxon_greater_p"]
                    if xc:
                        fam2c[s] = xc["wilcoxon_two_sided_p"]
            res["holm_two_sided"], res["holm_greater"] = holm(fam2), holm(famg)
            res["holm_two_sided_ceiling_corrected"] = holm(fam2c)
            r5 = f"r5{v}"
            students = [s for s in sysm if s.startswith("oss") and (v == "" or s.endswith(v))]
            res["tost_students_vs_r5"] = {}
            for st in students:
                if r5 in sysm:
                    ks = sorted(set(sysm[st]) & set(sysm[r5]))
                    res["tost_students_vs_r5"][f"{st}__vs__{r5}"] = tost_paired(
                        [sysm[st][k] for k in ks], [sysm[r5][k] for k in ks], EPS)
            res["means"] = {s: round(sum(m.values()) / len(m), 6) for s, m in sorted(sysm.items())}
            rep[f"spider/{lang}{v}/bt_q@{bt}"] = res
    out = R / "C7/round_tests_btsim_ml.json"
    out.write_text(json.dumps(rep, indent=1))
    for k, r in rep.items():
        if not isinstance(r, dict) or "means" not in r:
            continue
        h1, h1b = r.get("H1_r3_vs_r2"), r.get("H1b_r2_vs_r1")
        t = "; ".join(f"{a.split('__')[0]} {x['diff']:+.4f} eq={x['equivalent']}" for a, x in r["tost_students_vs_r5"].items())
        print(f"{k:28s} H1 {h1['diff']:+.4f} p>={h1['wilcoxon_greater_p']:.2g} | H1b {h1b['diff']:+.4f} "
              f"p={h1b['wilcoxon_two_sided_p']:.2g} | TOST {t}")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
