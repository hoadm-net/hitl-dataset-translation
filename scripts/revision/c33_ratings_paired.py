"""
C33 — paired confidence intervals for Table 3 (ratings), exploratory (not in prereg-v1/v2).

Rating source, as in Table 3: mean of the two human raters (vi packs) or mean of the two LLM judges
(es/tr packs). Per item and system the rater mean is taken first; items are then paired across
systems by EN question key (every rated item was rated for all four systems).

Measures: meaning (1–4), naturalness (1–4), usable references (refs_ok, share), schema leakage
(share). Comparisons: student − R5, student − R1, student − MT, R5 − R1.
Per comparison: mean difference, paired t and bootstrap 95% CI (10,000, seed 42), Wilcoxon
two-sided p, and Holm over the 4 comparisons within each pack × measure.

Output: results/revision/C33/ratings_paired.json
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import holm, paired_continuous  # noqa: E402

R = ROOT / "results/revision"
MEASURES = {"meaning": "meaning_1to4", "naturalness": "naturalness_1to4"}
PACKS = {  # pack -> (rater files, system names: student, r5, r1, mt)
    "spider_vi": ("human", {"student": "oss", "r5": "r5", "r1": "r1", "mt": "madlad"}),
    "bird_vi": ("human", {"student": "oss", "r5": "r5", "r1": "r1", "mt": "madlad"}),
    "spider_es": ("judge", {"student": "oss_qwen_B", "r5": "r5_B", "r1": "r1", "mt": "madlad"}),
    "spider_tr": ("judge", {"student": "oss_qwen_B", "r5": "r5_B", "r1": "r1", "mt": "madlad"}),
}
PAIRS = [("student", "r5"), ("student", "r1"), ("student", "mt"), ("r5", "r1")]


def read(p: Path) -> dict[str, dict]:
    out = {}
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        try:
            m, n = int(r["meaning_1to4"]), int(r["naturalness_1to4"])
        except (ValueError, KeyError):
            continue
        labs = {x.strip() for x in (r.get("error_labels") or "").split(";") if x.strip()}
        out[r["item"]] = {"meaning": m, "naturalness": n,
                          "refs_ok": int((r.get("schema_value_refs_ok_yes_no") or "").strip().lower().startswith("y")),
                          "leakage": int("schema_leakage" in labs)}
    return out


def rater_files(pack: str, kind: str) -> list[Path]:
    if kind == "human":
        return [R / f"H2/{pack}/rater{i}.csv" for i in (1, 2)]
    return sorted(R.glob(f"H2/llm_*/{pack}/judged.csv"))


def main():
    rep = {"note": "exploratory; rater mean per item (humans for vi, LLM judges for es/tr); "
                   "diff = first − second; refs_ok and leakage as shares (×100 = points)", "packs": {}}
    for pack, (kind, sysmap) in PACKS.items():
        key = json.loads((R / f"H1/{pack}/key.json").read_text())
        files = rater_files(pack, kind)
        raters = [read(f) for f in files]
        # (system, en_key) -> measure -> mean over raters
        acc = defaultdict(lambda: defaultdict(list))
        for rt in raters:
            for item, v in rt.items():
                k = (key[item]["system"], key[item]["key"])
                for f, x in v.items():
                    acc[k][f].append(x)
        val = {k: {f: float(np.mean(x)) for f, x in d.items()} for k, d in acc.items() if all(len(x) == len(raters) for x in d.values())}
        by_sys = defaultdict(dict)
        for (s, ek), v in val.items():
            by_sys[s][ek] = v
        out = {"rater_source": [str(f.relative_to(ROOT)) for f in files], "means": {}, "comparisons": {}}
        for role, s in sysmap.items():
            d = by_sys.get(s, {})
            out["means"][role] = {"system": s, "n": len(d),
                                  **{f: round(float(np.mean([v[f] for v in d.values()])), 4)
                                     for f in ("meaning", "naturalness", "refs_ok", "leakage")}}
        for f in ("meaning", "naturalness", "refs_ok", "leakage"):
            res = {}
            for a, b in PAIRS:
                da, db = by_sys[sysmap[a]], by_sys[sysmap[b]]
                ks = sorted(set(da) & set(db))
                res[f"{a}__vs__{b}"] = paired_continuous([da[k][f] for k in ks], [db[k][f] for k in ks])
            hp = holm({c: r["wilcoxon_two_sided_p"] for c, r in res.items()})
            for c in res:
                res[c]["holm_p"] = hp[c]
            out["comparisons"][f] = res
        rep["packs"][pack] = out
    (R / "C33").mkdir(parents=True, exist_ok=True)
    (R / "C33/ratings_paired.json").write_text(json.dumps(rep, indent=1))
    for pack, o in rep["packs"].items():
        print(f"\n== {pack}  " + "  ".join(f"{r}:{m['system']} n={m['n']} M={m['meaning']:.2f} N={m['naturalness']:.2f}"
                                              for r, m in o["means"].items()))
        for f, res in o["comparisons"].items():
            sc = 100 if f in ("refs_ok", "leakage") else 1
            print(f"  {f:11s} " + " | ".join(
                f"{c.replace('__vs__', '−')} {r['diff'] * sc:+.2f} [{r['ci']['95']['t'][0] * sc:+.2f},{r['ci']['95']['t'][1] * sc:+.2f}] pH={r['holm_p']:.2g}"
                for c, r in res.items()))
    print(f"→ {R / 'C33/ratings_paired.json'}")


if __name__ == "__main__":
    main()
