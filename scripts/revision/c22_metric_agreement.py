"""
C22 — Agreement between translation-quality signals (answers R1-Q3 on BtSim reliability).

Signals per (lang, system, item): BtSim-opus, BtSim-NLLB, e5_sim, chrF++, COMET-22 (vs human
reference), LLR (spider42 A), EA (Qwen evaluator G6; GPT evaluator C21).
  item level  : Spearman between quality signals, pooled over Spider dev systems per language
                (human-dev systems excluded: they are the reference)
  system level: Spearman across systems of the system means (incl. EA and LLR)
Human-judgement agreement (C26) is added once H2 ratings exist.

Output: results/revision/C22/metric_agreement.json
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/revision"
REF = {"vi": "ref_ms_vi", "es": "ref_human_B", "tr": "ref_human_B"}


def jl(p):
    for l in open(p, encoding="utf-8"):
        yield json.loads(l)


def main():
    v = defaultdict(lambda: defaultdict(dict))   # (lang, system) -> signal -> {key: val}
    for f in (R / "C19").glob("btsim_*.jsonl"):
        for r in jl(f):
            if r["ds"] == "spider" and r["split"] == "dev":
                v[(r["lang"], r["system"])][f"btsim_{r['backtranslator']}"][r["key"]] = r["bt"]
    for f in (R / "C22").glob("e5sim_*.jsonl"):
        for r in jl(f):
            if r["ds"] == "spider" and r["split"] == "dev":
                v[(r["lang"], r["system"])]["e5sim"][r["key"]] = r["e5_sim"]
    for name, f in [("chrf", "mt_items_chrf.jsonl"), ("comet22", "mt_items_comet22.jsonl")]:
        for r in jl(R / "C20" / f):
            if r["ds"] == "spider" and r["split"] == "dev" and r["ref"] == REF[r["lang"]]:
                v[(r["lang"], r["system"])][name][r["key"]] = r["score"]
    for r in jl(R / "C5/llr_registry_items.jsonl"):
        if r["ds"] == "spider" and r["inv"] == "spider42" and r["schema"] == "A" and r["llr"] is not None:
            v[(r["lang"], r["system"])]["llr"][r["key"]] = r["llr"]
    for lang in ["vi", "es", "tr"]:
        for sub, tag in [(R / f"G6/spider_{lang}", "ea_qwen"),
                         (R / ("C21/spider" if lang == "vi" else f"C21/spider_{lang}"), "ea_gpt")]:
            for f in sub.glob("*.jsonl") if sub.exists() else []:
                for r in jl(f):
                    v[(lang, f.stem)][tag][r["key"]] = r["ea"]

    quality = ["btsim_opus", "btsim_nllb", "e5sim", "chrf", "comet22"]
    rep = {}
    for lang in ["vi", "es", "tr"]:
        systems = [s for (l, s) in v if l == lang and not s.startswith("human") and s != "en"
                   and all(v[(l, s)].get(q) for q in quality)]
        item = {}
        for i, a in enumerate(quality):
            for b in quality[i + 1:]:
                xs, ys = [], []
                for s in systems:
                    da, db = v[(lang, s)][a], v[(lang, s)][b]
                    for k in set(da) & set(db):
                        xs.append(da[k]); ys.append(db[k])
                rho = spearmanr(xs, ys).correlation if len(xs) > 10 else None
                item[f"{a}~{b}"] = {"rho": round(float(rho), 4) if rho is not None else None, "n": len(xs)}
        sysmeans = {s: {m: float(np.mean(list(d.values()))) for m, d in v[(lang, s)].items() if d} for s in systems}
        sys_level = {}
        mets = quality + ["llr", "ea_qwen", "ea_gpt"]
        for i, a in enumerate(mets):
            for b in mets[i + 1:]:
                ss = [s for s in systems if a in sysmeans[s] and b in sysmeans[s]]
                if len(ss) >= 5:
                    rho = spearmanr([sysmeans[s][a] for s in ss], [sysmeans[s][b] for s in ss]).correlation
                    sys_level[f"{a}~{b}"] = {"rho": round(float(rho), 4), "n_systems": len(ss)}
        rep[lang] = {"systems": sorted(systems), "item_level": item, "system_level": sys_level,
                     "system_means": {s: {m: round(x, 4) for m, x in d.items()} for s, d in sysmeans.items()},
                     # unrounded, for tables that print fewer decimals (rounding a rounded mean can be off by one)
                     "system_means_full": sysmeans}
    out = R / "C22/metric_agreement.json"
    out.write_text(json.dumps(rep, indent=1))
    for lang, r in rep.items():
        print(f"== {lang} ({len(r['systems'])} systems)")
        print("  item:", {k: x["rho"] for k, x in r["item_level"].items()})
        print("  system:", {k: x["rho"] for k, x in r["system_level"].items()
                            if any(t in k for t in ["ea_qwen", "llr~", "comet22~", "~comet22"])})


if __name__ == "__main__":
    main()
