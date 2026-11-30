"""
H2 analysis (feeds C25b, C26) — human raters and LLM judges on the blind packages.

Sources per pack (spider_vi, bird_vi, spider_es, spider_tr):
  humans : results/revision/H2/<pack>/rater1.csv, rater2.csv            (when delivered)
  judges : results/revision/H2/llm_<judge>/<pack>/judged.csv
  key    : results/revision/H1/<pack>/key.json  (opaque item → EN key, system)

Outputs (results/revision/H2/analysis.json):
  per rater/judge × system: mean meaning, naturalness, refs_ok rate, error-label rates
  agreement (Krippendorff α; ordinal for 1–4 scores, nominal for refs_ok and each label):
      rater1~rater2, judge~judge, each judge ~ each human, judge-mean ~ human-mean
  C26: Spearman of BtSim (opus/NLLB), e5_sim, COMET-22 with meaning (human mean, else judge mean)
  C25b: logistic regression EA (Qwen evaluator) ~ error labels + system, per pack
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/revision"
PACKS = {"spider_vi": ("spider", "vi"), "bird_vi": ("bird", "vi"), "spider_es": ("spider", "es"),
         "spider_tr": ("spider", "tr")}
LABELS = ["over_translation", "schema_leakage", "question_type_change", "quantity_or_comparison_error",
          "missing_condition", "broken_match_value", "other"]


def read(p: Path) -> dict[str, dict] | None:
    if not p.exists():
        return None
    out = {}
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        try:
            m, n = int(r["meaning_1to4"]), int(r["naturalness_1to4"])
        except (ValueError, KeyError):
            continue
        labs = {l.strip() for l in (r.get("error_labels") or "").split(";") if l.strip()}
        out[r["item"]] = {"meaning": m, "naturalness": n,
                          "refs_ok": 1 if (r.get("schema_value_refs_ok_yes_no") or "").strip().lower().startswith("y") else 0,
                          **{l: int(l in labs) for l in LABELS}}
    return out or None


def alpha(a: dict, b: dict, field: str, level: str):
    import krippendorff
    ks = sorted(set(a) & set(b))
    if len(ks) < 10:
        return None
    data = np.array([[a[k][field] for k in ks], [b[k][field] for k in ks]], dtype=float)
    if np.all(data == data[0, 0]):
        return None
    return round(float(krippendorff.alpha(reliability_data=data, level_of_measurement=level)), 4)


def jl(p):
    for l in open(p, encoding="utf-8"):
        yield json.loads(l)


def main():
    from scipy.stats import spearmanr
    rep = {}
    for pack, (ds, lang) in PACKS.items():
        keyp = R / f"H1/{pack}/key.json"
        if not keyp.exists():
            continue
        key = json.loads(keyp.read_text())
        raters = {}
        for i in (1, 2):
            x = read(R / f"H2/{pack}/rater{i}.csv")
            if x:
                raters[f"human{i}"] = x
        for jd in sorted(R.glob(f"H2/llm_*/{pack}/judged.csv")):
            x = read(jd)
            if x:
                raters[jd.parent.parent.name] = x
        if not raters:
            continue
        out = {"raters": sorted(raters), "by_system": {}, "agreement": {}}
        for rn, data in raters.items():
            agg = defaultdict(lambda: defaultdict(list))
            for item, v in data.items():
                s = key[item]["system"]
                for f, val in v.items():
                    agg[s][f].append(val)
            out["by_system"][rn] = {s: {f: round(float(np.mean(v)), 4) for f, v in d.items()} for s, d in agg.items()}
        names = sorted(raters)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                out["agreement"][f"{a}~{b}"] = {
                    "meaning": alpha(raters[a], raters[b], "meaning", "ordinal"),
                    "naturalness": alpha(raters[a], raters[b], "naturalness", "ordinal"),
                    "refs_ok": alpha(raters[a], raters[b], "refs_ok", "nominal"),
                    **{l: alpha(raters[a], raters[b], l, "nominal") for l in LABELS}}
        humans = [n for n in names if n.startswith("human")]
        judges = [n for n in names if n.startswith("llm_")]
        def mean_of(group):
            m = defaultdict(lambda: defaultdict(list))
            for g in group:
                for item, v in raters[g].items():
                    for f, val in v.items():
                        m[item][f].append(val)
            return {it: {f: float(np.mean(x)) for f, x in d.items()} for it, d in m.items()}
        if humans and judges:
            out["agreement"]["judge_mean~human_mean"] = {
                f: alpha(mean_of(judges), mean_of(humans), f, "interval") for f in ["meaning", "naturalness"]}
        ref_group = humans or judges
        ref = mean_of(ref_group)
        out["meaning_source"] = "humans" if humans else "llm_judges"
        # C26: automatic metrics vs meaning
        auto = defaultdict(dict)  # metric -> (system,key) -> v
        for f in (R / "C19").glob(f"btsim_*_{lang}.jsonl"):
            for r in jl(f):
                if r["ds"] == ds and r["split"] == "dev" and r["field"] == "q":
                    auto[f"btsim_{r['backtranslator']}"][(r["system"], r["key"])] = r["bt"]
        p = R / f"C22/e5sim_{lang}.jsonl"
        if p.exists():
            for r in jl(p):
                if r["ds"] == ds and r["split"] == "dev" and r.get("field", "q") == "q":
                    auto["e5sim"][(r["system"], r["key"])] = r["e5_sim"]
        for r in jl(R / "C20/mt_items_comet22.jsonl"):
            if r["ds"] == ds and r["split"] == "dev" and r["lang"] == lang and r["ref"] in ("ref_ms_vi", "ref_human_B"):
                auto["comet22"][(r["system"], r["key"])] = r["score"]
        c26 = {}
        for met, d in auto.items():
            xs, ys = [], []
            for item, v in ref.items():
                k = (key[item]["system"], key[item]["key"])
                if k in d:
                    xs.append(d[k]); ys.append(v["meaning"])
            if len(xs) > 20:
                c26[met] = {"spearman_vs_meaning": round(float(spearmanr(xs, ys).correlation), 4), "n": len(xs)}
        out["C26_metric_vs_meaning"] = c26
        # C25b: EA ~ labels (+ system)
        try:
            import pandas as pd
            import statsmodels.formula.api as smf
            ea = {}
            for f in (R / f"G6/{ds}_{lang}").glob("*.jsonl"):
                for r in jl(f):
                    ea[(f.stem, r["key"])] = r["ea"]
            rows = []
            for item, v in ref.items():
                k = (key[item]["system"], key[item]["key"])
                if k in ea:
                    rows.append({"ea": ea[k], "system": k[0], **{l: int(v[l] >= 0.5) for l in LABELS},
                                 "refs_ok": int(v["refs_ok"] >= 0.5)})
            df = pd.DataFrame(rows)
            use = [l for l in LABELS + ["refs_ok"] if df[l].sum() >= 5]
            fit = smf.logit("ea ~ " + " + ".join(use + ["C(system)"]), data=df).fit(disp=0)
            out["C25b_logit"] = {"labels_source": out["meaning_source"], "n": int(fit.nobs),
                                 "coef": {k: round(float(v), 4) for k, v in fit.params.items() if not k.startswith("C(")},
                                 "p": {k: float(v) for k, v in fit.pvalues.items() if not k.startswith("C(")},
                                 "label_rate_on_ea_fail": {l: round(float(df[df.ea == 0][l].mean()), 4) for l in use}}
        except Exception as e:
            out["C25b_logit"] = {"error": str(e)}
        rep[pack] = out
        print(f"== {pack} raters={names}")
        for k, v in out["agreement"].items():
            print(f"   α {k}: meaning={v.get('meaning')} naturalness={v.get('naturalness')} refs_ok={v.get('refs_ok')}")
        print("   C26", {k: v["spearman_vs_meaning"] for k, v in c26.items()})
    (R / "H2").mkdir(parents=True, exist_ok=True)
    (R / "H2/analysis.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
