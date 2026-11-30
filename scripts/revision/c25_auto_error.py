"""
C25a (exploratory, outside prereg-v1) — automatic error proxies linked to EA, before human labels.

Per item and system (Spider dev, every language; Qwen evaluator G6):
  value_lost      : a gold-SQL string literal that appears in the EN question is missing from the translation
  schema_retained : share of schema tokens (table/column-name words of the item's DB that appear as
                    words in the EN question) still present as English words in the translation
Analyses
  1. discordant pairs hybrid vs GPT R5: proxy rates where only GPT is correct vs only hybrid is correct
  2. logistic regression EA ~ value_lost + schema_retained + sql_class, per language, pooled over
     the main systems (r1, r2, r5*, madlad, oss*, human*), with system fixed effects

Output: results/revision/C25/auto_error.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402
from utils.llr import _QUOTED, ascii_words, schema_tokens  # noqa: E402

R = ROOT / "results/revision"
LIT = re.compile(r"'([^']+)'|\"([^\"]+)\"")


def proxies(r: dict) -> tuple[int | None, float | None]:
    lits = [a or b for a, b in LIT.findall(r["gold"]) if (a or b).strip()]
    lits = [l for l in lits if l.lower() in r["question"].lower()]
    vl = None if not lits else int(not all(l.lower() in (r["tgt_q"] or "").lower() for l in lits))
    toks = schema_tokens(r["db_id"], "spider")
    src = ascii_words(_QUOTED.sub(" ", r["question"])) & toks
    src = {t for t in src if len(t) >= 3}
    sr = None if not src else len(src & ascii_words(r["tgt_q"] or "")) / len(src)
    return vl, sr


def load_ea(lang: str, name: str) -> dict[str, int]:
    p = R / f"G6/spider_{lang}/{name}.jsonl"
    return {json.loads(l)["key"]: json.loads(l)["ea"] for l in open(p)} if p.exists() else {}


def main():
    import statsmodels.formula.api as smf
    import pandas as pd
    rep = {}
    for lang in ["vi", "es", "tr"]:
        names = [n for n in S.list_systems("spider", lang)
                 if n in ("r1", "r2", "r5", "r5_A", "r5_B", "madlad", "oss", "oss_qwen_A", "oss_qwen_B",
                          "oss_llama", "oss_llama_A", "oss_llama_B", "oss_e5_zeroshot", "human_ms_vi", "human_A", "human_B")]
        rows = []
        for n in names:
            ea = load_ea(lang, n)
            for r in S.load_system("spider", lang, n):
                if r["key"] not in ea:
                    continue
                vl, sr = proxies(r)
                rows.append({"system": n, "key": r["key"], "ea": ea[r["key"]], "value_lost": vl,
                             "schema_retained": sr, "sql_class": r["sql_class"]})
        df = pd.DataFrame(rows)
        out = {"n_rows": len(df), "proxy_means": df.groupby("system")[["value_lost", "schema_retained", "ea"]].mean().round(4).to_dict()}
        # discordant pairs hybrid vs GPT R5
        pairs = [("oss", "r5")] if lang == "vi" else [(f"oss_qwen_{v}", f"r5_{v}") for v in "AB"]
        disc = {}
        for h, g in pairs:
            a = df[df.system == h].set_index("key")
            b = df[df.system == g].set_index("key")
            ks = a.index.intersection(b.index)
            a, b = a.loc[ks], b.loc[ks]
            only_g = ks[(b.ea == 1) & (a.ea == 0)]
            only_h = ks[(a.ea == 1) & (b.ea == 0)]
            def rates(sub_a, sub_b, idx):
                return {"n": int(len(idx)),
                        "value_lost_hybrid": round(float(sub_a.loc[idx].value_lost.mean()), 4) if len(idx) else None,
                        "value_lost_gpt": round(float(sub_b.loc[idx].value_lost.mean()), 4) if len(idx) else None,
                        "schema_retained_hybrid": round(float(sub_a.loc[idx].schema_retained.mean()), 4) if len(idx) else None,
                        "schema_retained_gpt": round(float(sub_b.loc[idx].schema_retained.mean()), 4) if len(idx) else None}
            disc[f"{h}_vs_{g}"] = {"only_gpt_correct": rates(a, b, only_g), "only_hybrid_correct": rates(a, b, only_h)}
        out["discordant"] = disc
        # logistic regression with system fixed effects
        d2 = df.dropna(subset=["schema_retained"]).copy()
        d2["value_lost"] = d2["value_lost"].fillna(0)
        try:
            fit = smf.logit("ea ~ value_lost + schema_retained + C(sql_class) + C(system)", data=d2).fit(disp=0)
            out["logit"] = {"n": int(fit.nobs),
                            "coef": {k: round(float(v), 4) for k, v in fit.params.items() if not k.startswith("C(")},
                            "p": {k: float(v) for k, v in fit.pvalues.items() if not k.startswith("C(")}}
        except Exception as e:
            out["logit"] = {"error": str(e)}
        rep[lang] = out
        print(f"== {lang}: logit {out['logit'].get('coef')}  p={ {k: round(v, 4) for k, v in out['logit'].get('p', {}).items()} }")
        for k, v in disc.items():
            print(f"  {k}: only-GPT-correct {v['only_gpt_correct']} | only-hybrid-correct {v['only_hybrid_correct']}")
    (R / "C25").mkdir(parents=True, exist_ok=True)
    (R / "C25/auto_error.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
