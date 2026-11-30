"""
C16 analysis (E6) — paired Human vs GPT-R5 on the held-out L5\\L3 items (replaces Table 8).

For Spider vi/es/tr and BIRD vi, the same source items translated by humans and by GPT R5
(L3 exemplars, so the held-out items are never exemplars):
  BtSim (opus and NLLB back-translators; BIRD q and e) — paired difference GPT − Human,
        t/bootstrap CI 90/95, Wilcoxon, paired-t TOST ε = 0.01
  e5_sim (C22) — same tests
  LLR (spider42, A/B) — paired difference (items with defined LLR)
es/tr: human A and human B are both compared.

Output: results/revision/C16/heldout_human_vs_gpt.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.llr import item_llr, schema_tokens  # noqa: E402
from utils.paired_stats import paired_continuous, tost_paired  # noqa: E402

R = ROOT / "results/revision"


def jl(p):
    for l in open(p, encoding="utf-8"):
        yield json.loads(l)


def main():
    # metric -> (ds, lang, system) -> {key: value}
    vals = defaultdict(lambda: defaultdict(dict))
    for f in sorted((R / "C19").glob("btsim_*.jsonl")):
        for r in jl(f):
            if r["split"] == "heldout":
                vals[f"btsim_{r['backtranslator']}_{r['field']}"][(r["ds"], r["lang"], r["system"])][r["key"]] = r["bt"]
    for f in sorted((R / "C22").glob("e5sim_*.jsonl")):
        for r in jl(f):
            if r.get("split") == "heldout":
                vals[f"e5sim_{r.get('field', 'q')}"][(r["ds"], r["lang"], r["system"])][r["key"]] = r["e5_sim"]
    rep = {}
    for metric, by in vals.items():
        for (ds, lang, sysname), gm in by.items():
            if not sysname.startswith("gpt"):
                continue
            humans = [k for k in by if k[0] == ds and k[1] == lang and k[2].startswith("human")]
            for hk in humans:
                hm = by[hk]
                ks = sorted(set(gm) & set(hm))
                if len(ks) < 10:
                    continue
                g = [gm[k] for k in ks]
                h = [hm[k] for k in ks]
                rep[f"{ds}/{lang}/{metric}/{sysname}_vs_{hk[2]}"] = {
                    "paired": paired_continuous(g, h), "tost_eps0.01": tost_paired(g, h, 0.01)}
    # LLR on held-out, from the translation texts
    J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    l3 = {x["id"] for x in J(ROOT / "data/spider/extracted/seeds/L3_greedy.json")}
    ho = [r for r in J(ROOT / "data/spider/manual/L5_vi.json") if r["id"] not in l3]
    for lang in ["vi", "es", "tr"]:
        hum = {"human": {r["id"]: r["question_vi"] for r in ho}} if lang == "vi" else {}
        if lang != "vi":
            rows = {r["id"]: r for r in J(ROOT / f"data/spider/multilingual/{lang}/train.json")}
            hum = {f"human_{v}": {r["id"]: rows[r["id"]][f"question_tgt_{v}"] for r in ho if rows[r["id"]]["aligned"]}
                   for v in "AB"}
        for gp in sorted((ROOT / f"data/spider/multilingual/{lang}/gpt/heldout").glob("r5*/translations.json")):
            g = {r["id"]: r["question_tgt"] for r in J(gp)}
            for hn, hm in hum.items():
                for schema in "AB":
                    pairs = []
                    for r in ho:
                        if r["id"] in g and r["id"] in hm:
                            ex = schema_tokens(r["db_id"], "spider") if schema == "B" else frozenset()
                            a = item_llr(r["question"], g[r["id"]], "spider42", ex)["llr"]
                            b = item_llr(r["question"], hm[r["id"]], "spider42", ex)["llr"]
                            if a == a and b == b:
                                pairs.append((a, b))
                    if len(pairs) >= 10:
                        rep[f"spider/{lang}/llr_spider42_{schema}/gpt_{gp.parent.name}_vs_{hn}"] = {
                            "paired": paired_continuous([x for x, _ in pairs], [y for _, y in pairs]),
                            "tost_eps0.01": tost_paired([x for x, _ in pairs], [y for _, y in pairs], 0.01)}
    out = R / "C16"
    out.mkdir(parents=True, exist_ok=True)
    (out / "heldout_human_vs_gpt.json").write_text(json.dumps(rep, indent=1))
    for k, v in sorted(rep.items()):
        p, t = v["paired"], v["tost_eps0.01"]
        print(f"{k:62s} n={p['n']:4d} diff={p['diff']:+.4f} 90%={t['ci90']} TOST_eq={t['equivalent']}")


if __name__ == "__main__":
    main()
