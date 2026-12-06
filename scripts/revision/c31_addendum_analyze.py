"""
C31 — prereg-v2 analyses for the addendum (prereg/analysis_plan_v2.md).

Inputs: EA per item from results/revision/G6/spider_{lang}/*.jsonl (Qwen2.5-Coder, G6 protocol) and
LLR per item from results/revision/C5/llr_registry_items.jsonl (run c5b_llr_registry.py first).

A (neutral prompt), per language and LLR metric:
  HA1  LLR rk_neutral vs rk, k ∈ {1,2,3,5}: Wilcoxon two-sided, Holm over the 4 rounds
  HA2  EA  rk_neutral − rk: Newcombe 95% CI, McNemar, Holm over the 4 rounds
  HA3  LLR r3_neutral > r2_neutral (one-sided), r2_neutral vs r1_neutral (two-sided); EA same pairs
  HA4  students (v1) vs r5_neutral: EA and LLR
  decision rule: LLR(r1_neutral) − LLR(r1) > 0 with Holm p < 0.05 (spider42 A) in ≥ 2 of 3 languages
B (1% / 2% seeds), per language and LLR metric:
  HB1  LLR seedN > r1 (one-sided, Holm over N); seedN vs r3 (two-sided, Holm over N)
  HB2  TOST LLR seedN − r3, ε = 0.02
  HB3  EA seedN − r1 and seedN − r3: Newcombe, McNemar
  HB4  LLR / EA curve over k ∈ {0,1,2,5,10,15,20,25}%

Output: results/revision/A_prompt/analysis.json, results/revision/B_lowseed/analysis.json
(each with per-system EA/LLR means, n, and every paired comparison).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402
from utils.paired_stats import holm, paired_binary, paired_continuous, tost_paired  # noqa: E402

R = ROOT / "results/revision"
LANGS = ["vi", "es", "tr"]
N_DEV = 1034
TOST_EPS_B = 0.02
PRIMARY_LLR = "spider42_A_q"


def jl(p: Path):
    for l in open(p, encoding="utf-8"):
        if l.strip():
            yield json.loads(l)


def load_ea(lang: str) -> dict[str, dict[str, int]]:
    d = R / f"G6/spider_{lang}"
    return {f.stem: {r["key"]: int(r["ea"]) for r in jl(f)} for f in sorted(d.glob("*.jsonl"))} if d.exists() else {}


def load_llr() -> dict[tuple[str, str], dict[str, dict[str, float]]]:
    """(lang, metric) -> system -> key -> llr (defined items only)."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for r in jl(R / "C5/llr_registry_items.jsonl"):
        if r["ds"] != "spider" or r["llr"] is None:
            continue
        out[(r["lang"], f"{r['inv']}_{r['schema']}_{r['field']}")][r["system"]][r["key"]] = r["llr"]
    return out


def cmp_bin(a: dict, b: dict) -> dict | None:
    ks = sorted(set(a) & set(b))
    return paired_binary([a[k] for k in ks], [b[k] for k in ks]) if ks else None


def cmp_cont(a: dict, b: dict) -> dict | None:
    ks = sorted(set(a) & set(b))
    return paired_continuous([a[k] for k in ks], [b[k] for k in ks]) if len(ks) >= 10 else None


def tost(a: dict, b: dict, eps: float) -> dict | None:
    ks = sorted(set(a) & set(b))
    return tost_paired([a[k] for k in ks], [b[k] for k in ks], eps) if len(ks) >= 10 else None


def means(ea: dict, llr: dict, names: list[str]) -> dict:
    out = {}
    for s in names:
        e = ea.get(s, {})
        out[s] = {"n_ea": len(e), "ea": round(sum(e.values()) / len(e), 4) if e else None,
                  "complete": len(e) == N_DEV}
        for m, sysm in llr.items():
            v = sysm.get(s, {})
            out[s][f"llr_{m}"] = round(sum(v.values()) / len(v), 4) if v else None
            out[s][f"n_llr_{m}"] = len(v)
    return out


def names_for(lang: str) -> dict[str, str]:
    v = "" if lang == "vi" else "_A"
    students = ["oss", "oss_llama"] if lang == "vi" else ["oss_qwen_A", "oss_llama_A"]
    return {"v": v, "r3": f"r3{v}", "r5": f"r5{v}", "students": students}


def analyse_A(lang, ea, llr) -> dict:
    n = names_for(lang)
    pairs = {"r1": ("r1_neutral", "r1"), "r2": ("r2_neutral", "r2"),
             "r3": (f"{n['r3']}_neutral", n["r3"]), "r5": (f"{n['r5']}_neutral", n["r5"])}
    systems = sorted({x for p in pairs.values() for x in p} | set(n["students"]))
    rep = {"systems": means(ea, llr, systems), "HA1_llr": {}, "HA2_ea": {}, "HA3": {}, "HA4": {}}
    # HA2 — EA
    res = {k: cmp_bin(ea.get(a, {}), ea.get(b, {})) for k, (a, b) in pairs.items()}
    res = {k: v for k, v in res.items() if v}
    rep["HA2_ea"] = {"pairs": {f"{pairs[k][0]}__vs__{pairs[k][1]}": v for k, v in res.items()},
                     "holm_mcnemar": holm({f"{pairs[k][0]}__vs__{pairs[k][1]}": v["mcnemar"]["p"] for k, v in res.items()})}
    # HA1 — LLR, per metric
    for m, sysm in llr.items():
        r = {k: cmp_cont(sysm.get(a, {}), sysm.get(b, {})) for k, (a, b) in pairs.items()}
        r = {f"{pairs[k][0]}__vs__{pairs[k][1]}": v for k, v in r.items() if v}
        rep["HA1_llr"][m] = {"pairs": r, "holm_two_sided": holm({k: v["wilcoxon_two_sided_p"] for k, v in r.items()})}
    # HA3 — v1 H1/H1b under the neutral prompt
    r3n, r2n, r1n = f"{n['r3']}_neutral", "r2_neutral", "r1_neutral"
    rep["HA3"]["ea"] = {f"{r3n}__vs__{r2n}": cmp_bin(ea.get(r3n, {}), ea.get(r2n, {})),
                        f"{r2n}__vs__{r1n}": cmp_bin(ea.get(r2n, {}), ea.get(r1n, {}))}
    rep["HA3"]["llr"] = {m: {f"H1_{r3n}__vs__{r2n}": cmp_cont(s.get(r3n, {}), s.get(r2n, {})),
                             f"H1b_{r2n}__vs__{r1n}": cmp_cont(s.get(r2n, {}), s.get(r1n, {}))}
                         for m, s in llr.items()}
    # HA4 — students vs r5_neutral
    r5n = f"{n['r5']}_neutral"
    for st in n["students"]:
        rep["HA4"][f"{st}__vs__{r5n}"] = {
            "ea": cmp_bin(ea.get(st, {}), ea.get(r5n, {})),
            "llr": {m: cmp_cont(s.get(st, {}), s.get(r5n, {})) for m, s in llr.items()}}
    # decision-rule input (primary LLR metric)
    h = rep["HA1_llr"].get(PRIMARY_LLR, {})
    key = "r1_neutral__vs__r1"
    p = h.get("pairs", {}).get(key)
    rep["decision_input"] = {"metric": PRIMARY_LLR, "diff": p["diff"] if p else None,
                             "holm_p": h.get("holm_two_sided", {}).get(key),
                             "meets": bool(p and p["diff"] > 0 and h["holm_two_sided"].get(key, 1) < 0.05)}
    return rep


def analyse_B(lang, ea, llr) -> dict:
    n = names_for(lang)
    seeds = [f"seed{k}{n['v']}" for k in S.ADDENDUM_SEED_N]
    curve = [("0", "r1"), ("1", seeds[0]), ("2", seeds[1])] + \
            [(str(5 * i), f"r{i + 2}{n['v']}") for i in range(1, 6)]
    rep = {"systems": means(ea, llr, [s for _, s in curve]), "HB1_llr": {}, "HB2_tost": {},
           "HB3_ea": {}, "HB4_curve": {}}
    for m, s in llr.items():
        vs_r1 = {f"{x}__vs__r1": cmp_cont(s.get(x, {}), s.get("r1", {})) for x in seeds}
        vs_r3 = {f"{x}__vs__{n['r3']}": cmp_cont(s.get(x, {}), s.get(n["r3"], {})) for x in seeds}
        vs_r1 = {k: v for k, v in vs_r1.items() if v}
        vs_r3 = {k: v for k, v in vs_r3.items() if v}
        rep["HB1_llr"][m] = {"vs_r1": vs_r1, "holm_greater_vs_r1": holm({k: v["wilcoxon_greater_p"] for k, v in vs_r1.items()}),
                             "vs_r3": vs_r3, "holm_two_sided_vs_r3": holm({k: v["wilcoxon_two_sided_p"] for k, v in vs_r3.items()})}
        rep["HB2_tost"][m] = {f"{x}__vs__{n['r3']}": tost(s.get(x, {}), s.get(n["r3"], {}), TOST_EPS_B) for x in seeds}
        rep["HB4_curve"][f"llr_{m}"] = {k: rep["systems"].get(x, {}).get(f"llr_{m}") for k, x in curve}
    for x in seeds:
        rep["HB3_ea"][f"{x}__vs__r1"] = cmp_bin(ea.get(x, {}), ea.get("r1", {}))
        rep["HB3_ea"][f"{x}__vs__{n['r3']}"] = cmp_bin(ea.get(x, {}), ea.get(n["r3"], {}))
    rep["HB4_curve"]["ea"] = {k: rep["systems"].get(x, {}).get("ea") for k, x in curve}
    # smallest N equivalent to 5% (primary LLR metric)
    t = rep["HB2_tost"].get(PRIMARY_LLR, {})
    eq = [k for k in S.ADDENDUM_SEED_N if (t.get(f"seed{k}{n['v']}__vs__{n['r3']}") or {}).get("equivalent")]
    rep["smallest_equivalent_seed_n"] = min(eq) if eq else None
    return rep


def main():
    llr_all = load_llr()
    A, B = {"prereg": "prereg/analysis_plan_v2.md", "langs": {}}, {"prereg": "prereg/analysis_plan_v2.md", "tost_eps": TOST_EPS_B, "langs": {}}
    for lang in LANGS:
        ea = load_ea(lang)
        llr = {m: sysm for (lg, m), sysm in llr_all.items() if lg == lang}
        A["langs"][lang] = analyse_A(lang, ea, llr)
        B["langs"][lang] = analyse_B(lang, ea, llr)
    met = [lg for lg, r in A["langs"].items() if r["decision_input"]["meets"]]
    A["decision_rule"] = {"rule": "LLR(r1_neutral) − LLR(r1) > 0, Holm p < 0.05 (spider42 A) in ≥ 2 of 3 languages",
                          "languages_meeting": met, "rewrite_leakage_as_partly_instruction_driven": len(met) >= 2}
    for name, rep in [("A_prompt", A), ("B_lowseed", B)]:
        (R / name).mkdir(parents=True, exist_ok=True)
        (R / name / "analysis.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    # console summary
    for lang in LANGS:
        a, b = A["langs"][lang], B["langs"][lang]
        print(f"\n== {lang}")
        for s, v in a["systems"].items():
            print(f"  A {s:22s} n={v['n_ea']:4d} EA={v['ea']}  LLR(s42A)={v.get('llr_' + PRIMARY_LLR)}")
        for s, v in b["systems"].items():
            print(f"  B {s:22s} n={v['n_ea']:4d} EA={v['ea']}  LLR(s42A)={v.get('llr_' + PRIMARY_LLR)}")
        print(f"  decision input: {a['decision_input']}  | smallest equivalent N: {b['smallest_equivalent_seed_n']}")
    print(f"\ndecision rule: {A['decision_rule']}")


if __name__ == "__main__":
    main()
