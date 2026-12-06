"""
C30 — exploratory (prereg-v2): split the EA gap student − GPT R5 by whether the gold SQL contains a
string literal (a DB value), for every student/R5 pair of the RQ3 table (Qwen evaluator, G6).

Two splits:
  any_literal      : gold SQL has a '…' or "…" string literal
  literal_in_q     : gold SQL has a string literal that occurs verbatim (case-insensitive) in the EN
                     question (the C25 definition — the value the translation must carry over)
For each stratum: n, share of items, EA of both systems, gap with Newcombe 95% CI and McNemar, and
its contribution to the overall gap (share × stratum gap; contributions sum to the overall gap).

Output: results/revision/C30/gap_decomposition.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402
from utils.paired_stats import paired_binary  # noqa: E402

R = ROOT / "results/revision"
LIT = re.compile(r"'([^']+)'|\"([^\"]+)\"")  # same as C25

PAIRS = {  # (ds, lang): [(student, gpt_r5)]
    ("spider", "vi"): [("oss", "r5"), ("oss_llama", "r5")],
    ("bird", "vi"): [("oss", "r5")],
    ("spider", "es"): [(f"oss_{b}_{v}", f"r5_{v}") for b in ("qwen", "llama") for v in "AB"],
    ("spider", "tr"): [(f"oss_{b}_{v}", f"r5_{v}") for b in ("qwen", "llama") for v in "AB"],
}


def literals(gold: str) -> list[str]:
    return [a or b for a, b in LIT.findall(gold or "") if (a or b).strip()]


def load_ea(ds: str, lang: str, name: str) -> dict[str, int]:
    p = R / f"G6/{ds}_{lang}/{name}.jsonl"
    if not p.exists():
        return {}
    return {json.loads(l)["key"]: int(json.loads(l)["ea"]) for l in open(p, encoding="utf-8") if l.strip()}


def decompose(a: dict, b: dict, strata: dict[str, bool]) -> dict:
    ks = sorted(set(a) & set(b) & set(strata))
    n = len(ks)
    overall = paired_binary([a[k] for k in ks], [b[k] for k in ks])
    out = {"n": n, "overall": overall, "strata": {}}
    for flag, label in [(True, "with"), (False, "without")]:
        sk = [k for k in ks if strata[k] is flag]
        if not sk:
            continue
        pb = paired_binary([a[k] for k in sk], [b[k] for k in sk])
        share = len(sk) / n
        out["strata"][label] = {"n": len(sk), "share": round(share, 4), "ea_student": pb["mean_a"],
                                "ea_r5": pb["mean_b"], "gap": pb["diff"], "ci95_newcombe": pb["ci"]["95"]["newcombe"],
                                "mcnemar_p": pb["mcnemar"]["p"], "contribution": round(share * pb["diff"], 6)}
    gap = overall["diff"]
    for v in out["strata"].values():
        v["share_of_gap"] = round(v["contribution"] / gap, 4) if gap else None
    return out


def main():
    rep = {"definition": "gap = EA(student) − EA(GPT R5), Qwen2.5-Coder G6; exploratory (prereg-v2)", "pairs": {}}
    for (ds, lang), pairs in PAIRS.items():
        rows = S.load_system(ds, lang, "en")
        any_lit = {r["key"]: bool(literals(r["gold"])) for r in rows}
        in_q = {r["key"]: any(l.lower() in r["question"].lower() for l in literals(r["gold"])) for r in rows}
        for st, r5 in pairs:
            a, b = load_ea(ds, lang, st), load_ea(ds, lang, r5)
            if not a or not b:
                print(f"[skip] {ds}/{lang} {st} vs {r5}: missing G6 items")
                continue
            rep["pairs"][f"{ds}/{lang}/{st}__vs__{r5}"] = {
                "any_literal": decompose(a, b, any_lit), "literal_in_q": decompose(a, b, in_q)}
    out = R / "C30"
    out.mkdir(parents=True, exist_ok=True)
    (out / "gap_decomposition.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep["pairs"].items():
        for split in ("any_literal", "literal_in_q"):
            x = v[split]
            s = "  ".join(f"{lab}: n={y['n']} gap={y['gap']:+.3f} {y['ci95_newcombe']} share_of_gap={y['share_of_gap']}"
                          for lab, y in x["strata"].items())
            print(f"{k:42s} {split:13s} overall={x['overall']['diff']:+.4f} | {s}")
    print(f"→ {out / 'gap_decomposition.json'}")


if __name__ == "__main__":
    main()
