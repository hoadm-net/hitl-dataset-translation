"""
EA analysis over registry systems for one evaluator (prereg-v1 comparisons).

  --evaluator gpt  → results/revision/C21/{ds}[_{lang}]/*.jsonl
  --evaluator qwen → results/revision/G6/{ds}_{lang}/*.jsonl (+ vi falls back to C6 items)

Per (ds, lang): EA of every system on the common key set (EN ∩ system), and paired
comparisons (diff = first − second, Newcombe/bootstrap/Wald 90/95, McNemar):
  quality effect r3* vs r2; format effect r2 vs r1; rk* vs r1 (Holm over r3..r7 per variant);
  r5* vs en; hybrid (oss*) vs r5*, vs r1, vs madlad; madlad vs r5*; selectors vs QF-BKD r5*;
  human dev vs en and vs r5*. Non-inferiority hybrid vs r5* with δ = 0.5 × (EA_r5* − EA_madlad)
  when madlad exists (one-sided α 0.025 → 95% CI, reported also at 90%).

Output: results/revision/EA_{evaluator}_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import holm, noninferiority, paired_binary  # noqa: E402


def load_dir(d: Path) -> dict[str, dict[str, int]]:
    out = {}
    for f in sorted(d.glob("*.jsonl")) if d.exists() else []:
        m = {}
        for l in open(f, encoding="utf-8"):
            try:
                r = json.loads(l)
                m[r["key"]] = int(r["ea"])
            except Exception:
                pass
        out[f.stem] = m
    return out


def analyse(sysm: dict[str, dict[str, int]], n_expected: int) -> dict:
    complete = {s: m for s, m in sysm.items() if len(m) >= 0.98 * n_expected or s.startswith("human")}
    rep = {"ea": {s: {"n": len(m), "ea": round(sum(m.values()) / len(m), 4)} for s, m in complete.items()},
           "incomplete": {s: len(m) for s, m in sysm.items() if s not in complete}, "paired": {}, "holm": {}, "ni": {}}

    def cmp(a, b):
        if a in complete and b in complete:
            ks = sorted(set(complete[a]) & set(complete[b]))
            rep["paired"][f"{a}__vs__{b}"] = paired_binary([complete[a][k] for k in ks], [complete[b][k] for k in ks])

    variants = [v for v in ["_A", "_B"] if f"r5{v}" in complete] or [""]
    cmp("r2", "r1")
    for v in variants:
        cmp(f"r3{v}", "r2")
        for k in range(3, 8):
            cmp(f"r{k}{v}", "r1")
        fam = {f"r{k}{v}": rep["paired"][f"r{k}{v}__vs__r1"]["mcnemar"]["p"]
               for k in range(3, 8) if f"r{k}{v}__vs__r1" in rep["paired"]}
        if fam:
            rep["holm"][f"r3..r7{v}_vs_r1"] = holm(fam)
        r5 = f"r5{v}"
        cmp(r5, "en")
        cmp("madlad", r5)
        for sel in ["random42", "random123", "random456", "rbm25"]:
            cmp(f"{r5}_sel-{sel}", r5)
        hybrids = [s for s in complete if s.startswith("oss") and (v == "" or s.endswith(v))]
        for h in hybrids:
            for b in [r5, "r1", "madlad", "en"]:
                cmp(h, b)
            if "madlad" in complete and r5 in complete:
                delta = (rep["ea"][r5]["ea"] - rep["ea"]["madlad"]["ea"]) / 2
                ks = sorted(set(complete[h]) & set(complete[r5]))
                rep["ni"][f"{h}__vs__{r5}"] = noninferiority([complete[h][k] for k in ks],
                                                            [complete[r5][k] for k in ks], delta)
        for hd in [s for s in complete if s.startswith("human")]:
            cmp(hd, "en")
            cmp(hd, r5)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluator", choices=["gpt", "qwen"], required=True)
    a = ap.parse_args()
    base = ROOT / "results/revision" / ("C21" if a.evaluator == "gpt" else "G6")
    rep = {}
    for ds, lang, n in [("spider", "vi", 1034), ("spider", "es", 1034), ("spider", "tr", 1034), ("bird", "vi", 1534)]:
        d = base / (ds if (a.evaluator == "gpt" and lang == "vi") else f"{ds}_{lang}")
        sysm = load_dir(d)
        if a.evaluator == "qwen" and lang == "vi":  # existing vi Qwen items (C6) for systems not re-run
            c6 = ROOT / f"results/revision/C6/ea_items_{ds}.json"
            if c6.exists():
                for r in json.loads(c6.read_text()):
                    for s, v in r.items():
                        if s not in ("key", "sql_class", "difficulty") and s not in sysm:
                            sysm.setdefault(s, {})[r["key"]] = int(v)
        if sysm:
            rep[f"{ds}/{lang}"] = analyse(sysm, n)
    out = ROOT / f"results/revision/EA_{a.evaluator}_summary.json"
    out.write_text(json.dumps(rep, indent=1))
    for k, r in rep.items():
        print(f"\n== {k}  incomplete={r['incomplete']}")
        print("  " + "  ".join(f"{s}={v['ea']:.3f}" for s, v in sorted(r["ea"].items())))
        for c, p in r["paired"].items():
            if any(t in c for t in ["r3_A__vs__r2", "r3_B__vs__r2", "r3__vs__r2", "r2__vs__r1", "oss", "sel-", "r5_A__vs__en", "r5_B__vs__en"]):
                print(f"  {c:34s} {p['diff']:+.4f} 95%N={p['ci']['95']['newcombe']} p={p['mcnemar']['p']:.3g}")


if __name__ == "__main__":
    main()
