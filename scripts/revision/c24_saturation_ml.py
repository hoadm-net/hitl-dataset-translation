"""
C24 — Saturation (prereg H2) for every language and seed variant, using the C8 fitting code.
Metrics: LLR (spider42 A/B; BIRD also qe) from C5b, BtSim opus/NLLB from C19, EA (Qwen G6, GPT C21).
k ∈ {0,5,10,15,20,25} = r1, r3*, r4*, r5*, r6*, r7*; primary k* = step rule ε = 0.002 (prereg).

Output: results/revision/C24/saturation_ml.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/revision"))
import c8_saturation as C8  # noqa: E402

R = ROOT / "results/revision"


def jl(p):
    for l in open(p, encoding="utf-8"):
        yield json.loads(l)


def main():
    m = defaultdict(lambda: defaultdict(dict))  # (ds, lang, metric) -> system -> {key: v}
    for r in jl(R / "C5/llr_registry_items.jsonl"):
        if r["llr"] is not None:
            m[(r["ds"], r["lang"], f"llr_{r['inv']}_{r['schema']}_{r['field']}")][r["system"]][r["key"]] = r["llr"]
    for f in (R / "C19").glob("btsim_*.jsonl"):
        for r in jl(f):
            if r["split"] == "dev":
                m[(r["ds"], r["lang"], f"bt_{r['field']}@{r['backtranslator']}")][r["system"]][r["key"]] = r["bt"]
    for base, tag in [(R / "G6", "ea_qwen"), (R / "C21", "ea_gpt")]:
        for d in base.iterdir() if base.exists() else []:
            if not d.is_dir():
                continue
            ds, lang = (d.name.split("_") + ["vi"])[:2]
            for f in d.glob("*.jsonl"):
                for r in jl(f):
                    m[(ds, lang, tag)][f.stem][r["key"]] = r["ea"]
    rep = {}
    for (ds, lang, metric), sysm in m.items():
        for v in ([""] if f"r5_A" not in sysm else ["_A", "_B"]):
            rounds = {"r1": sysm.get("r1")}
            for k in range(3, 8):
                rounds[f"r{k}"] = sysm.get(f"r{k}{v}")
            if any(x is None for x in rounds.values()):
                continue
            res = C8.analyse(rounds)
            if res:
                rep[f"{ds}/{lang}{v}/{metric}"] = res
    out = R / "C24"
    out.mkdir(parents=True, exist_ok=True)
    (out / "saturation_ml.json").write_text(json.dumps(rep, indent=1))
    for k, r in sorted(rep.items()):
        if any(t in k for t in ["llr_spider42_A_q", "bt_q@opus", "ea_qwen"]):
            ft = r["fit"] or {}
            print(f"{k:38s} means={list(r['means'].values())} k*(0.002)={r['kstar_step']['0.002']} "
                  f"k90={ft.get('k90', float('nan')):.1f} ident={ft.get('identifiable')} CI={r['k90_ci95']}")


if __name__ == "__main__":
    main()
