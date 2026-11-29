"""
C21 analysis — EA tables for the GPT (non-Qwen) NL2SQL evaluator, same comparisons as C6,
plus evaluator agreement with Qwen (per-system EA and paired OSS−R5 gap under both evaluators).

Input : results/revision/C21/{ds}/*.jsonl, results/revision/C6/ea_items_{ds}.json
Output: results/revision/C21/ea_gpt_eval_{ds}.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import holm, paired_binary  # noqa: E402

D = ROOT / "results/revision/C21"


def main():
    for ds in ["spider", "bird"]:
        sysm = {}
        for f in sorted((D / ds).glob("*.jsonl")):
            sysm[f.stem] = {json.loads(l)["key"]: json.loads(l)["ea"] for l in open(f, encoding="utf-8")}
        base = [s for s in ["en"] + [f"r{k}" for k in range(1, 8)] + ["madlad", "oss"] if s in sysm]
        keys = sorted(set.intersection(*[set(sysm[s]) for s in base]))
        rep = {"evaluator": "gpt-5.4-nano zero-shot (OpenRouter)", "n_common": len(keys),
               "systems": {}, "paired": {}, "vs_qwen": {}}
        for s, m in sysm.items():
            ks = [k for k in keys if k in m] if s in base else list(m)
            v = np.array([m[k] for k in ks])
            rep["systems"][s] = {"n": len(ks), "ea": round(float(v.mean()), 4)}
        vec = lambda s: [sysm[s][k] for k in keys]
        comps = [(f"r{k}", "r1") for k in range(2, 8)] + [(f"r{k}", "r2") for k in range(3, 8)]
        comps += [("r1", "en"), ("r5", "en"), ("oss", "en"), ("madlad", "en"),
                  ("oss", "r5"), ("madlad", "r5"), ("oss", "madlad"), ("oss", "r1"), ("r1", "r5")]
        for a, b in comps:
            if a in sysm and b in sysm:
                rep["paired"][f"{a}_vs_{b}"] = paired_binary(vec(a), vec(b))
        rep["holm_r3_r7_vs_r1"] = holm({f"r{k}": rep["paired"][f"r{k}_vs_r1"]["mcnemar"]["p"] for k in range(3, 8)})
        # agreement with Qwen evaluator (C6 items)
        q = {r["key"]: r for r in json.loads((ROOT / f"results/revision/C6/ea_items_{ds}.json").read_text())}
        qk = [k for k in keys if k in q]
        for s in base:
            a = np.array([sysm[s][k] for k in qk]); b = np.array([q[k][s] for k in qk])
            rep["vs_qwen"][s] = {"n": len(qk), "ea_gpt": round(float(a.mean()), 4), "ea_qwen": round(float(b.mean()), 4),
                                 "agreement": round(float((a == b).mean()), 4)}
        # human dev conditions (Spider) vs EN on the same keys
        for s in [x for x in sysm if x.startswith(("human", "es_", "tr_"))]:
            ks = [k for k in sysm[s] if k in sysm["en"]]
            rep["paired"][f"{s}_vs_en"] = paired_binary([sysm[s][k] for k in ks], [sysm["en"][k] for k in ks])
            if "r5" in sysm:
                ks2 = [k for k in ks if k in sysm["r5"]]
                rep["paired"][f"{s}_vs_r5vi"] = paired_binary([sysm[s][k] for k in ks2], [sysm["r5"][k] for k in ks2])
        (D / f"ea_gpt_eval_{ds}.json").write_text(json.dumps(rep, indent=1))
        print(f"\n== {ds} (GPT evaluator) n_common={len(keys)}")
        for s, v in rep["systems"].items():
            print(f"  {s:12s} EA={v['ea']:.4f} (n={v['n']})  qwen={rep['vs_qwen'].get(s, {}).get('ea_qwen', '')}")
        for c in ["oss_vs_r5", "oss_vs_r1", "madlad_vs_r5", "oss_vs_madlad", "r1_vs_en", "r5_vs_en", "r2_vs_r1", "r5_vs_r1"]:
            r = rep["paired"][c]
            print(f"  {c:14s} {r['diff']:+.4f} 95%N={r['ci']['95']['newcombe']} McN p={r['mcnemar']['p']:.3g}")


if __name__ == "__main__":
    main()
