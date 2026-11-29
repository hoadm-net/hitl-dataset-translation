"""
C10 — Post-hoc non-inferiority for vi (Spider, BIRD): OSS hybrid vs GPT R5 on EA,
δ = 50% × (EA_GPT_R5 − EA_MT) on the same dev set, judged at 90% and 95% two-sided CI
(= one-sided α 0.05 / 0.025), with Newcombe, bootstrap and Wald intervals.
Also reports the δ at which each CI bound would pass (the smallest δ declaring NI).

Input: results/revision/C6/ea_items_{ds}.json   Output: results/revision/C10/noninferiority_vi.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import noninferiority  # noqa: E402

OUT = ROOT / "results/revision/C10"


def main():
    rep = {}
    for ds in ["spider", "bird"]:
        items = json.loads((ROOT / f"results/revision/C6/ea_items_{ds}.json").read_text())
        oss = [r["oss"] for r in items]
        r5 = [r["r5"] for r in items]
        mt = [r["madlad"] for r in items]
        gap = sum(r5) / len(r5) - sum(mt) / len(mt)
        delta = gap / 2
        ni = noninferiority(oss, r5, delta)
        rep[ds] = {"ea_gpt_r5_minus_mt": round(gap, 4), "delta": round(delta, 4), **ni,
                   "min_delta_passing": {lv: {m: round(-ci[0], 4) for m, ci in cis.items()}
                                         for lv, cis in ni["result"]["ci"].items()}}
        print(ds, "delta", round(delta, 4), "diff", ni["result"]["diff"],
              "NI", ni["noninferior"], "min δ", rep[ds]["min_delta_passing"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "noninferiority_vi.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
