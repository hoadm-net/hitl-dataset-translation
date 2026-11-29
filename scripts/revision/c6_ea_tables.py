"""
C6 — Recompute all EA tables (Spider, BIRD; vi) with paired statistics.

Systems: en, r1..r7 (r2 = GPT-control), madlad, oss (hybrid). All aligned on EN question
(+evidence) text, because BIRD GPT files are 0-indexed while OSS/MADLAD files are 1-indexed.

For every system: EA mean, 95% bootstrap CI (single-system), by sql_class / difficulty.
Paired comparisons (diff = first - second; Newcombe/bootstrap/Wald 90/95 + McNemar):
  rk vs r1 (k=2..7)   — Holm over {r3..r7} and separately over {r2..r7}
  rk vs r2 (k=3..7)
  r1 vs en, r5 vs en, oss vs en, madlad vs en
  oss vs r5, madlad vs r5, oss vs madlad, oss vs r1, r1 vs r5

Outputs: results/revision/C6/ea_{dataset}.json, results/revision/C6/ea_items_{dataset}.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import holm, paired_binary  # noqa: E402

OUT = ROOT / "results/revision/C6"


def J(p):
    return json.loads((ROOT / p).read_text())


def qkey(r: dict) -> str:
    return (r["question"].strip() + " || " + (r.get("evidence") or "").strip()).lower()


def attach(ea_items: list[dict], src: list[dict]) -> dict[str, dict]:
    """Map EN-question key -> EA item, using a translation/dev file with the same id scheme."""
    by_id = {r["id"]: r for r in src}
    out = {}
    for e in ea_items:
        s = by_id.get(e["id"])
        if s is not None:
            out[qkey(s)] = {**e, "ea": int(bool(e["ea"])), "sql_class": s.get("sql_class", e.get("sql_class")),
                            "difficulty": s.get("difficulty", e.get("difficulty")), "hardness": s.get("hardness")}
    return out


def load_spider() -> dict[str, dict[str, dict]]:
    p3 = J("data/spider/gpt/eval/ea_items.json")
    src = J("data/spider/gpt/dev_rounds/round_1/translations.json")
    sysm = {}
    for rnd in ["en"] + [f"r{k}" for k in range(1, 8)]:
        sysm[rnd] = attach([r for r in p3 if r["round"] == rnd], src)
    sysm["madlad"] = attach([r for r in J("data/spider/baselines/nl2sql_items.json") if r["run"] == "madlad"],
                            J("data/spider/baselines/madlad_dev.json"))
    sysm["oss"] = attach([r for r in J("data/spider/phase5/nl2sql_vi_items.json") if r["run"] == "vi_hybrid"],
                         J("data/spider/oss/oss_dev.json"))
    return sysm


def load_bird() -> dict[str, dict[str, dict]]:
    src = J("data/bird/gpt/dev_rounds/round_1/translations.json")  # 0-indexed, same as ea_items_r*
    sysm = {}
    for rnd in ["en"] + [f"r{k}" for k in range(1, 8)]:
        sysm[rnd] = attach(J(f"data/bird/gpt/eval/ea_items_{rnd}.json"), src)
    sysm["madlad"] = attach(J("data/bird/baselines/nl2sql_items.json"), J("data/bird/baselines/madlad_dev.json"))
    sysm["oss"] = attach([r for r in J("data/bird/phase5/nl2sql_vi_items.json") if r["run"] == "vi_hybrid"],
                         J("data/bird/oss/oss_dev.json"))
    return sysm


def boot_ci(v: np.ndarray, n=10_000, seed=42):
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return [round(float(x), 4) for x in np.percentile(m, [2.5, 97.5])]


def analyse(ds: str, sysm: dict[str, dict[str, dict]]) -> dict:
    keys = sorted(set.intersection(*[set(v) for v in sysm.values()]))
    rep: dict = {"dataset": ds, "n_common": len(keys),
                 "n_per_system": {k: len(v) for k, v in sysm.items()}, "systems": {}, "paired": {}}
    group_field = "sql_class" if ds == "spider" else "difficulty"
    for s, m in sysm.items():
        v = np.array([m[k]["ea"] for k in keys])
        groups = defaultdict(list)
        for k in keys:
            groups[m[k].get(group_field) or "NA"].append(m[k]["ea"])
        rep["systems"][s] = {"ea": round(float(v.mean()), 4), "ci95_bootstrap": boot_ci(v),
                             f"by_{group_field}": {g: {"n": len(x), "ea": round(float(np.mean(x)), 4)}
                                                   for g, x in sorted(groups.items())}}
    vec = lambda s: [sysm[s][k]["ea"] for k in keys]
    comps = [(f"r{k}", "r1") for k in range(2, 8)] + [(f"r{k}", "r2") for k in range(3, 8)]
    comps += [("r1", "en"), ("r5", "en"), ("oss", "en"), ("madlad", "en"),
              ("oss", "r5"), ("madlad", "r5"), ("oss", "madlad"), ("oss", "r1"), ("r1", "r5")]
    for a, b in comps:
        rep["paired"][f"{a}_vs_{b}"] = paired_binary(vec(a), vec(b))
    for fam, members in {"holm_r3_r7_vs_r1": [f"r{k}" for k in range(3, 8)],
                         "holm_r2_r7_vs_r1": [f"r{k}" for k in range(2, 8)]}.items():
        rep[fam] = holm({m: rep["paired"][f"{m}_vs_r1"]["mcnemar"]["p"] for m in members})
    items = [{"key": k, **{s: sysm[s][k]["ea"] for s in sysm},
              group_field: sysm["r1"][k].get(group_field)} for k in keys]
    return rep, items


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for ds, loader in [("spider", load_spider), ("bird", load_bird)]:
        rep, items = analyse(ds, loader())
        (OUT / f"ea_{ds}.json").write_text(json.dumps(rep, indent=1))
        (OUT / f"ea_items_{ds}.json").write_text(json.dumps(items))
        print(f"\n== {ds}  n_common={rep['n_common']}  per-system={rep['n_per_system']}")
        for s, v in rep["systems"].items():
            print(f"  {s:7s} EA={v['ea']:.4f} {v['ci95_bootstrap']}")
        for c, r in rep["paired"].items():
            print(f"  {c:16s} diff={r['diff']:+.4f} 95%N={r['ci']['95']['newcombe']} McNemar p={r['mcnemar']['p']:.3g}")


if __name__ == "__main__":
    main()
