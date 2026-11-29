"""
C7 — Rk vs R1 (and Rk vs R2) paired tests on BtSim and LLR, per dataset.

BtSim source (default = existing phase-3 back-translation items; rerun after C19 with
--btsim results/revision/C19/btsim_items.jsonl):
  Spider: data/spider/gpt/analysis/backtrans_items.json  (rounds 1–7)
  BIRD  : data/bird/gpt/analysis/backtrans_items.json    (rounds 1,3–7; q and e fields)
LLR source: results/revision/C5/llr_items.jsonl (all variants).

For each comparison: paired_continuous (diff, t/bootstrap CI 90/95, Wilcoxon two-sided and
one-sided 'greater' p). BtSim also reported ceiling-corrected (drop items with R1 BtSim >= 0.99;
n kept is reported). Holm over R3–R7 per metric (two-sided and one-sided separately).

Output: results/revision/C7/round_tests.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import holm, paired_continuous  # noqa: E402

OUT = ROOT / "results/revision/C7"
CEIL = 0.99


def J(p):
    return json.loads((ROOT / p).read_text())


def qkey(q: str, e: str = "") -> str:
    return (q.strip() + " || " + (e or "").strip()).lower()


def btsim_default() -> dict:
    """-> {ds: {metric: {round: {key: value}}}}"""
    out = defaultdict(lambda: defaultdict(dict))
    sp = J("data/spider/gpt/analysis/backtrans_items.json")
    dev = {r["id"]: r for r in J("data/spider/extracted/dev.json")}
    for rk, items in sp.items():
        k = f"r{rk.split('_')[1]}"
        out["spider"]["bt_q"][k] = {qkey(dev[i["id"]]["question"]): i["bt_e5_sim"] for i in items}
    for i in J("data/bird/gpt/analysis/backtrans_items.json"):
        k = f"r{i['round']}"
        key = qkey(i["question"], i.get("evidence", ""))
        out["bird"]["bt_q"].setdefault(k, {})[key] = i["bt_e5_sim_question"]
        if (i.get("evidence") or "").strip():
            out["bird"]["bt_e"].setdefault(k, {})[key] = i["bt_e5_sim_evidence"]
    return out


def btsim_from_jsonl(path: Path) -> dict:
    """path = a C19 btsim_*.jsonl file or the C19 directory (all files); vi dev rounds only."""
    out = defaultdict(lambda: defaultdict(dict))
    files = sorted(path.glob("btsim_*.jsonl")) if path.is_dir() else [path]
    for line in (l for f in files for l in open(f, encoding="utf-8")):
        r = json.loads(line)
        if r["split"] != "dev" or r.get("lang", "vi") != "vi" or not r["system"].startswith("r") or "_sel-" in r["system"]:
            continue
        out[r["ds"]][f"bt_{r['field']}@{r['backtranslator']}"].setdefault(r["system"], {})[r["key"]] = r["bt"]
    return out


def llr_items() -> dict:
    out = defaultdict(lambda: defaultdict(dict))
    for line in open(ROOT / "results/revision/C5/llr_items.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["split"] != "dev" or not r["system"].startswith("r") or r["llr"] is None:
            continue
        m = f"llr_{r['inv']}_{r['schema']}_{r['field']}"
        out[r["ds"]][m].setdefault(r["system"], {})[r["key"]] = r["llr"]
    return out


def compare(a: dict, b: dict, keys=None) -> dict | None:
    ks = sorted(set(a) & set(b) if keys is None else set(a) & set(b) & set(keys))
    if len(ks) < 10:
        return None
    return paired_continuous([a[k] for k in ks], [b[k] for k in ks])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--btsim", default="", help="C19 btsim_items.jsonl (optional)")
    a = ap.parse_args()
    bt = btsim_from_jsonl(Path(a.btsim)) if a.btsim else btsim_default()
    ll = llr_items()
    rep: dict = {"btsim_source": a.btsim or "phase3 backtrans_items", "ceiling": CEIL}
    for ds in ["spider", "bird"]:
        metrics = {**{m: v for m, v in bt[ds].items()}, **{m: v for m, v in ll[ds].items()}}
        for m, rounds in metrics.items():
            if "r1" not in rounds:
                continue
            res = {}
            for k in range(2, 8):
                rk = f"r{k}"
                if rk in rounds:
                    res[f"{rk}_vs_r1"] = compare(rounds[rk], rounds["r1"])
                    if m.startswith("bt_"):
                        keep = [x for x, v in rounds["r1"].items() if v < CEIL]
                        res[f"{rk}_vs_r1_ceiling_corrected"] = compare(rounds[rk], rounds["r1"], keep)
                    if "r2" in rounds and k > 2:
                        res[f"{rk}_vs_r2"] = compare(rounds[rk], rounds["r2"])
            fam = [f"r{k}_vs_r1" for k in range(3, 8) if res.get(f"r{k}_vs_r1")]
            res["holm_two_sided_r3_r7"] = holm({f: res[f]["wilcoxon_two_sided_p"] for f in fam})
            res["holm_greater_r3_r7"] = holm({f: res[f]["wilcoxon_greater_p"] for f in fam})
            res["means"] = {r: round(sum(v.values()) / len(v), 6) for r, v in sorted(rounds.items())}
            rep.setdefault(ds, {})[m] = res
    OUT.mkdir(parents=True, exist_ok=True)
    out_name = "round_tests.json" if not a.btsim else "round_tests_c19.json"
    (OUT / out_name).write_text(json.dumps(rep, indent=1))
    for ds in ["spider", "bird"]:
        for m in ["bt_q", "bt_e", "llr_spider42_A_q", "llr_spider42_B_q"]:
            r = rep.get(ds, {}).get(m)
            if not r:
                continue
            print(f"\n{ds} {m} means={r['means']}")
            for k in range(2, 8):
                x = r.get(f"r{k}_vs_r1")
                if x:
                    cc = r.get(f"r{k}_vs_r1_ceiling_corrected")
                    print(f"  r{k}-r1 {x['diff']:+.4f} p2={x['wilcoxon_two_sided_p']:.3g} p>={x['wilcoxon_greater_p']:.3g}"
                          + (f" | ceil n={cc['n']} {cc['diff']:+.4f} p>={cc['wilcoxon_greater_p']:.3g}" if cc else ""))


if __name__ == "__main__":
    main()
