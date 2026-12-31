"""
C34 — three derived summaries read by the manuscript scripts, rebuilt from stored item-level files.

  G6_official/paired_official.json  every paired comparison of EA_qwen_summary.json, recomputed from the
                                    re-executed predictions (G6_official/<set>/<system>.jsonl) under the
                                    unified comparison rule ("ours") and the official BIRD rule ("bird_off")
  G7/llama_summary.json             execution accuracy and the main paired comparisons with the
                                    Llama-3.1-8B evaluator, over the items common to all systems of a set
  C25/seed_value_loss.json          share of Spider training questions whose literal database value is
                                    lost, for the Vietnamese human seeds (L3, L5) and the LLM translations
                                    of the 25 per cent training share (same proxy as c25_auto_error.py)

No model is called. Usage: python scripts/revision/c34_derived_summaries.py [--check DIR]
With --check, the rebuilt files are compared with those under DIR instead of being written.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import paired_binary  # noqa: E402

R = ROOT / "results/revision"
LIT = re.compile(r"'([^']+)'|\"([^\"]+)\"")


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def paired_official() -> dict:
    summ = json.loads((R / "EA_qwen_summary.json").read_text())
    out = {}
    for ds, v in summ.items():
        d = R / "G6_official" / ds.replace("/", "_")
        cache: dict[str, dict] = {}
        for key in v["paired"]:
            a, b = key.split("__vs__")
            for s in (a, b):
                if s not in cache:
                    cache[s] = {r["id"]: r for r in jl(d / f"{s}.jsonl")}
            ids = [i for i in cache[a] if i in cache[b]]
            out[f"{ds}|{key}"] = {rule: paired_binary([cache[a][i][rule] for i in ids],
                                                      [cache[b][i][rule] for i in ids])
                                  for rule in ("ours", "bird_off")}
    return out


LLAMA_PAIRS = {
    "spider_vi": ["oss__vs__r5", "oss__vs__madlad", "r2__vs__r1", "r5__vs__r1", "r5__vs__en", "madlad__vs__r5"],
    "ml": [f"oss_{m}_{v}__vs__{o}" for o in ("r5_{v}", "madlad") for m in ("qwen", "llama") for v in "AB"]
          + ["r2__vs__r1", "human_A__vs__en", "human_B__vs__en"],
}


def llama_summary() -> dict:
    out = {}
    for d in sorted((R / "G7/llama31_8b").iterdir()):
        ea = {p.stem: {r.get("key", r.get("id")): int(r["ea"]) for r in jl(p)} for p in sorted(d.glob("*.jsonl"))}
        common = set.intersection(*(set(x) for x in ea.values()))
        order = [k for k in next(iter(ea.values())) if k in common]
        pairs = LLAMA_PAIRS["spider_vi"] if d.name == "spider_vi" else [p.format(v=p.split("__vs__")[0][-1]) for p in LLAMA_PAIRS["ml"]]
        paired = {}
        for key in pairs:
            a, b = key.split("__vs__")
            if a in ea and b in ea:
                paired[key] = paired_binary([ea[a][i] for i in order], [ea[b][i] for i in order])
        out[d.name] = {"n_common": len(common), "n_each": {s: len(x) for s, x in ea.items()},
                       "ea": {s: round(sum(x[i] for i in order) / len(order), 4) for s, x in ea.items()},
                       "paired": paired}
    return out


def value_lost(question: str, gold: str, target: str) -> int | None:
    lits = [a or b for a, b in LIT.findall(gold) if (a or b).strip()]
    lits = [l for l in lits if l.lower() in question.lower()]
    return None if not lits else int(not all(l.lower() in (target or "").lower() for l in lits))


def seed_value_loss() -> dict:
    out = {"rule": "C25 value_lost proxy: a gold-SQL string literal that appears in the EN question is missing from the translation"}
    for name, p in (("vi_seed_L5", "data/spider/manual/L5_greedy_vi.json"),
                    ("vi_gpt_train_25pct", "data/spider/gpt/gpt_train_25pct.json"),
                    ("vi_seed_L3", "data/spider/manual/L3_greedy_vi.json")):
        v = [value_lost(r["question"], r["query"], r["question_vi"]) for r in json.loads((ROOT / p).read_text(encoding="utf-8"))]
        v = [x for x in v if x is not None]
        out[name] = {"n": len(v), "pct": round(100 * sum(v) / len(v), 1)}
    return out


TARGETS = {"G6_official/paired_official.json": paired_official,
           "G7/llama_summary.json": llama_summary,
           "C25/seed_value_loss.json": seed_value_loss}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=Path, help="compare with the files under this directory instead of writing")
    a = ap.parse_args()
    for rel, fn in TARGETS.items():
        new = fn()
        if a.check:
            old = json.loads((a.check / rel).read_text())
            same = json.dumps(old, sort_keys=True) == json.dumps(new, sort_keys=True)
            print(f"{rel}: {'identical' if same else 'DIFFERENT'}")
            if not same:
                ko, kn = set(old), set(new)
                print("   keys only in old:", sorted(ko - kn)[:5], "only in new:", sorted(kn - ko)[:5])
                for k in sorted(ko & kn):
                    if json.dumps(old[k], sort_keys=True) != json.dumps(new[k], sort_keys=True):
                        print("   first difference at", k, "\n    old:", json.dumps(old[k])[:300], "\n    new:", json.dumps(new[k])[:300])
                        break
        else:
            (R / rel).parent.mkdir(parents=True, exist_ok=True)
            (R / rel).write_text(json.dumps(new, ensure_ascii=False, indent=1) + "\n")
            print("written", rel)


if __name__ == "__main__":
    main()
