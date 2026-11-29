"""
C5 — Recompute LLR for every translation system with the single implementation
(scripts/utils/llr.py), under all variants:

  inventory   : spider42, bird45
  schema      : A (no exclusion), B (exclude lexemes matching the item's DB schema tokens)
  BIRD fields : q (question only), qe (question + evidence concatenated, as in Appendix)

Systems — Spider dev: r1..r7 (r2 = GPT-control), madlad, oss, human_ms_vi (MultiSpider vi dev)
          Spider train: human_L5 (ours)
          BIRD dev: r1..r7, madlad, oss ; BIRD train: human_L5 (ours)

Outputs:
  results/revision/C5/llr_summary.json   corpus means per system × variant
  results/revision/C5/llr_items.jsonl    per-item values (key = EN question[+evidence]) for paired tests
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.llr import corpus_llr, item_llr, schema_tokens  # noqa: E402

OUT = ROOT / "results/revision/C5"


def qkey(r: dict) -> str:
    return (r["question"].strip() + " || " + (r.get("evidence") or "").strip()).lower()


def load(path: str) -> list[dict]:
    return json.loads((ROOT / path).read_text())


def systems() -> list[tuple[str, str, str, list[dict]]]:
    """(dataset, split, system, items with question/(evidence)/question_vi/(evidence_vi))"""
    out = []
    for k in range(1, 8):
        out.append(("spider", "dev", f"r{k}", load(f"data/spider/gpt/dev_rounds/round_{k}/translations.json")))
    out.append(("spider", "dev", "madlad", load("data/spider/baselines/madlad_dev.json")))
    out.append(("spider", "dev", "oss", load("data/spider/oss/oss_dev.json")))
    ms_vi = load("data/external/multispider/dataset/multispider/with_english_value/dev_vi.json")
    dev = load("data/spider/extracted/dev.json")
    out.append(("spider", "dev", "human_ms_vi",
                [{**d, "question_vi": m["question"]} for d, m in zip(dev, ms_vi)]))
    out.append(("spider", "train", "human_L5", load("data/spider/manual/L5_vi.json")))
    for k in range(1, 8):
        out.append(("bird", "dev", f"r{k}", load(f"data/bird/gpt/dev_rounds/round_{k}/translations.json")))
    out.append(("bird", "dev", "madlad", load("data/bird/baselines/madlad_dev.json")))
    out.append(("bird", "dev", "oss", load("data/bird/oss/oss_dev.json")))
    out.append(("bird", "train", "human_L5", load("data/bird/manual/L5_vi.json")))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    with open(OUT / "llr_items.jsonl", "w", encoding="utf-8") as fo:
        for ds, split, sysname, items in systems():
            tkey = "spider" if ds == "spider" else f"bird_{split}"
            fields = ["q"] if ds == "spider" else ["q", "qe"]
            for inv in ["spider42", "bird45"]:
                for schema in ["A", "B"]:
                    for field in fields:
                        vals = []
                        for r in items:
                            en = r["question"]
                            tgt = r.get("question_vi") or ""
                            if field == "qe":
                                en = en + " " + (r.get("evidence") or "")
                                tgt = tgt + " " + (r.get("evidence_vi") or "")
                            excl = schema_tokens(r["db_id"], tkey) if schema == "B" else frozenset()
                            res = item_llr(en, tgt, inv, excl)
                            vals.append(res["llr"])
                            fo.write(json.dumps({"ds": ds, "split": split, "system": sysname,
                                                 "inv": inv, "schema": schema, "field": field,
                                                 "id": r["id"], "key": qkey(r),
                                                 "llr": None if res["llr"] != res["llr"] else res["llr"],
                                                 "n_terms": res["n_terms"], "retained": res["retained"]},
                                                ensure_ascii=False) + "\n")
                        summary.setdefault(f"{ds}/{split}/{sysname}", {})[f"{inv}|{schema}|{field}"] = corpus_llr(vals)
    (OUT / "llr_summary.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        print(k, {kk: vv["mean"] for kk, vv in v.items()})


if __name__ == "__main__":
    main()
