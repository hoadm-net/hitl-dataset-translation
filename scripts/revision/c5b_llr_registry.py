"""
C5b — LLR for every registry system (all languages; rerun whenever new systems complete).
Same implementation and variants as C5: inventory spider42/bird45 × schema A/B × BIRD field q/qe.

Output: results/revision/C5/llr_registry_summary.json, results/revision/C5/llr_registry_items.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402
from utils.llr import INVENTORIES, corpus_llr, item_llr, schema_tokens  # noqa: E402

OUT = ROOT / "results/revision/C5"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    with open(OUT / "llr_registry_items.jsonl", "w", encoding="utf-8") as fo:
        for ds, lang in [("spider", "vi"), ("spider", "es"), ("spider", "tr"), ("bird", "vi")]:
            tkey = "spider" if ds == "spider" else "bird_dev"
            for name in S.list_systems(ds, lang):
                if name == "en":
                    continue
                rows = S.load_system(ds, lang, name)
                extra = [k for k in INVENTORIES if k.startswith(f"{lang}_auto")] if ds == "spider" else []
                for inv in ["spider42", "bird45"] + extra:
                    for schema in "AB":
                        for field in (["q"] if ds == "spider" else ["q", "qe"]):
                            vals = []
                            for r in rows:
                                en, tg = r["question"], r["tgt_q"]
                                if field == "qe":
                                    en, tg = en + " " + r["evidence"], tg + " " + r["tgt_e"]
                                ex = schema_tokens(r["db_id"], tkey) if schema == "B" else frozenset()
                                x = item_llr(en, tg, inv, ex)
                                vals.append(x["llr"])
                                fo.write(json.dumps({"ds": ds, "lang": lang, "system": name, "inv": inv,
                                                     "schema": schema, "field": field, "key": r["key"],
                                                     "llr": None if x["llr"] != x["llr"] else x["llr"],
                                                     "retained": x["retained"]}, ensure_ascii=False) + "\n")
                            summary.setdefault(f"{ds}/{lang}/{name}", {})[f"{inv}|{schema}|{field}"] = corpus_llr(vals)
    (OUT / "llr_registry_summary.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        print(f"{k:34s} s42|A|q={v['spider42|A|q']['mean']}  s42|B|q={v['spider42|B|q']['mean']}")


if __name__ == "__main__":
    main()
