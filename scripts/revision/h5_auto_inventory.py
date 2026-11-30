"""
H5 (automatic) — language-specific LLR inventories for es / tr derived from native human translations
(MultiSpider es, TURSpider tr; train + dev; variants A and B), in place of native-speaker review.

For each spider42 lexeme: n = source questions containing it; kept = share of those where the human
translation still contains the English word. A lexeme stays in the language inventory if n ≥ 10 and
kept ≤ threshold; two thresholds are produced: 0.20 (`{lang}_auto20`) and 0.05 (`{lang}_auto05`).
Rationale: if native translators keep the English word, it is not a localisation decision in that language.

Output: results/revision/H5/{lang}_auto_inventory.json (decisions + inventories)
        results/revision/H5/{lang}_auto_decisions.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.llr import SPIDER42, ascii_words, source_terms  # noqa: E402

OUT = ROOT / "results/revision/H5"
THRESH = {"auto20": 0.20, "auto05": 0.05}
MIN_N = 10


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in ["es", "tr"]:
        rows = []
        for split in ["train", "dev"]:
            rows += [r for r in json.loads((ROOT / f"data/spider/multilingual/{lang}/{split}.json").read_text())
                     if r["aligned"]]
        dec = []
        for term in SPIDER42:
            hits = [r for r in rows if term in source_terms(r["question"])]
            kept = {v: (sum(term in ascii_words(r[f"question_tgt_{v}"]) for r in hits) / len(hits)) if hits else None
                    for v in "AB"}
            k = max(x for x in kept.values() if x is not None) if hits else None
            dec.append({"term": term, "n": len(hits), "kept_A": round(kept["A"], 4) if hits else "",
                        "kept_B": round(kept["B"], 4) if hits else "", "kept_max": round(k, 4) if hits else "",
                        **{name: bool(hits) and len(hits) >= MIN_N and k <= t for name, t in THRESH.items()}})
        inv = {f"{lang}_{name}": sorted(d["term"] for d in dec if d[name]) for name in THRESH}
        (OUT / f"{lang}_auto_inventory.json").write_text(json.dumps({"decisions": dec, "inventories": inv,
                                                                     "min_n": MIN_N, "thresholds": THRESH}, indent=1))
        with open(OUT / f"{lang}_auto_decisions.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dec[0].keys()))
            w.writeheader()
            w.writerows(dec)
        dropped = {k: sorted(set(SPIDER42) - set(v)) for k, v in inv.items()}
        print(f"[{lang}] kept terms: { {k: len(v) for k, v in inv.items()} }  dropped: {dropped}")


if __name__ == "__main__":
    main()
