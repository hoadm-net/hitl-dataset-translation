"""
H5 — Native-speaker review sheet for the LLR inventory (es, tr).

One row per inventory lexeme (spider42) with: occurrences in Spider dev EN questions, retention
rate (English kept) for the main systems, two example source/translation pairs where the English
word was kept (from GPT zero-shot) and two where it was localised (from the human translation).
Reviewer columns: stable_equivalent (yes/no), typical_equivalent, must_stay_english (yes/no), comment.

Output: results/revision/H5/{lang}_inventory_review.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402
from utils.llr import SPIDER42, ascii_words, source_terms  # noqa: E402

SYSTEMS = ["r1", "r5_B", "oss_qwen_B", "madlad", "human_B"]


def main():
    out = ROOT / "results/revision/H5"
    out.mkdir(parents=True, exist_ok=True)
    for lang in ["es", "tr"]:
        data = {s: S.load_system("spider", lang, s) for s in SYSTEMS if s in S.list_systems("spider", lang)}
        rows = []
        for term in SPIDER42:
            rec = {"term": term}
            occ = None
            for s, items in data.items():
                hits = [r for r in items if term in source_terms(r["question"])]
                occ = len(hits) if occ is None else occ
                kept = [r for r in hits if term in ascii_words(r["tgt_q"])]
                rec[f"kept_rate_{s}"] = round(len(kept) / len(hits), 3) if hits else ""
                if s == "r1":
                    rec["examples_kept"] = " || ".join(f"{r['question']} → {r['tgt_q']}" for r in kept[:2])
                if s == "human_B":
                    loc = [r for r in hits if term not in ascii_words(r["tgt_q"])]
                    rec["examples_human"] = " || ".join(f"{r['question']} → {r['tgt_q']}" for r in loc[:2])
            rec["occurrences_dev"] = occ or 0
            rec.update(stable_equivalent="", typical_equivalent="", must_stay_english="", comment="")
            rows.append(rec)
        cols = ["term", "occurrences_dev"] + [f"kept_rate_{s}" for s in data] + \
               ["examples_kept", "examples_human", "stable_equivalent", "typical_equivalent", "must_stay_english", "comment"]
        with open(out / f"{lang}_inventory_review.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"[{lang}] {len(rows)} terms → {out / f'{lang}_inventory_review.csv'}")


if __name__ == "__main__":
    main()
