"""
C18 — Contamination check: does GPT zero-shot output reproduce the public human translations
(MultiSpider es/vi, TURSpider tr) more than expected?

For each language, on Spider dev: chrF++ and exact-match rate of
  (a) GPT R1 vs the public human reference,
  (b) GPT R1 vs an independent system (MADLAD, when available; else GPT R5 / random-selector run)
  (c) the independent system vs the human reference,
plus the share of items where GPT R1 is identical to the human reference.
Unusually high (a) relative to (c), or many exact matches, flags possible memorisation.

Output: results/revision/C18/contamination.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402
from sacrebleu.metrics import CHRF  # noqa: E402

OUT = ROOT / "results/revision/C18"


def norm(s: str) -> str:
    return " ".join((s or "").lower().replace("¿", "").replace("?", "").replace(".", "").split())


def main():
    chrf = CHRF(word_order=2)
    rep = {}
    for lang, ref_name in [("vi", "human_ms_vi"), ("es", "human_A"), ("es", "human_B"),
                           ("tr", "human_A"), ("tr", "human_B")]:
        names = S.list_systems("spider", lang)
        if "r1" not in names or ref_name not in names:
            continue
        ref = {r["key"]: r["tgt_q"] for r in S.load_system("spider", lang, ref_name)}
        r1 = {r["key"]: r["tgt_q"] for r in S.load_system("spider", lang, "r1")}
        other_name = next((n for n in ["madlad", "r5_sel-random42", "r5_A_sel-random42", "r5"] if n in names), None)
        other = {r["key"]: r["tgt_q"] for r in S.load_system("spider", lang, other_name)} if other_name else {}
        keys = sorted(set(ref) & set(r1) & (set(other) if other else set(r1)))

        def score(h, r):
            return round(chrf.corpus_score([h[k] for k in keys], [[r[k] for k in keys]]).score, 2)

        rep[f"{lang}/{ref_name}"] = {
            "n": len(keys), "independent_system": other_name,
            "chrf_r1_vs_ref": score(r1, ref),
            "chrf_other_vs_ref": score(other, ref) if other else None,
            "chrf_r1_vs_other": score(r1, other) if other else None,
            "exact_r1_eq_ref": round(sum(norm(r1[k]) == norm(ref[k]) for k in keys) / len(keys), 4),
            "exact_other_eq_ref": round(sum(norm(other[k]) == norm(ref[k]) for k in keys) / len(keys), 4) if other else None,
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "contamination.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
