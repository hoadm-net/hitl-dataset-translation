"""
H1 — Build the blind human-evaluation package.

Sample (fixed, seed 42): 150 Spider dev items stratified by the 10 sql_class values (15 each, or
all if fewer, topped up proportionally) and 100 BIRD dev items stratified by difficulty.
Systems per language: MT (madlad), zero-shot (r1), GPT R5, hybrid (Qwen student).
  vi Spider: madlad, r1, r5, oss          vi BIRD: madlad, r1, r5, oss
  es/tr Spider: madlad, r1, r5_B, oss_qwen_B   (variant B = prereg primary pipeline input? both
                variants are run; human eval uses B to keep load at 4 systems; A noted as limitation)
Output per language (+ BIRD): one CSV per rater with shuffled rows and opaque item ids, a key
file mapping opaque ids to (key, system), the 20-item calibration subset, and the guideline.
Missing systems are reported; rerun when they exist.

Output: results/revision/H1/{lang}/rater{1,2}.csv, key.json, calibration.csv; guideline.md
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402

OUT = ROOT / "results/revision/H1"
PLAN = {("spider", "vi"): ["madlad", "r1", "r5", "oss"],
        ("spider", "es"): ["madlad", "r1", "r5_B", "oss_qwen_B"],
        ("spider", "tr"): ["madlad", "r1", "r5_B", "oss_qwen_B"],
        ("bird", "vi"): ["madlad", "r1", "r5", "oss"]}
COLS = ["item", "english_question", "english_evidence", "sql", "translation",
        "meaning_1to4", "naturalness_1to4", "schema_value_refs_ok_yes_no", "error_labels", "comment"]
GUIDE = """# Human evaluation guideline (blind)

For each row read the English question (and evidence for BIRD), the SQL, and the translation.
- meaning_1to4: 4 = same meaning; 3 = minor nuance lost; 2 = meaning partly changed; 1 = wrong/unusable.
- naturalness_1to4: 4 = fluent native text; 3 = understandable, slightly unnatural; 2 = awkward; 1 = not target-language text.
- schema_value_refs_ok_yes_no: yes if every DB value / entity needed to answer is still recoverable (e.g. exact strings, numbers) and no structural information is lost.
- error_labels (semicolon-separated, empty if none): over_translation; schema_leakage; question_type_change (e.g. list→count); quantity_or_comparison_error; missing_condition; broken_match_value; other.
Do not try to guess which system produced a translation. Complete the 20 calibration rows first and discuss disagreements before the main set.
"""


def sample_keys() -> dict[str, list[str]]:
    rng = random.Random(42)
    out = {}
    sp = sorted(S.load_system("spider", "vi", "en"), key=lambda r: r["key"])
    by = defaultdict(list)
    for r in sp:
        by[r["sql_class"]].append(r["key"])
    picked = []
    for c in sorted(by):
        rng.shuffle(by[c])
        picked += by[c][:15]
    rest = [k for c in sorted(by) for k in by[c][15:]]
    rng.shuffle(rest)
    picked += rest[: 150 - len(picked)]
    out["spider"] = picked[:150]
    bd = sorted(S.load_system("bird", "vi", "en"), key=lambda r: r["key"])
    byd = defaultdict(list)
    for r in bd:
        byd[r["difficulty"]].append(r["key"])
    quota = {"simple": 50, "moderate": 35, "challenging": 15}
    bk = []
    for d, q in quota.items():
        rng.shuffle(byd[d])
        bk += byd[d][:q]
    out["bird"] = bk
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "guideline.md").write_text(GUIDE, encoding="utf-8")
    keys = sample_keys()
    (OUT / "sample_keys.json").write_text(json.dumps(keys, indent=1))
    status = {}
    for (ds, lang), syss in PLAN.items():
        avail = set(S.list_systems(ds, lang))
        missing = [s for s in syss if s not in avail]
        status[f"{ds}_{lang}"] = {"missing": missing}
        if missing:
            print(f"[{ds}/{lang}] waiting for: {missing}")
            continue
        data = {s: {r["key"]: r for r in S.load_system(ds, lang, s)} for s in syss}
        rows, key = [], {}
        for k in keys[ds]:
            for s in syss:
                r = data[s][k]
                oid = hashlib.sha1(f"{ds}|{lang}|{s}|{k}".encode()).hexdigest()[:10]
                key[oid] = {"key": k, "system": s}
                tr = r["tgt_q"] + (("\n[evidence] " + r["tgt_e"]) if ds == "bird" and r["tgt_e"] else "")
                rows.append({"item": oid, "english_question": r["question"], "english_evidence": r["evidence"],
                             "sql": r["gold"], "translation": tr})
        od = OUT / f"{ds}_{lang}"
        od.mkdir(parents=True, exist_ok=True)
        (od / "key.json").write_text(json.dumps(key, indent=1))
        calib_keys = set(keys[ds][:5])
        calib = [x for x in rows if key[x["item"]]["key"] in calib_keys]
        for rater in (1, 2):
            rr = list(rows)
            random.Random(1000 + rater).shuffle(rr)
            for name, part in [(f"rater{rater}.csv", rr), ("calibration.csv", calib)]:
                with open(od / name, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=COLS)
                    w.writeheader()
                    for x in part:
                        w.writerow({c: x.get(c, "") for c in COLS})
        status[f"{ds}_{lang}"]["rows"] = len(rows)
        print(f"[{ds}/{lang}] {len(rows)} rows per rater → {od}")
    (OUT / "status.json").write_text(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
