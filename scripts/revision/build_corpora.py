"""
Build fine-tuning corpora for the GPU students (CPU; run after the GPT batches).

  Spider es/tr, variant A|B : human L3 (aligned rows, question_tgt_{v}) + GPT train25 (r5_{v})
                              → data/spider/multilingual/{lang}/corpus_{v}.json
  Spider vi (Llama, E3)     : existing data/spider/merged/finetune_corpus.json (used as is)
  E5 CycleDistill-style     : GPT zero-shot on the same L3 ∪ train25 ids, minimally cleaned
      Spider vi → data/spider/multilingual/vi/corpus_e5_zeroshot.json
      BIRD vi   → data/bird/revision/corpus_e5_zeroshot.json
Cleaning (E5 only): keep the first non-empty line that is not an echoed prompt field
("SQL:", "Bảng:", "Cơ sở dữ liệu:", "Database:", "Table:"); count of modified items is logged.
Corpus rows use the phase-4 field names (question_vi / evidence_vi) regardless of language.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "data/spider/multilingual"
ECHO = re.compile(r"^\s*(SQL|Bảng|Cơ sở dữ liệu|CSDL|Database|Table|Schema)\s*:", re.I)


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def clean(text: str) -> tuple[str, bool]:
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    keep = [l for l in lines if not ECHO.match(l)]
    out = keep[0] if keep else (lines[0] if lines else "")
    return out, out != (text or "").strip()


def main():
    stats = {}
    l3_ids = [x["id"] for x in J(ROOT / "data/spider/extracted/seeds/L3_greedy.json")]
    for lang in ["es", "tr"]:
        rows = {r["id"]: r for r in J(ML / lang / "train.json")}
        for v in "AB":
            gpt_p = ML / lang / f"gpt/train25/r5_{v}/translations.json"
            if not gpt_p.exists():
                print(f"[skip] {lang}/{v}: GPT train25 not complete")
                continue
            human = [{"id": i, "db_id": rows[i]["db_id"], "question": rows[i]["question"], "query": rows[i]["query"],
                      "sql_class": rows[i]["sql_class"], "question_vi": rows[i][f"question_tgt_{v}"], "source": "human-l3"}
                     for i in l3_ids if rows[i]["aligned"]]
            gpt = [{"id": r["id"], "db_id": r["db_id"], "question": r["question"], "query": r["query"],
                    "sql_class": r.get("sql_class", ""), "question_vi": r["question_tgt"], "source": "gpt-25pct"}
                   for r in J(gpt_p)]
            corpus = human + gpt
            (ML / lang / f"corpus_{v}.json").write_text(json.dumps(corpus, ensure_ascii=False, indent=1))
            stats[f"spider_{lang}_{v}"] = {"human": len(human), "gpt": len(gpt)}
    # E5 Spider vi
    p = ML / "vi/gpt/ft40/r1/translations.json"
    if p.exists():
        out, changed = [], 0
        for r in J(p):
            q, c = clean(r["question_tgt"])
            changed += c
            out.append({"id": r["id"], "db_id": r["db_id"], "question": r["question"], "query": r["query"],
                        "sql_class": r.get("sql_class", ""), "question_vi": q, "source": "gpt-zeroshot"})
        (ML / "vi/corpus_e5_zeroshot.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        stats["spider_vi_e5"] = {"n": len(out), "cleaned": changed}
    # E5 BIRD vi
    p = ROOT / "data/bird/revision/gpt/ft40/r1/translations.json"
    if p.exists():
        out, changed = [], 0
        for r in J(p):
            q, c1 = clean(r["question_vi"])
            e, c2 = clean(r["evidence_vi"])
            changed += c1 or c2
            out.append({"id": r["id"], "db_id": r["db_id"], "question": r["question"], "evidence": r["evidence"],
                        "SQL": r["SQL"], "sql_class": r.get("sql_class", ""), "question_vi": q, "evidence_vi": e,
                        "source": "gpt-zeroshot"})
        (ROOT / "data/bird/revision/corpus_e5_zeroshot.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        stats["bird_vi_e5"] = {"n": len(out), "cleaned": changed}
    (ROOT / "results/revision").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/revision/corpora_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
