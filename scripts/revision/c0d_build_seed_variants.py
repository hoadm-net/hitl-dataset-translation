"""
C0d — Build human-translation files for es / tr aligned to repo Spider ids, two variants:
  [A] original human translation
      es: MultiSpider with_original_value ; tr: TURSpider as released
  [B] DB values restored to the English DB values
      es: MultiSpider with_english_value
      tr: TURSpider question with each target-SQL literal replaced by the positionally
          aligned EN-SQL literal (only when literal counts match)
Rows whose SQL skeleton differs from Spider (misaligned / rewritten) get aligned=False.

Output: data/spider/multilingual/{es,tr}/{train,dev}.json
  fields: id, db_id, question(EN), query(EN), sql_class, question_tgt_A, question_tgt_B,
          aligned, values_kept_A, values_kept_B
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c0_audit_external import (EXT, MS, ROOT, LIT, literals, load_repo, load_tur,  # noqa: E402
                               skeleton)

OUT = ROOT / "data/spider/multilingual"
MS_ORIG = EXT / "multispider/dataset/multispider/with_original_value"


def raw_literals(sql: str) -> list[str]:
    return [a if a is not None and m.group(0)[0] == "'" else b
            for m in LIT.finditer(sql or "") for a, b in [m.groups()]]


def values_kept(en_q: str, en_sql: str, tgt_q: str) -> bool | None:
    lits = [l for l in literals(en_sql) if l.lower() in en_q.lower()]
    if not lits:
        return None
    return all(l.lower() in tgt_q.lower() for l in lits)


def restore_tr(q_tr: str, sql_tr: str, sql_en: str) -> str:
    lt, le = raw_literals(sql_tr), raw_literals(sql_en)
    if len(lt) != len(le):
        return q_tr
    out = q_tr
    for t, e in zip(lt, le):
        t, e = (t or "").strip(), (e or "").strip()
        if not t or not e or t.lower() == e.lower():
            continue
        out = re.sub(re.escape(t), e.replace("\\", r"\\"), out, flags=re.IGNORECASE)
    return out


def main():
    stats = {}
    for lang in ["es", "tr"]:
        (OUT / lang).mkdir(parents=True, exist_ok=True)
        for split in ["train", "dev"]:
            repo = load_repo(split)
            if lang == "es":
                a = json.loads((MS_ORIG / f"{split}_es.json").read_text())
                b = json.loads((MS / f"{split}_es.json").read_text())
                qa = [x["question"] for x in a]
                qb = [x["question"] for x in b]
                aligned = [skeleton(r["query"]) == skeleton(x["query"]) for r, x in zip(repo, b)]
            else:
                t = load_tur(split)
                qa = [x["question"] for x in t]
                qb = [restore_tr(x["question"], x["query"], r["query"]) for r, x in zip(repo, t)]
                aligned = [skeleton(r["query"]) == skeleton(x["query"]) for r, x in zip(repo, t)]
            rows = []
            for i, r in enumerate(repo):
                rows.append({
                    "id": r["id"], "db_id": r["db_id"], "question": r["question"],
                    "query": r["query"], "sql_class": r.get("sql_class", ""),
                    "question_tgt_A": qa[i], "question_tgt_B": qb[i],
                    "aligned": aligned[i],
                    "values_kept_A": values_kept(r["question"], r["query"], qa[i]),
                    "values_kept_B": values_kept(r["question"], r["query"], qb[i]),
                })
            (OUT / lang / f"{split}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
            vk = lambda k: (lambda v: round(sum(v) / len(v), 4))([x[k] for x in rows if x[k] is not None])
            stats[f"{lang}_{split}"] = {
                "n": len(rows), "aligned": sum(x["aligned"] for x in rows),
                "values_kept_A": vk("values_kept_A"), "values_kept_B": vk("values_kept_B"),
                "changed_by_B": sum(x["question_tgt_A"] != x["question_tgt_B"] for x in rows),
            }
    seeds = {f"L{k}": {x["id"] for x in json.loads(
        (ROOT / f"data/spider/extracted/seeds/L{k}_greedy.json").read_text())} for k in range(1, 6)}
    for lang in ["es", "tr"]:
        tr = {x["id"]: x for x in json.loads((OUT / lang / "train.json").read_text())}
        stats[f"{lang}_seed_unaligned"] = {L: sum(not tr[i]["aligned"] for i in ids)
                                           for L, ids in seeds.items()}
    (ROOT / "results/revision/C0").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/revision/C0/seed_variants_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
