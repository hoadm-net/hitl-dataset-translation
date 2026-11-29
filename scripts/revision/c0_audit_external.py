"""
C0 — Audit external human translations of Spider (MultiSpider es/vi, TURSpider tr)
against the repo's Spider train/dev order and ids.

Checks per language and split:
  1. alignment   : row i of external file == spider-{split}-{i+1:05d} (SQL skeleton match)
  2. values      : string literals of the EN gold SQL that appear verbatim in the EN question
                   — fraction still verbatim in the target question
  3. identifiers : snake_case / identifier-shaped tokens in the question (EN vs target)
  4. schema words: translated schema names (natural form) mentioned in target question
Also writes a 50-item side-by-side sample (L5 seed ids) for manual reading.

Output: results/revision/C0/audit.json, results/revision/C0/sample_L5.md
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data/external"
MS = EXT / "multispider/dataset/multispider/with_english_value"
OUT = ROOT / "results/revision/C0"

SQL_KW = set("""SELECT FROM WHERE GROUP BY ORDER HAVING LIMIT JOIN ON AS AND OR NOT IN LIKE
BETWEEN IS NULL DISTINCT COUNT SUM AVG MIN MAX UNION INTERSECT EXCEPT ASC DESC EXISTS
INNER LEFT OUTER CASE WHEN THEN ELSE END CAST""".split())
TOK = re.compile(r"'[^']*'|\"[^\"]*\"|[A-Za-z_À-ɏİıŞşĞğ][\wÀ-ɏİıŞşĞğ]*|\d+(?:\.\d+)?|[^\s\w]",
                 re.UNICODE)
LIT = re.compile(r"'([^']*)'|\"([^\"]*)\"")
IDENT = re.compile(r"\b\w+_\w+\b", re.UNICODE)


def skeleton(sql: str) -> list[str]:
    out = []
    toks = [t for t in TOK.findall(sql or "") if t != ";"]
    for j, t in enumerate(toks):
        u = t.upper()
        if t[0] == '"' and j > 0 and toks[j - 1] == ".":   # T1."no" is an identifier
            out.append("ID")
        elif u in SQL_KW or re.fullmatch(r"\d+(?:\.\d+)?", t) or re.fullmatch(r"[^\s\w]", t):
            out.append(u)
        elif t[0] in "'\"":
            out.append("LIT")
        else:
            out.append("ID")
    return out


def literals(sql: str) -> list[str]:
    return [a or b for a, b in LIT.findall(sql or "") if (a or b).strip()]


def load_repo(split: str) -> list[dict]:
    return json.loads((ROOT / f"data/spider/extracted/{split}.json").read_text())


def load_ms(lang: str, split: str) -> list[dict]:
    return json.loads((MS / f"{split}_{lang}.json").read_text())


def load_tur(split: str) -> list[dict]:
    path = EXT / f"turspider_hf/{split}.csv"
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def schema_names(tables_path: Path) -> dict[str, list[str]]:
    """db_id -> list of natural column + table names (lowercased)."""
    out = {}
    for db in json.loads(tables_path.read_text()):
        names = [c[1].lower() for c in db["column_names"] if c[0] >= 0]
        names += [t.lower() for t in db["table_names"]]
        out[db["db_id"]] = names
    return out


def audit(lang: str, split: str, ext: list[dict], repo: list[dict], seed_ids: set[str],
          en_schema: dict, tgt_schema: dict | None, db_map: dict[str, str] | None) -> dict:
    n = min(len(ext), len(repo))
    res = Counter()
    mismatches = []
    for i in range(n):
        r, e = repo[i], ext[i]
        if skeleton(r["query"]) == skeleton(e["query"]):
            res["skeleton_match"] += 1
        else:
            mismatches.append(r["id"])
        q_en, q_t = r["question"], e["question"]
        # values
        lits = [l for l in literals(r["query"]) if l.lower() in q_en.lower()]
        if lits:
            res["items_with_value"] += 1
            if all(l.lower() in q_t.lower() for l in lits):
                res["values_all_kept"] += 1
        # identifier-shaped tokens
        res["ident_en"] += bool(IDENT.search(q_en))
        res["ident_tgt"] += bool(IDENT.search(q_t))
        # translated schema words mentioned
        if tgt_schema is not None:
            db_t = db_map.get(r["db_id"], r["db_id"]) if db_map else r["db_id"]
            en_names = set(en_schema.get(r["db_id"], []))
            tn = [w for w in tgt_schema.get(db_t, []) if len(w) >= 4 and w not in en_names]
            ql = q_t.lower()
            if any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", ql) for w in tn):
                res["mentions_translated_schema_name"] += 1
            if any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", ql) for w in en_names if len(w) >= 4):
                res["mentions_english_schema_name"] += 1
        if r["id"] in seed_ids:
            res["seed_items"] += 1
    rate = lambda k, d=n: round(res[k] / d, 4) if d else None
    return {
        "lang": lang, "split": split, "n_external": len(ext), "n_repo": len(repo),
        "skeleton_match_rate": rate("skeleton_match"),
        "first_mismatches": mismatches[:10],
        "value_kept_rate": rate("values_all_kept", res["items_with_value"]),
        "n_items_with_value": res["items_with_value"],
        "ident_shaped_en_rate": rate("ident_en"),
        "ident_shaped_tgt_rate": rate("ident_tgt"),
        "translated_schema_name_rate": rate("mentions_translated_schema_name") if tgt_schema else None,
        "english_schema_name_rate": rate("mentions_english_schema_name") if tgt_schema else None,
        "seed_items_covered": res["seed_items"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seed_ids = {x["id"] for x in json.loads((ROOT / "data/spider/extracted/seeds/L5_greedy.json").read_text())}
    en_schema = schema_names(MS / "tables_en.json")
    report = {"checks": []}
    ext_all = {}
    for split in ["train", "dev"]:
        repo = load_repo(split)
        for lang in ["en", "es", "vi"]:
            ext = load_ms(lang, split)
            ext_all[(f"ms_{lang}", split)] = ext
            tgt_schema = schema_names(MS / f"tables_{lang}.json") if lang != "en" else None
            report["checks"].append(audit(f"ms_{lang}", split, ext, repo, seed_ids,
                                          en_schema, tgt_schema, None))
        tur = load_tur(split)
        ext_all[("tr", split)] = tur
        report["checks"].append(audit("tr_turspider", split, tur, repo, seed_ids,
                                      en_schema, None, None))
        # EN question text equality for MultiSpider en (sanity)
        ms_en = ext_all[("ms_en", split)]
        report[f"ms_en_question_equal_{split}"] = round(
            sum(a["question"].strip() == b["question"].strip() for a, b in zip(repo, ms_en)) / len(repo), 4)

    # ours (vi human L5) for reference on value / ident rates
    l5 = json.loads((ROOT / "data/spider/manual/L5_vi.json").read_text())
    ours = Counter()
    for r in l5:
        lits = [l for l in literals(r["query"]) if l.lower() in r["question"].lower()]
        if lits:
            ours["with_value"] += 1
            ours["kept"] += all(l.lower() in r["question_vi"].lower() for l in lits)
        ours["ident"] += bool(IDENT.search(r["question_vi"]))
    report["ours_vi_L5"] = {"n": len(l5), "value_kept_rate": round(ours["kept"] / ours["with_value"], 4),
                            "ident_shaped_tgt_rate": round(ours["ident"] / len(l5), 4)}

    (OUT / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))

    # 50-item side-by-side sample from L5 seed (train)
    repo = load_repo("train")
    idx = {r["id"]: i for i, r in enumerate(repo)}
    ours_map = {r["id"]: r["question_vi"] for r in l5}
    random.seed(42)
    ids = random.sample(sorted(seed_ids), 50)
    lines = ["# C0 sample — 50 L5 seed items (train)\n"]
    for sid in ids:
        i = idx[sid]
        lines.append(f"## {sid} ({repo[i]['db_id']})\n")
        lines.append(f"- SQL: `{repo[i]['query']}`")
        lines.append(f"- EN: {repo[i]['question']}")
        lines.append(f"- es (MultiSpider): {ext_all[('ms_es','train')][i]['question']}")
        lines.append(f"- tr (TURSpider): {ext_all[('tr','train')][i]['question']}")
        lines.append(f"- tr SQL: `{ext_all[('tr','train')][i]['query']}`")
        lines.append(f"- vi (ours): {ours_map.get(sid,'')}")
        lines.append(f"- vi (MultiSpider): {ext_all[('ms_vi','train')][i]['question']}\n")
    (OUT / "sample_L5.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
