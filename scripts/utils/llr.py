"""
Single Lexical Localisation Rate (LLR) implementation for every analysis.

    LLR(x, y) = 1 - |R(y)| / |T(x)|,   items with |T(x)| = 0 are excluded (NaN).

T(x): distinct inventory lexemes appearing as standalone ASCII words in the EN source,
      outside quoted literals, minus per-item exclusions.
R(y): lexemes of T(x) still present as standalone ASCII words in the target text.
Words containing non-ASCII letters never match (so Vietnamese/Spanish/Turkish words
with diacritics are never mistaken for English).

Inventories:
    "spider42"  — the 42-term list used in the paper (Spider phase 3).
    "bird45"    — spider42 + {school, county, district, income, rate} (BIRD phase 5 list).
Variants:
    exclude_schema=False  [A] inventory as is
    exclude_schema=True   [B] drop, per item, lexemes that equal a token of a table/column
                              name of the item's database
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SPIDER42 = [
    "name", "names", "age", "gender", "sex", "salary", "weight", "height", "birth",
    "first", "last", "country", "countries", "city", "cities", "state", "language",
    "languages", "year", "years", "date", "dates", "email", "address", "phone",
    "department", "position", "title", "budget", "rank", "score", "scores", "singer",
    "singers", "student", "students", "teacher", "teachers", "price", "population",
    "area", "description",
]
INVENTORIES = {
    "spider42": frozenset(SPIDER42),
    "bird45": frozenset(SPIDER42 + ["school", "county", "district", "income", "rate"]),
}

# language-specific inventories derived from native translations (H5 automatic), if present
for _lang in ("es", "tr"):
    _p = ROOT / f"results/revision/H5/{_lang}_auto_inventory.json"
    if _p.exists():
        for _name, _terms in json.loads(_p.read_text())["inventories"].items():
            INVENTORIES[_name] = frozenset(_terms)

_WORD = re.compile(r"(?<![\w])([A-Za-z]+)(?![\w])")
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"|`[^`]*`")
_SPLIT_ID = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")

TABLES = {
    "spider": ROOT / "data/spider/tables.json",
    "bird_dev": ROOT / "data/bird/dev/dev_tables.json",
    "bird_train": ROOT / "data/bird/train/train_tables.json",
}


def ascii_words(text: str) -> set[str]:
    return {m.lower() for m in _WORD.findall(text or "")}


def source_terms(en_text: str, inventory: str = "spider42") -> set[str]:
    inv = INVENTORIES[inventory]
    unquoted = _QUOTED.sub(" ", en_text or "")
    return ascii_words(unquoted) & inv


@lru_cache(maxsize=None)
def _schema_tokens(tables_key: str) -> dict[str, frozenset[str]]:
    path = TABLES[tables_key]
    out = {}
    for db in json.loads(path.read_text()):
        toks: set[str] = set()
        names = [c[1] for c in db.get("column_names_original", []) if c[0] >= 0]
        names += [c[1] for c in db.get("column_names", []) if c[0] >= 0]
        names += db.get("table_names_original", []) + db.get("table_names", [])
        for n in names:
            for part in re.split(r"[\s_]+", n):
                toks.update(t.lower() for t in _SPLIT_ID.findall(part))
        out[db["db_id"]] = frozenset(toks)
    return out


def schema_tokens(db_id: str, tables_key: str) -> frozenset[str]:
    return _schema_tokens(tables_key).get(db_id, frozenset())


def item_llr(en_text: str, tgt_text: str, inventory: str = "spider42",
             exclude: set[str] | frozenset[str] = frozenset()) -> dict:
    t = source_terms(en_text, inventory) - set(exclude)
    if not t:
        return {"llr": float("nan"), "n_terms": 0, "retained": []}
    r = sorted(t & ascii_words(tgt_text or ""))
    return {"llr": 1.0 - len(r) / len(t), "n_terms": len(t), "retained": r}


def corpus_llr(values: list[float]) -> dict:
    v = [x for x in values if not (isinstance(x, float) and math.isnan(x))]
    return {"n_valid": len(v), "n_total": len(values),
            "mean": round(sum(v) / len(v), 6) if v else None}
