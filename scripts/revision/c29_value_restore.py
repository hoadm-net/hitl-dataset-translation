"""
C29 / E8 (exploratory, outside prereg-v1) — Does restoring DB values in translations recover EA?

Motivated by C25a: student translations lose DB values (strings that must match DB content).
For each system and Spider dev item, required values V come from one of two sources:
  oracle  : gold-SQL string literals that appear verbatim in the EN question (upper bound)
  dbmatch : EN-question n-grams (1–6 words, ≥3 chars) equal to a text value stored in the item's DB
            (deployable: no gold SQL)
Values missing from the translation (case-insensitive substring) are restored by one of:
  append   : append ' ("v1", "v2")' to the translation (deterministic)
  postedit : gpt-5.4-nano minimal edit so each value appears verbatim; if the output still misses
             a value, fall back to append. Items with nothing missing are left unchanged.
Then EA is computed with the GPT evaluator (scripts/revision/nl2sql_eval.py, registry systems
`<system>__vf-<source>-<method>`), and compared paired with the original system and GPT R5.

  python scripts/revision/c29_value_restore.py build   [--limit N]
  python scripts/revision/c29_value_restore.py prefill   # reuse original EA for unchanged items
  python scripts/revision/nl2sql_eval.py --backend gpt --dataset spider --lang <l> --systems <...>
  python scripts/revision/c29_value_restore.py analyze
Output: data/spider/multilingual/{lang}/valuefix/<system>__vf-<src>-<method>/translations.json,
        results/revision/C29/value_restore.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402

ML = ROOT / "data/spider/multilingual"
DB = ROOT / "data/spider/database"
OUT = ROOT / "results/revision/C29"
LANG = {"vi": "Vietnamese", "es": "Spanish", "tr": "Turkish"}
TARGETS = {
    "vi": ["oss", "oss_llama", "oss_e5_zeroshot", "madlad", "r5"],
    "es": ["oss_qwen_A", "oss_qwen_B", "oss_llama_A", "oss_llama_B", "madlad", "r5_A", "r5_B"],
    "tr": ["oss_qwen_A", "oss_qwen_B", "oss_llama_A", "oss_llama_B", "madlad", "r5_A", "r5_B"],
}
LIT = re.compile(r"'([^']+)'|\"([^\"]+)\"")
STOP = set("the a an of in on at to for and or with by from is are was were be what which who whom whose how "
           "many much all any each every name names list show find give return count number".split())
SYS_PE = ("You minimally edit a translated database question so that the given database values appear "
          "exactly as written. Do not translate or alter those values. Change only what is necessary and "
          "keep the rest of the translation identical. Output only the edited translation.")


@lru_cache(maxsize=None)
def db_values(db_id: str) -> frozenset[str]:
    vals = set()
    p = DB / db_id / f"{db_id}.sqlite"
    try:
        con = sqlite3.connect(str(p))
        con.text_factory = lambda b: b.decode(errors="ignore")
        for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            for col in con.execute(f'PRAGMA table_info("{t}")').fetchall():
                try:
                    for (v,) in con.execute(f'SELECT DISTINCT "{col[1]}" FROM "{t}" LIMIT 3000'):
                        if isinstance(v, str) and 3 <= len(v.strip()) <= 60 and re.search(r"[A-Za-z]", v):
                            vals.add(v.strip().lower())
                except sqlite3.Error:
                    pass
        con.close()
    except sqlite3.Error:
        pass
    return frozenset(vals)


def values_oracle(r: dict) -> list[str]:
    q = r["question"]
    out = []
    for a, b in LIT.findall(r["gold"]):
        v = (a or b).strip()
        if v and v.lower() in q.lower():
            i = q.lower().index(v.lower())
            out.append(q[i:i + len(v)])
    return list(dict.fromkeys(out))


def values_dbmatch(r: dict) -> list[str]:
    vals = db_values(r["db_id"])
    toks = re.findall(r"[\w'.&-]+", r["question"])
    found, used = [], set()
    for n in range(6, 0, -1):
        for i in range(len(toks) - n + 1):
            if any(j in used for j in range(i, i + n)):
                continue
            gram = " ".join(toks[i:i + n]).strip(".")
            if len(gram) < 3 or all(t.lower() in STOP for t in toks[i:i + n]):
                continue
            if gram.lower() in vals:
                found.append(gram)
                used.update(range(i, i + n))
    return found


def append_fix(tgt: str, missing: list[str]) -> str:
    return f'{tgt.rstrip()} (' + ", ".join(f'"{m}"' for m in missing) + ")"


def build(limit: int, workers: int):
    from utils.gpt_client import LLMCallError, responses_completion
    for lang, systems in TARGETS.items():
        avail = set(S.list_systems("spider", lang))
        for name in systems:
            if name not in avail:
                print(f"[skip] {lang}/{name} not available")
                continue
            rows = S.load_system("spider", lang, name)
            if limit:
                rows = rows[:limit]
            for src, fn in [("oracle", values_oracle), ("dbmatch", values_dbmatch)]:
                need = {r["key"]: [v for v in fn(r) if v.lower() not in (r["tgt_q"] or "").lower()] for r in rows}
                for method in ["append", "postedit"]:
                    od = ML / lang / "valuefix" / f"{name}__vf-{src}-{method}"
                    od.mkdir(parents=True, exist_ok=True)
                    final = od / "translations.json"
                    if final.exists() and not limit:
                        continue
                    cache_p = od / "postedit_cache.jsonl"
                    cache = {}
                    if cache_p.exists():
                        for l in open(cache_p, encoding="utf-8"):
                            x = json.loads(l)
                            cache[x["key"]] = x["out"]
                    lock = threading.Lock()
                    os.environ["LLM_RUN_TAG"] = f"C29-{lang}-{name}-{src}"

                    def fix(r):
                        miss = need[r["key"]]
                        if not miss:
                            return r["tgt_q"], "unchanged"
                        if method == "append":
                            return append_fix(r["tgt_q"], miss), "append"
                        if r["key"] in cache:
                            out = cache[r["key"]]
                        else:
                            user = (f"English question: {r['question']}\n{LANG[lang]} translation: {r['tgt_q']}\n"
                                    f"Values that must appear verbatim (copy exactly, do not translate): "
                                    + ", ".join(f'"{m}"' for m in miss) + "\nEdited translation:")
                            try:
                                out = responses_completion(SYS_PE, user)
                            except LLMCallError:
                                return append_fix(r["tgt_q"], miss), "fallback_error"
                            with lock, open(cache_p, "a", encoding="utf-8") as fo:
                                fo.write(json.dumps({"key": r["key"], "out": out}, ensure_ascii=False) + "\n")
                        out = (out or "").strip().splitlines()[0] if out and out.strip() else ""
                        if out and all(m.lower() in out.lower() for m in miss):
                            return out, "postedit"
                        return append_fix(r["tgt_q"], miss), "fallback_append"

                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        res = list(pool.map(fix, rows))
                    recs, counts = [], {}
                    for r, (t, how) in zip(rows, res):
                        counts[how] = counts.get(how, 0) + 1
                        recs.append({"id": r["id"], "db_id": r["db_id"], "question": r["question"],
                                     "query": r["gold"], "question_tgt": t, "fix": how,
                                     "values_required": [v for v in (values_oracle(r) if src == "oracle" else values_dbmatch(r))],
                                     "values_missing": need[r["key"]]})
                    if not limit:
                        final.write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
                    (od / "stats.json").write_text(json.dumps(counts, indent=1))
                    print(f"[{lang}/{name}/{src}/{method}] {counts}")


def prefill():
    """Copy the original system's GPT-evaluator result for every item left unchanged, so only
    modified items are re-scored (isolates the effect of the fix; avoids evaluator noise)."""
    for lang, systems in TARGETS.items():
        base = ROOT / "results/revision/C21" / ("spider" if lang == "vi" else f"spider_{lang}")
        for name in systems:
            src = base / f"{name}.jsonl"
            if not src.exists():
                continue
            orig = {json.loads(l)["key"]: l for l in open(src, encoding="utf-8")}
            for d in sorted((ML / lang / "valuefix").glob(f"{name}__vf-*")):
                tj = d / "translations.json"
                if not tj.exists():
                    continue
                rows = json.loads(tj.read_text(encoding="utf-8"))
                dst = base / f"{d.name}.jsonl"
                have = set()
                if dst.exists():
                    have = {json.loads(l)["key"] for l in open(dst, encoding="utf-8")}
                n = 0
                with open(dst, "a", encoding="utf-8") as fo:
                    for r in rows:
                        k = S.qkey(r["question"])
                        if r["fix"] == "unchanged" and k in orig and k not in have:
                            x = json.loads(orig[k]); x["system"] = d.name
                            fo.write(json.dumps(x, ensure_ascii=False) + "\n"); n += 1
                print(f"[prefill] {lang}/{d.name}: {n} unchanged items copied")


def analyze():
    sys.path.insert(0, str(ROOT / "scripts"))
    from utils.paired_stats import paired_binary
    rep = {}
    for lang, systems in TARGETS.items():
        base = ROOT / "results/revision/C21" / ("spider" if lang == "vi" else f"spider_{lang}")
        load = lambda n: ({json.loads(l)["key"]: json.loads(l)["ea"] for l in open(base / f"{n}.jsonl")}
                          if (base / f"{n}.jsonl").exists() else {})
        for name in systems:
            orig = load(name)
            r5 = load("r5" if lang == "vi" else f"r5_{name[-1]}" if name[-2] == "_" else "r5_B")
            for src in ["oracle", "dbmatch"]:
                for method in ["append", "postedit"]:
                    vf = load(f"{name}__vf-{src}-{method}")
                    if not vf or not orig:
                        continue
                    ks = sorted(set(vf) & set(orig) & set(r5))
                    st = ML / lang / "valuefix" / f"{name}__vf-{src}-{method}" / "stats.json"
                    rep[f"{lang}/{name}/{src}-{method}"] = {
                        "fix_counts": json.loads(st.read_text()) if st.exists() else None,
                        "ea_orig": round(sum(orig[k] for k in ks) / len(ks), 4),
                        "ea_fixed": round(sum(vf[k] for k in ks) / len(ks), 4),
                        "fixed_vs_orig": paired_binary([vf[k] for k in ks], [orig[k] for k in ks]),
                        "fixed_vs_gpt_r5": paired_binary([vf[k] for k in ks], [r5[k] for k in ks]),
                        "orig_vs_gpt_r5_diff": round(sum(orig[k] - r5[k] for k in ks) / len(ks), 4)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "value_restore.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep.items():
        a, b = v["fixed_vs_orig"], v["fixed_vs_gpt_r5"]
        print(f"{k:42s} EA {v['ea_orig']:.3f}→{v['ea_fixed']:.3f}  Δ={a['diff']:+.4f} {a['ci']['95']['newcombe']} | "
              f"vs R5 before {v['orig_vs_gpt_r5_diff']:+.4f} after {b['diff']:+.4f} {b['ci']['95']['newcombe']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "prefill", "analyze"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"build": lambda: build(a.limit, a.workers), "prefill": prefill, "analyze": analyze}[a.stage]()


if __name__ == "__main__":
    main()
