"""
Re-score the stored G6 SQL predictions (results/revision/G6/<ds>_<lang>/*.jsonl) by re-executing them on
the real SQLite databases, under two comparison rules (CPU only, no model calls):

  ours     : the G6 rule — multiset of rows with values sorted inside each row; row order only
             matters when the Spider gold SQL contains ORDER BY (BIRD: never). Uses the exact
             execution/comparison functions of {spider,bird}/phase3_gpt/02_evaluate.py.
  bird_off : official BIRD rule — set(pred_rows) == set(gold_rows), column order kept.

Per system → results/revision/G6_official/<ds>_<lang>/<system>.jsonl, one line per item:
  {id, stored_ea, ours, bird_off, gold_ok}
Per run    → results/revision/G6_official/<ds>_<lang>_summary.json with, per system: n, EA stored /
  ours / bird_off, ours_ne_stored (sanity: re-execution should reproduce stored EA) and gold_failed.

  python scripts/revision/g6_official_rescore.py --dataset bird   --lang vi --db-root data/bird/dev/dev_databases
  python scripts/revision/g6_official_rescore.py --dataset spider --lang vi --db-root data/spider/database
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402

OUT = ROOT / "results/revision/G6_official"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["spider", "bird"], required=True)
    ap.add_argument("--lang", choices=["vi", "es", "tr"], default="vi")
    ap.add_argument("--db-root", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--systems", nargs="+", default=["all"])
    a = ap.parse_args()
    ds = a.dataset
    ev = _load_module(ROOT / f"scripts/{ds}/phase3_gpt/02_evaluate.py", f"ev_{ds}")
    db_root = Path(a.db_root)
    src = ROOT / f"results/revision/G6/{ds}_{a.lang}"
    gold = {r["key"]: r for r in S.load_system(ds, a.lang, "en")}  # key → db_id, gold SQL, id

    cache: dict[tuple[str, str], tuple[bool, list | None]] = {}
    lock = threading.Lock()

    def run(db_id: str, sql: str):
        k = (db_id, sql)
        with lock:
            if k in cache:
                return cache[k]
        res = ev._execute_sql(db_root / db_id / f"{db_id}.sqlite", sql)
        with lock:
            cache[k] = res
        return res

    def gold_sql(r):
        return ev._postprocess_sql(r["gold"]) if ds == "spider" else r["gold"]

    files = sorted(src.glob("*.jsonl")) if a.systems == ["all"] else [src / f"{s}.jsonl" for s in a.systems]
    out_dir = OUT / f"{ds}_{a.lang}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for f in files:
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]

        def score(x):
            g = gold.get(x["key"])
            if g is None:
                return None
            gs = gold_sql(g)
            ok_g, g_rows = run(g["db_id"], gs)
            ok_p, p_rows = run(g["db_id"], x["sql_pred"])
            if ok_p and ok_g and p_rows is not None and g_rows is not None:
                order = ("order by" in gs.lower()) if ds == "spider" else False
                ours = int(bool(ev._result_eq(g_rows, p_rows, order)))
                try:
                    off = int(set(p_rows) == set(g_rows))
                except TypeError:  # unhashable cell values
                    off = int(sorted(map(repr, set(map(tuple, p_rows)))) == sorted(map(repr, set(map(tuple, g_rows)))))
            else:
                ours = off = 0
            return {"id": x["id"], "stored_ea": int(x["ea"]), "ours": ours, "bird_off": off, "gold_ok": bool(ok_g)}

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            res = [r for r in pool.map(score, rows) if r is not None]
        with open(out_dir / f"{f.stem}.jsonl", "w", encoding="utf-8") as fo:
            for r in res:
                fo.write(json.dumps(r) + "\n")
        n = len(res)
        s = {"n": n, "ea_stored": round(sum(r["stored_ea"] for r in res) / n, 4),
             "ea_ours": round(sum(r["ours"] for r in res) / n, 4),
             "ea_bird_off": round(sum(r["bird_off"] for r in res) / n, 4),
             "ours_ne_stored": sum(r["ours"] != r["stored_ea"] for r in res),
             "ours_ne_bird_off": sum(r["ours"] != r["bird_off"] for r in res),
             "gold_failed": sum(not r["gold_ok"] for r in res), "unmatched_keys": len(rows) - n}
        summary[f.stem] = s
        print(f"{ds}_{a.lang:2s} {f.stem:28s} n={n:4d} stored={s['ea_stored']:.4f} ours={s['ea_ours']:.4f} "
              f"bird_off={s['ea_bird_off']:.4f} ours_ne_stored={s['ours_ne_stored']} "
              f"ours_ne_bird_off={s['ours_ne_bird_off']} gold_failed={s['gold_failed']}", flush=True)
    (OUT / f"{ds}_{a.lang}_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
