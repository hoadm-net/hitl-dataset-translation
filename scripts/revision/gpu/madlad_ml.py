"""
G2 — MADLAD-400-3B-MT translation of the Spider dev questions into es / tr, reusing the vi baseline
code (scripts/baselines/01_translate_madlad.py: fp32, beam 4, max_new 256), with the target prefix
changed to <2es> / <2tr>. Needs transformers<=4.47 (see the baseline script) → separate venv on Vast.

  python scripts/revision/gpu/madlad_ml.py --lang es
Output: data/spider/multilingual/{lang}/madlad/dev/translations.json (question_tgt)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["es", "tr"], required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    m = _load_module(ROOT / "scripts/baselines/01_translate_madlad.py", "madlad_base")
    m.VI_PREFIX = f"<2{a.lang}> "
    dev = json.loads((ROOT / "data/spider/extracted/dev.json").read_text())
    if a.limit:
        dev = dev[: a.limit]
    od = ROOT / f"data/spider/multilingual/{a.lang}/madlad/dev"
    od.mkdir(parents=True, exist_ok=True)
    path = od / "translations.jsonl"
    done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if path.exists() else set()
    todo = [r for r in dev if r["id"] not in done]
    tok, model = m.load_model(fp16=False)
    with open(path, "a", encoding="utf-8") as fo:
        for i in range(0, len(todo), 64):  # write every 64 items (resume granularity)
            chunk = todo[i:i + 64]
            outs = m.translate_batch(tok, model, [r["question"] for r in chunk], m.MAX_NEW_Q, a.batch_size)
            for r, t in zip(chunk, outs):
                fo.write(json.dumps({"id": r["id"], "db_id": r["db_id"], "question": r["question"],
                                     "query": r["query"], "sql_class": r.get("sql_class", ""),
                                     "question_tgt": t.strip()}, ensure_ascii=False) + "\n")
            fo.flush()
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    if not a.limit and len(rows) >= len(dev):
        order = {r["id"]: k for k, r in enumerate(dev)}
        rows.sort(key=lambda r: order[r["id"]])
        (od / "translations.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print(f"[done] → {od / 'translations.json'}")


if __name__ == "__main__":
    main()
