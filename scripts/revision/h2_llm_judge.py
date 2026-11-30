"""
H2b — LLM judges for the blind human-evaluation packages (all packs: spider_vi, bird_vi, spider_es,
spider_tr). Judges are from model families other than the translator (gpt-5.4-nano):
  anthropic/claude-sonnet-5.5, google/gemini-4-carbon   (temperature 0, via OpenRouter)
Each row is judged independently with the same guideline and fields as the human raters, the
system identity hidden (opaque item ids). On vi, judge-vs-human agreement calibrates how far the
judges can be trusted on es/tr, where no human raters are available.

  python scripts/revision/h2_llm_judge.py --limit 10      # pilot
  python scripts/revision/h2_llm_judge.py
Output: results/revision/H2/llm_<judge>/<pack>/judged.csv (same columns as rater files)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.gpt_client import LLMCallError, LLMFatalError, responses_completion  # noqa: E402

H1 = ROOT / "results/revision/H1"
OUT = ROOT / "results/revision/H2"
JUDGES = {"claude-sonnet-5.5": "anthropic/claude-sonnet-5.5", "gemini-4-carbon": "google/gemini-4-carbon"}
PACKS = {"spider_vi": "Vietnamese", "bird_vi": "Vietnamese", "spider_es": "Spanish", "spider_tr": "Turkish"}
LABELS = ["over_translation", "schema_leakage", "question_type_change", "quantity_or_comparison_error",
          "missing_condition", "broken_match_value", "other"]
SCORE_COLS = ["meaning_1to4", "naturalness_1to4", "schema_value_refs_ok_yes_no", "error_labels", "comment"]

SYSTEM = """You are a careful bilingual evaluator of translated database questions (Text-to-SQL benchmarks).
You rate one translation at a time, following this guideline exactly:
- meaning_1to4: 4 = same meaning; 3 = minor nuance lost; 2 = meaning partly changed; 1 = wrong/unusable.
- naturalness_1to4: 4 = fluent native {lang} text; 3 = understandable, slightly unnatural; 2 = awkward; 1 = not {lang} text.
- schema_value_refs_ok: "yes" if every database value/entity needed to answer is still recoverable (exact strings, numbers) and no structural information is lost; otherwise "no".
- error_labels: zero or more of: over_translation; schema_leakage; question_type_change; quantity_or_comparison_error; missing_condition; broken_match_value; other.
  over_translation = a term that must stay as in the database (value, identifier) was translated;
  schema_leakage = English column/table names or English domain words left untranslated where {lang} has a natural word.
Return ONLY a JSON object: {{"meaning": int, "naturalness": int, "refs_ok": "yes"|"no", "labels": [..], "comment": "<= 15 words"}}"""

USER = """English question: {q}
{ev}SQL: {sql}
{lang} translation: {t}"""


def parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        x = json.loads(m.group(0))
        mean, nat = int(x["meaning"]), int(x["naturalness"])
        if not (1 <= mean <= 4 and 1 <= nat <= 4):
            return None
        labels = [l for l in (x.get("labels") or []) if l in LABELS]
        return {"meaning_1to4": mean, "naturalness_1to4": nat,
                "schema_value_refs_ok_yes_no": "yes" if str(x.get("refs_ok", "")).lower().startswith("y") else "no",
                "error_labels": ";".join(labels), "comment": str(x.get("comment", ""))[:200]}
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="+", default=list(JUDGES))
    ap.add_argument("--packs", nargs="+", default=list(PACKS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    for jn in a.judges:
        model = JUDGES[jn]
        for pack in a.packs:
            src = H1 / pack / "rater1.csv"
            if not src.exists():
                print(f"[skip] {pack}: no package")
                continue
            rows = list(csv.DictReader(open(src, encoding="utf-8")))
            if a.limit:
                rows = rows[: a.limit]
            od = OUT / f"llm_{jn}" / pack
            od.mkdir(parents=True, exist_ok=True)
            cache_p = od / "raw.jsonl"
            done = {}
            if cache_p.exists():
                for l in open(cache_p, encoding="utf-8"):
                    x = json.loads(l)
                    if x.get("parsed"):
                        done[x["item"]] = x["parsed"]
            todo = [r for r in rows if r["item"] not in done]
            print(f"[{jn}/{pack}] {len(rows)} rows, {len(done)} done, {len(todo)} to run")
            os.environ["LLM_RUN_TAG"] = f"H2-judge-{jn}-{pack}"
            lang = PACKS[pack]
            sysmsg = SYSTEM.format(lang=lang)
            lock = threading.Lock()

            def work(r):
                ev = f"English evidence: {r['english_evidence']}\n" if r.get("english_evidence") else ""
                user = USER.format(q=r["english_question"], ev=ev, sql=r["sql"], lang=lang, t=r["translation"])
                for _ in range(2):  # one re-ask on unparsable output
                    try:
                        raw = responses_completion(sysmsg, user, model=model)
                    except LLMCallError:
                        return r["item"], None, None
                    p = parse(raw)
                    if p:
                        return r["item"], p, raw
                return r["item"], None, raw

            with ThreadPoolExecutor(max_workers=a.workers) as pool, open(cache_p, "a", encoding="utf-8") as fo:
                futs = [pool.submit(work, r) for r in todo]
                for f in as_completed(futs):
                    try:
                        item, p, raw = f.result()
                    except LLMFatalError as e:
                        print(f"[FATAL] {e}", file=sys.stderr)
                        sys.exit(2)
                    with lock:
                        fo.write(json.dumps({"item": item, "parsed": p, "raw": raw}, ensure_ascii=False) + "\n")
                        fo.flush()
                    if p:
                        done[item] = p
            with open(od / "judged.csv", "w", newline="", encoding="utf-8") as f:
                cols = list(rows[0].keys())
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in rows:
                    w.writerow({**r, **done.get(r["item"], {c: "" for c in SCORE_COLS})})
            print(f"[{jn}/{pack}] judged {sum(r['item'] in done for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
