"""
C20 — reference-based and QE translation metrics.

  chrF++ (sacreBLEU, sentence level; CPU) and COMET-22 (Unbabel/wmt22-comet-da; GPU) against
  human references:
     Spider dev vi : MultiSpider vi (with_english_value) — `ref_ms_vi`
     Spider dev es/tr : human A and human B (two references, scored separately)
     Spider held-out (L5\\L3) vi : the team's human translations; es/tr : human A / B
  CometKiwi (Unbabel/wmt22-cometkiwi-da; GPU, reference-free) for BIRD dev systems (q and e).

Output: results/revision/C20/mt_items.jsonl  {ds, lang, split, system, field, ref, metric, key, score}
  python scripts/revision/gpu/mt_metrics.py --metrics chrf            (CPU)
  python scripts/revision/gpu/mt_metrics.py --metrics comet cometkiwi (GPU)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402

OUT = ROOT / "results/revision/C20"


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def spider_refs(lang: str) -> dict[str, dict[str, str]]:
    """ref_name -> {key: reference}"""
    dev = J(ROOT / "data/spider/extracted/dev.json")
    if lang == "vi":
        ms = J(ROOT / "data/external/multispider/dataset/multispider/with_english_value/dev_vi.json")
        return {"ref_ms_vi": {S.qkey(d["question"]): m["question"] for d, m in zip(dev, ms)}}
    rows = [r for r in J(ROOT / f"data/spider/multilingual/{lang}/dev.json") if r["aligned"]]
    return {f"ref_human_{v}": {S.qkey(r["question"]): r[f"question_tgt_{v}"] for r in rows} for v in "AB"}


def heldout_sets() -> list[tuple]:
    """(lang, system, {key: hyp}, {ref_name: {key: ref}}, {key: src})"""
    out = []
    l3 = {x["id"] for x in J(ROOT / "data/spider/extracted/seeds/L3_greedy.json")}
    ho = [r for r in J(ROOT / "data/spider/manual/L5_vi.json") if r["id"] not in l3]
    src = {S.qkey(r["question"]): r["question"] for r in ho}
    for lang in ["vi", "es", "tr"]:
        if lang == "vi":
            refs = {"ref_human_team": {S.qkey(r["question"]): r["question_vi"] for r in ho}}
        else:
            rows = {r["id"]: r for r in J(ROOT / f"data/spider/multilingual/{lang}/train.json")}
            refs = {f"ref_human_{v}": {S.qkey(rows[r["id"]]["question"]): rows[r["id"]][f"question_tgt_{v}"]
                                       for r in ho if rows[r["id"]]["aligned"]} for v in "AB"}
        d = ROOT / f"data/spider/multilingual/{lang}/gpt/heldout"
        for sub in sorted(d.glob("r5*/translations.json")) if d.exists() else []:
            hyp = {S.qkey(r["question"]): r["question_tgt"] for r in J(sub)}
            out.append((lang, f"gpt_{sub.parent.name}", hyp, refs, src))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="+", default=["chrf"], choices=["chrf", "comet", "cometkiwi"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--gpus", type=int, default=1)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    jobs = []  # (ds, lang, split, system, field, ref_name, [(key, src, hyp, ref)])
    for lang in ["vi", "es", "tr"]:
        refs = spider_refs(lang)
        for name in S.list_systems("spider", lang):
            if name == "en":
                continue
            rows = S.load_system("spider", lang, name)
            for rn, rm in refs.items():
                items = [(r["key"], r["question"], r["tgt_q"], rm[r["key"]]) for r in rows if r["key"] in rm]
                jobs.append(("spider", lang, "dev", name, "q", rn, items))
    for lang, name, hyp, refs, src in heldout_sets():
        for rn, rm in refs.items():
            items = [(k, src[k], hyp[k], rm[k]) for k in hyp if k in rm and k in src]
            jobs.append(("spider", lang, "heldout", name, "q", rn, items))

    if "chrf" in a.metrics:
        from sacrebleu.metrics import CHRF
        chrf = CHRF(word_order=2)
        with open(OUT / "mt_items_chrf.jsonl", "w", encoding="utf-8") as fo:
            for ds, lang, split, name, field, rn, items in jobs:
                for k, _, hyp, ref in items:
                    s = chrf.sentence_score(hyp or "", [ref]).score
                    fo.write(json.dumps({"ds": ds, "lang": lang, "split": split, "system": name, "field": field,
                                         "ref": rn, "metric": "chrf++", "key": k, "score": round(s, 4)}) + "\n")
        print(f"[chrF++] {sum(len(j[-1]) for j in jobs)} segments")

    if "comet" in a.metrics:
        from comet import download_model, load_from_checkpoint
        model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
        with open(OUT / "mt_items_comet22.jsonl", "w", encoding="utf-8") as fo:
            for ds, lang, split, name, field, rn, items in jobs:
                data = [{"src": s, "mt": h or "", "ref": r} for _, s, h, r in items]
                scores = model.predict(data, batch_size=a.batch, gpus=a.gpus, progress_bar=False).scores
                for (k, *_), sc in zip(items, scores):
                    fo.write(json.dumps({"ds": ds, "lang": lang, "split": split, "system": name, "field": field,
                                         "ref": rn, "metric": "comet22", "key": k, "score": round(float(sc), 6)}) + "\n")
                print(f"[comet22] {lang}/{split}/{name}/{rn} done")

    if "cometkiwi" in a.metrics:
        from comet import download_model, load_from_checkpoint
        model = load_from_checkpoint(download_model("Unbabel/wmt22-cometkiwi-da"))
        with open(OUT / "mt_items_cometkiwi.jsonl", "w", encoding="utf-8") as fo:
            for name in S.list_systems("bird", "vi"):
                if name == "en":
                    continue
                rows = S.load_system("bird", "vi", name)
                for field, sk, tk in [("q", "question", "tgt_q"), ("e", "evidence", "tgt_e")]:
                    items = [r for r in rows if r[sk].strip()]
                    data = [{"src": r[sk], "mt": r[tk] or ""} for r in items]
                    scores = model.predict(data, batch_size=a.batch, gpus=a.gpus, progress_bar=False).scores
                    for r, sc in zip(items, scores):
                        fo.write(json.dumps({"ds": "bird", "lang": "vi", "split": "dev", "system": name, "field": field,
                                             "ref": "none", "metric": "cometkiwi", "key": r["key"],
                                             "score": round(float(sc), 6)}) + "\n")
                print(f"[cometkiwi] bird/{name} done")


if __name__ == "__main__":
    main()
