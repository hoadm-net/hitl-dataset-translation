"""
C19 — BtSim for every system with two back-translators (GPU recommended).

  [opus] Helsinki-NLP/opus-mt-{vi,es,tr}-en      (vi = the original paper setting)
  [nllb] facebook/nllb-200-distilled-600M        (src vie_Latn / spa_Latn / tur_Latn → eng_Latn)
BtSim = cos(E5("query: " + back_translation), E5("query: " + EN source)), intfloat/multilingual-e5-large.

Systems: all registry dev systems (scripts/revision/systems.py) for spider vi/es/tr and bird vi,
plus train-side sets: human L5 (spider vi, bird vi), held-out L5\\L3 human and GPT-R5 (E6;
spider vi/es/tr, bird vi). BIRD scores question (q) and evidence (e) separately.
Back-translations are cached by (backtranslator, text) in results/revision/C19/bt_cache_*.jsonl.

Output: results/revision/C19/btsim_{opus|nllb}_{lang}.jsonl (rewritten each run)
  {ds, lang, split, system, field, backtranslator, key, bt}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402

OUT = ROOT / "results/revision/C19"
OPUS = {"vi": "Helsinki-NLP/opus-mt-vi-en", "es": "Helsinki-NLP/opus-mt-es-en", "tr": "Helsinki-NLP/opus-mt-tr-en"}
NLLB = "facebook/nllb-200-distilled-600M"
NLLB_SRC = {"vi": "vie_Latn", "es": "spa_Latn", "tr": "tur_Latn"}


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def h(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def train_side() -> list[tuple]:
    """(ds, lang, split, system, rows[key, src_q, src_e, tgt_q, tgt_e])"""
    out = []
    sp_l5 = J(ROOT / "data/spider/manual/L5_vi.json")
    out.append(("spider", "vi", "train", "human_L5",
                [(S.qkey(r["question"]), r["question"], "", r["question_vi"], "") for r in sp_l5]))
    bd_l5 = J(ROOT / "data/bird/manual/L5_vi.json")
    out.append(("bird", "vi", "train", "human_L5",
                [(S.qkey(r["question"], r.get("evidence", "")), r["question"], r.get("evidence", ""),
                  r["question_vi"], r.get("evidence_vi", "")) for r in bd_l5]))
    l3 = {x["id"] for x in J(ROOT / "data/spider/extracted/seeds/L3_greedy.json")}
    ho = [r for r in sp_l5 if r["id"] not in l3]
    out.append(("spider", "vi", "heldout", "human",
                [(S.qkey(r["question"]), r["question"], "", r["question_vi"], "") for r in ho]))
    for lang in ["vi", "es", "tr"]:
        d = ROOT / f"data/spider/multilingual/{lang}/gpt/heldout"
        for sub in sorted(d.glob("r5*/translations.json")) if d.exists() else []:
            out.append(("spider", lang, "heldout", f"gpt_{sub.parent.name}",
                        [(S.qkey(r["question"]), r["question"], "", r["question_tgt"], "") for r in J(sub)]))
        if lang != "vi":
            rows = {r["id"]: r for r in J(ROOT / f"data/spider/multilingual/{lang}/train.json")}
            for v in "AB":
                out.append(("spider", lang, "heldout", f"human_{v}",
                            [(S.qkey(rows[r["id"]]["question"]), rows[r["id"]]["question"], "",
                              rows[r["id"]][f"question_tgt_{v}"], "") for r in ho if rows[r["id"]]["aligned"]]))
    bl3 = {x["id"] for x in J(ROOT / "data/bird/extracted/seeds/L3_greedy.json")}
    bho = [r for r in bd_l5 if r["id"] not in bl3]
    out.append(("bird", "vi", "heldout", "human",
                [(S.qkey(r["question"], r.get("evidence", "")), r["question"], r.get("evidence", ""),
                  r["question_vi"], r.get("evidence_vi", "")) for r in bho]))
    p = ROOT / "data/bird/revision/gpt/heldout/r5/translations.json"
    if p.exists():
        out.append(("bird", "vi", "heldout", "gpt_r5",
                    [(S.qkey(r["question"], r.get("evidence", "")), r["question"], r.get("evidence", ""),
                      r["question_vi"], r.get("evidence_vi", "")) for r in J(p)]))
    return out


def dev_side() -> list[tuple]:
    out = []
    for ds, lang in [("spider", "vi"), ("spider", "es"), ("spider", "tr"), ("bird", "vi")]:
        for name in S.list_systems(ds, lang):
            if name == "en":
                continue
            rows = S.load_system(ds, lang, name)
            out.append((ds, lang, "dev", name,
                        [(r["key"], r["question"], r["evidence"], r["tgt_q"], r["tgt_e"]) for r in rows]))
    return out


class BackTranslator:
    def __init__(self, kind: str, lang: str, device: str, batch: int):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.kind, self.lang, self.batch, self.device = kind, lang, batch, device
        name = OPUS[lang] if kind == "opus" else NLLB
        self.tok = AutoTokenizer.from_pretrained(name, **({"src_lang": NLLB_SRC[lang]} if kind == "nllb" else {}))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()

    def __call__(self, texts: list[str]) -> list[str]:
        import torch
        out = []
        for i in range(0, len(texts), self.batch):
            chunk = [t if t.strip() else "." for t in texts[i:i + self.batch]]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            kw = {"forced_bos_token_id": self.tok.convert_tokens_to_ids("eng_Latn")} if self.kind == "nllb" else {}
            with torch.inference_mode():
                gen = self.model.generate(**enc, num_beams=4, max_new_tokens=256, **kw)
            out.extend(self.tok.batch_decode(gen, skip_special_tokens=True))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--backtranslators", nargs="+", default=["opus", "nllb"])
    ap.add_argument("--limit", type=int, default=0, help="pilot: rows per system")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sets = dev_side() + train_side()
    if a.limit:
        sets = [(d, l, s, n, rows[: a.limit]) for d, l, s, n, rows in sets]

    from sentence_transformers import SentenceTransformer
    e5 = SentenceTransformer("intfloat/multilingual-e5-large", device=a.device)

    for bt_kind in a.backtranslators:
        for lang in ["vi", "es", "tr"]:
            lang_sets = [x for x in sets if x[1] == lang]
            if not lang_sets:
                continue
            cache_p = OUT / f"bt_cache_{bt_kind}_{lang}.jsonl"
            cache = {}
            if cache_p.exists():
                for l in open(cache_p, encoding="utf-8"):
                    r = json.loads(l)
                    cache[r["h"]] = r["bt"]
            texts = sorted({t for *_, rows in lang_sets for (_, _, _, tq, te) in rows for t in (tq, te)
                            if t and t.strip() and h(t) not in cache})
            print(f"[{bt_kind}/{lang}] {len(texts)} new texts to back-translate")
            if texts:
                bt = BackTranslator(bt_kind, lang, a.device, a.batch)
                with open(cache_p, "a", encoding="utf-8") as fo:
                    for i in range(0, len(texts), 512):
                        chunk = texts[i:i + 512]
                        for t, b in zip(chunk, bt(chunk)):
                            cache[h(t)] = b
                            fo.write(json.dumps({"h": h(t), "bt": b}, ensure_ascii=False) + "\n")
                        fo.flush()
                del bt
            # similarities
            with open(OUT / f"btsim_{bt_kind}_{lang}.jsonl", "w", encoding="utf-8") as fo:
                for ds, lg, split, name, rows in lang_sets:
                    for field, si, ti in [("q", 1, 3), ("e", 2, 4)]:
                        pairs = [(r[0], r[si], r[ti]) for r in rows if r[si] and r[si].strip()]
                        if not pairs or (field == "e" and ds != "bird"):
                            continue
                        src = ["query: " + p[1] for p in pairs]
                        bts = ["query: " + (cache.get(h(p[2]), "") if p[2].strip() else "") for p in pairs]
                        es = e5.encode(src, batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
                        eb = e5.encode(bts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
                        sims = (es * eb).sum(1)
                        for (k, _, _), s in zip(pairs, sims):
                            fo.write(json.dumps({"ds": ds, "lang": lg, "split": split, "system": name, "field": field,
                                                 "backtranslator": bt_kind, "key": k, "bt": round(float(s), 6)}) + "\n")
            print(f"[{bt_kind}/{lang}] similarities written")


if __name__ == "__main__":
    main()
