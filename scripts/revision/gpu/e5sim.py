"""
C22 input — direct cross-lingual embedding similarity e5_sim for every system (GPU recommended).

e5_sim = cos(E5("query: " + EN source), E5("query: " + translation)), intfloat/multilingual-e5-large,
the same encoder and prefix as the paper (Section 4.2) and as BtSim (C19). Empty translations are
scored as produced (embedding of "query: ").

Systems and splits: exactly those of C19 (scripts/revision/gpu/btsim.py: dev_side + train_side), i.e.
every registry dev system for spider vi/es/tr and bird vi, plus human L5 and held-out human / GPT-R5.
BIRD scores question (q) and evidence (e) separately.

  python scripts/revision/gpu/e5sim.py --device cuda
Output: results/revision/C22/e5sim_{lang}.jsonl  {ds, lang, split, system, field, key, e5_sim}
"""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/revision/C22"


def _load_btsim():
    spec = importlib.util.spec_from_file_location("btsim", ROOT / "scripts/revision/gpu/btsim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="pilot: rows per system")
    a = ap.parse_args()
    bt = _load_btsim()
    sets = bt.dev_side() + bt.train_side()
    if a.limit:
        sets = [(d, l, s, n, rows[: a.limit]) for d, l, s, n, rows in sets]

    from sentence_transformers import SentenceTransformer
    e5 = SentenceTransformer("intfloat/multilingual-e5-large", device=a.device)
    OUT.mkdir(parents=True, exist_ok=True)

    for lang in ["vi", "es", "tr"]:
        lang_sets = [x for x in sets if x[1] == lang]
        texts = sorted({"query: " + t for *_, rows in lang_sets for r in rows for t in (r[1], r[2], r[3], r[4])})
        emb = dict(zip(texts, e5.encode(texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True)))
        with open(OUT / f"e5sim_{lang}.jsonl", "w", encoding="utf-8") as fo:
            for ds, lg, split, name, rows in lang_sets:
                for field, si, ti in [("q", 1, 3), ("e", 2, 4)]:
                    if field == "e" and ds != "bird":
                        continue
                    for r in rows:
                        if not (r[si] and r[si].strip()):
                            continue
                        s = float((emb["query: " + r[si]] * emb["query: " + r[ti]]).sum())
                        fo.write(json.dumps({"ds": ds, "lang": lg, "split": split, "system": name, "field": field,
                                             "key": r[0], "e5_sim": round(s, 6)}) + "\n")
        print(f"[{lang}] {len(lang_sets)} system-sets, {len(texts)} unique texts → {OUT / f'e5sim_{lang}.jsonl'}")


if __name__ == "__main__":
    main()
