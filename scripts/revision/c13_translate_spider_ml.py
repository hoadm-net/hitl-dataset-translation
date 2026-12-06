"""
C12–C17 — Spider GPT translation for any target language (vi / es / tr), reusing the
phase-3 QF-BKD selection and prompts (spider/phase3_gpt/01_translate_dev.py).

Prompts: vi uses the original templates verbatim; es/tr use the same templates with the
language name substituted (written to <out>/prompts/ for the record).

Seeds (exemplar pools):
  vi    : data/spider/manual/L{1..5}_greedy_vi.json (human)
  es/tr : data/spider/multilingual/{lang}/train.json, field question_tgt_{A|B}, restricted to
          the L{1..5} ids; tr rows with aligned=False are dropped (prereg-v1).
  R2    : GPT zero-shot translation of L1 into the target language (variant-free).
Quality weights for QF-BKD: e5_sim(EN, exemplar translation), cached per language/variant.

Splits (targets):
  dev      : Spider dev (1,034)
  train25  : the GPT-25% train ids used for vi (data/spider/gpt/gpt_train_25pct.json)
  heldout  : L5 \ L3 train ids (E6)
  ft40     : L3 ∪ train25 ids (E5, zero-shot only)
Selectors: qfbkd (default), random (--sel-seed), rbm25 (BM25 top-100 + n-gram-coverage rerank,
after Agrawal et al. 2023). Pool for random/rbm25 = the same seed level, no class restriction.

Addendum (prereg-v2):
  --prompt-variant neutral : rule 2 ("Keep ALL technical terms in English …") removed from both
                             system prompts, later rules renumbered; everything else verbatim.
                             R2 then uses its own GPT zero-shot L1 seed made with the same prompt.
                             Tag suffix "_neutral".
  --seed-n N               : with --round 3, the exemplar pool is the first N items of L1 in greedy
                             selection order (a prefix of the greedy cover, so pools stay nested);
                             es/tr then drop aligned=False rows as in prereg-v1. Tag "seed{N}".
  --tag-suffix S           : appended to the output tag (e.g. a reproduction check).

Robustness: per-item JSONL checkpoint (resume), transient LLM errors skipped and retried on the
next run, fatal errors stop the run, --limit for pilots.

Examples:
  python scripts/revision/c13_translate_spider_ml.py --lang es --variant A --split dev --round 5 --limit 20
  python scripts/revision/c13_translate_spider_ml.py --lang tr --split dev --round 1
  python scripts/revision/c13_translate_spider_ml.py --lang vi --split dev --round 5 --selector rbm25
Output: data/spider/multilingual/{lang}/gpt/{split}/{tag}/translations.jsonl (+ .json when complete)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.gpt_client import LLMCallError, LLMFatalError, responses_completion  # noqa: E402

LANG_NAME = {"vi": "Vietnamese", "es": "Spanish", "tr": "Turkish"}
ML = ROOT / "data/spider/multilingual"
ROUND_LEVEL = {3: 1, 4: 2, 5: 3, 6: 4, 7: 5}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TD = _load_module(ROOT / "scripts/spider/phase3_gpt/01_translate_dev.py", "spider_td")


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def ids_of(path) -> list[str]:
    return [x["id"] for x in J(path)]


# ── prompts ──────────────────────────────────────────────────────────────────

RULE2 = re.compile(r"^2\. Keep ALL technical terms in English \(table names, column names, database names\)\n",
                   re.MULTILINE)


def neutralise(system_prompt: str) -> str:
    """Drop rule 2 and renumber the rules after it (3→2, 4→3)."""
    out, n = RULE2.subn("", system_prompt)
    if n != 1:
        raise ValueError("rule 2 not found exactly once in the system prompt")
    return re.sub(r"^([3-9])\. ", lambda m: f"{int(m.group(1)) - 1}. ", out, flags=re.MULTILINE)


def templates(lang: str, out_dir: Path, prompt_variant: str = "orig") -> dict[str, str]:
    t = TD._load_templates()
    if lang != "vi":
        t = {k: v.replace("Vietnamese", LANG_NAME[lang]) for k, v in t.items()}
    if prompt_variant == "neutral":
        t = {k: (neutralise(v) if k in ("system_fs", "system_zs") else v) for k, v in t.items()}
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
    for k, v in t.items():
        (out_dir / "prompts" / f"{k}.txt").write_text(v, encoding="utf-8")
    return t


# ── seeds ────────────────────────────────────────────────────────────────────

def human_seed(lang: str, variant: str, level: int, first_n: int = 0) -> list[dict]:
    """Human exemplar pool of level L{level}; first_n > 0 keeps only the first first_n ids of
    L{level} in greedy selection order (file order of L{level}_greedy.json)."""
    order = ids_of(ROOT / f"data/spider/extracted/seeds/L{level}_greedy.json")
    if first_n:
        if first_n > len(order):
            raise ValueError(f"--seed-n {first_n} exceeds L{level} size {len(order)}")
        order = order[:first_n]
    if lang == "vi":
        rows = J(ROOT / f"data/spider/manual/L{level}_greedy_vi.json")
        if [r["id"] for r in rows[:len(order)]] != order:
            raise ValueError(f"L{level}_greedy_vi.json is not in greedy order")
        return rows[:len(order)]
    ids = set(order)
    rows = J(ML / lang / "train.json")
    out = []
    for r in rows:
        if r["id"] in ids and r["aligned"]:
            out.append({"id": r["id"], "db_id": r["db_id"], "question": r["question"], "query": r["query"],
                        "sql_class": r["sql_class"], "question_vi": r[f"question_tgt_{variant}"]})
    return out


def quality_scores(lang: str, tag: str, seed: list[dict]) -> dict[str, float]:
    if lang == "vi" and not tag.startswith("r2"):  # vi human pool: phase-2 scores
        return TD._load_quality_scores()
    cache = ML / lang / f"seed_quality_{tag}.json"
    q = J(cache) if cache.exists() else {}
    miss = [s for s in seed if s["id"] not in q]
    if miss:
        from utils.similarity import compute_similarities_batch
        sims = compute_similarities_batch([s["question"] for s in miss], [s["question_vi"] for s in miss])
        q.update({s["id"]: float(v) for s, v in zip(miss, sims)})
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(q))
    return q


# ── selectors ────────────────────────────────────────────────────────────────

_TOK = re.compile(r"[a-z0-9]+")


def _toks(s: str) -> list[str]:
    return _TOK.findall(s.lower())


class RBM25:
    """BM25 retrieval (top-100) + greedy n-gram (1–4) coverage rerank of the source."""

    def __init__(self, pool: list[dict]):
        from rank_bm25 import BM25Okapi
        self.pool = pool
        self.bm = BM25Okapi([_toks(p["question"]) for p in pool])

    @staticmethod
    def _ngrams(t: list[str]) -> set:
        return {tuple(t[i:i + n]) for n in range(1, 5) for i in range(len(t) - n + 1)}

    def select(self, q: str, k: int) -> list[dict]:
        qt = _toks(q)
        scores = self.bm.get_scores(qt)
        top = np.argsort(-scores)[:100]
        need = self._ngrams(qt)
        chosen = []
        for _ in range(k):
            best, best_gain = None, -1
            for i in top:
                if i in chosen:
                    continue
                gain = len(need & self._ngrams(_toks(self.pool[i]["question"])))
                if gain > best_gain:
                    best, best_gain = i, gain
            if best is None:
                break
            chosen.append(best)
            need -= self._ngrams(_toks(self.pool[best]["question"]))
        return [self.pool[i] for i in chosen]


def random_select(pool: list[dict], item_id: str, seed: int, k: int) -> list[dict]:
    h = int(hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()[:12], 16)
    return random.Random(h).sample(pool, min(k, len(pool)))


# ── targets ──────────────────────────────────────────────────────────────────

def targets(split: str) -> list[dict]:
    if split == "dev":
        return J(ROOT / "data/spider/extracted/dev.json")
    train = {r["id"]: r for r in J(ROOT / "data/spider/extracted/train.json")}
    t25 = ids_of(ROOT / "data/spider/gpt/gpt_train_25pct.json")
    l3 = ids_of(ROOT / "data/spider/extracted/seeds/L3_greedy.json")
    l5 = ids_of(ROOT / "data/spider/extracted/seeds/L5_greedy.json")
    ids = {"train25": t25, "heldout": [i for i in l5 if i not in set(l3)], "ft40": l3 + t25}[split]
    return [train[i] for i in ids]


def embeddings(items: list[dict]) -> dict[str, np.ndarray]:
    caches = [ROOT / "data/spider/extracted/dev_embeddings_e5.npz",
              ROOT / "data/spider/manual/seed_embeddings_e5.npz",
              ROOT / "data/spider/gpt/gpt_train_25pct_emb.npz"]
    out = {}
    for c in caches:
        if c.exists():
            z = np.load(c, allow_pickle=False)
            out.update({str(i): e for i, e in zip(z["ids"].tolist(), z["embeddings"])})
    miss = [it for it in items if it["id"] not in out]
    if miss:
        out.update(TD._load_or_compute_embeddings(miss, ROOT / "data/spider/multilingual/extra_emb_e5.npz", "extra"))
    return out


# ── R2 control seed (GPT zero-shot L1 in target language) ────────────────────

def r2_seed(lang: str, workers: int, prompt_variant: str = "orig") -> list[dict]:
    sfx = "" if prompt_variant == "orig" else f"_{prompt_variant}"
    path = ML / lang / "gpt" / f"r2_seed{sfx}" / "translations.jsonl"
    l1 = J(ROOT / "data/spider/extracted/seeds/L1_greedy.json")
    run_items(lang, l1, lambda it: [], path, workers, templates(lang, path.parent, prompt_variant), f"r2seed{sfx}")
    done = {json.loads(l)["id"]: json.loads(l) for l in open(path, encoding="utf-8")}
    if prompt_variant != "orig" and len(done) < len(l1):  # addendum: never run R2 on a partial seed
        print(f"[r2seed{sfx}] incomplete ({len(done)}/{len(l1)}) — re-run to fill skipped items", file=sys.stderr)
        sys.exit(3)
    return [{**it, "question_vi": done[it["id"]]["question_tgt"]} for it in l1 if it["id"] in done]


# ── runner ───────────────────────────────────────────────────────────────────

def run_items(lang, items, pick, out_path: Path, workers: int, tmpl: dict, run_tag: str) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    todo = [it for it in items if it["id"] not in done]
    print(f"[{run_tag}] {len(items)} items, {len(done)} done, {len(todo)} to run → {out_path}")
    if not todo:
        return {"ok": 0, "skipped": 0, "done": len(done)}
    os.environ["LLM_RUN_TAG"] = run_tag
    jobs = []
    for it in todo:  # exemplar selection is cheap and deterministic: do it up front
        fs = pick(it)
        jobs.append((it, [{"id": e["id"], "db_id": e["db_id"], "question": e["question"],
                           "query": e["query"], "question_vi": e["question_vi"]} for e in fs]))
    fatal = threading.Event()
    stats = Counter()

    def work(job):
        if fatal.is_set():
            return None
        it, fs = job
        sp, up = TD._build_prompt({**it, "few_shot_examples": fs}, tmpl)
        try:
            out = responses_completion(sp, up)
        except LLMCallError:
            return "skip"
        return {"id": it["id"], "db_id": it["db_id"], "question": it["question"], "query": it["query"],
                "sql_class": it.get("sql_class", ""), "question_tgt": out,
                "exemplar_ids": [e["id"] for e in fs]}

    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=workers) as pool, open(out_path, "a", encoding="utf-8") as fo:
        futs = [pool.submit(work, j) for j in jobs]
        try:
            for f in as_completed(futs):
                try:
                    r = f.result()
                except LLMFatalError as e:
                    fatal.set()
                    print(f"[FATAL] {e} — stopping; finished items are saved.", file=sys.stderr)
                    continue
                except Exception as e:
                    stats["skipped"] += 1
                    print(f"[warn] {type(e).__name__}: {e}", file=sys.stderr)
                    continue
                if r is None:
                    continue
                if r == "skip":
                    stats["skipped"] += 1
                    continue
                with lock:
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fo.flush()
                stats["ok"] += 1
        except KeyboardInterrupt:
            fatal.set()
            raise
    if fatal.is_set():
        sys.exit(2)
    stats["done"] = len(done) + stats["ok"]
    print(f"[{run_tag}] ok={stats['ok']} skipped={stats['skipped']} total_done={stats['done']}/{len(items)}")
    return dict(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["vi", "es", "tr"], required=True)
    ap.add_argument("--variant", choices=["A", "B"], default="A", help="human-seed variant (es/tr)")
    ap.add_argument("--split", choices=["dev", "train25", "heldout", "ft40"], default="dev")
    ap.add_argument("--round", type=int, default=0, help="1 zero-shot, 2 GPT-control, 3–7 human L1–L5")
    ap.add_argument("--quality-only", action="store_true", help="precompute QF-BKD quality cache for the L5 pool and exit")
    ap.add_argument("--selector", choices=["qfbkd", "random", "rbm25"], default="qfbkd")
    ap.add_argument("--sel-seed", type=int, default=42)
    ap.add_argument("--prompt-variant", choices=["orig", "neutral"], default="orig",
                    help="neutral = rule 2 (keep technical terms in English) removed (prereg-v2, exp. A)")
    ap.add_argument("--seed-n", type=int, default=0,
                    help="with --round 3: pool = first N L1 items in greedy order (prereg-v2, exp. B)")
    ap.add_argument("--tag-suffix", default="", help="appended to the output tag")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.seed_n and a.round != 3:
        ap.error("--seed-n needs --round 3 (the L1 pool)")

    if a.quality_only:
        seed = human_seed(a.lang, a.variant, 5)
        q = quality_scores(a.lang, a.variant, seed)
        print(f"[quality] {a.lang}/{a.variant}: {len(q)} cached")
        return
    if a.round not in range(1, 8):
        ap.error("--round 1..7 required")

    if a.round == 1:
        tag = "r1"
    elif a.round == 2:
        tag = "r2"
    else:
        tag = (f"seed{a.seed_n}" if a.seed_n else f"r{a.round}") + ("" if a.lang == "vi" else f"_{a.variant}")
    if a.selector != "qfbkd":
        tag += f"_sel-{a.selector}" + (str(a.sel_seed) if a.selector == "random" else "")
    if a.prompt_variant != "orig":
        tag += f"_{a.prompt_variant}"
    tag += a.tag_suffix
    out_dir = ML / a.lang / "gpt" / a.split / tag
    tmpl = templates(a.lang, out_dir, a.prompt_variant)

    items = targets(a.split)
    if a.limit:
        items = items[: a.limit]

    if a.round == 1:
        pick = lambda it: []
    else:
        if a.round == 2:
            seed = r2_seed(a.lang, a.workers, a.prompt_variant)
            qtag = "r2" if a.prompt_variant == "orig" else f"r2_{a.prompt_variant}"
        else:
            seed = human_seed(a.lang, a.variant, ROUND_LEVEL[a.round], a.seed_n)
            print(f"[seed] {a.lang}/{a.variant} L{ROUND_LEVEL[a.round]}"
                  + (f" first {a.seed_n}" if a.seed_n else "") + f": {len(seed)} exemplars")
            qtag = a.variant if a.lang != "vi" else "vi"
        if a.selector == "qfbkd":
            qs = quality_scores(a.lang, qtag, seed)
            by_class = defaultdict(list)
            for s in seed:
                by_class[s.get("sql_class", "")].append(s)
            emb = embeddings(items + seed)
            pick = lambda it: TD.select_bkd(it, emb[it["id"]], by_class, emb, qs)
        elif a.selector == "random":
            pick = lambda it: random_select(seed, it["id"], a.sel_seed, TD.FEW_SHOT_K)
        else:
            rb = RBM25(seed)
            pick = lambda it: rb.select(it["question"], TD.FEW_SHOT_K)

    path = out_dir / "translations.jsonl"
    stats = run_items(a.lang, items, pick, path, a.workers, tmpl, f"C13-{a.lang}-{a.split}-{tag}")
    if not a.limit and stats.get("done") == len(items):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        order = {it["id"]: i for i, it in enumerate(items)}
        rows.sort(key=lambda r: order.get(r["id"], 1e9))
        (out_dir / "translations.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[done] complete → {out_dir / 'translations.json'}")


if __name__ == "__main__":
    main()
