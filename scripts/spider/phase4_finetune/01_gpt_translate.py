"""
Phase 4 — Spider: GPT translates 25% of non-L5 train items (R5 config, L3_vi exemplars)

Pipeline:
  1. Load train.json, exclude L5 IDs → 6,494 non-L5 items
  2. Greedy-sample 2,165 items (≈25% of train) by sql_class coverage
  3. BKD-Select 3 exemplars per item from L3_vi pool (same config as Phase 3 R5)
  4. GPT translate with ThreadPoolExecutor(MAX_WORKERS) — parallel API calls
  5. Batch-compute bt_sim on main thread (GPU-safe)
  6. Checkpoint every CHECKPOINT_EVERY completions

Outputs → data/spider/gpt/
  gpt_train_25pct.json     — 2,165 translated items (final)
  gpt_train_25pct_ckpt.json — checkpoint (in-progress)

Usage:
  python scripts/spider/phase4_finetune/01_gpt_translate.py
  python scripts/spider/phase4_finetune/01_gpt_translate.py --dry-run
  python scripts/spider/phase4_finetune/01_gpt_translate.py --workers 30
  python scripts/spider/phase4_finetune/01_gpt_translate.py --force
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.gpt_client import responses_completion          # noqa: E402
from utils.similarity import compute_similarities_batch    # noqa: E402
from utils.schema_loader import format_schema_text         # noqa: E402
from utils.sampler import greedy_cover                     # noqa: E402

# ── Paths ────────────────────────────────────────────────────────────────────
TRAIN_INPUT     = ROOT / "data/spider/extracted/train.json"
L5_SEED_FILE    = ROOT / "data/spider/manual/L5_greedy_vi.json"
L3_SEED_FILE    = ROOT / "data/spider/manual/L3_greedy_vi.json"
ANNOTATIONS     = ROOT / "data/spider/manual/annotations_with_scores.json"
TABLES_JSON     = str(ROOT / "data/spider/tables.json")
PROMPTS_DIR     = ROOT / "scripts/spider/phase3_gpt/prompts"  # reuse Phase 3 prompts

TRAIN_EMB_CACHE = ROOT / "data/spider/gpt/gpt_train_25pct_emb.npz"
SEED_EMB_CACHE  = ROOT / "data/spider/manual/seed_embeddings_e5.npz"  # shared with Phase 3

OUT_DIR         = ROOT / "data/spider/gpt"
OUT_FILE        = OUT_DIR / "gpt_train_25pct.json"
CKPT_FILE       = OUT_DIR / "gpt_train_25pct_ckpt.json"

# ── Hyper-parameters ─────────────────────────────────────────────────────────
GPT_SAMPLE_SIZE  = 2165          # 25% of 8,659 train items
FEW_SHOT_K       = 3
MMR_ALPHA        = 0.7
MMR_BETA         = 0.3
DB_PENALTY       = 0.1
SIM_THRESHOLD    = 0.75
QUALITY_THRESHOLD = 0.85
MAX_WORKERS      = 20            # parallel GPT API calls
SIM_BATCH_SIZE   = 50            # collect N results then batch-compute similarity
CHECKPOINT_EVERY = 100

SQL_CLASS_COMPLEXITY = [
    "SET_OP", "NESTED", "GROUP_HAVING", "GROUP_BY", "JOIN_ORDER",
    "JOIN", "ORDER_LIMIT", "AGG_ONLY", "SELECT_WHERE", "SIMPLE",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _complexity_distance(cls_a: str, cls_b: str) -> int:
    r_a = SQL_CLASS_COMPLEXITY.index(cls_a) if cls_a in SQL_CLASS_COMPLEXITY else 999
    r_b = SQL_CLASS_COMPLEXITY.index(cls_b) if cls_b in SQL_CLASS_COMPLEXITY else 999
    return abs(r_a - r_b)


def _load_quality_scores() -> dict[str, float]:
    if not ANNOTATIONS.exists():
        print("[quality] annotations_with_scores.json not found — quality weighting disabled.")
        return {}
    records = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    return {r["id"]: float(r.get("e5_sim", QUALITY_THRESHOLD)) for r in records}


def _load_or_compute_embeddings(
    items: list[dict],
    cache_path: Path,
    text_field: str = "question",
    desc: str = "items",
) -> dict[str, np.ndarray]:
    id_to_emb: dict[str, np.ndarray] = {}
    if cache_path.exists():
        cache = np.load(cache_path, allow_pickle=False)
        for cid, emb in zip(cache["ids"].tolist(), cache["embeddings"]):
            id_to_emb[str(cid)] = emb

    missing = [it for it in items if it["id"] not in id_to_emb]
    if missing:
        print(f"[embed] Computing e5-large for {len(missing)} {desc} …")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("intfloat/multilingual-e5-large")
        new_embs = model.encode(
            ["query: " + it[text_field] for it in missing],
            batch_size=64, show_progress_bar=True, normalize_embeddings=True,
        )
        for it, emb in zip(missing, new_embs):
            id_to_emb[it["id"]] = emb
        all_ids  = list(id_to_emb.keys())
        all_embs = np.stack([id_to_emb[i] for i in all_ids])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(cache_path), ids=np.array(all_ids), embeddings=all_embs)
        print(f"[embed] Saved → {cache_path} ({len(all_ids)} items)")
    return id_to_emb


def select_bkd(
    target: dict,
    target_emb: np.ndarray,
    seed_by_class: dict[str, list[dict]],
    seed_id_to_emb: dict[str, np.ndarray],
    quality_scores: dict[str, float],
) -> list[dict]:
    """Quality-Filtered BKD-Select (identical to Phase 3 implementation)."""
    if not seed_by_class:
        return []

    target_class = target.get("sql_class", "")
    same_class   = seed_by_class.get(target_class, [])

    quality_same = [c for c in same_class
                    if quality_scores.get(c["id"], 0.0) >= QUALITY_THRESHOLD]

    if len(quality_same) >= FEW_SHOT_K:
        candidates = quality_same
    elif len(same_class) >= FEW_SHOT_K:
        candidates = same_class
    else:
        candidates = list(same_class)
        other_classes = sorted(
            (c for c in seed_by_class if c != target_class),
            key=lambda c: _complexity_distance(target_class, c),
        )
        for cls in other_classes:
            quality_other = [c for c in seed_by_class[cls]
                             if quality_scores.get(c["id"], 0.0) >= QUALITY_THRESHOLD]
            candidates.extend(quality_other or seed_by_class[cls])
            if len(candidates) >= FEW_SHOT_K * 3:
                break

    if not candidates:
        return []

    cands = [c for c in candidates if c["id"] in seed_id_to_emb]
    if not cands:
        return candidates[:FEW_SHOT_K]
    if len(cands) <= FEW_SHOT_K:
        return cands

    cand_embs    = np.stack([seed_id_to_emb[c["id"]] for c in cands])
    sim_to_query = cand_embs @ target_emb
    sim_matrix   = cand_embs @ cand_embs.T

    selected_idx: list[int] = []
    selected_db_ids: list[str] = []
    remaining = list(range(len(cands)))

    while len(selected_idx) < FEW_SHOT_K and remaining:
        best_score = -float("inf")
        best_i = remaining[0]
        for i in remaining:
            q = quality_scores.get(cands[i]["id"], QUALITY_THRESHOLD)
            quality_w = max(0.7, min(1.2, q / QUALITY_THRESHOLD))
            rel = MMR_ALPHA * float(sim_to_query[i]) * quality_w
            div = MMR_BETA * float(sim_matrix[i, selected_idx].max()) if selected_idx else 0.0
            pen = DB_PENALTY if cands[i]["db_id"] in selected_db_ids else 0.0
            score = rel - div - pen
            if score > best_score:
                best_score = score
                best_i = i
        selected_idx.append(best_i)
        selected_db_ids.append(cands[best_i]["db_id"])
        remaining.remove(best_i)

    return [cands[i] for i in selected_idx]


def _load_templates() -> dict[str, str]:
    return {
        "system_fs":     (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8"),
        "user_fs":       (PROMPTS_DIR / "user.txt").read_text(encoding="utf-8"),
        "example_block": (PROMPTS_DIR / "example_block.txt").read_text(encoding="utf-8"),
        "system_zs":     (PROMPTS_DIR / "system_zeroshot.txt").read_text(encoding="utf-8"),
        "user_zs":       (PROMPTS_DIR / "user_zeroshot.txt").read_text(encoding="utf-8"),
    }


def _build_prompt(item: dict, tmpls: dict[str, str]) -> tuple[str, str]:
    few_shot = item.get("few_shot_examples", [])
    try:
        db_schema = format_schema_text(TABLES_JSON, item["db_id"])
    except (KeyError, FileNotFoundError):
        db_schema = item["db_id"]

    if few_shot:
        blocks = []
        for ex in few_shot:
            try:
                ex_schema = format_schema_text(TABLES_JSON, ex["db_id"])
            except (KeyError, FileNotFoundError):
                ex_schema = ex["db_id"]
            blocks.append(
                tmpls["example_block"].format(
                    database=ex_schema,
                    english_question=ex["question"],
                    sql_query=ex["query"],
                    vietnamese_translation=ex["question_vi"],
                )
            )
        examples_section = "EXAMPLES:\n\n" + "\n".join(blocks) + "\n\n"
        user_prompt = tmpls["user_fs"].format(
            examples_section=examples_section,
            database=db_schema,
            english_question=item["question"],
            sql_query=item["query"],
        )
        return tmpls["system_fs"], user_prompt
    else:
        user_prompt = tmpls["user_zs"].format(
            database=db_schema,
            english_question=item["question"],
            sql_query=item["query"],
        )
        return tmpls["system_zs"], user_prompt


def _load_checkpoint() -> dict[str, dict]:
    if CKPT_FILE.exists():
        data = json.loads(CKPT_FILE.read_text(encoding="utf-8"))
        return data.get("completed", {})
    return {}


def _save_checkpoint(completed: dict[str, dict], total: int, lock: threading.Lock) -> None:
    with lock:
        payload = {
            "total": total,
            "done": len(completed),
            "last_saved": datetime.now(timezone.utc).isoformat(),
            "completed": completed,
        }
        tmp = CKPT_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(CKPT_FILE)


# ── GPT worker (runs in thread pool — pure I/O) ───────────────────────────────

def _gpt_worker(
    item: dict,
    few_shot: list[dict],
    quality_scores: dict[str, float],
    tmpls: dict[str, str],
) -> tuple[dict, float, str]:
    """Build prompt → call GPT → return (item, exemplar_mean_quality, question_vi)."""
    item_with_fs = {
        **item,
        "few_shot_examples": [
            {"id": ex["id"], "db_id": ex["db_id"],
             "question": ex["question"], "query": ex["query"],
             "question_vi": ex["question_vi"]}
            for ex in few_shot
        ],
    }
    exemplar_mean_quality = (
        sum(quality_scores.get(ex["id"], QUALITY_THRESHOLD) for ex in few_shot)
        / len(few_shot) if few_shot else 0.0
    )
    system_p, user_p = _build_prompt(item_with_fs, tmpls)
    question_vi = responses_completion(system_p, user_p)
    return item, exemplar_mean_quality, question_vi


# ── Main translate function ───────────────────────────────────────────────────

def translate(
    sampled_items: list[dict],
    item_id_to_emb: dict[str, np.ndarray],
    seed_by_class: dict[str, list[dict]],
    seed_id_to_emb: dict[str, np.ndarray],
    quality_scores: dict[str, float],
    dry_run: bool = False,
    force: bool = False,
    max_workers: int = MAX_WORKERS,
) -> list[dict]:
    """
    Translate sampled_items using parallel GPT calls + BKD exemplars from L3_vi.

    Strategy:
    - ThreadPoolExecutor(max_workers): all GPT calls run in parallel (I/O bound)
    - Similarity computation happens on main thread in batches (GPU-safe)
    - Checkpoint is saved every CHECKPOINT_EVERY completions (thread-safe lock)
    """
    tmpls    = _load_templates()
    completed = {} if force else _load_checkpoint()
    total     = len(sampled_items)

    if dry_run:
        cross_class = 0
        qual_scores: list[float] = []
        for item in sampled_items[:20]:
            target_emb = item_id_to_emb[item["id"]]
            few_shot   = select_bkd(item, target_emb, seed_by_class, seed_id_to_emb,
                                    quality_scores)
            for ex in few_shot:
                qual_scores.append(quality_scores.get(ex["id"], QUALITY_THRESHOLD))
            if any(ex.get("sql_class") != item.get("sql_class") for ex in few_shot):
                cross_class += 1
        mean_q = sum(qual_scores) / len(qual_scores) if qual_scores else 0.0
        print(f"[dry-run] {len(sampled_items)} items to translate (workers={max_workers})")
        print(f"  exemplar mean quality (first 20): {mean_q:.4f}")
        print(f"  cross-class fallback (first 20):  {cross_class}/20")
        return []

    pending = [it for it in sampled_items if it["id"] not in completed]
    if completed:
        print(f"[translate] Resuming — {len(completed)}/{total} done, {len(pending)} pending.")
    else:
        print(f"[translate] Starting fresh — {total} items, {max_workers} parallel workers.")

    # Pre-compute BKD exemplars for all pending items (fast, CPU)
    print("[translate] Pre-selecting BKD exemplars …")
    pending_with_exemplars: list[tuple[dict, list[dict], float]] = []
    for item in pending:
        target_emb = item_id_to_emb[item["id"]]
        few_shot   = select_bkd(item, target_emb, seed_by_class, seed_id_to_emb,
                                quality_scores)
        pending_with_exemplars.append((item, few_shot))

    ckpt_lock   = threading.Lock()
    sim_batch:  list[tuple[dict, float, str]] = []   # (item, exemplar_mean_q, question_vi)

    def flush_sim_batch() -> None:
        """Compute bt_sim for accumulated batch, update completed, save checkpoint."""
        if not sim_batch:
            return
        questions    = [x[0]["question"] for x in sim_batch]
        translations = [x[2] for x in sim_batch]
        sims         = compute_similarities_batch(questions, translations)

        for (item, exemplar_mean_q, question_vi), sim in zip(sim_batch, sims):
            record = {
                "id":                    item["id"],
                "db_id":                 item["db_id"],
                "question":              item["question"],
                "query":                 item["query"],
                "sql_class":             item.get("sql_class", ""),
                "source":                item.get("source", ""),
                "question_vi":           question_vi,
                "similarity_score":      round(float(sim), 4),
                "flagged":               float(sim) < SIM_THRESHOLD,
                "num_exemplars":         3,
                "exemplar_mean_quality": round(exemplar_mean_q, 4),
                "phase":                 "4-gpt",
            }
            with ckpt_lock:
                completed[item["id"]] = record

        if len(completed) % CHECKPOINT_EVERY < len(sim_batch):
            _save_checkpoint(completed, total, ckpt_lock)

        sim_batch.clear()

    pbar = tqdm(total=total, initial=len(completed), unit="item", desc="gpt_train_25pct")

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_gpt_worker, item, few_shot, quality_scores, tmpls): item
            for item, few_shot in pending_with_exemplars
        }

        for fut in as_completed(futures):
            try:
                result = fut.result()         # (item, exemplar_mean_q, question_vi)
                sim_batch.append(result)
                pbar.update(1)

                if len(sim_batch) >= SIM_BATCH_SIZE:
                    flush_sim_batch()

            except Exception as exc:          # noqa: BLE001
                item = futures[fut]
                print(f"\n[ERROR] item {item['id']}: {exc}")

    # Flush remaining
    flush_sim_batch()
    pbar.close()

    # Final checkpoint
    _save_checkpoint(completed, total, ckpt_lock)

    all_records = list(completed.values())
    flagged     = [r for r in all_records if r["flagged"]]
    mean_sim    = sum(r["similarity_score"] for r in all_records) / len(all_records)
    print(f"[translate] Done — {len(all_records)} items, mean_sim={mean_sim:.4f}, "
          f"flagged={len(flagged)} ({100*len(flagged)/len(all_records):.1f}%)")
    return all_records


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4 Spider: GPT translates 25% train subset with L3_vi exemplars."
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Run BKD exemplar selection only, no API calls.")
    parser.add_argument("--force", action="store_true",
                        help="Ignore checkpoint and retranslate from scratch.")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS,
                        help=f"Parallel GPT workers (default: {MAX_WORKERS}).")
    parser.add_argument("--sample-seed", type=int, default=42,
                        help="Random seed for greedy sampler tie-breaking (default: 42).")
    args = parser.parse_args()

    # ── Load source data ───────────────────────────────────────────────────
    print("[load] Loading train.json …")
    train_all: list[dict] = json.loads(TRAIN_INPUT.read_text(encoding="utf-8"))

    print("[load] Loading L5_greedy_vi.json (to exclude from GPT sample) …")
    l5_items: list[dict] = json.loads(L5_SEED_FILE.read_text(encoding="utf-8"))
    l5_ids = {it["id"] for it in l5_items}

    print("[load] Loading L3_greedy_vi.json (exemplar pool for BKD-Select) …")
    l3_seed: list[dict] = json.loads(L3_SEED_FILE.read_text(encoding="utf-8"))

    # ── Build non-L5 pool ─────────────────────────────────────────────────
    remainder = [it for it in train_all if it["id"] not in l5_ids]
    print(f"[data] train total={len(train_all)}, L5={len(l5_ids)}, "
          f"non-L5 remainder={len(remainder)}")

    # ── Greedy sample GPT_SAMPLE_SIZE items ───────────────────────────────
    if OUT_FILE.exists() and not args.force:
        print(f"[sample] Output already exists: {OUT_FILE} — skipping sampling.")
        print("  Use --force to retranslate from scratch.")
        return

    print(f"[sample] Greedy-sampling {GPT_SAMPLE_SIZE} items from {len(remainder)} …")
    import random
    random.seed(args.sample_seed)
    sampled, _ = greedy_cover(remainder, GPT_SAMPLE_SIZE)
    print(f"[sample] Sampled {len(sampled)} items.")

    # Log sql_class distribution
    from collections import Counter
    dist = Counter(it.get("sql_class", "?") for it in sampled)
    print("[sample] sql_class distribution:")
    for cls in SQL_CLASS_COMPLEXITY:
        print(f"  {cls:<18} {dist.get(cls, 0):4d}")

    # ── Embeddings ─────────────────────────────────────────────────────────
    print("[embed] Loading/computing embeddings for sampled train items …")
    item_id_to_emb = _load_or_compute_embeddings(
        sampled, TRAIN_EMB_CACHE, desc="train_25pct"
    )

    print("[embed] Loading/computing embeddings for L3_vi seed …")
    seed_id_to_emb = _load_or_compute_embeddings(
        l3_seed, SEED_EMB_CACHE, desc="L3_vi seed"
    )

    # ── Build quality scores + seed_by_class ──────────────────────────────
    quality_scores = _load_quality_scores()
    seed_by_class: dict[str, list[dict]] = {}
    for item in l3_seed:
        seed_by_class.setdefault(item.get("sql_class", ""), []).append(item)

    total_quality = sum(quality_scores.get(s["id"], 0) >= QUALITY_THRESHOLD
                        for cls_items in seed_by_class.values()
                        for s in cls_items)
    total_seed = sum(len(v) for v in seed_by_class.values())
    print(f"[seed] L3_vi: {total_seed} items, "
          f"quality(>={QUALITY_THRESHOLD})={total_quality} "
          f"({100*total_quality/max(total_seed,1):.1f}%)")

    # ── Translate ──────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = translate(
        sampled, item_id_to_emb, seed_by_class, seed_id_to_emb, quality_scores,
        dry_run=args.dry_run,
        force=args.force,
        max_workers=args.workers,
    )

    if args.dry_run or not results:
        return

    # ── Save final output ─────────────────────────────────────────────────
    OUT_FILE.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[output] Saved {len(results)} items → {OUT_FILE}")

    # ── Summary ───────────────────────────────────────────────────────────
    flagged  = [r for r in results if r["flagged"]]
    mean_sim = sum(r["similarity_score"] for r in results) / len(results)
    print(f"\n{'─'*55}")
    print(f"Phase 4 Step 1 complete")
    print(f"  Items translated : {len(results)}")
    print(f"  Mean bt_sim      : {mean_sim:.4f}")
    print(f"  Flagged (< 0.75) : {len(flagged)} ({100*len(flagged)/len(results):.1f}%)")
    print(f"  Output           : {OUT_FILE}")
    print(f"  Next step        : python scripts/spider/phase4_finetune/02_merge.py")
    print(f"{'─'*55}")


if __name__ == "__main__":
    main()
