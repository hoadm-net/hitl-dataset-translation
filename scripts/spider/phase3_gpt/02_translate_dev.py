"""
Phase 3 — Spider: Translate Dev Set at Each Round (BKD exemplar selection)

For each round k (0-5):
  - Input  : data/spider/extracted/dev.json (1,034 items — held-out)
  - Seed   : data/spider/manual/L{k}_greedy_vi.json  (empty for Round 0)
  - Select : BKD-Select — MMR (α=0.7, β=0.3), k=3 exemplars, DB penalty λ=0.1
  - Output : data/spider/gpt/dev_rounds/round_{k}/translations.json

Dev embeddings cached at : data/spider/extracted/dev_embeddings_e5.npz
Seed embeddings cached at: data/spider/manual/seed_embeddings_e5.npz

Usage:
    python 02_translate_dev.py --round 0   # zero-shot
    python 02_translate_dev.py --round 3   # BKD with L3 seed
    python 02_translate_dev.py --all       # run all 6 rounds sequentially
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

# ── Repo root on the Python path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.gpt_client import responses_completion       # noqa: E402
from utils.similarity import compute_similarities_batch # noqa: E402
from utils.schema_loader import format_schema_text      # noqa: E402

# ── Paths ────────────────────────────────────────────────────────────────────
DEV_INPUT       = ROOT / "data/spider/extracted/dev.json"
DEV_EMB_CACHE   = ROOT / "data/spider/extracted/dev_embeddings_e5.npz"
SEED_DIR        = ROOT / "data/spider/manual"
SEED_EMB_CACHE  = ROOT / "data/spider/manual/seed_embeddings_e5.npz"
OUT_BASE        = ROOT / "data/spider/gpt/dev_rounds"
TABLES_JSON     = str(ROOT / "data/spider/tables.json")
PROMPTS_DIR     = Path(__file__).parent / "prompts"

# ── Hyper-parameters ────────────────────────────────────────────────────────
FEW_SHOT_K      = 3
MMR_ALPHA       = 0.7
MMR_BETA        = 0.3
DB_PENALTY      = 0.1
SIM_THRESHOLD   = 0.75
CHECKPOINT_EVERY = 10

SQL_CLASS_COMPLEXITY = [
    "SET_OP", "NESTED", "GROUP_HAVING", "GROUP_BY", "JOIN_ORDER",
    "JOIN", "ORDER_LIMIT", "AGG_ONLY", "SELECT_WHERE", "SIMPLE",
]


# ── Embedding helpers ────────────────────────────────────────────────────────

def _complexity_distance(cls_a: str, cls_b: str) -> int:
    r_a = SQL_CLASS_COMPLEXITY.index(cls_a) if cls_a in SQL_CLASS_COMPLEXITY else 999
    r_b = SQL_CLASS_COMPLEXITY.index(cls_b) if cls_b in SQL_CLASS_COMPLEXITY else 999
    return abs(r_a - r_b)


def _load_or_compute_embeddings(
    items: list[dict],
    cache_path: Path,
    desc: str = "items",
) -> dict[str, np.ndarray]:
    """Return {item_id: embedding} for each item; update cache if needed."""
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
            ["query: " + it["question"] for it in missing],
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


# ── BKD-Select ───────────────────────────────────────────────────────────────

def select_bkd(
    target: dict,
    target_emb: np.ndarray,
    seed_by_class: dict[str, list[dict]],
    seed_id_to_emb: dict[str, np.ndarray],
) -> list[dict]:
    """MMR-based exemplar selection for a single target item."""
    if not seed_by_class:
        return []

    target_class = target.get("sql_class", "")
    same_class = seed_by_class.get(target_class, [])

    if len(same_class) >= FEW_SHOT_K:
        candidates = same_class
    else:
        candidates = list(same_class)
        other_classes = sorted(
            (c for c in seed_by_class if c != target_class),
            key=lambda c: _complexity_distance(target_class, c),
        )
        for cls in other_classes:
            candidates.extend(seed_by_class[cls])
            if len(candidates) >= FEW_SHOT_K * 3:
                break

    if not candidates:
        return []

    cands = [c for c in candidates if c["id"] in seed_id_to_emb]
    if not cands:
        return candidates[:FEW_SHOT_K]
    if len(cands) <= FEW_SHOT_K:
        return cands

    cand_embs    = np.stack([seed_id_to_emb[c["id"]] for c in cands])  # (N, D)
    sim_to_query = cand_embs @ target_emb                                # (N,)
    sim_matrix   = cand_embs @ cand_embs.T                              # (N, N)

    selected_idx: list[int] = []
    selected_db_ids: list[str] = []
    remaining = list(range(len(cands)))

    while len(selected_idx) < FEW_SHOT_K and remaining:
        best_score = -float("inf")
        best_i = remaining[0]

        for i in remaining:
            rel = MMR_ALPHA * float(sim_to_query[i])
            div = MMR_BETA  * float(sim_matrix[i, selected_idx].max()) if selected_idx else 0.0
            pen = DB_PENALTY if cands[i]["db_id"] in selected_db_ids else 0.0
            score = rel - div - pen
            if score > best_score:
                best_score = score
                best_i = i

        selected_idx.append(best_i)
        selected_db_ids.append(cands[best_i]["db_id"])
        remaining.remove(best_i)

    return [cands[i] for i in selected_idx]


# ── Prompt helpers ───────────────────────────────────────────────────────────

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


# ── Checkpoint helpers ───────────────────────────────────────────────────────

def _load_checkpoint(path: Path) -> dict[str, dict]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("completed", {})
    return {}


def _save_checkpoint(path: Path, completed: dict[str, dict], total: int) -> None:
    payload = {
        "total": total,
        "done": len(completed),
        "last_saved": datetime.now(timezone.utc).isoformat(),
        "completed": completed,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


# ── Translation loop ─────────────────────────────────────────────────────────

def translate_round(
    dev_items: list[dict],
    dev_id_to_emb: dict[str, np.ndarray],
    seed_by_class: dict[str, list[dict]],
    seed_id_to_emb: dict[str, np.ndarray],
    round_k: int,
) -> None:
    """Translate dev_items using BKD exemplars from seed, with checkpoint/resume."""
    out_dir = OUT_BASE / f"round_{round_k}"
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "checkpoint.json"
    output_path     = out_dir / "translations.json"
    flagged_path    = out_dir / "flagged.json"

    completed = _load_checkpoint(checkpoint_path)
    if completed:
        print(f"[translate] round_{round_k}: resuming — {len(completed)}/{len(dev_items)} done.")

    pending  = [it for it in dev_items if it["id"] not in completed]
    tmpls    = _load_templates()

    with tqdm(total=len(dev_items), initial=len(completed),
              unit="item", desc=f"round_{round_k}") as pbar:
        for item in pending:
            target_emb = dev_id_to_emb[item["id"]]
            few_shot   = select_bkd(item, target_emb, seed_by_class, seed_id_to_emb)

            item_with_fs = {**item, "few_shot_examples": [
                {
                    "id": ex["id"],
                    "db_id": ex["db_id"],
                    "question": ex["question"],
                    "query": ex["query"],
                    "question_vi": ex["question_vi"],
                }
                for ex in few_shot
            ]}

            system_p, user_p = _build_prompt(item_with_fs, tmpls)
            question_vi = responses_completion(system_p, user_p)

            scores = compute_similarities_batch([item["question"]], [question_vi])
            sim = float(scores[0])

            record = {
                "id":               item["id"],
                "db_id":            item["db_id"],
                "question":         item["question"],
                "query":            item["query"],
                "sql_class":        item.get("sql_class", ""),
                "hardness":         item.get("hardness", ""),
                "question_vi":      question_vi,
                "similarity_score": round(sim, 4),
                "flagged":          sim < SIM_THRESHOLD,
                "num_exemplars":    len(few_shot),
            }
            completed[item["id"]] = record
            pbar.update(1)

            if len(completed) % CHECKPOINT_EVERY == 0:
                _save_checkpoint(checkpoint_path, completed, len(dev_items))

    _save_checkpoint(checkpoint_path, completed, len(dev_items))

    all_records = list(completed.values())
    flagged     = [r for r in all_records if r["flagged"]]

    output_path.write_text(
        json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    flagged_path.write_text(
        json.dumps(flagged, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    mean_sim = sum(r["similarity_score"] for r in all_records) / len(all_records)
    print(
        f"[translate] round_{round_k} done — {len(all_records)} items, "
        f"mean_sim={mean_sim:.4f}, flagged={len(flagged)}"
    )
    print(f"  → {output_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Spider Phase 3: Translate dev set per round with BKD exemplars."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--round", "-r", type=int, choices=range(0, 6), metavar="K",
        help="Round number (0 = zero-shot, 1-5 = use L{K}_greedy_vi.json as seed)",
    )
    group.add_argument(
        "--all", action="store_true",
        help="Run all 6 rounds sequentially (0 → 5)",
    )
    args = parser.parse_args()

    # ── Load dev set ──────────────────────────────────────────────────────
    raw_dev: list[dict] = json.load(DEV_INPUT.open(encoding="utf-8"))
    dev_items = [
        {
            "id":        f"spider-dev-{i:05d}",
            "db_id":     it["db_id"],
            "question":  it["question"],
            "query":     it["query"],
            "sql_class": it.get("sql_class", ""),
            "hardness":  it.get("hardness", ""),
        }
        for i, it in enumerate(raw_dev)
    ]
    print(f"[main] Dev set: {len(dev_items)} items")

    # ── Dev embeddings (computed once, shared across rounds) ──────────────
    dev_id_to_emb = _load_or_compute_embeddings(dev_items, DEV_EMB_CACHE, desc="dev items")

    rounds = list(range(0, 6)) if args.all else [args.round]

    for k in rounds:
        print(f"\n{'='*60}")
        print(f"Round {k} — seed: {'zero-shot' if k == 0 else f'L{k}_greedy_vi.json'}")
        print(f"{'='*60}")

        # ── Load seed ─────────────────────────────────────────────────────
        seed: list[dict] = []
        if k > 0:
            seed_path = SEED_DIR / f"L{k}_greedy_vi.json"
            if not seed_path.exists():
                sys.exit(f"[main] Seed file not found: {seed_path}")
            seed = json.load(seed_path.open(encoding="utf-8"))
            print(f"[main] Seed L{k}: {len(seed)} items")

        seed_id_to_emb = (
            _load_or_compute_embeddings(seed, SEED_EMB_CACHE, desc="seed items")
            if seed else {}
        )
        seed_by_class: dict[str, list[dict]] = {}
        for item in seed:
            seed_by_class.setdefault(item["sql_class"], []).append(item)

        translate_round(
            dev_items=dev_items,
            dev_id_to_emb=dev_id_to_emb,
            seed_by_class=seed_by_class,
            seed_id_to_emb=seed_id_to_emb,
            round_k=k,
        )

    print("\n[main] All requested rounds complete.")


if __name__ == "__main__":
    main()
