"""
GPT Translation — TAT-QA dev set (Phase 3).

Translates the 1,668-item TAT-QA dev set via GPT using two rounds:
  Round 1 — Zero-shot (no exemplars)
  Round 5 — Few-shot with L3 human-translated exemplars (BKD-Select / QF-BKD)

BKD-Select for TAT-QA:
  - Stratifies on qa_class ("answer_type|answer_from|scale") instead of sql_class
  - No DB penalty (no db_id field)
  - Embeddings over question text only (no evidence field)
  - Quality threshold = 0.85 (from Phase 2 e5_sim scores)

Outputs:
  data/tat_qa/gpt/dev_rounds/round_1/translations.json
  data/tat_qa/gpt/dev_rounds/round_5/translations.json

Usage:
  python scripts/tat_qa/phase3_gpt/01_translate_dev.py --round 1
  python scripts/tat_qa/phase3_gpt/01_translate_dev.py --round 5
  python scripts/tat_qa/phase3_gpt/01_translate_dev.py --round 1 --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.gpt_client import responses_completion

# ── Paths ────────────────────────────────────────────────────────────────────

DEV_PATH         = ROOT / "data/tat_qa/extracted/dev.json"
SEED_L3_PATH     = ROOT / "data/tat_qa/manual/L3_greedy_vi.json"
ANNOTATIONS_PATH = ROOT / "data/tat_qa/manual/annotations_with_scores.json"
DEV_EMB_CACHE    = ROOT / "data/tat_qa/extracted/dev_embeddings_e5.npz"
SEED_EMB_CACHE   = ROOT / "data/tat_qa/manual/seed_embeddings_e5.npz"
OUT_BASE         = ROOT / "data/tat_qa/gpt/dev_rounds"
PROMPTS_DIR      = Path(__file__).parent / "prompts"

# ── Hyperparameters ───────────────────────────────────────────────────────────

FEW_SHOT_K       = 3
QUALITY_THRESHOLD = 0.85
MMR_ALPHA        = 0.7
MMR_BETA         = 0.3
CHECKPOINT_EVERY = 10
SIM_THRESHOLD    = 0.70    # flag low-quality translations

# ── Quality helpers ───────────────────────────────────────────────────────────

def _load_quality_scores() -> dict[str, float]:
    """Return {item_id: e5_sim} from Phase 2 quality annotations."""
    if not ANNOTATIONS_PATH.exists():
        print("[quality] annotations_with_scores.json not found — quality weighting disabled.")
        return {}
    records = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    mapping = {r["id"]: float(r.get("e5_sim", QUALITY_THRESHOLD)) for r in records}
    print(f"[quality] Loaded {len(mapping)} e5_sim scores from Phase 2 annotations.")
    return mapping


# ── Embedding helpers ─────────────────────────────────────────────────────────

def _text_for_embedding(question: str) -> str:
    return f"query: {question}"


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
        texts = [_text_for_embedding(it["question"]) for it in missing]
        new_embs = model.encode(
            texts,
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


# ── BKD-Select (QF-BKD, TAT-QA variant) ─────────────────────────────────────

def select_bkd(
    target: dict,
    target_emb: np.ndarray,
    seed_by_class: dict[str, list[dict]],
    seed_id_to_emb: dict[str, np.ndarray],
    quality_scores: dict[str, float],
) -> list[dict]:
    """Quality-Filtered BKD-Select adapted for TAT-QA.

    Stratifies on qa_class ("answer_type|answer_from|scale").
    No DB penalty — TAT-QA has no db_id field.
    """
    if not seed_by_class:
        return []

    target_class = target.get("qa_class", "")
    same_class = seed_by_class.get(target_class, [])

    # ── 1. Candidate pool ───────────────────────────────────────────────────
    quality_same = [
        c for c in same_class
        if quality_scores.get(c["id"], 0.0) >= QUALITY_THRESHOLD
    ]

    if len(quality_same) >= FEW_SHOT_K:
        candidates = quality_same
    elif len(same_class) >= FEW_SHOT_K:
        candidates = same_class
    else:
        # Cross-class fallback: prefer classes with matching answer_type
        candidates = list(same_class)
        target_at = target_class.split("|")[0] if "|" in target_class else target_class
        # Sort other classes: same answer_type first, then rest
        other_classes = sorted(
            (c for c in seed_by_class if c != target_class),
            key=lambda c: (0 if c.startswith(target_at) else 1, c),
        )
        for cls in other_classes:
            quality_other = [
                c for c in seed_by_class[cls]
                if quality_scores.get(c["id"], 0.0) >= QUALITY_THRESHOLD
            ]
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

    # ── 2. Quality-weighted MMR (no DB penalty) ─────────────────────────────
    cand_embs    = np.stack([seed_id_to_emb[c["id"]] for c in cands])
    sim_to_query = cand_embs @ target_emb
    sim_matrix   = cand_embs @ cand_embs.T

    selected_idx: list[int] = []
    remaining = list(range(len(cands)))

    while len(selected_idx) < FEW_SHOT_K and remaining:
        best_score = -float("inf")
        best_i = remaining[0]

        for i in remaining:
            q = quality_scores.get(cands[i]["id"], QUALITY_THRESHOLD)
            quality_w = max(0.7, min(1.2, q / QUALITY_THRESHOLD))

            rel = MMR_ALPHA * float(sim_to_query[i]) * quality_w
            div = MMR_BETA  * float(sim_matrix[i, selected_idx].max()) if selected_idx else 0.0
            score = rel - div
            if score > best_score:
                best_score = score
                best_i = i

        selected_idx.append(best_i)
        remaining.remove(best_i)

    return [cands[i] for i in selected_idx]


# ── Prompt helpers ────────────────────────────────────────────────────────────

def _load_templates() -> dict[str, str]:
    return {
        "system_fs":     (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8"),
        "user_fs":       (PROMPTS_DIR / "user.txt").read_text(encoding="utf-8"),
        "example_block": (PROMPTS_DIR / "example_block.txt").read_text(encoding="utf-8"),
        "system_zs":     (PROMPTS_DIR / "system_zeroshot.txt").read_text(encoding="utf-8"),
        "user_zs":       (PROMPTS_DIR / "user_zeroshot.txt").read_text(encoding="utf-8"),
    }


def _build_prompt(item: dict, tmpls: dict[str, str]) -> tuple[str, str]:
    """Build system + user prompts for single-field (question only) translation."""
    few_shot = item.get("few_shot_examples", [])
    answer_type = item.get("answer_type", "NA")

    if few_shot:
        blocks = []
        for ex in few_shot:
            blocks.append(
                tmpls["example_block"].format(
                    answer_type=ex.get("answer_type", "NA"),
                    english_question=ex["question"],
                    vietnamese_question=ex["question_vi"],
                )
            )
        examples_section = "EXAMPLES:\n\n" + "\n".join(blocks) + "\n"
        user_prompt = tmpls["user_fs"].format(
            examples_section=examples_section,
            answer_type=answer_type,
            english_question=item["question"],
        )
        return tmpls["system_fs"], user_prompt
    else:
        user_prompt = tmpls["user_zs"].format(
            answer_type=answer_type,
            english_question=item["question"],
        )
        return tmpls["system_zs"], user_prompt


def _parse_response(response: str) -> str:
    """Extract question_vi from GPT response.

    Expected format: "Question VI: <translation>"
    Falls back to first non-empty line.
    """
    lines = response.strip().split("\n")
    for line in lines:
        line_clean = line.strip()
        if not line_clean:
            continue
        if re.match(r"^Question\s+VI\s*:", line_clean, re.IGNORECASE):
            return re.sub(r"^Question\s+VI\s*:\s*", "", line_clean, flags=re.IGNORECASE).strip()
    # Fallback: first non-empty line
    non_empty = [l.strip() for l in lines if l.strip()]
    return non_empty[0] if non_empty else ""


# ── Checkpoint helpers ────────────────────────────────────────────────────────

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


# ── Translation loop ──────────────────────────────────────────────────────────

def translate_round(
    dev_items: list[dict],
    dev_id_to_emb: dict[str, np.ndarray],
    seed_by_class: dict[str, list[dict]],
    seed_id_to_emb: dict[str, np.ndarray],
    quality_scores: dict[str, float],
    round_k: int,
    dry_run: bool = False,
    force: bool = False,
) -> None:
    """Translate dev items using BKD exemplars (or zero-shot for R1)."""
    out_dir = OUT_BASE / f"round_{round_k}"
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "checkpoint.json"
    output_path     = out_dir / "translations.json"

    if dry_run:
        _dry_run_report(dev_items, dev_id_to_emb, seed_by_class, seed_id_to_emb,
                        quality_scores, round_k)
        return

    completed = {} if force else _load_checkpoint(checkpoint_path)
    if completed:
        print(f"[translate] round_{round_k}: resuming — {len(completed)}/{len(dev_items)} done.")

    pending = [it for it in dev_items if it["id"] not in completed]
    tmpls   = _load_templates()

    with tqdm(total=len(dev_items), initial=len(completed),
              unit="item", desc=f"round_{round_k}") as pbar:
        for item in pending:
            if seed_by_class:
                target_emb = dev_id_to_emb[item["id"]]
                few_shot   = select_bkd(item, target_emb, seed_by_class,
                                        seed_id_to_emb, quality_scores)
            else:
                few_shot = []

            item_with_fs = {**item, "few_shot_examples": [
                {
                    "id":           ex["id"],
                    "question":     ex["question"],
                    "question_vi":  ex["question_vi"],
                    "answer_type":  ex.get("answer_type", "NA"),
                    "qa_class":     ex.get("qa_class", ""),
                }
                for ex in few_shot
            ]}

            exemplar_mean_quality = (
                sum(quality_scores.get(ex["id"], QUALITY_THRESHOLD) for ex in few_shot)
                / len(few_shot)
                if few_shot else 0.0
            )

            system_p, user_p = _build_prompt(item_with_fs, tmpls)
            response = responses_completion(system_p, user_p)
            question_vi = _parse_response(response)

            record = {
                "id":                    item["id"],
                "doc_uid":               item["doc_uid"],
                "question_uid":          item["question_uid"],
                "question":              item["question"],
                "answer":                item["answer"],
                "answer_type":           item["answer_type"],
                "answer_from":           item["answer_from"],
                "scale":                 item["scale"],
                "derivation":            item.get("derivation", ""),
                "rel_paragraphs":        item.get("rel_paragraphs", []),
                "req_comparison":        item.get("req_comparison"),
                "qa_class":              item.get("qa_class", ""),
                "question_vi":           question_vi,
                "num_exemplars":         len(few_shot),
                "exemplar_mean_quality": round(exemplar_mean_quality, 4),
                "phase":                 f"gpt-round{round_k}",
            }
            completed[item["id"]] = record
            pbar.update(1)

            if len(completed) % CHECKPOINT_EVERY == 0:
                _save_checkpoint(checkpoint_path, completed, len(dev_items))

    _save_checkpoint(checkpoint_path, completed, len(dev_items))

    all_records = list(completed.values())
    output_path.write_text(
        json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[done] round_{round_k}: {len(all_records)} items → {output_path}")
    vi_count = sum(1 for r in all_records if r.get("question_vi"))
    print(f"[check] question_vi present: {vi_count}/{len(all_records)}")


def _dry_run_report(
    dev_items: list[dict],
    dev_id_to_emb: dict[str, np.ndarray],
    seed_by_class: dict[str, list[dict]],
    seed_id_to_emb: dict[str, np.ndarray],
    quality_scores: dict[str, float],
    round_k: int,
) -> None:
    total_seed = sum(len(v) for v in seed_by_class.values())
    total_qual = sum(
        quality_scores.get(s["id"], 0) >= QUALITY_THRESHOLD
        for cls_items in seed_by_class.values()
        for s in cls_items
    )
    print(f"\n[dry-run] round_{round_k}: seed={total_seed}, "
          f"quality(>={QUALITY_THRESHOLD})={total_qual} "
          f"({100*total_qual/max(total_seed,1):.1f}%)")

    exemplar_qualities: list[float] = []
    cross_class_count = 0
    for item in dev_items[:50]:  # sample 50 for speed
        target_emb = dev_id_to_emb.get(item["id"])
        if target_emb is None:
            continue
        few_shot = select_bkd(item, target_emb, seed_by_class, seed_id_to_emb,
                               quality_scores)
        for ex in few_shot:
            exemplar_qualities.append(quality_scores.get(ex["id"], QUALITY_THRESHOLD))
        if few_shot and any(ex.get("qa_class") != item.get("qa_class") for ex in few_shot):
            cross_class_count += 1

    if exemplar_qualities:
        mean_q = sum(exemplar_qualities) / len(exemplar_qualities)
        pct_hi = sum(1 for q in exemplar_qualities if q >= QUALITY_THRESHOLD) / len(exemplar_qualities)
        print(f"  exemplar mean sim    : {mean_q:.4f}")
        print(f"  exemplar pct quality : {100*pct_hi:.1f}%")
        print(f"  cross-class fallback : {cross_class_count}/50 (sample)")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, choices=[1, 5], required=True,
                        help="Translation round: 1=zero-shot, 5=L3-human exemplars")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report BKD stats without calling GPT API")
    parser.add_argument("--force", action="store_true",
                        help="Ignore existing checkpoint and retranslate from scratch")
    args = parser.parse_args()

    # ── Load dev items ───────────────────────────────────────────────────────
    if not DEV_PATH.exists():
        sys.exit(f"[error] Dev file not found: {DEV_PATH}\n"
                 "  Run: python scripts/tat_qa/phase1_prepare/00_extract_dev.py")
    dev_items: list[dict] = json.loads(DEV_PATH.read_text(encoding="utf-8"))
    print(f"[load] dev: {len(dev_items)} items")

    # ── Dev embeddings ───────────────────────────────────────────────────────
    dev_id_to_emb = _load_or_compute_embeddings(dev_items, DEV_EMB_CACHE, "dev")

    # ── Seed (R5 only) ───────────────────────────────────────────────────────
    seed_by_class: dict[str, list[dict]] = {}
    seed_id_to_emb: dict[str, np.ndarray] = {}
    quality_scores: dict[str, float] = {}

    if args.round == 5:
        if not SEED_L3_PATH.exists():
            sys.exit(f"[error] L3 seed not found: {SEED_L3_PATH}")
        seed: list[dict] = json.loads(SEED_L3_PATH.read_text(encoding="utf-8"))
        print(f"[load] L3 seed: {len(seed)} items")

        quality_scores = _load_quality_scores()
        seed_id_to_emb = _load_or_compute_embeddings(seed, SEED_EMB_CACHE, "L3 seed")
        for item in seed:
            seed_by_class.setdefault(item.get("qa_class", ""), []).append(item)
        print(f"[load] qa_classes in seed: {len(seed_by_class)}")

    # ── Translate ────────────────────────────────────────────────────────────
    translate_round(
        dev_items=dev_items,
        dev_id_to_emb=dev_id_to_emb,
        seed_by_class=seed_by_class,
        seed_id_to_emb=seed_id_to_emb,
        quality_scores=quality_scores,
        round_k=args.round,
        dry_run=args.dry_run,
        force=args.force,
    )


if __name__ == "__main__":
    main()
