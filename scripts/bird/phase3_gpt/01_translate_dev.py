"""
Phase 3 — BIRD: Translate Dev Set at Each Round (Evidence-Aware BKD Selection)

For each round k (1-7, excluding 2):
  - Input  : data/bird/dev/dev.json (1,534 items — held-out)
  - Seed   : data/bird/manual/L{seed}_greedy_vi.json  (empty for Round 1 zero-shot)
  - Select : Evidence-Aware BKD-Select — MMR (α=0.7, β=0.3), k=3 exemplars, DB penalty λ=0.1
  - Output : data/bird/gpt/dev_rounds/round_{k}/translations.json

Key difference from Spider: BIRD has an `evidence` field (domain knowledge for SQL).
Translation strategy: Compute embeddings over (question + evidence) concatenation,
select exemplars based on combined similarity, translate BOTH fields together in GPT prompt.

Dev embeddings cached at : data/bird/extracted/dev_embeddings_e5.npz
Seed embeddings cached at: data/bird/manual/seed_embeddings_e5.npz

Round labeling:
  R1 = zero-shot (no seed)
  R2 = GPT-exemplar control  (--control flag,  seed  = GPT-translated L1)
  R3 = BKD L1 seed  (5% human)
  R4 = BKD L2 seed  (10% human)
  R5 = BKD L3 seed  (15% human)
  R6 = BKD L4 seed  (20% human)
  R7 = BKD L5 seed  (25% human)

Usage:
    python 01_translate_dev.py --round 1   # zero-shot
    python 01_translate_dev.py --round 3   # BKD with L1 seed
    python 01_translate_dev.py --all       # run all rounds sequentially
"""

from __future__ import annotations

import argparse
import json
import re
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
DEV_INPUT       = ROOT / "data/bird/dev/dev.json"
DEV_EMB_CACHE   = ROOT / "data/bird/extracted/dev_embeddings_e5.npz"
SEED_DIR        = ROOT / "data/bird/manual"
SEED_EMB_CACHE  = ROOT / "data/bird/manual/seed_embeddings_e5.npz"
ANNOTATIONS_PATH = ROOT / "data/bird/manual/annotations_with_scores.json"
OUT_BASE        = ROOT / "data/bird/gpt/dev_rounds"
TABLES_JSON     = str(ROOT / "data/bird/dev/dev_tables.json")
PROMPTS_DIR     = Path(__file__).parent / "prompts"

# ── Round 2 — GPT control group paths ──────────────────────────────────────────────
GPT_CTRL_DIR       = ROOT / "data/bird/gpt/round_2"
GPT_CTRL_SEED_FILE = GPT_CTRL_DIR / "gpt_L1_vi.json"
GPT_CTRL_EMB_CACHE = GPT_CTRL_DIR / "gpt_L1_emb_e5.npz"
GPT_CTRL_CKPT      = GPT_CTRL_DIR / "gpt_L1_checkpoint.json"
L1_EXTRACT_PATH    = ROOT / "data/bird/extracted/seeds/L1_greedy.json"

# ── Round → seed level mapping ───────────────────────────────────────────────────
SEED_LEVEL_MAP = {1: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5}  # round k → L{seed} number
ALL_ROUNDS     = [1, 3, 4, 5, 6, 7]                      # all non-control rounds

# ── Hyper-parameters ────────────────────────────────────────────────────────
FEW_SHOT_K       = 3
MMR_ALPHA        = 0.7
MMR_BETA         = 0.3
DB_PENALTY       = 0.1
SIM_THRESHOLD    = 0.75
CHECKPOINT_EVERY = 10

# Quality-Filtered BKD-Select (QF-BKD)
# Use e5_sim (combined question+evidence score) from Phase 2 as quality gate
QUALITY_THRESHOLD = 0.85

SQL_CLASS_COMPLEXITY = [
    "SET_OP", "NESTED", "GROUP_HAVING", "GROUP_BY", "JOIN_ORDER",
    "JOIN", "ORDER_LIMIT", "AGG_ONLY", "SELECT_WHERE", "SIMPLE",
]


# ── Quality helpers ─────────────────────────────────────────────────────────

def _load_quality_scores() -> dict[str, float]:
    """Return {item_id: e5_sim (combined)} from Phase 2 quality annotations."""
    if not ANNOTATIONS_PATH.exists():
        print("[quality] annotations_with_scores.json not found — quality weighting disabled.")
        return {}
    records = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    # Use e5_sim (combined = min(question, evidence)) for quality filtering
    mapping = {r["id"]: float(r.get("e5_sim", QUALITY_THRESHOLD)) for r in records}
    print(f"[quality] Loaded {len(mapping)} combined similarity scores from Phase 2 annotations.")
    return mapping


# ── Embedding helpers ────────────────────────────────────────────────────────

def _complexity_distance(cls_a: str, cls_b: str) -> int:
    r_a = SQL_CLASS_COMPLEXITY.index(cls_a) if cls_a in SQL_CLASS_COMPLEXITY else 999
    r_b = SQL_CLASS_COMPLEXITY.index(cls_b) if cls_b in SQL_CLASS_COMPLEXITY else 999
    return abs(r_a - r_b)


def _combined_text_for_embedding(question: str, evidence: str) -> str:
    """Combine question + evidence for embedding. Handle empty evidence gracefully."""
    evidence_clean = evidence.strip()
    if evidence_clean:
        return f"query: {question} {evidence_clean}"
    else:
        return f"query: {question}"


def _load_or_compute_embeddings(
    items: list[dict],
    cache_path: Path,
    desc: str = "items",
) -> dict[str, np.ndarray]:
    """Return {item_id: embedding} for each item; update cache if needed.
    
    For BIRD: Embeddings are computed over (question + evidence) concatenation.
    """
    id_to_emb: dict[str, np.ndarray] = {}

    if cache_path.exists():
        cache = np.load(cache_path, allow_pickle=False)
        for cid, emb in zip(cache["ids"].tolist(), cache["embeddings"]):
            id_to_emb[str(cid)] = emb

    missing = [it for it in items if it["id"] not in id_to_emb]

    if missing:
        print(f"[embed] Computing e5-large for {len(missing)} {desc} (question+evidence) …")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("intfloat/multilingual-e5-large")
        
        # Combine question + evidence for each item
        texts = [
            _combined_text_for_embedding(it["question"], it.get("evidence", ""))
            for it in missing
        ]
        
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


# ── BKD-Select ───────────────────────────────────────────────────────────────

def select_bkd(
    target: dict,
    target_emb: np.ndarray,
    seed_by_class: dict[str, list[dict]],
    seed_id_to_emb: dict[str, np.ndarray],
    quality_scores: dict[str, float],
) -> list[dict]:
    """Quality-Filtered BKD-Select (QF-BKD) adapted for BIRD evidence-aware retrieval.
    
    Same algorithm as Spider but embeddings are computed over (question + evidence).
    Quality filtering uses e5_sim (combined score = min(question_sim, evidence_sim)).
    """
    if not seed_by_class:
        return []

    target_class = target.get("sql_class", "")
    same_class = seed_by_class.get(target_class, [])

    # ── 1. Candidate pool: quality-first, cross-class fallback ──────────────
    quality_same = [
        c for c in same_class
        if quality_scores.get(c["id"], 0.0) >= QUALITY_THRESHOLD
    ]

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

    # ── 2. Quality-weighted MMR ──────────────────────────────────────────────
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
            q = quality_scores.get(cands[i]["id"], QUALITY_THRESHOLD)
            quality_w = max(0.7, min(1.2, q / QUALITY_THRESHOLD))

            rel = MMR_ALPHA * float(sim_to_query[i]) * quality_w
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

def _dry_run_report(
    dev_items: list[dict],
    dev_id_to_emb: dict[str, np.ndarray],
    seed_by_class: dict[str, list[dict]],
    seed_id_to_emb: dict[str, np.ndarray],
    quality_scores: dict[str, float],
    round_k: int,
) -> None:
    """Print exemplar quality stats without calling the GPT API."""
    total_quality = sum(quality_scores.get(s["id"], 0) >= QUALITY_THRESHOLD
                        for cls_items in seed_by_class.values()
                        for s in cls_items)
    total_seed    = sum(len(v) for v in seed_by_class.values())
    print(f"\n[dry-run] round_{round_k}: seed={total_seed}, "
          f"quality(>={QUALITY_THRESHOLD})={total_quality} "
          f"({100*total_quality/max(total_seed,1):.1f}%)")

    exemplar_qualities: list[float] = []
    cross_class_count = 0
    for item in dev_items:
        target_emb = dev_id_to_emb[item["id"]]
        few_shot   = select_bkd(item, target_emb, seed_by_class, seed_id_to_emb,
                                quality_scores)
        if not few_shot:
            continue
        for ex in few_shot:
            exemplar_qualities.append(quality_scores.get(ex["id"], QUALITY_THRESHOLD))
        if any(ex.get("sql_class") != item.get("sql_class") for ex in few_shot):
            cross_class_count += 1

    if exemplar_qualities:
        mean_q = sum(exemplar_qualities) / len(exemplar_qualities)
        pct_hi = sum(1 for q in exemplar_qualities if q >= QUALITY_THRESHOLD) / len(exemplar_qualities)
        print(f"  exemplar mean sim    : {mean_q:.4f}")
        print(f"  exemplar pct quality : {100*pct_hi:.1f}%")
        print(f"  cross-class fallback : {cross_class_count}/{len(dev_items)} items")


def _load_templates() -> dict[str, str]:
    return {
        "system_fs":     (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8"),
        "user_fs":       (PROMPTS_DIR / "user.txt").read_text(encoding="utf-8"),
        "example_block": (PROMPTS_DIR / "example_block.txt").read_text(encoding="utf-8"),
        "system_zs":     (PROMPTS_DIR / "system_zeroshot.txt").read_text(encoding="utf-8"),
        "user_zs":       (PROMPTS_DIR / "user_zeroshot.txt").read_text(encoding="utf-8"),
    }


def _build_prompt(item: dict, tmpls: dict[str, str]) -> tuple[str, str]:
    """Build system + user prompts for dual-field (question + evidence) translation."""
    few_shot = item.get("few_shot_examples", [])
    try:
        db_schema = format_schema_text(TABLES_JSON, item["db_id"])
    except (KeyError, FileNotFoundError):
        db_schema = item["db_id"]

    # Format evidence: show "(no evidence provided)" if empty
    def format_evidence(ev: str) -> str:
        return ev.strip() if ev.strip() else "(no evidence provided)"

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
                    english_evidence=format_evidence(ex.get("evidence", "")),
                    sql_query=ex["query"],
                    vietnamese_question=ex["question_vi"],
                    vietnamese_evidence=ex.get("evidence_vi", ""),
                )
            )
        examples_section = "EXAMPLES:\n\n" + "\n".join(blocks) + "\n\n"
        user_prompt = tmpls["user_fs"].format(
            examples_section=examples_section,
            database=db_schema,
            english_question=item["question"],
            english_evidence=format_evidence(item.get("evidence", "")),
            sql_query=item["query"],
        )
        return tmpls["system_fs"], user_prompt
    else:
        user_prompt = tmpls["user_zs"].format(
            database=db_schema,
            english_question=item["question"],
            english_evidence=format_evidence(item.get("evidence", "")),
            sql_query=item["query"],
        )
        return tmpls["system_zs"], user_prompt


def _parse_dual_field_response(response: str) -> tuple[str, str]:
    """Parse GPT response for question_vi and evidence_vi.
    
    Expected format:
        Question VI: <translation>
        Evidence VI: <translation>
    
    Returns (question_vi, evidence_vi). Handles various formats gracefully.
    """
    lines = response.strip().split("\n")
    question_vi = ""
    evidence_vi = ""
    
    for line in lines:
        line_clean = line.strip()
        if not line_clean:
            continue
        
        # Match "Question VI:" or "Question VI :"
        if re.match(r"^Question\s+VI\s*:", line_clean, re.IGNORECASE):
            question_vi = re.sub(r"^Question\s+VI\s*:\s*", "", line_clean, flags=re.IGNORECASE).strip()
        # Match "Evidence VI:" or "Evidence VI :"
        elif re.match(r"^Evidence\s+VI\s*:", line_clean, re.IGNORECASE):
            evidence_vi = re.sub(r"^Evidence\s+VI\s*:\s*", "", line_clean, flags=re.IGNORECASE).strip()
    
    # Fallback: if format is wrong, try to extract first two non-empty lines
    if not question_vi:
        non_empty = [l.strip() for l in lines if l.strip()]
        if len(non_empty) >= 1:
            question_vi = non_empty[0]
        if len(non_empty) >= 2:
            evidence_vi = non_empty[1]
    
    return question_vi, evidence_vi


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

def prepare_gpt_control_seed(
    dry_run: bool = False,
    force: bool = False,
) -> tuple[list[dict], dict[str, list[dict]], dict[str, np.ndarray], dict[str, float]]:
    """Zero-shot GPT translate L1 items (question + evidence) for Round 2 control.
    
    Returns (seed, seed_by_class, seed_id_to_emb, quality_scores_gpt).
    """
    GPT_CTRL_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load L1 base items (English only, no human translation) ─────────────
    if not L1_EXTRACT_PATH.exists():
        sys.exit(f"[control] L1 seed file not found: {L1_EXTRACT_PATH}")
    raw_l1: list[dict] = json.load(L1_EXTRACT_PATH.open(encoding="utf-8"))
    l1_items = [
        {
            "id":        it["id"],
            "db_id":     it["db_id"],
            "question":  it["question"],
            "evidence":  it.get("evidence", ""),
            "query":     it.get("SQL", ""),
            "sql_class": it.get("sql_class", ""),
            "hardness":  it.get("hardness", ""),
        }
        for it in raw_l1
    ]
    print(f"[control] L1 base items: {len(l1_items)}")

    # ── Translate L1 zero-shot by GPT (with checkpoint) ──────────────────────
    if GPT_CTRL_SEED_FILE.exists() and not force:
        seed = json.load(GPT_CTRL_SEED_FILE.open(encoding="utf-8"))
        print(f"[control] GPT seed loaded from cache: {len(seed)} items")
    elif dry_run:
        print(f"[control] dry-run: would zero-shot translate {len(l1_items)} L1 items → GPT seed.")
        return [], {}, {}, {}
    else:
        tmpls     = _load_templates()
        completed = _load_checkpoint(GPT_CTRL_CKPT) if not force else {}
        if completed:
            print(f"[control] Resuming GPT seed: {len(completed)}/{len(l1_items)} done.")
        pending = [it for it in l1_items if it["id"] not in completed]

        with tqdm(total=len(l1_items), initial=len(completed),
                  unit="item", desc="gpt_L1_zeroshot") as pbar:
            for item in pending:
                item_zs = {**item, "few_shot_examples": []}
                system_p, user_p = _build_prompt(item_zs, tmpls)
                response = responses_completion(system_p, user_p)
                question_vi, evidence_vi = _parse_dual_field_response(response)

                # Compute similarity for quality scoring
                combined_en = _combined_text_for_embedding(item["question"], item["evidence"])
                combined_vi = _combined_text_for_embedding(question_vi, evidence_vi)
                scores = compute_similarities_batch([combined_en], [combined_vi])
                sim = float(scores[0])
                
                record = {
                    **item,
                    "question_vi":      question_vi,
                    "evidence_vi":      evidence_vi,
                    "similarity_score": round(sim, 4),
                    "flagged":          sim < SIM_THRESHOLD,
                }
                completed[item["id"]] = record
                pbar.update(1)
                if len(completed) % CHECKPOINT_EVERY == 0:
                    _save_checkpoint(GPT_CTRL_CKPT, completed, len(l1_items))

        _save_checkpoint(GPT_CTRL_CKPT, completed, len(l1_items))
        seed = list(completed.values())
        mean_sim = sum(r["similarity_score"] for r in seed) / len(seed)
        flagged  = [r for r in seed if r["flagged"]]
        print(f"[control] GPT L1 done — {len(seed)} items, "
              f"mean_sim={mean_sim:.4f}, flagged={len(flagged)}")
        GPT_CTRL_SEED_FILE.write_text(
            json.dumps(seed, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[control] GPT seed saved → {GPT_CTRL_SEED_FILE}")

    # ── Quality scores & embeddings ──────────────────────────────────────────
    quality_scores_gpt = {s["id"]: s["similarity_score"] for s in seed}
    seed_id_to_emb = _load_or_compute_embeddings(
        seed, GPT_CTRL_EMB_CACHE, "control seed (GPT L1)"
    )
    seed_by_class: dict[str, list[dict]] = {}
    for item in seed:
        seed_by_class.setdefault(item.get("sql_class", ""), []).append(item)

    return seed, seed_by_class, seed_id_to_emb, quality_scores_gpt


def translate_round(
    dev_items: list[dict],
    dev_id_to_emb: dict[str, np.ndarray],
    seed_by_class: dict[str, list[dict]],
    seed_id_to_emb: dict[str, np.ndarray],
    quality_scores: dict[str, float],
    round_k: int | str,
    dry_run: bool = False,
    force: bool = False,
    out_suffix: str = "",
) -> None:
    """Translate dev_items (question + evidence) using BKD exemplars, with checkpoint/resume."""
    out_dir = OUT_BASE / f"round_{round_k}{out_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "checkpoint.json"
    output_path     = out_dir / "translations.json"
    flagged_path    = out_dir / "flagged.json"

    if dry_run:
        _dry_run_report(dev_items, dev_id_to_emb, seed_by_class, seed_id_to_emb,
                        quality_scores, round_k)
        return

    completed = _load_checkpoint(checkpoint_path)
    if force:
        completed = {}
        print(f"[translate] round_{round_k}: --force → ignoring existing checkpoint.")
    elif completed:
        print(f"[translate] round_{round_k}: resuming — {len(completed)}/{len(dev_items)} done.")

    pending  = [it for it in dev_items if it["id"] not in completed]
    tmpls    = _load_templates()

    with tqdm(total=len(dev_items), initial=len(completed),
              unit="item", desc=f"round_{round_k}") as pbar:
        for item in pending:
            target_emb = dev_id_to_emb[item["id"]]
            few_shot   = select_bkd(item, target_emb, seed_by_class, seed_id_to_emb,
                                    quality_scores)

            item_with_fs = {**item, "few_shot_examples": [
                {
                    "id": ex["id"],
                    "db_id": ex["db_id"],
                    "question": ex["question"],
                    "evidence": ex.get("evidence", ""),
                    "query": ex.get("SQL", ex.get("query", "")),
                    "question_vi": ex["question_vi"],
                    "evidence_vi": ex.get("evidence_vi", ""),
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
            question_vi, evidence_vi = _parse_dual_field_response(response)

            # Compute similarity for combined (question + evidence)
            combined_en = _combined_text_for_embedding(item["question"], item.get("evidence", ""))
            combined_vi = _combined_text_for_embedding(question_vi, evidence_vi)
            scores = compute_similarities_batch([combined_en], [combined_vi])
            sim = float(scores[0])

            record = {
                "id":                    item["id"],
                "db_id":                 item["db_id"],
                "question":              item["question"],
                "evidence":              item.get("evidence", ""),
                "query":                 item["query"],
                "sql_class":             item.get("sql_class", ""),
                "hardness":              item.get("hardness", ""),
                "difficulty":            item.get("difficulty", ""),
                "question_vi":           question_vi,
                "evidence_vi":           evidence_vi,
                "similarity_score":      round(sim, 4),
                "flagged":               sim < SIM_THRESHOLD,
                "num_exemplars":         len(few_shot),
                "exemplar_mean_quality": round(exemplar_mean_quality, 4),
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
        description="BIRD Phase 3: Translate dev set per round with evidence-aware BKD exemplars."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--round", "-r", type=int, choices=ALL_ROUNDS, metavar="K",
        help="Round number (1=zero-shot, 3-7=use L{seed}_greedy_vi.json as seed)",
    )
    group.add_argument(
        "--all", action="store_true",
        help="Run all rounds sequentially (1, 3, 4, 5, 6, 7)",
    )
    group.add_argument(
        "--control", action="store_true",
        help=(
            "Round 2 control group: zero-shot GPT translate L1 items (question+evidence), "
            "then use those GPT-translated exemplars for dev set translation."
        ),
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print exemplar quality stats per round without calling the GPT API.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite existing translations.json (ignore checkpoint).",
    )
    parser.add_argument(
        "--n", type=int, default=None, metavar="N",
        help="Limit to first N dev items (useful for smoke tests).",
    )
    parser.add_argument(
        "--out-suffix", type=str, default="",
        help="Append suffix to output dir name, e.g. '_smoke' → dev_rounds/round_1_smoke/",
    )
    args = parser.parse_args()

    # ── Load quality scores (Phase 2 e5_sim combined) ─────────────────────
    quality_scores = _load_quality_scores()

    # ── Load dev set ──────────────────────────────────────────────────────
    raw_dev: list[dict] = json.load(DEV_INPUT.open(encoding="utf-8"))
    dev_items = [
        {
            "id":         it.get("id", f"bird-dev-{i:05d}"),
            "db_id":      it["db_id"],
            "question":   it["question"],
            "evidence":   it.get("evidence", ""),
            "query":      it.get("SQL", ""),
            "sql_class":  it.get("sql_class", ""),
            "hardness":   it.get("hardness", ""),
            "difficulty": it.get("difficulty", ""),
        }
        for i, it in enumerate(raw_dev)
    ]
    print(f"[main] Dev set: {len(dev_items)} items")
    if args.n:
        dev_items = dev_items[:args.n]
        print(f"[main] Limited to {len(dev_items)} items (--n {args.n})")
    
    # ── Dev embeddings (question + evidence) ──────────────────────────────
    dev_id_to_emb = _load_or_compute_embeddings(dev_items, DEV_EMB_CACHE, desc="dev items")

    if args.control:
        print(f"\n{'='*60}")
        print("Round 2 — Control: GPT-translated exemplars at 5%")
        print(f"{'='*60}")
        seed, seed_by_class, seed_id_to_emb, quality_scores_gpt = prepare_gpt_control_seed(
            dry_run=args.dry_run,
            force=args.force,
        )
        translate_round(
            dev_items=dev_items,
            dev_id_to_emb=dev_id_to_emb,
            seed_by_class=seed_by_class,
            seed_id_to_emb=seed_id_to_emb,
            quality_scores=quality_scores_gpt,
            round_k="2",
            dry_run=args.dry_run,
            force=args.force,
            out_suffix=args.out_suffix,
        )
        return

    rounds = ALL_ROUNDS if args.all else [args.round]

    for k in rounds:
        seed_level = SEED_LEVEL_MAP[k]
        print(f"\n{'='*60}")
        print(f"Round {k} — seed: {'zero-shot' if seed_level == 0 else f'L{seed_level}_greedy_vi.json'}")
        print(f"{'='*60}")

        # ── Load seed ─────────────────────────────────────────────────────
        seed: list[dict] = []
        if seed_level > 0:
            seed_path = SEED_DIR / f"L{seed_level}_greedy_vi.json"
            if not seed_path.exists():
                sys.exit(f"[main] Seed file not found: {seed_path}")
            seed = json.load(seed_path.open(encoding="utf-8"))
            print(f"[main] Seed L{seed_level}: {len(seed)} items")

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
            quality_scores=quality_scores,
            round_k=k,
            dry_run=args.dry_run,
            force=args.force,
            out_suffix=args.out_suffix,
        )

    print("\n[main] All requested rounds complete.")


if __name__ == "__main__":
    main()
