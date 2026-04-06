"""
Phase 3 — Spider: GPT Translation with Checkpoint / Resume

Translates each item in samples_with_fewshot.json using gpt-5.4-nano via the
OpenAI Responses API.  Progress is checkpointed every CHECKPOINT_EVERY items
so the run can be safely interrupted and resumed by re-running the same command.

Semantic similarity validation (multilingual-e5-large):
  score ≥ 0.75 → accepted
  score  < 0.75 → flagged (kept in output, NOT retried per locked design)

Usage:
    # Translate pool items for round k
    python 02_translate.py --round 0
    python 02_translate.py --round 1

    # Translate the dev set (zero-shot, run once)
    python 02_translate.py --dev

Outputs:
    data/spider/gpt/round_{k}/translations.json   — all completed translations
    data/spider/gpt/round_{k}/flagged.json         — subset with similarity_score < 0.75
    data/spider/gpt/round_{k}/checkpoint.json      — auto-managed resume file
    data/spider/gpt/dev_vi_gpt.json               — dev set (--dev only)
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

# ── Repo root on the Python path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from utils.gpt_client import responses_completion  # noqa: E402
from utils.similarity import compute_similarities_batch  # noqa: E402
from utils.schema_loader import format_schema_text  # noqa: E402

# ── Constants ────────────────────────────────────────────────────────────────
SIMILARITY_THRESHOLD = 0.75
CHECKPOINT_EVERY = 10          # flush to disk after every N completed items

PROMPTS_DIR = Path(__file__).parent / "prompts"
TABLES_JSON = str(ROOT / "data/spider/tables.json")
GPT_DIR = ROOT / "data/spider/gpt"
DEV_INPUT = ROOT / "data/spider/extracted/dev.json"
DEV_OUTPUT = GPT_DIR / "dev_vi_gpt.json"
DEV_CHECKPOINT = GPT_DIR / "dev_checkpoint.json"


# ── Prompt helpers ───────────────────────────────────────────────────────────

def _load_templates() -> dict[str, str]:
    """Return all template strings keyed by name."""
    return {
        "system_fs":      (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8"),
        "user_fs":        (PROMPTS_DIR / "user.txt").read_text(encoding="utf-8"),
        "example_block":  (PROMPTS_DIR / "example_block.txt").read_text(encoding="utf-8"),
        "system_zs":      (PROMPTS_DIR / "system_zeroshot.txt").read_text(encoding="utf-8"),
        "user_zs":        (PROMPTS_DIR / "user_zeroshot.txt").read_text(encoding="utf-8"),
    }


def _build_prompt(
    item: dict,
    tmpls: dict[str, str],
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for *item*, auto-selecting zero-shot or few-shot template."""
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
    """Return the completed-items dict, or {} if no checkpoint exists."""
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("completed", {})
    return {}


def _save_checkpoint(
    path: Path,
    completed: dict[str, dict],
    total: int,
) -> None:
    """Atomically write checkpoint JSON."""
    payload = {
        "total": total,
        "done": len(completed),
        "last_saved": datetime.now(timezone.utc).isoformat(),
        "completed": completed,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)  # atomic on POSIX


# ── Translation loop ─────────────────────────────────────────────────────────

def translate_items(
    items: list[dict],
    checkpoint_path: Path,
    output_json: Path,
    flagged_json: Path,
) -> None:
    """Core translation loop with checkpoint/resume and tqdm progress."""
    tmpls = _load_templates()

    completed = _load_checkpoint(checkpoint_path)
    if completed:
        print(f"[translate] Resuming — {len(completed)}/{len(items)} already done.")

    pending = [it for it in items if it["id"] not in completed]

    with tqdm(total=len(items), initial=len(completed), unit="item",
              desc="Translating") as pbar:
        for item in pending:
            system_prompt, user_prompt = _build_prompt(item, tmpls)
            question_vi = responses_completion(system_prompt, user_prompt)

            # Semantic similarity validation — flag only, no retry
            scores = compute_similarities_batch(
                [item["question"]], [question_vi]
            )
            similarity_score = float(scores[0])

            record = {
                "id": item["id"],
                "db_id": item["db_id"],
                "question": item["question"],
                "query": item["query"],
                "sql_class": item.get("sql_class", ""),
                "source": item.get("source", "spider"),
                "hardness": item.get("hardness", ""),
                "question_vi": question_vi,
                "similarity_score": round(similarity_score, 4),
                "flagged": similarity_score < SIMILARITY_THRESHOLD,
            }
            completed[item["id"]] = record
            pbar.update(1)

            if len(completed) % CHECKPOINT_EVERY == 0:
                _save_checkpoint(checkpoint_path, completed, len(items))

    # Final flush
    _save_checkpoint(checkpoint_path, completed, len(items))

    # Write translations.json + flagged.json
    all_records = list(completed.values())
    flagged = [r for r in all_records if r["flagged"]]

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    flagged_json.write_text(
        json.dumps(flagged, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n[translate] Done — {len(all_records)} translated, "
          f"{len(flagged)} flagged (similarity_score < {SIMILARITY_THRESHOLD})")    print(f"  → {output_json}")
    print(f"  → {flagged_json}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Spider Phase 3: GPT translation with checkpoint/resume.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--round", "-r", type=int, choices=range(0, 6), metavar="K",
        help="Translate pool items for round K using samples_with_fewshot.json",
    )
    group.add_argument(
        "--dev", action="store_true",
        help="Translate the dev set (zero-shot); output → dev_vi_gpt.json",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None, metavar="DIR",
        help="Override output directory (default: data/spider/gpt/round_{k}/)",
    )
    args = parser.parse_args()

    if args.dev:
        # ── Dev set translation (zero-shot) ──────────────────────────────
        raw_dev: list[dict] = json.load(DEV_INPUT.open(encoding="utf-8"))
        # Normalise to same structure (no few_shot_examples)
        items = [
            {
                "id": f"spider-dev-{i:05d}",
                "db_id": it["db_id"],
                "question": it["question"],
                "query": it["query"],
                "sql_class": "",
                "source": "spider",
                "hardness": it.get("hardness", ""),
                "few_shot_examples": [],
            }
            for i, it in enumerate(raw_dev)
        ]
        GPT_DIR.mkdir(parents=True, exist_ok=True)
        translate_items(items, DEV_CHECKPOINT, DEV_OUTPUT, GPT_DIR / "dev_flagged.json")

    else:
        # ── Pool translation for round k ──────────────────────────────────
        k = args.round
        round_dir = GPT_DIR / f"round_{k}"
        out_dir = args.out_dir if args.out_dir else round_dir
        # Prefer samples_with_fewshot.json from out_dir (e.g. a subset), fall back to round_dir
        samples_path = out_dir / "samples_with_fewshot.json"
        if not samples_path.exists():
            samples_path = round_dir / "samples_with_fewshot.json"
        if not samples_path.exists():
            sys.exit(
                f"[translate] samples_with_fewshot.json not found at {samples_path}\n"
                f"  Run: python 01_select_samples.py --round {k}"
            )
        items = json.load(samples_path.open(encoding="utf-8"))
        out_dir.mkdir(parents=True, exist_ok=True)
        translate_items(
            items,
            checkpoint_path=out_dir / "checkpoint.json",
            output_json=out_dir / "translations.json",
            flagged_json=out_dir / "flagged.json",
        )


if __name__ == "__main__":
    main()
