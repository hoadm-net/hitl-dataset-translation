# Pipeline: Phase-by-Phase Plan

## Overview

```mermaid
flowchart LR
    P1["Phase 1\nData Preparation"]
    P2["Phase 2\nManual Annotation"]
    FL["filter_level.py\nL1–L4 from L5"]
    P3["Phase 3\nGPT dev translations\nR1–R7"]
    P4["Phase 4\nOSS Fine-tune"]
    P5["Phase 5\nDownstream Eval"]

    P1 --> P2
    P1 --> P3
    P2 --> FL --> P3
    P2 --> P4
    P3 --> P4
    P4 --> P5
```

| Phase | Spider | BIRD |
|---|---|---|
| Phase 1 — Data Preparation | ✅ | ✅ |
| Phase 2 — Manual Annotation | ✅ | ✅ |
| Phase 3 — GPT Translation | ✅ | ✅ |
| Phase 4 — OSS Fine-tune | ✅ | ✅ |
| Phase 5 — Downstream Eval | ✅ | ✅ |

---

## Phase 1 — Data Preparation

| Script | Input → Output |
|---|---|
| `scripts/{spider,bird}/phase1_prepare/01_extract.py` | Raw dataset JSON → `extracted/train.json`, `extracted/dev.json` |
| `scripts/{spider,bird}/phase1_prepare/02_sample_seeds.py` | `extracted/train.json` → `seeds/L{1..5}_greedy.json`, `seeds/L{1..5}_random_{42,123,456}.json`, `seeds/remaining.json` |

**Outputs:**

| File | Spider | BIRD |
|---|---|---|
| `extracted/train.json` | 8,659 | 9,428 |
| `extracted/dev.json` | 1,034 | 1,534 |
| `seeds/L5_greedy.json` (Pool) | 2,165 | 2,357 |
| `seeds/remaining.json` | 6,494 | 7,071 |
| `sql_class` coverage @ L1 | 10/10 | 10/10 |

---

## Phase 2 — Manual Annotation

Input to annotators: `seeds/L5_greedy.json` — Spider: `question` only; BIRD: `question` + `evidence`.

| Script | Input → Output |
|---|---|
| `scripts/{spider,bird}/phase2_manual/01_parse_label_studio.py` | Label Studio export → `manual/raw_annotations.json`, `manual/L5_vi.json` |
| `scripts/{spider,bird}/phase2_manual/02_compute_embeddings.py --with-backtrans` | `L5_vi.json` → per-item `e5_sim`, `bt_sim` scores |
| `scripts/{spider,bird}/phase2_manual/03_analyze_quality.py` | Scores → `manual/quality_report.json` |
| `scripts/utils/filter_level.py --all-levels` | `manual/L5_vi.json` → `manual/L{1..5}_greedy_vi.json` |

**Outputs:**

| File | Description |
|---|---|
| `manual/L5_vi.json` | Full annotated pool (Spider: 2,165 / BIRD: 2,357) |
| `manual/L{1..5}_greedy_vi.json` | Nested seed subsets derived by ID filter |
| `manual/quality_report.json` | e5_sim + bt_sim distribution, quality verdict |

---

## Phase 3 — GPT Translation

Translates the **dev set** at 7 rounds (R1–R7). Each round uses a different L-level seed as few-shot exemplars (BKD-Select, k=3). Evaluation per round answers RQ1/RQ2.

| Round | Seed exemplar |
|---|---|
| R1 | zero-shot |
| R2 | GPT-translated L1 (control) |
| R3 | L1 (5%) |
| R4 | L2 (10%) |
| R5 | L3 (15%) — k\* |
| R6 | L4 (20%) |
| R7 | L5 (25%) |

**Scripts (same structure for Spider and BIRD):**

| Script | Input → Output |
|---|---|
| `01_translate_dev.py` | `dev.json` + `L{k}_greedy_vi.json` → `gpt/dev_rounds/round_{k}/translations.json` (R1–R7) |
| `02_evaluate.py` | `dev_rounds/` + DB → `gpt/eval/ea_items.json`, `ea_summary.json` |
| `03_backtranslation.py` | `dev_rounds/translations.json` → `gpt/analysis/backtrans_report.json` |
| `04_lexical_localization.py` | `dev_rounds/translations.json` → `gpt/analysis/llr_report.json` |
| `05_prove_improvement.py` | analysis reports → `gpt/analysis/saturation_report.json`, `hypothesis_report.json` |

> BIRD adaptation: combined (question + evidence) embeddings for BKD-Select; dual-field prompts;
> empty evidence handling (149 items). See `docs/bird_phase3_evidence_strategy.md`.

---

## Phase 4 — Hybrid Corpus + OSS Fine-tune

Builds fine-tune corpus (15% human + 25% GPT), trains OSS translator, then translates remaining 60% of train and full dev.

**Scripts (same structure for Spider and BIRD):**

| Script | Input → Output |
|---|---|
| `00_gpt_translate.py` / `01_gpt_translate.py` | `train.json` (non-L5) → sample 25% → `gpt/gpt_train_25pct.json` |
| `02_merge.py` / `01_merge_and_split.py` | `L3_greedy_vi.json` + `gpt_train_25pct.json` → `merged/finetune_corpus.json` |
| `02_finetune.py` | `merged/finetune_corpus.json` → `models/qwen25_{spider,bird}_translator/` |
| `03_translate_oss.py` | remaining train + dev → `oss/oss_train_remaining.json`, `oss/oss_dev.json` |
| `03_evaluate.py` / `04_evaluate_quality.py` | OSS vs human held-out gold (L5\L3) → `oss/quality_report.json` |

**Key outputs:**

| File | Spider | BIRD |
|---|---|---|
| `merged/finetune_corpus.json` | 3,464 items | 3,772 items |
| HF adapter | `hoadm/qwen25-spider-translator-vi` | `hoadm/qwen25-bird-translator-vi` |
| `oss/oss_train_remaining.json` | 5,195 items | 5,656 items |
| `oss/oss_dev.json` | 1,034 items | 1,534 items |

---

## Phase 5 — Downstream Validation

Evaluates OSS hybrid translations on NL2SQL task (zero-shot `Qwen2.5-Coder-7B-Instruct`, 4-bit NF4) and compares against GPT R5 reference via TOST.

**Scripts (same structure for Spider and BIRD):**

| Script | Input → Output |
|---|---|
| `01_quality_check.py` | `oss_dev.json` + `round_5/` → `phase5/quality_check.json` (bt_sim + LLR, TOST ε=1pp) |
| `02_nl2sql_eval.py` | `oss_dev.json` + DB → `phase5/nl2sql_vi_items.json`, `nl2sql_vi_report.json` |
| `03_nl2sql_compare.py` | `nl2sql_vi_report.json` + Phase 3 EA ref → `phase5/nl2sql_compare.json` (TOST ε=3pp) |

> BIRD adaptation: evidence field injected into NL2SQL prompt; VES supplementary metric;
> per-difficulty breakdown (simple / moderate / challenging).

---

## TAT-QA — Transfer Validation Track (Question-Only)

Purpose: validate that the HITL translation pattern transfers beyond NL2SQL to
table+text QA in a narrow domain (finance) without requiring full manual corpus creation.

Locked setting:
- Translate `question` only (`question_vi`)
- Keep `table` and `paragraphs` in English
- Preserve Phase 1–5 structure and control logic used in Spider/BIRD

See [`docs/todo_tat.md`](todo_tat.md) for full implementation plan.
