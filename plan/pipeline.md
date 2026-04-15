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
| Phase 2 — Manual Annotation | ✅ | ⏳ |
| Phase 3 — GPT Translation | ✅ | ⏳ |
| Phase 4 — OSS Fine-tune | ✅ | ⏳ |
| Phase 5 — Downstream Eval | ✅ | ⏳ |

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

> BIRD only: `scripts/bird/phase2_manual/04_filter.py` — post-annotation filtering step.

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

**Spider:**

| Script | Input → Output |
|---|---|
| `scripts/spider/phase3_gpt/01_translate_dev.py` | `dev.json` + `L{k}_greedy_vi.json` → `gpt/dev_rounds/round_{k}/translations.json` (R1–R7) |
| `scripts/spider/phase3_gpt/02_evaluate.py` | `dev_rounds/` + DB → `gpt/eval/ea_items.json`, `ea_summary.json` |
| `scripts/spider/phase3_gpt/03_backtranslation.py` | `dev_rounds/translations.json` → `gpt/analysis/backtrans_report.json` |
| `scripts/spider/phase3_gpt/04_lexical_localization.py` | `dev_rounds/translations.json` → `gpt/analysis/llr_report.json` |
| `scripts/spider/phase3_gpt/05_prove_improvement.py` | analysis reports → `gpt/analysis/saturation_report.json`, `hypothesis_report.json` |

**BIRD** (in progress):

| Script | Input → Output |
|---|---|
| `scripts/bird/phase3_gpt/01_select_samples.py` | `L{k}_greedy_vi.json` → BKD exemplar index |
| `scripts/bird/phase3_gpt/02_translate.py` | `dev.json` + exemplar index → `gpt/dev_rounds/round_{k}/translations.json` |

**Key outputs (Spider):**

| File | Description |
|---|---|
| `gpt/dev_rounds/round_{1..7}/translations.json` | VI dev translations per round (1,034 items) |
| `gpt/eval/ea_summary.json` | Execution accuracy per round |
| `gpt/analysis/backtrans_report.json` | bt_sim per round |
| `gpt/analysis/llr_report.json` | LLR per round |
| `gpt/analysis/saturation_report.json` | Saturation curve, k\* |
| `gpt/analysis/hypothesis_report.json` | Wilcoxon tests R1 vs R3–R7 |

---

## Phase 4 — Hybrid Corpus + OSS Fine-tune

Builds fine-tune corpus (15% human + 25% GPT = 3,464 items), trains OSS translator, then translates remaining 60% of train and full dev.

**Spider:**

| Script | Input → Output |
|---|---|
| `scripts/spider/phase4_finetune/01_gpt_translate.py` | `train.json` (non-L5, 6,494) → sample 2,165 → `gpt/gpt_train_25pct.json` |
| `scripts/spider/phase4_finetune/02_merge.py` | `L3_greedy_vi.json` (1,299) + `gpt_train_25pct.json` (2,165) → `merged/finetune_corpus.json` (3,464) |
| `scripts/spider/phase4_finetune/02_finetune.py` | `merged/finetune_corpus.json` → `models/qwen25_spider_translator/` |
| `scripts/spider/phase4_finetune/03_translate_oss.py` | `train.json` (5,195) + `dev.json` (1,034) → `oss/oss_train_remaining.json`, `oss/oss_dev.json` |
| `scripts/spider/phase4_finetune/04_evaluate_quality.py` | `oss_train_remaining.json` vs human gold L5\L3 (866) → `oss/quality_report.json` |

**BIRD** (to implement):

| Script | Input → Output |
|---|---|
| `scripts/bird/phase4_finetune/01_merge_and_split.py` | `L3_greedy_vi.json` + GPT 25% → fine-tune corpus split |
| `scripts/bird/phase4_finetune/02_finetune.py` | Fine-tune corpus → `models/qwen25_bird_translator/` |
| `scripts/bird/phase4_finetune/03_evaluate.py` | OSS translations vs human held-out gold → quality report |

**Key outputs (Spider):**

| File | Description |
|---|---|
| `gpt/gpt_train_25pct.json` | GPT-translated 25% non-L5 train (2,165 items) |
| `merged/finetune_corpus.json` | Fine-tune input: L3 (1,299) + GPT 25% (2,165) = 3,464 |
| `merged/finetune_corpus_stats.json` | Corpus statistics |
| `models/qwen25_spider_translator/adapter/` | LoRA adapter (665 MB), HF: `hoadm/qwen25-spider-translator-vi` |
| `oss/oss_train_remaining.json` | OSS-translated 5,195 train items |
| `oss/oss_dev.json` | OSS-translated 1,034 dev items |
| `oss/quality_report.json` | bt_sim + LLR vs held-out gold (866 items) |

---

## Phase 5 — Downstream Validation

Evaluates OSS hybrid translations on NL2SQL task (zero-shot Qwen2.5-Coder-7B-Instruct) and compares against GPT R5 reference.

**Spider:**

| Script | Input → Output |
|---|---|
| `scripts/spider/phase5_evaluate/01_quality_check.py` | `oss_dev.json` + `dev_rounds/round_5/` → `phase5/quality_check.json` |
| `scripts/spider/phase5_evaluate/02_nl2sql_eval.py` | `oss_dev.json` + DB → `phase5/nl2sql_vi_items.json`, `nl2sql_vi_report.json` |
| `scripts/spider/phase5_evaluate/03_nl2sql_compare.py` | `nl2sql_vi_report.json` + Phase 3 EA ref → `phase5/nl2sql_compare.json` |

**BIRD:** scripts to be implemented in `scripts/bird/phase5_evaluate/`.

**Key outputs (Spider):**

| File | Description |
|---|---|
| `phase5/quality_check.json` | bt_sim + LLR: OSS hybrid vs GPT R5 (1,034 items), TOST |
| `phase5/nl2sql_vi_report.json` | EA on OSS-translated dev (zero-shot Qwen) |
| `phase5/nl2sql_compare.json` | TOST comparison: hybrid EA vs GPT R5 EA |

---

## TAT-QA — Transfer Validation Track (Question-Only)

Purpose: validate that the HITL translation pattern transfers beyond NL2SQL to
table+text QA in a narrow domain (finance) without requiring full manual corpus creation.

Locked setting:
- Translate `question` only (`question_vi`)
- Keep `table` and `paragraphs` in English
- Preserve Phase 1–5 structure and control logic used in Spider/BIRD

Initial scripts:

| Script | Input → Output |
|---|---|
| `scripts/tat_qa/phase2_manual/00_prepare_label_studio_import.py` | `data/tat_qa/tatqa_dataset_train.json` → `data/tat_qa/extracted/seeds/L{1..5}_greedy.json`, `data/tat_qa/manual/label_studio_import_l5.json` |

Planned continuation mirrors Spider/BIRD phase layout in `plan/todo_tat.md`.

