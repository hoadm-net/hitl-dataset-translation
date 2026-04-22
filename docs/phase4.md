# Phase 4 — Hybrid Corpus + OSS Fine-tune

## Overview

Phase 4 extends the translation corpus to 100% of the training set using a two-stage hybrid strategy:

1. **GPT translates 25%** of the non-L5 training items using the k\*-optimal configuration (L3 exemplars, R5 config) — validated as human-equivalent quality in Phase 3.
2. **Fine-tune an open-source translator** on the resulting 40% hybrid corpus (L3 human + GPT 25%).
3. **OSS translator covers the remaining 60%** of training and the full dev set.
4. **Quality evaluation** on held-out gold (L5 \ L3) validates that OSS translations are equivalent to human gold.

**Status:** ✅ Complete (Spider + BIRD)

---

## Corpus design

```
Train (100% = 8,659 items)
├── L3_greedy_vi        (1,299 — 15%, human gold)       ← Phase 2 output
├── gpt_train_25pct     (2,165 — 25%, GPT@R5/L3)        ← Step 1
│   └── fine-tune input = L3 + GPT25 = 3,464 items      ← Step 2
└── Remaining           (5,195 — 60%)                    ← Step 4
    ├── non-L5 \ GPT25  (4,329 items not yet translated)
    └── L5 \ L3         (  866 items = held-out gold, re-translated for comparison)
```

`L5 \ L3` (866 items) is held out from the fine-tune corpus. It serves as the validation set in Step 5: the OSS model translates these items, which are then compared against the original human gold.

---

## 1. GPT translates 25% non-L5 train — `01_gpt_translate.py`

Selects 2,165 items from the 6,494 non-L5 train items by greedy `sql_class` coverage, then translates them using the same BKD-Select + L3 exemplar configuration as Phase 3 R5.

**Input:**
- `data/spider/extracted/train.json` — all 8,659 train items
- `data/spider/manual/L3_greedy_vi.json` — L3 human seed (exemplar pool)
- `data/spider/tables.json` — database schemas

**Output:**
- `data/spider/gpt/gpt_train_25pct.json` — 2,165 translated items

```bash
# Standard run (parallel API calls, 20 workers)
python scripts/spider/phase4_finetune/01_gpt_translate.py

# Inspect BKD exemplar selection without calling GPT
python scripts/spider/phase4_finetune/01_gpt_translate.py --dry-run

# Custom worker count
python scripts/spider/phase4_finetune/01_gpt_translate.py --workers 30

# Overwrite existing output (re-translate from scratch)
python scripts/spider/phase4_finetune/01_gpt_translate.py --force
```

Key behaviour:
- Greedy samples 2,165 from 6,494 non-L5 items to maximize `sql_class` coverage
- Uses the same QF-BKD exemplar selector as Phase 3 (see [`bkd_select.md`](bkd_select.md))
- Checkpoints every 50 completions to `gpt_train_25pct_ckpt.json`; resumable after interruption

---

## 2. Merge fine-tune corpus — `02_merge.py`

Combines L3 human annotations (1,299) and GPT translations (2,165) into a single fine-tune corpus with normalized schema and zero ID overlap.

**Input:**
- `data/spider/manual/L3_greedy_vi.json`
- `data/spider/gpt/gpt_train_25pct.json`

**Output:**
- `data/spider/merged/finetune_corpus.json` — 3,464 items
- `data/spider/merged/finetune_corpus_stats.json` — class/source breakdown

```bash
python scripts/spider/phase4_finetune/02_merge.py

# Check counts without writing output
python scripts/spider/phase4_finetune/02_merge.py --dry-run
```

Deduplication rule: if an ID appears in both inputs (impossible by construction, but guarded), the human-annotated version takes priority.

---

## 3. Fine-tune translator — `02_finetune.py`

Fine-tunes `Qwen/Qwen2.5-7B-Instruct` with LoRA (r=16, α=32) on the 3,464-item corpus.  
Task: `(EN question + SQL + schema) → VI question`.

**Input:**
- `data/spider/merged/finetune_corpus.json`
- `data/spider/tables.json`

**Output:**
- `models/qwen25_spider_translator/adapter/` — LoRA adapter weights (665 MB)
- `models/qwen25_spider_translator/merged/` — merged model (for inference)

```bash
# Standard training run (~3 hours on single A100/H100)
python scripts/spider/phase4_finetune/02_finetune.py

# Custom epochs / batch size
python scripts/spider/phase4_finetune/02_finetune.py --epochs 3 --batch-size 4

# Dry run: print prompt sample + dataset stats, no training
python scripts/spider/phase4_finetune/02_finetune.py --dry-run
```

**LoRA config (locked):**

| Parameter | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-7B-Instruct` |
| Quantization | 4-bit NF4 (bitsandbytes) |
| LoRA r | 16 |
| LoRA α | 32 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| lr | 2e-5 (cosine schedule, warmup_ratio=0.03) |
| Epochs | 3 |
| Effective batch | 32 (batch_size=4 × grad_accum=8) |
| dtype | bf16 |

The adapter is also published to HuggingFace Hub at [`hoadm/qwen25-spider-translator-vi`](https://huggingface.co/hoadm/qwen25-spider-translator-vi).

> **Note on `02_finetune.py` vs `02_merge.py` naming:** both scripts are prefixed `02_` because they are independent preparation steps — merging the corpus and fine-tuning can be developed separately and either can be re-run without affecting the other.

---

## 4. OSS translation — `03_translate_oss.py`

Runs batched inference with the merged fine-tuned model to translate two sets:

- **Train remaining (5,195 items):** `non-L5 \ GPT25` (4,329) + `L5 \ L3 held-out` (866)
- **Dev set (1,034 items)**

**Input:**
- `models/qwen25_spider_translator/merged/`
- `data/spider/extracted/train.json`, `dev.json`
- `data/spider/manual/L5_greedy_vi.json`, `L3_greedy_vi.json` (to identify held-out gold)
- `data/spider/gpt/gpt_train_25pct.json` (to identify already-translated items)

**Output:**
- `data/spider/oss/oss_train_remaining.json` — 5,195 translated train items
- `data/spider/oss/oss_dev.json` — 1,034 translated dev items

```bash
# Standard run (batch_size=8, ~1h44m on A100)
python scripts/spider/phase4_finetune/03_translate_oss.py

# Custom batch size
python scripts/spider/phase4_finetune/03_translate_oss.py --batch-size 4

# Print a sample prompt without running inference
python scripts/spider/phase4_finetune/03_translate_oss.py --dry-run
```

Checkpoints to `oss_train_remaining_ckpt.json` and `oss_dev_ckpt.json`; resumable.

---

## 5. Quality evaluation — `04_evaluate_quality.py`

Evaluates OSS translations against human gold on the 866 held-out items (`L5_vi \ L3_vi`).

**Input:**
- `data/spider/manual/L5_greedy_vi.json` (human gold, 2,165 items)
- `data/spider/manual/L3_greedy_vi.json` (to identify held-out = L5 \ L3)
- `data/spider/oss/oss_train_remaining.json`

**Output:**
- `data/spider/oss/quality_report.json`

```bash
python scripts/spider/phase4_finetune/04_evaluate_quality.py

# Custom TOST equivalence margin (default: 0.01 = 1pp)
python scripts/spider/phase4_finetune/04_evaluate_quality.py --epsilon 0.02
```

Metrics computed per item:
- **bt_sim**: `multilingual-e5-large` back-translation similarity (paired t-test + TOST)
- **LLR** (Lexical Localization Rate): fraction of domain terms translated into Vietnamese (Wilcoxon)
- **Cohen's d**: effect size for bt_sim

Spider results (n=866): bt_sim OSS=0.9089 vs gold=0.9009 (+0.0080), TOST ε=0.01 p=0.001 → **EQUIVALENT ✓**. LLR gap −0.0130, Wilcoxon p=0.017 (OSS slightly less localized than human gold, consistent with Phase 3 pattern).

---

## 6. Spider output files

| File | Description |
|---|---|
| `data/spider/gpt/gpt_train_25pct.json` | GPT-translated 25% non-L5 train (2,165 items) |
| `data/spider/merged/finetune_corpus.json` | Fine-tune input: L3 + GPT25 (3,464 items) |
| `data/spider/merged/finetune_corpus_stats.json` | Class/source breakdown for the corpus |
| `models/qwen25_spider_translator/adapter/` | LoRA adapter (665 MB) |
| `models/qwen25_spider_translator/merged/` | Merged model for inference |
| `data/spider/oss/oss_train_remaining.json` | OSS-translated 5,195 train items |
| `data/spider/oss/oss_dev.json` | OSS-translated 1,034 dev items |
| `data/spider/oss/quality_report.json` | bt_sim + LLR vs held-out gold (n=866) |

---

## 7. BIRD extension

BIRD Phase 4 mirrors Spider with one addition: both `question` and `evidence` are translated together in the same model call. The prompt includes `Evidence: {evidence_en}` in the input and expects `Evidence (VI): {evidence_vi}` in the output.

Scripts: `scripts/bird/phase4_finetune/` — fully implemented and executed.  
Model: `models/qwen25_bird_translator/` — HF Hub: `hoadm/qwen25-bird-translator-vi`.  
See [`docs/bird_results.md`](bird_results.md) §4 for BIRD Phase 4 results (held-out gold TOST, both fields EQUIVALENT ✓).
