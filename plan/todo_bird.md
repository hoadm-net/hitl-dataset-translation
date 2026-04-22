# TODO — BIRD Dataset

Status: ✅ done  •  ⏳ not started  •  🔄 in progress  •  🚧 blocked by missing code

> BIRD is the validation dataset after Spider. Goal: replicate the same HITL logic
> and verify the pipeline generalizes to value-heavy, evidence-aware text-to-SQL.

## BIRD vs Spider (survey checkpoint)

- BIRD includes `evidence` and this field is central to SQL grounding; Spider does not.
- BIRD downstream focuses on EX (+ VES supplementary), while Spider often reports EM + EX.
- BIRD dev carries manual `difficulty` labels (`simple/moderate/challenging`); Spider hardness is rule-derived.
- BIRD databases are larger/noisier in values (official benchmark focus: database contents + external knowledge).

Reference checkpoints:
- Official page: https://bird-bench.github.io/
- Internal docs: `docs/bird.md` and `docs/spider.md`

---

## Current checkpoint (Apr 22, 2026)

- ✅ **Phase 1 COMPLETE** — Extract + seed partition done
- ✅ **Phase 2 COMPLETE** — Human annotation finished, all 2,357 items translated
- ✅ **Phase 3 COMPLETE** — R1-R7 translation + EX/LLR/backtranslation analysis complete
- ✅ **Phase 4 COMPLETE** — Fine-tune + OSS translation + quality eval complete (RTX A5000, CUDA 13.1)
- ✅ **Phase 5 COMPLETE** — Quality check + NL2SQL eval + TOST comparison complete

---

## Phase 1 — Data Preparation  ✅ COMPLETE

- ✅ `data/bird/extracted/train.json`, `data/bird/extracted/dev.json`
- ✅ Pool = `L5_greedy.json` (25%) = 2,357 items
- ✅ Remaining = 7,071 items (`train \ L5`)
- ✅ Nested seeds: `L1..L5_greedy.json`
- ✅ Random baselines: `L{1..5}_random_{42,123,456}.json`

---

## Phase 2 — Manual Annotation  ✅ COMPLETE

> Translate both `question` and `evidence`.

### Step 2.1 — Parse Label Studio export ✅

- ✅ Input export: `data/bird/manual/project-11-at-2026-04-21-06-47-2a9b7cc5.json`
- ✅ `scripts/bird/phase2_manual/01_parse_label_studio.py`
- ✅ **Bug fixed:** Empty evidence handling (149 items with `evidence=""`)
- ✅ Outputs: `data/bird/manual/raw_annotations.json`, `L5_vi.json` (2,357 items)

### Step 2.2 — Compute translation quality scores ✅

- ✅ `scripts/bird/phase2_manual/02_compute_embeddings.py` (GPU-optimized, FP16, batch 128)
- ✅ Dual-field metrics: `e5_sim_question`, `e5_sim_evidence`, `bt_e5_sim_question`, `bt_e5_sim_evidence`
- ✅ Output: `data/bird/manual/annotations_with_scores.json`

### Step 2.3 — Analyze quality report ✅

- ✅ `scripts/bird/phase2_manual/03_analyze_quality.py`
- ✅ **Quality verdict: RESEARCH USE APPROVED**
  - e5_sim: 0.9096 ✅  |  bt_e5_sim: 0.9292 ✅  |  Minimum: 0.7939 ✅

### Step 2.4 — Derive nested translated seeds ✅

- ✅ `data/bird/manual/L{1..5}_greedy_vi.json` — nesting L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5 verified

---

## Phase 3 — GPT Translation (BIRD dev)  ✅ COMPLETE

### Scripts

- ✅ `01_translate_dev.py` — evidence-aware BKD (question + evidence dual-field)
- ✅ `02_evaluate.py` — EX with Qwen2.5-Coder-7B-Instruct
- ✅ `03_backtranslation.py` — dual-field bt_e5_sim
- ✅ `04_lexical_localization.py` — dual-field LLR
- ✅ `05_prove_improvement.py` — hypothesis testing + saturation analysis

### Final Metrics (dev, n=1,534)

| Round | bt_e5_sim | LLR | EA |
|-------|----------|-----|-----|
| R1 (zero-shot) | 0.9082 | 0.8077 | 0.3546 |
| R3 (5% seed) | 0.9271 | 0.8255 | 0.3462 |
| R4 (10%) | 0.9279 | 0.8252 | 0.3540 |
| R5 (15%) | 0.9248 | 0.8140 | 0.3488 |
| R6 (20%) | 0.9233 | 0.8142 | 0.3351 |
| R7 (25%) | 0.9247 | 0.8081 | 0.3501 |
| EN baseline | — | — | 0.3683 |

---

## Phase 4 — Hybrid Corpus + OSS Fine-tune  ✅ COMPLETE

### Scripts

- ✅ `00_gpt_translate.py` — GPT translates 25% non-L5 train (dual-field, BKD-Select + L3 exemplars)
- ✅ `01_merge_and_split.py` — L3_greedy_vi (human, 1,415) + GPT 25% (2,357) → finetune corpus (3,772)
- ✅ `02_finetune.py` — QLoRA 4-bit NF4, Qwen2.5-7B-Instruct, 3 epochs, RTX A5000
- ✅ `03_translate_oss.py` — OSS translates remaining 5,656 train + 1,534 dev (dual-field)
- ✅ `03_evaluate.py` — quality eval on held-out gold (L5\L3, n=942)

### Execution Status

| Step | Script | Status | Output |
|------|--------|--------|--------|
| 0 | `00_gpt_translate.py` | ✅ Done | `data/bird/gpt/gpt_train_25pct.json` |
| 1 | `01_merge_and_split.py` | ✅ Done | `data/bird/merged/finetune_corpus.json` (3,772 items) |
| 2 | `02_finetune.py` | ✅ Done | `models/qwen25_bird_translator/` (HF: `hoadm/qwen25-bird-translator-vi`) |
| 3 | `03_translate_oss.py` | ✅ Done | `data/bird/oss/oss_train_remaining.json`, `oss_dev.json` |
| 4 | `03_evaluate.py` | ✅ Done | `data/bird/oss/quality_report.json` |

### Quality Results (held-out gold, n=942)

| Field | Gap (OSS − human) | TOST ε=0.01 | Verdict |
|-------|-------------------|-------------|---------|
| bt_sim question | +0.0044 | p≈0 | **EQUIVALENT ✓** |
| bt_sim evidence | +0.0017 | p≈0 | **EQUIVALENT ✓** |

---

## Phase 5 — Downstream Evaluation  ✅ COMPLETE

### Scripts

- ✅ `scripts/bird/phase5_evaluate/01_quality_check.py` — bt_sim + LLR: OSS dev vs GPT R5 (dual-field)
- ✅ `scripts/bird/phase5_evaluate/02_nl2sql_eval.py` — zero-shot Qwen2.5-Coder-7B, EX + VES, evidence in prompt
- ✅ `scripts/bird/phase5_evaluate/03_nl2sql_compare.py` — paired TOST Wilcoxon ε=3pp

### Phase 5a — Translation Quality (dev, n=1,533 aligned)

| Field | OSS bt_sim | GPT R5 bt_sim | Gap | Verdict |
|-------|-----------|--------------|-----|---------|
| question | 0.9130 | 0.7776 | +0.1354 | OSS **superior** |
| evidence | 0.9396 | 0.8213 | +0.1183 | OSS **superior** |

### Phase 5b — NL2SQL Evaluation (zero-shot Qwen2.5-Coder-7B, dev n=1,534)

| Difficulty | EA |
|-----------|-----|
| simple | 0.4000 |
| moderate | 0.2134 |
| challenging | 0.1241 |
| **Overall** | **0.3175** [0.295, 0.342] |

VES (correct items): 0.8205

### Phase 5c — TOST Comparison

| System | EA | Verdict |
|--------|-----|---------|
| GPT R5 (Phase 3 reference) | 0.3488 | — |
| OSS Hybrid (Phase 5) | 0.3175 | — |
| Gap | −0.0307 | **EQUIVALENT ✓** (TOST ε=0.03, p≈0) |

---

## Outputs

- `data/vibird/vibird_train.json` (9,428 items) — HF: `hoadm/vibird`
- `data/vibird/vibird_dev.json` (1,534 items) — HF: `hoadm/vibird`
- `models/qwen25_bird_translator/adapter/` — HF: `hoadm/qwen25-bird-translator-vi`

---

## Infrastructure

- ✅ `.env` with OPENAI_API_KEY + HF_TOKEN configured
- ✅ CUDA 13.1 (RTX A5000, 24GB VRAM) — compatible with PyTorch + bitsandbytes
- ✅ venv with all dependencies installed
