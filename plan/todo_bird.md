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

## Current checkpoint (Apr 21, 2026)

- ✅ **Phase 1 COMPLETE** — Extract + seed partition done
- ✅ **Phase 2 COMPLETE** — Human annotation finished, all 2,357 items translated
- ✅ Human annotation completed in Label Studio (project export processed)
- ✅ Parser bug fixed (empty evidence handling)
- ✅ Quality metrics computed (GPU-optimized)
- ✅ Research use approved (e5_sim: 0.9096, bt_e5_sim: 0.9292)
- ✅ Nested VI subsets L1-L5 derived
- ✅ Pushed to GitHub (commit 3cae2a4)
- ✅ **Phase 3 COMPLETE** — R1-R7 translation + EX/LLR/backtranslation analysis complete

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

- ✅ Input export ready:
  `data/bird/manual/project-11-at-2026-04-21-06-47-2a9b7cc5.json`
- ✅ Implemented `scripts/bird/phase2_manual/01_parse_label_studio.py`
- ✅ **Bug fixed:** Empty evidence handling (149 items with `evidence=""`)
- ✅ Generated outputs:
  - `data/bird/manual/raw_annotations.json` (2,357 items)
  - `data/bird/manual/L5_vi.json` (2,357 items)

### Step 2.2 — Compute translation quality scores ✅

- ✅ Implemented `scripts/bird/phase2_manual/02_compute_embeddings.py`
- ✅ GPU-optimized (FP16, batch 128) → 3-4x speedup
- ✅ Generated output:
  - `data/bird/manual/annotations_with_scores.json` (2,357 items)
- ✅ Metrics computed (dual-field):
  - `e5_sim_question`, `e5_sim_evidence`, `e5_sim` (combined)
  - `bt_e5_sim_question`, `bt_e5_sim_evidence`, `bt_e5_sim` (combined)
  - Back-translation texts for both fields

### Step 2.3 — Analyze quality report ✅

- ✅ Implemented `scripts/bird/phase2_manual/03_analyze_quality.py`
- ✅ Generated outputs:
  - `data/bird/manual/quality_report.json` (structured stats)
  - `data/bird/manual/analysis_summary.txt` (readable report)
- ✅ **Quality verdict:** RESEARCH USE APPROVED
  - e5_sim: 0.9096 (≥0.88 required) ✅
  - bt_e5_sim: 0.9292 (≥0.92 required) ✅
  - Minimum: 0.7939 (≥0.70 required) ✅

### Step 2.4 — Derive nested translated seeds ✅

- ✅ Ran `scripts/utils/filter_level.py --all-levels` on `L5_vi.json`
- ✅ Outputs:
  - `data/bird/manual/L{1..5}_greedy_vi.json`
- ✅ Nesting verified: L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5

**Phase 2 documentation:**
- ✅ `scripts/bird/phase2_manual/README.md`
- ✅ `data/bird/manual/PHASE2_COMPLETE.md`
- ✅ Updated `docs/bird.md`

---

## Phase 3 — GPT Translation (BIRD dev)  ✅ COMPLETE

**Status:** Scripts implemented and fully executed on dev (R1-R7)

### Implemented Scripts

- ✅ `01_translate_dev.py` — Main translation with evidence-aware BKD (question + evidence)
- ✅ `02_evaluate.py` — EX evaluation with Qwen2.5-Coder-7B-Instruct
- ✅ `03_backtranslation.py` — Dual-field back-translation fidelity (bt_e5_sim)
- ✅ `04_lexical_localization.py` — Dual-field LLR (naturalness metric)
- ✅ `05_prove_improvement.py` — Hypothesis testing + saturation analysis
- ✅ `prompts/` — Dual-field prompt templates (system, user, example blocks)

### Evidence-Aware Strategy

- ✅ Combined embeddings: (question + evidence) concatenation for BKD-Select
- ✅ Dual-field prompts: Show (question_vi, evidence_vi) pairs for consistency
- ✅ Quality filtering: Use Phase 2's e5_sim (combined score) ≥ 0.85
- ✅ Empty evidence handling: 149 items (6.3%) handled gracefully
- ✅ Documentation: `docs/bird_phase3_evidence_strategy.md`

### Execution Outcomes (Final)

- ✅ Smoke test completed (R1, n=10)
- ✅ Full rounds completed: R1-R7 (1,534 / 1,534 each)
- ✅ Outputs generated:
  - `data/bird/gpt/dev_rounds/round_{1..7}/translations.json`
  - `data/bird/gpt/eval/ea_items_en.json`, `ea_items_r1..r7.json`, `ea_summary.json`
  - `data/bird/gpt/analysis/backtrans_report.json`, `llr_report.json`, `hypothesis_report.json`

### Phase 3 Final Metrics (Dev)

- ✅ bt_e5_sim (combined):
  - R1: 0.9082
  - R3: 0.9271
  - R4: 0.9279 (best)
  - R5: 0.9248
  - R6: 0.9233
  - R7: 0.9247
- ✅ LLR (combined):
  - R1: 0.8077
  - R3: 0.8255 (best)
  - R4: 0.8252
  - R5: 0.8140
  - R6: 0.8142
  - R7: 0.8081
- ✅ EA:
  - EN baseline: 0.3683
  - R1: 0.3546
  - R2: 0.3579 (best VI round)
  - R3: 0.3462
  - R4: 0.3540
  - R5: 0.3488
  - R6: 0.3351
  - R7: 0.3501

### Benchmark policy note

- ✅ BIRD test set is not publicly released for local scoring.
- ✅ Phase 3 conclusions are based on public dev split only.

---

## Phase 4 — Hybrid Corpus + OSS Fine-tune  🔄 IN PROGRESS (blocked by GPU driver)

**Status checkpoint (2026-04-22):**
- ✅ Steps 0–1 executed on current server
- 🚧 Steps 2–4 blocked — PyTorch/CUDA mismatch, needs migration to compatible GPU server

### Implemented Scripts

- ✅ `scripts/bird/phase4_finetune/00_gpt_translate.py` — GPT translates 25% of non-L5 train (dual-field: question + evidence); BKD-Select with L3_greedy_vi exemplars; checkpoint + parallel API calls
- ✅ `scripts/bird/phase4_finetune/01_merge_and_split.py` — merge L3_greedy_vi (human) + GPT 25% → finetune corpus; human gold priority on ID conflicts
- ✅ `scripts/bird/phase4_finetune/02_finetune.py` — QLoRA fine-tune Qwen2.5-7B-Instruct for dual-field translation; output format: "Question VI: ...\nEvidence VI: ..."
- ✅ `scripts/bird/phase4_finetune/03_translate_oss.py` — OSS translate remaining train + dev (dual-field); checkpoint support
- ✅ `scripts/bird/phase4_finetune/03_evaluate.py` — quality eval on held-out gold (L5\L3); bt_sim (question + evidence) + LLR + TOST ε=0.01

### Key BIRD-specific Adaptations vs Spider

- Dual-field output: both `question_vi` and `evidence_vi` throughout the pipeline
- Combined (question + evidence) embeddings for BKD-Select
- Reuses Phase 3 BIRD prompts (`scripts/bird/phase3_gpt/prompts/`)
- Empty evidence handling: 149 items (6.3%) → "(no evidence)" placeholder
- Evaluation covers both fields (bt_sim_question primary, bt_sim_evidence supplementary)

### Execution Status

| Step | Script | Status | Output |
|------|--------|--------|--------|
| 0 | `00_gpt_translate.py` | ✅ Done | `data/bird/gpt/gpt_train_25pct.json` |
| 1 | `01_merge_and_split.py` | ✅ Done | `data/bird/merged/finetune_corpus.json` (3,772 items) |
| 2 | `02_finetune.py` | 🚧 Blocked | — needs GPU migration |
| 3 | `03_translate_oss.py` | ⏳ Pending | — |
| 4 | `03_evaluate.py` | ⏳ Pending | — |

### GPU Blocker — Migration Required

**Issue:** Server has RTX A4000 (16GB VRAM, suitable hardware) but PyTorch 2.11.0+cu130
requires CUDA driver ≥ 570, while installed driver is 565.77 (supports up to CUDA 12.7).

**On new server, resume from step 2:**

```bash
git clone https://github.com/hoadm-net/hitl-dataset-translation.git
cd hitl-dataset-translation
pip install -r requirements.txt  # ensure PyTorch matches CUDA driver

python scripts/bird/phase4_finetune/02_finetune.py    # ~1-2h on GPU
python scripts/bird/phase4_finetune/03_translate_oss.py  # ~1h on GPU
python scripts/bird/phase4_finetune/03_evaluate.py    # ~10min
```

**Server requirements:** GPU ≥ 16GB VRAM, CUDA driver compatible with PyTorch (≥ CUDA 12.1).

### Pending Outputs

- ⏳ `models/qwen25_bird_translator/` (after 02_finetune.py)
- ⏳ `data/bird/oss/oss_train_remaining.json`, `oss_dev.json` (after 03_translate_oss.py)
- ⏳ `data/bird/oss/quality_report.json` (after 03_evaluate.py)

---

## Phase 5 — Downstream Evaluation  🚧 BLOCKED BY MISSING CODE

- 🚧 `scripts/bird/phase5_evaluate/` currently only has placeholder README
- ⏳ To implement:
  - `01_quality_check.py` (bt_sim + lexical localization)
  - `02_nl2sql_eval.py` (EX primary, VES supplementary)
  - `03_nl2sql_compare.py` (TOST hybrid vs GPT R5)

---

## Immediate next actions (Phase 3 implementation)

**Goal:** Implement BIRD Phase 3 — GPT translation of dev set using evidence-aware BKD-Select

### Step 1: Review Spider Phase 3 architecture
- [x] Understand BKD-Select algorithm (MMR + quality filtering)
- [x] Review prompt engineering (system + user templates)
- [ ] Analyze evidence field strategic integration points

### Step 2: Design BIRD-specific adaptations
- [ ] **Evidence-aware similarity:** Compute embeddings over (question + evidence) concatenation
- [ ] **Dual-field prompts:** Show paired (question_vi, evidence_vi) in few-shot examples
- [ ] **Empty evidence handling:** Special templates for items with `evidence=""`
- [ ] **Terminological consistency:** Ensure technical terms align across question/evidence

### Step 3: Implement core scripts
- [ ] `01_translate_dev.py` — Main translation loop with BKD-Select
- [ ] `prompts/` — System prompt + user templates (zero-shot + few-shot)
- [ ] `02_evaluate.py` — EX metric computation using BIRD databases
- [ ] `03_backtranslation.py` — Dual-field back-translation analysis
- [ ] `04_lexical_localization.py` — LLR for question + evidence
- [ ] `05_prove_improvement.py` — Saturation analysis, find k*

### Step 4: Verification
- [ ] Test run R1 (zero-shot) on sample
- [ ] Test run R3 (L1 seed) on sample
- [ ] Verify dual-field output format matches expectations
- [ ] Check evidence field in prompts maintains consistency

**Priority:** Complete Step 1-2 analysis before coding to ensure evidence field is leveraged strategically, not just cosmetically added.

---

## Infrastructure

- ⏳ Confirm `.env` with OpenAI API key for BIRD runs
- ⏳ Verify CUDA + bitsandbytes + transformers in current venv
- ✅ Compute target remains local GPU
