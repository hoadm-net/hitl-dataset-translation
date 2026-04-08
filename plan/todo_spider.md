# TODO — Spider Dataset

Status: ✅ done  •  ⏳ not started  •  🔄 in progress  •  ❓ needs decision

> Spider is the **primary** dataset. Complete all phases here first, then
> replicate on BIRD (`plan/todo_bird.md`) to validate pipeline generalizability.

---

## Phase 1 — Data Preparation  ✅ COMPLETE

- ✅ Extraction with `sql_class` field → `data/spider/extracted/train.json`, `dev.json`
- ✅ 10-class SQL taxonomy in `sql_validator.py`
- ✅ Greedy + random sampler in `sampler.py`
- ✅ Pool = L5_greedy (25%) = 2,165 items; subsets `L1..L5_greedy.json`
- ✅ Remaining (75%) = 6,494 items → `remaining.json`
- ✅ Random baseline seeds: `L{1..5}_random_{42,123,456}.json`
- ✅ `filter_level.py`: derive any Lk from a translated L5 file

> Note: `pool_greedy.json` (45%, 3,897 items) is an artifact of the old design
> and is archived. The current Pool is `L5_greedy.json` (25%).

---

## Phase 2 — Manual Annotation  ✅ COMPLETE

### Human annotation
- ✅ Set up Label Studio project — Spider L5 (`question` field only)
- ✅ Collect translated file: `data/spider/manual/L5_vi.json`

### Quality pipeline
- ✅ `scripts/spider/phase2_manual/01_parse_label_studio.py`
  — extract `question_vi_edit` from Label Studio JSON export
- ✅ `scripts/spider/phase2_manual/02_compute_embeddings.py`
  — multilingual-e5-large similarity scores for all (EN, VI) pairs
- ✅ `scripts/spider/phase2_manual/03_analyze_quality.py`
  — score distribution report per `sql_class`, flags samples below threshold
- ✅ `scripts/spider/phase2_manual/04_filter.py`
  — export `L5_vi.json`; `--include-flagged` to include all samples

### Seed derivation
- ✅ Run `filter_level.py --all-levels` → `data/spider/manual/L{1..5}_greedy_vi.json`
- ✅ Nesting verified: L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5 ✅

### Artefacts
- `data/spider/manual/L5_vi.json` — full gold seed (all samples, option B)
- `data/spider/manual/L{1..5}_greedy_vi.json` — nested subsets
- `data/spider/manual/flagged_for_review.json` — samples below similarity threshold 0.85
- `data/spider/manual/quality_report.json` — score statistics per sql_class

---

## Phase 3 — GPT Translation  ✅ COMPLETE

### Dev-Set Translation (BKD-Select, 1,034 items × 7 rounds)
- ✅ Round 0 (zero-shot): `data/spider/gpt/dev_rounds/round_0/translations.json`
- ✅ Round 0.5 (GPT exemplar control): `data/spider/gpt/dev_rounds/round_0_5/translations.json`
  - GPT seed: `data/spider/gpt/round_0_5/gpt_L1_vi.json` (433 items, zero-shot)
- ✅ Round 1–5: `data/spider/gpt/dev_rounds/round_{1-5}/translations.json`

### Phase 3 Evaluation  ✅ COMPLETE
- ✅ `scripts/spider/phase3_gpt/05_backtranslation.py` — Helsinki-NLP/opus-mt-vi-en back-translation
  — Back-translate `question_vi` (R0–R5) → EN, measure multilingual-e5-large sim vs original EN
  — Key result: Spearman r=1.0 (p=0.0); bt_e5_sim: R0=0.9320 → R5=0.9418
  — Outputs: `data/spider/gpt/analysis/backtrans_report.json`, `backtrans_items.json`
- ✅ `scripts/spider/phase3_gpt/06_prove_improvement.py` — statistical proof for RQ1 + RQ2
  — RQ1: ceiling-corrected Wilcoxon (n=940) R0 vs R1–R5: all p=0.000 ✓
  — RQ2: saturation at R4 (seed=20%): 90% and 95% of total gain R0→R5 achieved
  — Per-class: SIMPLE (+0.022), SET_OP (+0.019), AGG_ONLY (+0.017) benefit most
  — Outputs: `data/spider/gpt/analysis/improvement_report.json`, `improvement_summary.txt`

---

## Phase 4 — Fine-tune OSS Model  ⏳

- ⏳ Translate Remaining 75% (6,494 items) with GPT at k* = R4 using L4_vi as BKD exemplars
  — Script: `scripts/spider/phase4_finetune/01_translate_remaining.py` (to implement)
  — Output: `data/spider/gpt/remaining_vi.json`
- ⏳ `scripts/spider/phase4_finetune/02_finetune.py`
  — QLoRA fine-tune Qwen2.5-7B-Instruct on L5_vi (2,165) + remaining_vi (6,494)
  — After fine-tune: translate dev → `data/spider/oss/dev_vi_oss.json`
- ⏳ `scripts/spider/phase4_finetune/03_evaluate.py`
  — multilingual-e5-large on `remaining_vi.json`; output mean score + flagged list

---

## Phase 5 — Downstream Evaluation  ⏳

### Implementation
- ⏳ `scripts/spider/phase5_evaluate/` — Python eval pipeline
  - Structural EM: normalize SQL (aliases, keywords, clause order)
  - Execution accuracy (EX): compare result sets on live DBs
  - Hardness breakdown: computed on-the-fly from SQL structure (no field in dev.json)
- ⏳ `experiments/run_ablation.py` — orchestrate ablation matrix (skeleton exists)

### Execution
- ⏳ EN baseline: fine-tune + eval on English dev
- ⏳ VI Rounds 0–5 (greedy): fine-tune + eval on `dev_vi_gpt.json`
- ⏳ VI Rounds 1–5 (random, 3 seeds): after greedy runs complete
- ⏳ Secondary eval on `dev_vi_oss_round{k}.json` (supplementary analysis)

---

## Infrastructure

- ⏳ Set up `.env` with actual OpenAI API key
- ⏳ Test GPU environment: bitsandbytes + transformers loadable in venv?
- ✅ Compute setup: local GPU (locked)
