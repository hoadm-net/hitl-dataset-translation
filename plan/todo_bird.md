# TODO — BIRD Dataset

Status: ✅ done  •  ⏳ not started  •  🔄 in progress  •  ❓ needs decision

> BIRD is the **validation** dataset. Run after Spider pipeline is complete
> to confirm the approach generalizes across datasets.
>
> Key BIRD differences vs Spider:
> - Annotators translate both `question` **and** `evidence` fields
> - Eval uses EX + VES (no EM); `difficulty` field read directly from dev.json
> - OSS model input/output includes `evidence` throughout all phases

---

## Phase 1 — Data Preparation  ✅ COMPLETE

- ✅ Extraction with `sql_class` field → `data/bird/extracted/train.json`, `dev.json`
- ✅ Seeds: `partition.json`, `pool_greedy.json`, `L1..L5_greedy.json`, `remaining.json`
- ✅ Random baseline seeds: `pool_random_{42,123,456}.json`, `L{1..5}_random_*.json`
- ✅ `filter_level.py`: derive any Lk from a translated L5 file

---

## Phase 2 — Manual Annotation  ⏳

> Translate **both** `question` and `evidence` fields for every sample.

### Human annotation
- ⏳ Set up Label Studio project — BIRD L5 (`question` + `evidence` fields)
- ⏳ Collect translated file: `data/bird/manual/L5_vi.json`

### Quality pipeline
- ⏳ `scripts/bird/phase2_manual/01_parse_label_studio.py`
  — extract `question_vi_edit` and `evidence_vi_edit` from Label Studio export
- ⏳ `scripts/bird/phase2_manual/02_compute_embeddings.py`
  — multilingual-e5-large similarity scores for both `question` and `evidence` (EN, VI) pairs
- ⏳ `scripts/bird/phase2_manual/03_analyze_quality.py`
  — distribution report per `sql_class`, flags samples below threshold
- ⏳ `scripts/bird/phase2_manual/04_filter.py`
  — export `L5_vi.json` with both `question_vi` and `evidence_vi` fields

### Seed derivation
- ⏳ Run `filter_level.py --all-levels` → `data/bird/manual/L{1..5}_greedy_vi.json`
- ⏳ Verify nesting: L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5

---

## Phase 3 — GPT Translation  ⏳

### Implementation
- ⏳ `scripts/bird/phase3_gpt/01_select_samples.py`
- ⏳ `scripts/bird/phase3_gpt/02_translate.py`
  — translate both `question` and `evidence`; multilingual-e5-large validation + checkpoint/resume

### Execution
- ⏳ Round 0 (zero-shot)
  - translate pool → `data/bird/gpt/round_0/translations.json`
  - translate dev → `data/bird/gpt/dev_vi_gpt.json` (`question` + `evidence`)
- ⏳ Rounds 1–5 — after Phase 2 complete

### Evaluation
- ⏳ `scripts/bird/phase3_gpt/05_backtranslation.py` — back-translate `question_vi` (R0–R5) → EN,
  measure multilingual-e5-large bt_sim vs original EN (mirrors Spider approach)
- ⏳ `scripts/bird/phase3_gpt/06_prove_improvement.py` — ceiling-corrected Wilcoxon + saturation curve
  — Confirms RQ1/RQ2 findings generalise from Spider to BIRD

---

## Phase 4 — Fine-tune OSS Model  ⏳

### Implementation
- ⏳ `scripts/bird/phase4_finetune/01_merge_and_split.py`
- ⏳ `scripts/bird/phase4_finetune/02_finetune.py`
  — model trained on `(EN question, EN evidence, SQL, schema) → (VI question, VI evidence)`
  — after each round translate dev → `data/bird/oss/dev_vi_oss_round{k}.json`
- ⏳ `scripts/bird/phase4_finetune/03_evaluate.py`
  — multilingual-e5-large on remaining `(EN, VI)` pairs; output mean score + flagged list

### Execution
- ⏳ Round 0 → Round 5 (greedy first, then random)

---

## Phase 5 — Downstream Evaluation  ⏳

### Implementation
- ⏳ `scripts/bird/phase5_evaluate/`
  — copy official VES code from BIRD repo; cite original paper + repo
  — EX + VES metrics; `difficulty` field read directly from dev.json
- ⏳ `experiments/run_ablation.py` — shared with Spider, orchestrates both datasets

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
