# TODO — TAT-QA Dataset

Status: ✅ done  •  ⏳ not started  •  🔄 in progress  •  ❓ needs decision

> TAT-QA is the **cross-task generalization** validation dataset.
> Goal: verify HITL translation principles transfer from Text-to-SQL to
> table+text QA with arithmetic reasoning (finance domain).
>
> Core strategy (locked for now):
> - Keep translator pipeline architecture aligned with Spider/BIRD
> - Use Qwen2.5-7B-Instruct for translation stages
> - **Downstream QA backbone: `Qwen2.5-Math-7B-Instruct` (zero-shot, 4-bit NF4)**
>   - Rationale: TAT-QA requires arithmetic reasoning over financial tables — Math model outperforms Coder/Instruct
>   - Single backbone (not two) for clean apples-to-apples comparison across methods
> - **Question-only translation**: keep table headers/cells and paragraphs in English

---

## Phase 0 — Scope Lock  ⏳

- ⏳ Confirm task framing: TAT-QA as transfer validation (not replacing Spider/BIRD core)
- ⏳ Lock evaluation split policy (dev only vs train/dev/test)
- ⏳ Lock equivalence margins for downstream metrics (EM/F1/accuracy)
- ⏳ Define compute budget and stop criteria (time, GPU hours)

---

## Phase 1 — Data Preparation  ⏳

- ⏳ Build unified extracted format (question-level records):
  - `id`, `doc_uid`, `question_uid`, `question`, `answer`, `answer_type`, `answer_from`, `scale`
  - keep `table` and `paragraphs` as English context for annotation and downstream QA
  - Optional reasoning supervision fields if available
- ⏳ Define complexity tags (qa_class) for stratified sampling:
  - table lookup / text lookup / multi-hop / arithmetic / comparison
- ⏳ Implement greedy seed sampler by qa_class coverage
- ⏳ Produce seed subsets L1..L5 and remaining split

Planned artifacts:
- `data/tat_qa/extracted/train.json`, `dev.json` (and `test.json` if used)
- `data/tat_qa/extracted/seeds/L{1..5}_greedy.json`
- `data/tat_qa/extracted/seeds/remaining.json`

---

## Phase 2 — Manual Annotation  ✅

- ✅ Label setup for question-only translation:
  - translate `question` to `question_vi_edit`
  - keep `table` and `paragraphs` in English as context only
- ✅ Prepare Label Studio import package from L5 seed
  - script: `scripts/tat_qa/phase2_manual/00_prepare_label_studio_import.py`
- ✅ Collect L5 human translations (3,304 items — full L5 pool annotated)
  - export: `data/tat_qa/manual/project-22-at-2026-05-06-14-09-cef1c0b2.json`
- ✅ Parse Label Studio export into pipeline format
  - script: `scripts/tat_qa/phase2_manual/01_parse_label_studio.py`
  - output: `data/tat_qa/manual/raw_annotations.json`, `data/tat_qa/manual/L5_vi.json` (3,304 items)
- ✅ Run quality analysis:
  - script: `scripts/tat_qa/phase2_manual/02_compute_embeddings.py --with-backtrans`
  - output: `data/tat_qa/manual/annotations_with_scores.json`
  - e5_sim mean = 0.8730  |  bt_e5_sim mean = 0.9121
  - script: `scripts/tat_qa/phase2_manual/03_analyze_quality.py`
  - output: `data/tat_qa/manual/quality_report.json`, `data/tat_qa/manual/analysis_summary.txt`
  - **verdict: research_use_approved = true** (thresholds adapted for finance domain)
- ✅ Derive nested L1..L5 translated subsets
  - script: `scripts/utils/filter_level.py --dataset tat_qa --all-levels`
  - L1=661, L2=1322, L3=1983, L4=2643, L5=3304

Produced artifacts:
- `data/tat_qa/manual/label_studio_import_l5.json` ✅
- `data/tat_qa/manual/L5_vi.json` ✅ (3,304 items)
- `data/tat_qa/manual/L{1..5}_greedy_vi.json` ✅
- `data/tat_qa/manual/quality_report.json` ✅
- `data/tat_qa/manual/analysis_summary.txt` ✅

---

## Phase 3 — GPT Translation Rounds (R1-R7)  🔄

- ✅ R1 (zero-shot): `data/tat_qa/gpt/dev_rounds/round_1/translations.json` — 1,668/1,668
- ✅ R5 (L3 exemplars): `data/tat_qa/gpt/dev_rounds/round_5/translations.json` — 1,667/1,668 (1 empty parse)
- ⏳ R2–R4, R6–R7 not yet run (not required for current eval scope)
- ⏳ Translation quality analysis (bt_sim trend, LLR, saturation point)

---

## Phase 4 — Hybrid Corpus + OSS Translator Fine-tune  🔄

- ✅ Translate fixed GPT subset from non-L5 pool (25%): `data/tat_qa/gpt/gpt_train_25pct.json`
  - 3,298/3,304 have `question_vi` (6 empty — parse failure from GPT, < 0.2%, acceptable)
- ✅ Merge L3 human + GPT subset into fine-tune corpus: `data/tat_qa/merged/finetune_corpus.json`
  - 5,281 items (1,983 human-l3 + 3,298 gpt-25pct)
- ✅ Fine-tune OSS translator: Qwen2.5-7B-Instruct, QLoRA 4-bit NF4, r=16, 3 epochs
  - train_loss=0.2803 · eval_loss=0.2469 · token_accuracy≈95%
  - adapter: `models/qwen25_tatqa_translator/adapter/`
  - merged: `models/qwen25_tatqa_translator/merged/`
- ⚠️ OSS translate dev — parse issue:
  - 541/1,668 dev items have `question_vi` in `data/tat_qa/oss/oss_dev.json`
  - Root cause: `_parse_response()` in `03_translate_oss.py` requires "Question VI:" prefix,
    but finetuned model outputs the translation directly without that prefix most of the time
  - Fix needed: broaden `_parse_response()` fallback to accept raw first-line output when
    "Question VI:" prefix is absent; then re-run `03_translate_oss.py --force`
- ⏳ Evaluate OSS quality against held-out human gold
- ⏳ Translate remaining train set with OSS translator

Known artifacts:
- `data/tat_qa/gpt/gpt_train_25pct.json` ✅
- `data/tat_qa/merged/finetune_corpus.json` ✅
- `data/tat_qa/oss/oss_dev.json` ⚠️ only 541/1,668 valid (parser bug)

---

## Phase 5 — Downstream QA Validation  🔄

Backbone: **`Qwen2.5-Math-7B-Instruct`**, zero-shot, 4-bit NF4 — fixed across all translation conditions.

Four translation conditions evaluated (mirrors Table 1 in paper):

| Condition | Source file |
|---|---|
| MT | `data/tat_qa/baselines/madlad_dev.json` |
| Zero-shot | `data/tat_qa/gpt/dev_rounds/round_1/translations.json` |
| GPT (R5) | `data/tat_qa/gpt/dev_rounds/round_5/translations.json` |
| OSS Hybrid | `data/tat_qa/oss/oss_dev.json` |

- ✅ Build QA eval script: `scripts/tat_qa/phase5_evaluate/01_qa_eval.py`
  - Prompt: Vietnamese question + English table + English paragraphs
  - Metrics: F1, EM (exact match after numeric normalization), TOST ε=0.02
  - `--filter-by-oss` flag to restrict eval to 541 items with valid OSS question_vi
- ⚠️ Two bugs found and fixed in `01_qa_eval.py`:
  1. `padding_side='right'` (default) on decoder-only model → garbage generation (F1≈0)
     **Fix**: set `tokenizer.padding_side = "left"` before model load
  2. `max_length=1024` too short for table+paragraph context
     **Fix**: increase to `max_length=2048`
- 🔄 QA eval re-running on 541 OSS-valid items across all 4 conditions (after bug fixes)
- ⏳ Full 1,668-item eval pending (blocked on OSS parse fix above)
- ⏳ Run TOST equivalence tests: OSS Hybrid vs GPT R5

Planned artifacts:
- `data/tat_qa/phase5/results.json` (per-condition F1/EM + TOST)
- `data/tat_qa/phase5/qa_ckpts/*.json` (per-condition checkpoints)

---

## Infrastructure  ⏳

- ⏳ Confirm `.env` keys for translation and optional eval APIs
- ⏳ Verify GPU setup for LoRA + inference
- ⏳ Add run scripts and checkpoint/resume support

---

## Immediate next (temporary stop point)  ✅

- ✅ Create this planning file (`plan/todo_tat.md`)
- ⏳ Wait for scope lock from user before implementing scripts
