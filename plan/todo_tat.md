# TODO — TAT-QA Dataset

Status: ✅ done  •  ⏳ not started  •  🔄 in progress  •  ❓ needs decision

> TAT-QA is the **cross-task generalization** validation dataset.
> Goal: verify HITL translation principles transfer from Text-to-SQL to
> table+text QA with arithmetic reasoning (finance domain).
>
> Core strategy (locked for now):
> - Keep translator pipeline architecture aligned with Spider/BIRD
> - Use Qwen2.5-7B-Instruct for translation stages
> - Compare two downstream QA backbones: Qwen2.5-7B-Instruct vs Qwen2.5-Math-7B-Instruct

---

## Phase 0 — Scope Lock  ⏳

- ⏳ Confirm task framing: TAT-QA as transfer validation (not replacing Spider/BIRD core)
- ⏳ Lock evaluation split policy (dev only vs train/dev/test)
- ⏳ Lock equivalence margins for downstream metrics (EM/F1/accuracy)
- ⏳ Define compute budget and stop criteria (time, GPU hours)

---

## Phase 1 — Data Preparation  ⏳

- ⏳ Build unified extracted format:
  - `id`, `table`, `paragraphs/text`, `question_en`, `answer`, `answer_type`
  - Optional reasoning supervision fields if available
- ⏳ Define complexity tags (qa_class) for stratified sampling:
  - table lookup / text lookup / multi-hop / arithmetic / comparison
- ⏳ Implement greedy seed sampler by qa_class coverage
- ⏳ Produce seed subsets L1..L5 and remaining split

Planned artifacts:
- `data/tatqa/extracted/train.json`, `dev.json` (and `test.json` if used)
- `data/tatqa/seeds/L{1..5}_greedy.json`
- `data/tatqa/seeds/remaining.json`

---

## Phase 2 — Manual Annotation  ⏳

- ⏳ Label setup for bilingual translation:
  - question (required)
  - supporting text chunks (if translated)
  - table headers/cells policy (translate or preserve)
- ⏳ Collect L5 human translations
- ⏳ Run quality analysis:
  - e5_sim / bt_sim
  - lexical naturalization metric adapted for finance/math terms
  - length and consistency diagnostics
- ⏳ Derive nested L1..L5 translated subsets

Planned artifacts:
- `data/tatqa/manual/L5_vi.json`
- `data/tatqa/manual/L{1..5}_greedy_vi.json`
- `data/tatqa/manual/quality_report.json`

---

## Phase 3 — GPT Translation Rounds (R1-R7)  ⏳

- ⏳ Implement control design aligned with Spider:
  - R1: zero-shot
  - R2: GPT-seed control
  - R3-R7: increasing human seeds
- ⏳ Translate dev set across all rounds
- ⏳ Evaluate translation quality:
  - bt_sim trend
  - lexical naturalization trend
  - control decomposition R1/R2/R3
- ⏳ Find saturation point k* and operating point

Planned artifacts:
- `data/tatqa/gpt/dev_rounds/round_{1..7}/translations.json`
- `data/tatqa/gpt/analysis/backtrans_report.json`
- `data/tatqa/gpt/analysis/llr_report.json`
- `data/tatqa/gpt/analysis/saturation_report.json`

---

## Phase 4 — Hybrid Corpus + OSS Translator Fine-tune  ⏳

- ⏳ Translate fixed GPT subset from non-L5 pool (target: 25%)
- ⏳ Merge L3 human + GPT subset into fine-tune corpus
- ⏳ Fine-tune OSS translator (Qwen2.5-7B-Instruct + LoRA)
- ⏳ Translate remaining train + dev with OSS translator
- ⏳ Evaluate against held-out human gold

Planned artifacts:
- `data/tatqa/gpt/gpt_train_25pct.json`
- `data/tatqa/merged/finetune_corpus.json`
- `data/tatqa/oss/oss_train_remaining.json`
- `data/tatqa/oss/oss_dev.json`
- `data/tatqa/oss/quality_report.json`

---

## Phase 5 — Downstream QA Validation  ⏳

- ⏳ Evaluate QA on translated dev using two backbones:
  - Qwen2.5-7B-Instruct
  - Qwen2.5-Math-7B-Instruct
- ⏳ Compare hybrid vs full-GPT translated dev
- ⏳ Run equivalence tests on downstream metrics
- ⏳ Report per-type performance (arithmetic vs non-arithmetic)

Planned metrics (to lock in Phase 0):
- EM / F1 / numeric accuracy (dataset-appropriate)
- Equivalence tests with pre-specified epsilon

Planned artifacts:
- `data/tatqa/phase5/qa_eval_instruct.json`
- `data/tatqa/phase5/qa_eval_math.json`
- `data/tatqa/phase5/qa_compare.json`

---

## Infrastructure  ⏳

- ⏳ Confirm `.env` keys for translation and optional eval APIs
- ⏳ Verify GPU setup for LoRA + inference
- ⏳ Add run scripts and checkpoint/resume support

---

## Immediate next (temporary stop point)  ✅

- ✅ Create this planning file (`plan/todo_tat.md`)
- ⏳ Wait for scope lock from user before implementing scripts
