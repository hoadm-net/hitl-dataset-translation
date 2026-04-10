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
- ✅ Pool = L5_greedy (25%) = 2,357 items; subsets `L1..L5_greedy.json`
- ✅ Remaining (75%) = 7,071 items → `remaining.json`
- ✅ Random baseline seeds: `L{1..5}_random_{42,123,456}.json`
- ✅ `filter_level.py`: derive any Lk from a translated L5 file

> Note: `pool_greedy.json` (45%) is an artifact of the old design and is archived.

---

## Phase 2 — Manual Annotation  ⏳

> Translate **both** `question` and `evidence` fields for every sample.

### Human annotation
- ⏳ Set up Label Studio project — BIRD L5 (`question` + `evidence` fields)
- ⏳ Collect translated file: `data/bird/manual/L5_vi.json`

### Quality pipeline
- ⏳ `scripts/bird/phase2_manual/01_parse_label_studio.py`
  — extract `question_vi_edit` and `evidence_vi_edit` from Label Studio export → `L5_vi.json`
- ⏳ `scripts/bird/phase2_manual/02_compute_embeddings.py --with-backtrans`
  — `e5_sim` + `bt_e5_sim` for both `question` and `evidence` (EN, VI) pairs
- ⏳ `scripts/bird/phase2_manual/03_analyze_quality.py`
  — distribution report per `sql_class` + hardness, length ratio, quality verdict

> No filtering. All annotations included. Mirror Spider Phase 2 design.

### Seed derivation
- ⏳ Run `filter_level.py --all-levels` → `data/bird/manual/L{1..5}_greedy_vi.json`
- ⏳ Verify nesting: L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5

---

## Phase 3 — GPT Translation  ⏳

### Dev-Set Translation (BKD-Select, 1,534 items × 7 rounds)
- ⏳ Round R1 (zero-shot): `data/bird/gpt/dev_rounds/round_1/translations.json`
- ⏳ Round R2 (GPT exemplar control): `data/bird/gpt/dev_rounds/round_2/translations.json`
  - GPT seed: `data/bird/gpt/round_2/gpt_L1_vi.json` (472 items, zero-shot)
- ⏳ Rounds R3–R7: `data/bird/gpt/dev_rounds/round_{3-7}/translations.json`
  - Translate both `question` and `evidence` fields per round

### Scripts (mirror Spider)
- ⏳ `scripts/bird/phase3_gpt/01_select_samples.py` — BKD exemplar selection
- ⏳ `scripts/bird/phase3_gpt/02_translate.py` — translate dev at each round R1–R7
- ⏳ back-translation, LLR, saturation scripts (to add, mirror Spider phase3_gpt/)

---

## Phase 4 — Fine-tune OSS Model  ⏳

- ⏳ GPT translates 25% of non-L5 train (7,071 items → sample 2,357) using L3_vi as BKD exemplars
  — Script: `scripts/bird/phase4_finetune/01_merge_and_split.py` (to implement; mirror Spider 01_gpt_translate.py)
  — Output: `data/bird/gpt/gpt_train_25pct.json` (both `question_vi` + `evidence_vi`)
- ⏳ Merge L3_vi (1,415) + gpt_train_25pct (2,357) → fine-tune corpus
  — Script: `scripts/bird/phase4_finetune/01_merge_and_split.py`
  — Output: `data/bird/merged/finetune_corpus.json`
- ⏳ Fine-tune Qwen2.5-7B-Instruct (LoRA r=16) on fine-tune corpus
  — Script: `scripts/bird/phase4_finetune/02_finetune.py`
  — Output: `models/qwen25_bird_translator/`
- ⏳ OSS translates remaining 60% train + full dev (both fields)
  — Script: translate step (to add; mirror Spider 03_translate_oss.py)
  — Outputs: `data/bird/oss/oss_train_remaining.json`, `oss_dev.json`
- ⏳ Validate OSS quality on held-out gold (L5\\ L3)
  — Script: `scripts/bird/phase4_finetune/03_evaluate.py`
  — Output: `data/bird/oss/quality_report.json`

---

## Phase 5 — Downstream Evaluation  ⏳

- ⏳ `scripts/bird/phase5_evaluate/` — scripts to implement (mirror Spider phase5_evaluate/)
  — 01_quality_check.py: bt_sim + LLR on OSS dev vs GPT R5
  — 02_nl2sql_eval.py: EA on OSS-translated dev (zero-shot Qwen2.5-Coder-7B-Instruct)
  — 03_nl2sql_compare.py: TOST hybrid EA vs GPT R5 EA

---

## Infrastructure

- ⏳ Set up `.env` with actual OpenAI API key
- ⏳ Test GPU environment: bitsandbytes + transformers loadable in venv
- ✅ Compute setup: local GPU (locked)
