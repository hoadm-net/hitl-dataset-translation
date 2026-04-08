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

### Dev-Set Translation (BKD-Select, 1,534 items × 7 rounds)
- ⏳ Round 0 (zero-shot): `data/bird/gpt/dev_rounds/round_0/translations.json`
- ⏳ Round 0.5 (GPT exemplar control): `data/bird/gpt/dev_rounds/round_0_5/translations.json`
- ⏳ Round 1–5: `data/bird/gpt/dev_rounds/round_{1-5}/translations.json`
  - Translate both `question` and `evidence` fields per round

### Scripts (mirror Spider)
- ⏳ `scripts/bird/phase3_gpt/02_translate_dev.py`
- ⏳ `scripts/bird/phase3_gpt/05_backtranslation.py` — bt_sim on `question` (primary), `evidence` (secondary)
- ⏳ `scripts/bird/phase3_gpt/06_prove_improvement.py` — Wilcoxon + saturation, confirm k* from Spider

---

## Phase 4 — Fine-tune OSS Model  ⏳

- ⏳ Translate Remaining 75% (7,071 items) with GPT at k* using L_k*_vi as BKD exemplars
  — Script: `scripts/bird/phase4_finetune/01_translate_remaining.py` (to implement)
  — Output: `data/bird/gpt/remaining_vi.json` (both `question_vi` + `evidence_vi`)
- ⏳ `scripts/bird/phase4_finetune/02_finetune.py`
  — QLoRA fine-tune on L5_vi + remaining_vi; model translates both fields
  — After fine-tune: translate dev → `data/bird/oss/dev_vi_oss.json`
- ⏳ `scripts/bird/phase4_finetune/03_evaluate.py`
  — multilingual-e5-large on `remaining_vi.json`; output mean score + flagged list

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
