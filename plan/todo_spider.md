# TODO — Spider Dataset

Status: ✅ done  •  ⏳ not started  •  🔄 in progress  •  ❓ needs decision

> Spider is the **primary** dataset. Complete all phases here first, then
> replicate on BIRD (`plan/todo_bird.md`) to validate pipeline generalizability.

---

## Phase 1 — Data Preparation  ✅ COMPLETE

- ✅ Extraction with `sql_class` field → `data/spider/extracted/train.json`, `dev.json`
- ✅ 10-class SQL taxonomy in `sql_validator.py`
- ✅ Greedy + random sampler in `sampler.py`
- ✅ Seeds: `partition.json`, `pool_greedy.json`, `L1..L5_greedy.json`, `remaining.json`
- ✅ Random baseline seeds: `pool_random_{42,123,456}.json`, `L{1..5}_random_*.json`
- ✅ `filter_level.py`: derive any Lk from a translated L5 file
- ✅ `docs/phase1.md`: full documentation of Phase 1 design

---

## Phase 2 — Manual Annotation  ✅ COMPLETE

### Human annotation
- ✅ Set up Label Studio project — Spider L5 (`question` field only)
- ✅ Collect translated file: `data/spider/manual/L5_vi.json`

### Quality pipeline
- ✅ `scripts/spider/phase2_manual/01_parse_label_studio.py`
  — extract `question_vi_edit` from Label Studio JSON export
- ✅ `scripts/spider/phase2_manual/02_compute_embeddings.py`
  — LaBSE cosine similarity for all (EN, VI) pairs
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
- `data/spider/manual/flagged_for_review.json` — samples below LaBSE 0.85
- `data/spider/manual/quality_report.json` — score statistics per sql_class

---

## Phase 3 — GPT Translation  ⏳

### Implementation
- ⏳ `scripts/spider/phase3_gpt/01_select_samples.py`
  — for each round k: select `Pool \ L_k`, assemble few-shot from `L_k_vi`
- ⏳ `scripts/spider/phase3_gpt/02_translate.py`
  — GPT-5.4-nano calls with LaBSE validation + checkpoint/resume

### Execution
- ⏳ Round 0 (zero-shot) — run now, no seed needed
  - translate pool → `data/spider/gpt/round_0/translations.json`
  - translate dev → `data/spider/gpt/dev_vi_gpt.json` (stable reference, produced once)
- ⏳ Round 1 — after Phase 2 complete (✅ already done)
- ⏳ Round 2 — after Round 1 fine-tune and merge
- ⏳ Round 3 — after Round 2
- ⏳ Round 4 — after Round 3
- ⏳ Round 5 — after Round 4

---

## Phase 4 — Fine-tune OSS Model  ⏳

### Implementation
- ⏳ `scripts/spider/phase4_finetune/01_merge_and_split.py`
  — merge `L_k_vi` + `GPT_k_vi` → full pool (45%); split for training
- ⏳ `scripts/spider/phase4_finetune/02_finetune.py`
  — QLoRA fine-tune Qwen2.5-7B-Instruct; after each round translate dev
    → `data/spider/oss/dev_vi_oss_round{k}.json`
- ⏳ `scripts/spider/phase4_finetune/03_evaluate.py`
  — LaBSE on `remaining_round{k}_vi.json`; output mean score + flagged list

### Execution (greedy strategy first, then random)
- ⏳ Round 0 — fine-tune on GPT zero-shot pool; translate remaining
- ⏳ Round 1 → 5 — fine-tune per round after GPT translation done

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
