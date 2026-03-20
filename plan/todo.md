# TODO List

Status: ✅ done  •  ⏳ not started  •  ❓ needs decision before implementing

---

## Phase 1 — Data Preparation  ✅ COMPLETE

- ✅ Spider + BIRD extraction with `sql_class` field
- ✅ 10-class SQL taxonomy in `sql_validator.py`
- ✅ Greedy + random sampler in `sampler.py`
- ✅ Spider seeds: `partition.json`, `pool`, `L1..L5`, `remaining`
- ✅ BIRD seeds: `partition.json`, `pool`, `L1..L5`, `remaining`
- ✅ `filter_level.py`: derive any Lk from a translated L5 file
- ✅ `docs/phase1.md`: full documentation of Phase 1 design

---

## Phase 2 — Manual Annotation  ⏳

### Human annotation work
- ⏳ Write annotation guidelines for translators
- ⏳ Set up Label Studio project — Spider L5 (2,165 samples, `question` field)
- ⏳ Set up Label Studio project — BIRD L5 (2,357 samples, `question` + `evidence` fields)
- ⏳ Collect translated file: `data/spider/manual/L5_vi.json`
- ⏳ Collect translated file: `data/bird/manual/L5_vi.json`

### Quality scripts (implement after annotations are delivered)
- ⏳ `scripts/{spider,bird}/phase2_manual/01_parse_label_studio.py`
- ⏳ `scripts/{spider,bird}/phase2_manual/02_compute_embeddings.py`
- ⏳ `scripts/{spider,bird}/phase2_manual/03_analyze_quality.py`
- ⏳ `scripts/{spider,bird}/phase2_manual/04_filter.py`

### After annotation + QA complete
- ⏳ Run `filter_level.py --all-levels` for Spider → `data/spider/manual/L{1..5}_greedy_vi.json`
- ⏳ Run `filter_level.py --all-levels` for BIRD → `data/bird/manual/L{1..5}_greedy_vi.json`
- ⏳ Verify nesting: confirm L1 ⊂ L2 ⊂ ... ⊂ L5 in vi files (IDs only)

---

## Phase 3 — GPT Translation  ⏳

### Design decisions  ✅ RESOLVED
- ✅ Prompt template: fixed template with `{examples}`, `{database}`, `{english_question}`, `{sql_query}`
  (+ `{evidence}` block for BIRD). See `plan/pipeline.md` for full template.
- ✅ Few-shot selection: **Intra-Class Diversity Selection** — same `sql_class` first,
  then maximize LaBSE cosine distance among candidates to pick 5 diverse examples.
- ✅ On LaBSE failure: **flag for manual review, no auto-retry**
  (threshold 0.75, not 0.85 — LaBSE underscores short questions; flagged samples
  collected in `gpt/round_{k}/flagged.json` for researcher inspection)

### Implementation
- ⏳ `scripts/{spider,bird}/phase3_gpt/01_select_samples.py`
  — build GPT input per round: select `Pool \ L_k`, assemble few-shot from `L_k_vi`
- ⏳ `scripts/{spider,bird}/phase3_gpt/02_translate.py`
  — GPT calls with LaBSE validation + checkpointing (resume on interruption)

### Execution order
- ⏳ Round 0 (zero-shot): can run immediately after Phase 1 — no seed needed
  - Also translate dev set zero-shot → `data/{dataset}/gpt/dev_vi_gpt.json`
- ⏳ Rounds 1–5: after Phase 2 annotations are delivered

### Dev set translation (GPT, zero-shot)
- ⏳ Spider: `data/spider/gpt/dev_vi_gpt.json` (1,034 samples, `question` only)
- ⏳ BIRD: `data/bird/gpt/dev_vi_gpt.json` (1,534 samples, `question` + `evidence`)

Produced once at Round 0. Stable reference for all downstream evaluation rounds.

---

## Phase 4 — Fine-tune Open-Source Model  ⏳

### Design decisions  ✅ RESOLVED
- ✅ QLoRA config: `r=16, alpha=32, dropout=0.05`, target all projection + MLP modules.
  Same config every round → all experiments are directly comparable.
- ✅ Training prompt format: follow established multilingual SFT recipe (literature);
  not a primary contribution — research and adopt without modification. (Details TBD in Phase 4)
- ✅ BIRD training data: OSS model trained on `(question, evidence)` pairs — both fields
  translated — ensuring consistency when the same model translates the BIRD dev set.
- ✅ Compute setup: **local GPU**.
- ✅ Merge conflict: **no conflict possible** — L_k and GPT_k are disjoint by construction
  (partition.json guarantees this); simple concatenation is sufficient.

### Implementation
- ⏳ `scripts/{spider,bird}/phase4_finetune/01_merge_and_split.py`
- ⏳ `scripts/{spider,bird}/phase4_finetune/02_finetune.py`
  - after fine-tuning at each round k, also translate dev set
    → `data/{dataset}/oss/dev_vi_oss_round{k}.json`
- ⏳ `scripts/{spider,bird}/phase4_finetune/03_evaluate.py`
  - compute LaBSE score on all `(EN, VI)` pairs in `remaining_round{k}_vi.json`
  - output: mean score, distribution, flagged list (< 0.75)

---

## Phase 5 — Downstream Evaluation  ⏳

### Design decisions  ✅ RESOLVED
- ✅ Fine-tuning hyperparameters: `lr=2e-5, cosine scheduler, 3 epochs, max_len=2048,
  effective_batch=32`. Best practices from 2025–2026 SFT literature; identical across
  EN baseline and all VI rounds → full hyperparameter parity.
- ✅ Spider eval: **Python rewrite** of official evaluation logic (no Java dependency).
  Replicates EM (structural normalization) + EX (result set comparison) + hardness breakdown.
  Note: Spider hardness **computed on-the-fly** from SQL structure (no field in dev.json);
  BIRD `difficulty` field (simple / moderate / challenging) **read directly** from dev.json.
- ✅ BIRD VES: **copy official code** from BIRD repo into `scripts/bird/phase5_evaluate/`;
  cite original paper + repo. Do not reimplement from scratch.
- ✅ `experiments/configs/ablation.yaml` — centrally manages all Phase 5 hyperparameters (locked).
- ✅ Strategy `{greedy, random}` applies to **Rounds 1–5 only** — Round 0 is zero-shot and
  strategy-agnostic (appears once in the result table, not twice).
- ✅ Compute priority: run greedy strategy first across all rounds before random-strategy runs.

### Implementation
- ⏳ `scripts/spider/phase5_evaluate/` — full eval pipeline (EM + EX + hardness breakdown)
- ⏳ `scripts/bird/phase5_evaluate/` (EX + VES + difficulty breakdown)
- ⏳ `experiments/run_ablation.py` — orchestrate full ablation matrix (currently skeleton)

### Dev set evaluation
- ⏳ VI downstream models evaluated on **both** `dev_vi_gpt.json` and `dev_vi_oss_round{k}.json`
- ⏳ EN baseline evaluated on original English dev (no translation)

---

## Infrastructure  ⏳

- ⏳ Set up `.env` with actual OpenAI API key
- ⏳ Test GPU environment: bitsandbytes + transformers loadable in venv?
- ✅ Compute setup: local GPU (locked)
