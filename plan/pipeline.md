# Pipeline: Phase-by-Phase Plan

## Architecture

```
Train set (100%)
├── Pool (45%)
│   ├── L_k  = manual seed (5k%, nested L1 ⊂ … ⊂ L5)  ─┐  Fine-tune data
│   └── GPT_k = Pool \ L_k  (GPT-5.4-nano translates)    ─┘  = 45% (constant)
└── Remaining (55%)  ←  fine-tuned OSS model translates
                                │
                                ▼
                     Downstream eval (dev set)
                     EN model  vs  VI model @ each round k
                     EM + EX (Spider)  /  EX + VES (BIRD)
```

---

## Phase 1 — Data Preparation  ✅ COMPLETE

### Outputs (committed to main)

```
data/spider/extracted/
    train.json (8,659)    dev.json (1,034)
    seeds/  partition.json  pool_greedy.json
            L1_greedy.json … L5_greedy.json
            pool_random_{42,123,456}.json
            L1_random_*.json … L5_random_*.json
            remaining.json (4,762)

data/bird/extracted/
    train.json (9,428)    dev.json (1,534)
    seeds/  partition.json  pool_greedy.json
            L1_greedy.json … L5_greedy.json
            pool_random_{42,123,456}.json
            L1_random_*.json … L5_random_*.json
            remaining.json (5,185)
```

### Key numbers

| Partition | Spider | BIRD |
|---|---|---|
| Pool (45%) | 3,897 | 4,243 |
| L1 seed (5%) | 433 | 472 |
| L5 seed (25%) | 2,165 | 2,357 |
| Remaining (55%) | 4,762 | 5,185 |
| `sql_class` coverage @ L1 | **10/10** | **10/10** |
| DB coverage @ L1 | **146/146** | **69/69** |

### Key scripts

| Script | Purpose |
|---|---|
| `scripts/{spider,bird}/phase1_prepare/01_extract.py` | Raw JSON → unified format + `sql_class` |
| `scripts/{spider,bird}/phase1_prepare/02_sample_seeds.py` | Greedy + random partitioning |
| `scripts/utils/filter_level.py` | Slice any Lk from a translated L5 file |

---

## Phase 2 — Manual Annotation  ⏳ NEXT

**Goal:** Human translators produce `L5_vi.json` for both datasets.
All other seed levels (L1–L4) are derived automatically — no re-translation.

### What to translate

| Dataset | File to give annotators | Fields to translate |
|---|---|---|
| Spider | `data/spider/extracted/seeds/L5_greedy.json` (2,165 rows) | `question` only |
| BIRD | `data/bird/extracted/seeds/L5_greedy.json` (2,357 rows) | `question` + `evidence` |

### Expected deliverables

```
data/spider/manual/L5_vi.json
data/bird/manual/L5_vi.json
```

### Derive all seed levels after annotation (one command each)

```bash
python scripts/utils/filter_level.py --dataset spider \
    --input data/spider/manual/L5_vi.json \
    --all-levels --output-dir data/spider/manual/

python scripts/utils/filter_level.py --dataset bird \
    --input data/bird/manual/L5_vi.json \
    --all-levels --output-dir data/bird/manual/
```

Produces `L{1..5}_greedy_vi.json` for each dataset.

### Quality assurance pipeline (scripts are stubs → implement after annotations ready)

| Step | Script | Input → Output |
|---|---|---|
| 1 | `01_parse_label_studio.py` | Label Studio export → internal JSON |
| 2 | `02_compute_embeddings.py` | (EN, VI) pairs → multilingual-e5-large similarity scores |
| 3 | `03_analyze_quality.py` | Scores → quality report + flagged list |
| 4 | `04_filter.py` | Re-annotate flagged → final gold seed |

Acceptance threshold: similarity ≥ 0.85 (multilingual-e5-large).

> **Why 0.85 here vs 0.75 in Phase 3/4:** Human translators work on full-length
> questions and are instructed to produce natural, complete translations — a higher
> threshold is appropriate. The 0.75 threshold in Phases 3/4 is a conservative
> boundary that accommodates occasional short questions where automated models
> produce compressed but accurate translations.

---

## Phase 3 — GPT Translation  ⏳ TODO

**Goal:** GPT-5.4-nano translates `Pool \ L_k` for each round k = 0 … 5,
using `L_k_vi.json` as few-shot context.

### Round breakdown

| Round | Seed (manual) | GPT translates | Few-shot source |
|---|---|---|---|
| 0 (baseline) | 0% | Pool (45%) | none — zero-shot |
| 1 | L1 (5%) | Pool \ L1 (40%) | L1_vi |
| 2 | L2 (10%) | Pool \ L2 (35%) | L2_vi |
| 3 | L3 (15%) | Pool \ L3 (30%) | L3_vi |
| 4 | L4 (20%) | Pool \ L4 (25%) | L4_vi |
| 5 | L5 (25%) | Pool \ L5 (20%) | L5_vi |

### GPT config

```yaml
model: gpt-5.4-nano
reasoning: {effort: none}   # Responses API; deterministic, no chain-of-thought tokens
few_shot_k: 5
similarity_threshold: 0.75   # multilingual-e5-large; flag for manual review if below — no auto-retry
```

> **Round 0 — zero-shot definition:** "zero-shot" means the prompt contains
> **no translation examples**. The `{database}` schema and `{sql_query}` fields
> are always present in all rounds including Round 0.
>
> **Two prompt templates (locked):**
> - `system.txt` / `user.txt` — used for Rounds 1–5 (few-shot); includes
>   Rule 4 ("follow the style in the examples below") and `EXAMPLES:` block.
> - `system_zeroshot.txt` / `user_zeroshot.txt` — used for Round 0 (zero-shot);
>   omits Rule 4 and the examples header to avoid contradictory instructions.
>
> **Empirical finding (Spider, 1,732 samples):**
> The old single-template approach inflated Round 0 flagged rate to 32.4% because
> Rule 4 referenced non-existent examples. With the clean zero-shot template,
> flagged rate drops to 5.0% — nearly identical to Round 1 (4.3%).
> The similarity-flagged gap between rounds narrows considerably:
>
> | Round | Exemplars | Flagged (1,732 fixed) | Mean similarity |
> |-------|-----------|----------------------|----------------|
> | 0 (clean) | 0 | 5.0% | 0.8598 |
> | 1 | L1 5% | 4.3% | 0.8660 |
> | 2 | L2 10% | 3.6% | 0.8657 |
> | 3 | L3 15% | 4.0% | 0.8642 |
> | 4 | L4 20% | 3.1% | 0.8673 |
> | 5 | L5 25% | 3.8% | 0.8603 |
>
> Note: scores above reflect LaBSE (historical; Phase 3 Spider already executed).
> Subsequent phases use multilingual-e5-large.
>
> multilingual-e5-large alone shows near-plateau; execution-based evaluation (see Phase 3
> Translation Quality Evaluation below) is needed to capture meaningful quality
> differences between rounds.

### Outputs

```
data/{dataset}/gpt/round_{k}/translations.json   # all translated samples
data/{dataset}/gpt/round_{k}/flagged.json        # samples with similarity_score < 0.75
data/{dataset}/gpt/dev_vi_gpt.json               # dev set (Round 0 only, zero-shot)
```

### Prompt template (locked)

```
You are a professional translator specializing in technical text-to-SQL questions.

TASK: Translate the English question into natural Vietnamese.

RULES:
1. Preserve the exact meaning and intent of the question
2. Keep ALL technical terms in English (table names, column names, database names)
3. Use natural Vietnamese phrasing that sounds native
4. Follow the translation style shown in the examples below

EXAMPLES:

{examples}

NOW TRANSLATE:

Database: {database}
English: {english_question}
SQL: {sql_query}

Vietnamese translation (only the translation, no explanation):
```

For BIRD, each example and the target block also include an `Evidence` line between `SQL` and the translation.

### Few-shot selection strategy (locked)

**Intra-Class Diversity Selection** — for each target sample:
1. Filter L_k candidates to those sharing the **same `sql_class`** as the target
2. Among those candidates, greedily select `few_shot_k=5` examples that **maximize
   pairwise cosine distance** in multilingual-e5-large embedding space (i.e., pick the most
   semantically diverse questions, not the most similar ones)
3. Fallback: if fewer than 5 same-class candidates exist, fill remaining slots
   with cross-class candidates, stepping through the complexity ranking in order:
   `SET_OP > NESTED > GROUP_HAVING > GROUP_BY > JOIN_ORDER > JOIN > ORDER_LIMIT
   > AGG_ONLY > SELECT_WHERE > SIMPLE` — prefer classes closest in complexity
   to the target class

Rationale: same `sql_class` ensures structural consistency; diversity within that
class exposes GPT to varied phrasings and reduces prompt bias.

### On similarity failure (locked)

multilingual-e5-large score < 0.75 → **flag for manual review** (do not drop, do not auto-retry).

**Threshold:** 0.75 — conservative boundary; avoids over-flagging short but
correct translations.

**No-retry:** retrying with different examples cannot fix a fundamentally ambiguous
question. Human inspection is the only reliable remedy.

Flagged samples are collected in `data/{dataset}/gpt/round_{k}/flagged.json`
for researcher inspection. No sample is dropped automatically.

### Dev set translation — zero-shot GPT

At Round 0, GPT-5.4-nano also translates the **entire dev set in zero-shot mode**
(no translation examples). This produces a stable Vietnamese dev reference used
consistently across all downstream evaluation rounds:

| Dataset | Input | Output |
|---|---|---|
| Spider | `data/spider/extracted/dev.json` (1,034) | `data/spider/gpt/dev_vi_gpt.json` |
| BIRD | `data/bird/extracted/dev.json` (1,534) | `data/bird/gpt/dev_vi_gpt.json` |

For BIRD, both `question` and `evidence` fields are translated.
Produced **once** at Round 0 — not re-translated in later rounds.

### Translation Quality Evaluation

**Goal:** Provide preliminary evidence for RQ1 (zero-shot vs. few-shot HITL) and
RQ2 (minimum seed ratio) using Phase 3 translations, without requiring Phase 4
fine-tuning.

> **Two-stage evaluation strategy:**
> - Phase 3 evaluation (this section) — **proxy metrics** on GPT translations
> - Phase 5 evaluation — **gold standard** via fine-tuned Qwen2.5-Coder on the
>   downstream Text-to-SQL task

**Evaluation set (locked):** `Pool \ L5` — 1,732 items, identical across all
rounds. These items never appear as few-shot exemplars in any round.

#### Primary metric — Execution Consistency (EC)

For each item in the evaluation set:
1. Build prompt: `(question_vi, compact DDL schema)` — gold SQL **not** shown
2. Call GPT-5.4-nano → `sql_pred`
3. Execute `sql_pred` and `sql_gold` on local SQLite DB
4. EC = 1 if result sets match (set comparison, float tolerance 1e-3), else 0

EC per round = fraction of 1,732 items with matching results.

```yaml
model: gpt-5.4-nano
reasoning: {effort: none}   # deterministic; consistent with translation config
schema_format: compact DDL  # CREATE TABLE with column names and types only
```

> **Limitation:** GPT has likely memorized Spider (public benchmark), so absolute
> EC values may overestimate real-world performance. Relative differences between
> rounds remain informative. Phase 5 (fine-tuned Qwen2.5-Coder, transfer learning
> setting) provides the definitive answer.

#### Secondary metric — Cross-lingual semantic similarity

Embed `question_en` and `question_vi` with `intfloat/multilingual-e5-large`
(prefix `query:` on both). Cosine similarity = meaning preservation score.
Same model as Phase 3 translation flagging — provides direct comparability.

Server benchmark: loads in 17s, encodes 1,732 sentences in ~4 min (CPU-only).

#### Statistical tests

| Test | Purpose |
|---|---|
| McNemar | Pairwise EC comparison: each R0–R4 vs. Rk+1 on binary per-item outcomes |
| Bootstrap 95% CI (N=1,000) | Confidence interval on EC difference between rounds |
| Saturation curve | Fit `EC(k) = a·(1−e^{−b·k})` over k∈{0,5,10,15,20,25}% for RQ2 |

All tests run on the fixed 1,732-item set. Per-`sql_class` breakdown reported
alongside aggregate results.

#### Implementation

**Script:** `scripts/spider/phase3_gpt/03_evaluate.py`

**Outputs:**
```
data/spider/gpt/eval/
    ec_results.json          # per-item, per-round: {id, round, ec, sql_pred, similarity_e5}
    ec_summary.json          # per-round aggregate EC + per-sql_class breakdown
    statistical_tests.json   # McNemar p-values, bootstrap CIs, saturation curve params
```

---

## Phase 4 — Fine-tune Open-Source Model  ⏳ TODO

**Goal:** Qwen2.5-7B-Instruct + QLoRA, trained on 45% pool per round,
translates Remaining (55%).

### Training data per round

```
Fine-tune input = L_k_vi  ∪  GPT_k_vi  =  Pool (45%, constant size)
```

For **BIRD**, each training sample includes both translated `question` and `evidence`
fields. The OSS model is trained on `(EN question, EN evidence, SQL, schema) →
(VI question, VI evidence)` pairs, maintaining context consistency when the same
model is applied to the dev set.

### Model config

```yaml
base_model: Qwen2.5-7B-Instruct
method: QLoRA (4-bit, PEFT)
task: (EN question + SQL + schema) → VI question        # Spider
      (EN question + EN evidence + SQL + schema) → (VI question + VI evidence)  # BIRD
output_dir: models/qwen25_{dataset}_round{k}/
```

### Outputs

```
data/{dataset}/merged/remaining_round{k}_vi.json    (55%)
data/{dataset}/merged/train_vi_round{k}.json        (100% merged, for downstream eval)
data/{dataset}/oss/dev_vi_oss_round{k}.json         (dev set, translated by OSS model)
```

### Dev set translation — OSS model

At each round k, after fine-tuning, the OSS model also translates the dev set.
This provides a second Vietnamese dev reference reflecting OSS translation quality:

| Dev translation | Produced by | When |
|---|---|---|
| `dev_vi_gpt.json` | GPT-5.4-nano, zero-shot | Phase 3, Round 0 (once) |
| `dev_vi_oss_round{k}.json` | Fine-tuned OSS model | Phase 4, each round k |

Both versions are carried into Phase 5, allowing comparison of how dev translation
quality affects downstream Text-to-SQL accuracy.

> **BIRD:** OSS model receives both `question` and `evidence` as input (same as
> training), ensuring consistency between training context and dev evaluation.

### QLoRA config (locked — best practices, applied uniformly across all rounds)

```yaml
quantization: 4-bit (bitsandbytes NF4)
lora_r: 16
lora_alpha: 32          # = 2 × r (standard ratio)
lora_dropout: 0.05
target_modules:          # standard for Qwen2.5 architecture
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj
bias: none
task_type: CAUSAL_LM
```

Same config for every round and both datasets — ensures all experiments are
directly comparable (hyperparameter parity).

### Training prompt format (to be determined)

Will follow the format used in recent multilingual instruction-tuning literature
(e.g., same family as Qwen2.5 SFT recipes). Not a primary contribution of this
research — adopt an established format without modification.

### Compute setup (locked)

Local GPU only.

### Merge strategy (locked — no conflict possible)

L_k (manual seed) and GPT_k (`Pool \ L_k`) are **mutually disjoint by construction**
— partition.json guarantees no sample appears in both sets. No conflict resolution
logic is needed; the two sets can be concatenated directly.

### Translation quality evaluation

Script: `scripts/{dataset}/phase4_finetune/03_evaluate.py`

Measures **multilingual-e5-large similarity score** for each `(EN, VI)` pair in `remaining_round{k}_vi.json`.
Outputs: mean score, distribution histogram, list of flagged samples (< 0.75).
Purpose: confirm OSS translation quality before merging into the full train set
for Phase 5 downstream fine-tuning.

---

## Phase 5 — Downstream Text-to-SQL Evaluation  ⏳ TODO

**Goal:** Fine-tune Qwen2.5-Coder-7B-Instruct on translated train sets,
evaluate on dev, compare EN baseline vs VI at each round.

All experiment parameters are centrally configured in
`experiments/configs/ablation.yaml` (✅ locked). Orchestration:
`experiments/run_ablation.py`.

### Experimental matrix

For each `dataset × round k × strategy {greedy, random}`:
1. Fine-tune on `train_vi_round{k}.json`
2. Evaluate on both VI dev translations: `dev_vi_gpt.json` and `dev_vi_oss_round{k}.json`
3. Record metrics

> **Strategy scope:** `strategy {greedy, random}` applies only to **Rounds 1–5** (seed
> selection). Round 0 is zero-shot and strategy-agnostic — it appears **once** in the
> result table regardless of strategy.

> **Compute priority:** run greedy strategy first across all rounds for both datasets
> before starting random-strategy runs, ensuring primary results are available if
> GPU time is limited.

### Target result table

Primary table (VI downstream model evaluated on **`dev_vi_gpt.json`** — stable reference):

| Round k | Seed % | Spider EM | Spider EX | BIRD EX | BIRD VES |
|---|---|---|---|---|---|
| 0 (zero-shot) | 0% | | | | |
| 1 | 5% | | | | |
| 2 | 10% | | | | |
| 3 | 15% | | | | |
| 4 | 20% | | | | |
| 5 | 25% | | | | |
| **EN baseline** | — | | | | |

Secondary table (same model evaluated on **`dev_vi_oss_round{k}.json`**) — isolates
the effect of OSS dev translation quality on downstream accuracy. Reported as
supplementary analysis, not the primary comparison.

### Downstream fine-tuning hyperparameters (locked — best practices, uniform across all experiments)

```yaml
# Based on modern 2025–2026 SFT practices for 7B-class instruction models
lr: 2e-5
lr_scheduler: cosine
warmup_ratio: 0.03
epochs: 3
max_length: 2048
batch_size: 4                  # per GPU
gradient_accumulation_steps: 8  # effective batch = 32
optimizer: adamw_torch_fused
dtype: bf16
```

Same config for EN baseline and all VI rounds — hyperparameter parity is required
for a fair comparison between languages and rounds.

### Spider evaluation (locked)

Rewrite the official Spider evaluation script in Python from scratch, following
the original evaluation design exactly. Do **not** use the Java-dependent official
script. The Python rewrite will be part of `scripts/spider/phase5_evaluate/`.

Key behaviors to replicate:
- Structural exact match (EM): normalize both predicted and gold SQL (remove
  aliases, lowercase keywords, sort clauses) before comparing
- Execution accuracy (EX): execute both SQLs on the database and compare result sets
- Hardness breakdown: easy / medium / hard / extra hard (rule-based classifier
  already partially implemented in `sql_validator.py`)

> **Spider vs BIRD hardness handling:** Spider dev.json has **no hardness field** —
> hardness must be **computed on-the-fly** by the eval script from the SQL structure.
> BIRD dev.json has a **`difficulty` field** (simple / moderate / challenging) stored
> directly in the JSON — read it directly, do not recompute.

### BIRD VES evaluation (locked)

Copy the VES (Valid Efficiency Score) evaluation code from the official
[BIRD benchmark repository](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/bird)
into `scripts/bird/phase5_evaluate/`. Cite the original BIRD paper and repo fully.
Do not reimplement — use their exact logic to stay compatible with published numbers.

---

## Dependency Graph

```mermaid
flowchart LR
    P1["✅ Phase 1\nData Preparation\n(done)"]
    P2["⏳ Phase 2\nManual Annotation\nL5_vi.json"]
    FL["filter_level.py\nL1..L4 from L5\n(no re-translation)"]
    P3_0["⏳ Phase 3\nRound 0\nzero-shot GPT"]
    P3_k["⏳ Phase 3\nRounds 1–5\nfew-shot GPT"]
    P4["⏳ Phase 4\nFine-tune OSS model\n(QLoRA)"]
    P5["⏳ Phase 5\nDownstream Eval\nEM + EX / VES"]

    P1 --> P2
    P1 --> P3_0
    P2 --> FL
    FL --> P3_k
    P3_0 --> P4
    P3_k --> P4
    P4 --> P5
```
