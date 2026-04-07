# Pipeline: Phase-by-Phase Plan

## Architecture

```
Train set (100%)
├── Pool (45%)
│   ├── L_k  = manual seed (L1–L5: 5%→25%)   Phase 2  ─┐  Phase 4 fine-tune data
│   └── GPT_k = Pool \ L_k  (GPT translates) Phase 3  ─┘  = 45% (constant)
└── Remaining (55%)  ←  fine-tuned OSS model translates          Phase 4

Dev set (held-out, 1,034 items — Spider / 1,534 — BIRD)
└── GPT translates at each round k=0…5                           Phase 3
                        │
                        ▼
          Back-translation similarity (bt_sim)       ← RQ1/RQ2 proxy
          R1–R5 > R0 (Wilcoxon)  /  saturation at k*
                        │
                        ▼
          Downstream eval: EN model vs VI model @ k              Phase 5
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

## Phase 3 — GPT Translation  ✅ COMPLETE (Spider) / ⏳ BIRD

**Goal:** Two parallel GPT translation tracks per round k = 0…5:
1. **Train pool track** — GPT-5.4-nano translates `Pool \ L_k` using `L_k_vi.json` as few-shot context → Phase 4 fine-tune data
2. **Dev set track** — GPT-5.4-nano translates the full dev set → back-translation evaluation for RQ1/RQ2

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
few_shot_k: 3               # k=3 balances prompt length and exemplar diversity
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
> multilingual-e5-large alone shows near-plateau on the pool; the dev-set
> back-translation track (see Translation Quality Evaluation below) is the
> primary metric for RQ1/RQ2.

### Outputs

```
data/{dataset}/gpt/round_{k}/translations.json             # pool translations (Phase 4 training data)
data/{dataset}/gpt/round_{k}/flagged.json                  # samples with similarity_score < 0.75
data/{dataset}/gpt/dev_rounds/round_{k}/translations.json  # dev set translations (Phase 3 eval)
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

### Few-shot selection strategy — BKD-Select

**BKD-Select (Balanced KNN + Diversity)** — for each target sample, selects k=3
exemplars that are both *relevant* to the target question and *diverse* among
themselves via MMR (Maximal Marginal Relevance):

#### Step 1 — Class-aware candidate filter
Keep only seed items with the same `sql_class` as the target. Fallback: if fewer
than k candidates share the class, expand to adjacent classes ordered by complexity
distance: `SET_OP > NESTED > GROUP_HAVING > GROUP_BY > JOIN_ORDER > JOIN >
ORDER_LIMIT > AGG_ONLY > SELECT_WHERE > SIMPLE`.

#### Step 2 — MMR selection

```
score(x) = α · sim(x, q)  −  β · max_{s ∈ S} sim(x, s)
           ↑ relevance        ↑ diversity from already-selected
```

Defaults: α=0.7, β=0.3. `sim` = cosine similarity on multilingual-e5-large
embeddings (prefix `query:`, L2-normalised). Greedy selection, k=3 iterations.

#### Step 3 — DB penalty
If a candidate shares `db_id` with any already-selected exemplar, subtract
λ=0.1 from its score. Prevents all exemplars clustering around one schema.

**Why BKD over pure max-min:** max-min maximises diversity but ignores relevance
to the target — can select structurally diverse but semantically distant questions.
MMR explicitly balances both objectives with a single tunable α.

Target embeddings (dev items) and seed embeddings (L_k_vi) are pre-computed and
cached in `seed_embeddings_e5.npz` / `dev_embeddings_e5.npz`.

### On similarity failure (locked)

multilingual-e5-large score < 0.75 → **flag for manual review** (do not drop, do not auto-retry).

**Threshold:** 0.75 — conservative boundary; avoids over-flagging short but
correct translations.

**No-retry:** retrying with different examples cannot fix a fundamentally ambiguous
question. Human inspection is the only reliable remedy.

Flagged samples are collected in `data/{dataset}/gpt/round_{k}/flagged.json`
for researcher inspection. No sample is dropped automatically.

### Dev set translation — all rounds (primary evaluation target)

GPT-5.4-nano translates the **dev set at every round k = 0…5**, using `L_k_vi` as
the exemplar pool (BKD-Select, k=3 exemplars). Per-round translations are directly
compared to measure the effect of increasing seed size on translation quality.

| Dataset | Dev size | Output per round |
|---|---|---|
| Spider | 1,034 items | `data/spider/gpt/dev_rounds/round_{k}/translations.json` |
| BIRD | 1,534 items | `data/bird/gpt/dev_rounds/round_{k}/translations.json` |

For BIRD, both `question` and `evidence` fields are translated.

> **Separation of concerns:** Pool translations from the original R0–R5 runs
> (`data/spider/gpt/round_{k}/`) are kept as-is and used as Phase 4 training data.
> Dev translations are a separate, clean evaluation track.

**Script:** `scripts/spider/phase3_gpt/02_translate_dev.py`

### Translation Quality Evaluation

**Primary research question:** Does increasing human seed size (0→5→…→25%) improve
GPT translation quality on the dev set, and at what k does it saturate (k*)?

**Evaluation target:** Dev set — held-out, independent of all pool/training splits.

#### Primary metric — Cross-lingual Semantic Similarity

Embed `question_en` and `question_vi` with `intfloat/multilingual-e5-large`
(prefix `query:` on both sides). Cosine similarity per item, mean per round.

```
sim_score(k) = mean cosine(embed(q_en), embed(q_vi_k))   over dev set
```

**Why primary:** No memorization bias. Sensitive to translation quality directly,
independent of any downstream model's knowledge.

#### Secondary metric — Back-translation Similarity

Back-translate `question_vi` (each round k) → English using `Helsinki-NLP/opus-mt-vi-en`
(MarianMT), then measure cosine similarity between the back-translated text and the
original English question using `intfloat/multilingual-e5-large`.

```
bt_sim(k) = mean cosine(embed(q_en), embed(backtrans(q_vi_k)))   over dev set
```

**Why this metric:** Independent of any downstream NL2SQL model, no memorization
bias. Directly tests whether the Vietnamese translation preserves the original
meaning through a language-neutral roundtrip.

Script: `scripts/spider/phase3_gpt/05_backtranslation.py`

#### Saturation analysis & k* determination

Fit saturation curve on sim_score:
```
S(k) = c + a · (1 − e^{−b·k}),   k ∈ {0, 5, 10, 15, 20, 25}%
```

**k* criterion:** smallest k where marginal gain `S(k+5) − S(k) < ε = 0.001`.
If no saturation is observed → conclude: *"even minimal human annotation (5%)
achieves near-optimal GPT translation quality"* (still a publishable finding).

#### Statistical tests

| Test | Purpose |
|---|---|
| Bootstrap 95% CI (N=1,000) | Confidence interval on bt_sim difference: R0 vs R1–R5 |
| Wilcoxon (ceiling-corrected) | Pairwise bt_sim: R0 vs R1–R5, excluding R0 ceiling items (bt_sim ≥ 0.99) |
| Saturation curve R² | Curve fit quality on bt_sim(k); low R² = no saturation trend |

Per-`sql_class` breakdown alongside aggregate results.

#### BIRD confirmation

After Spider analysis, run identical pipeline on BIRD dev (1,534 items) to confirm
that k* generalises across datasets. BIRD prompt additionally includes `evidence` field.

#### Implementation

**Scripts:**
```
scripts/spider/phase3_gpt/
    01_select_samples.py       # BKD exemplar selection (updated from max-min)
    02_translate_dev.py        # translate dev set at each round k using BKD
    05_backtranslation.py      # back-translate vi→en, compute bt_e5_sim per round
    06_prove_improvement.py    # ceiling-corrected Wilcoxon, saturation curve, per-class
```

**Outputs:**
```
data/spider/gpt/dev_rounds/
    round_{k}/translations.json    # per-item: {id, question_vi, similarity_score, flagged}

data/spider/gpt/analysis/
    backtrans_report.json          # per-round bt_e5_sim mean/std, trend Spearman
    backtrans_items.json           # per-item × per-round back-translation scores
    improvement_report.json        # Wilcoxon results, saturation curve params, per-class
    improvement_summary.txt        # human-readable summary of key findings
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
