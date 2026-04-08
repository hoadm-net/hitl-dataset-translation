# Pipeline: Phase-by-Phase Plan

## Architecture

```
Train set (100%)
├── Pool = L5 (25% = 2,165)  ← human-annotated              Phase 2
│   └── L1 (5%) ⊂ L2 (10%) ⊂ L3 (15%) ⊂ L4 (20%) ⊂ L5 (25%)
└── Remaining (75% = 6,494)  ← GPT translates ONCE at k*    Phase 4

Dev set (held-out, 1,034 items — Spider / 1,534 — BIRD)
└── GPT translates at each round k=0…5 using L_k as exemplars  Phase 3
                        │
                        ▼
          Back-translation similarity (bt_sim)       ← RQ1/RQ2 proxy
          R0/R0.5/R1–R5 Wilcoxon  /  saturation k*
                        │
                        ▼
          Downstream eval: EN model vs VI model @ k*            Phase 5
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
| Pool = L5 (25%) | 2,165 | 2,357 |
| L1 seed (5%) | 433 | 472 |
| L2 seed (10%) | 866 | 943 |
| L3 seed (15%) | 1,299 | 1,415 |
| L4 seed (20%) | 1,732 | 1,886 |
| Remaining (75%) | 6,494 | 7,071 |
| `sql_class` coverage @ L1 | **10/10** | **10/10** |
| DB coverage @ L1 | **146/146** | **69/69** |

### Key scripts

| Script | Purpose |
|---|---|
| `scripts/{spider,bird}/phase1_prepare/01_extract.py` | Raw JSON → unified format + `sql_class` |
| `scripts/{spider,bird}/phase1_prepare/02_sample_seeds.py` | Greedy + random partitioning |
| `scripts/utils/filter_level.py` | Slice any Lk from a translated L5 file |

---

## Phase 2 — Manual Annotation  ✅ COMPLETE (Spider) / ⏳ BIRD

**Goal:** Human translators produce `L5_vi.json` for both datasets.
All other seed levels (L1–L4) are derived automatically — no re-translation.
Phase 2 does **not** filter annotations — all items are included in `L5_vi.json`
regardless of score. The pipeline is analysis-only: quality metrics demonstrate
the translations are fit for research use.

### What to translate

| Dataset | File to give annotators | Fields to translate |
|---|---|---|
| Spider | `data/spider/extracted/seeds/L5_greedy.json` (2,165 rows) | `question` only |
| BIRD | `data/bird/extracted/seeds/L5_greedy.json` (2,357 rows) | `question` + `evidence` |

### Quality assurance pipeline

| Step | Script | Input → Output |
|---|---|---|
| 1 | `01_parse_label_studio.py` | Label Studio export → `raw_annotations.json` + `L5_vi.json` |
| 2 | `02_compute_embeddings.py` | (EN, VI) pairs → `e5_sim` + `bt_e5_sim` (with `--with-backtrans`) |
| 3 | `03_analyze_quality.py` | Scores → `quality_report.json` + `analysis_summary.txt` |

Two metrics:
- **`e5_sim`** — multilingual-e5-large cosine similarity EN↔VI (cross-lingual alignment)
- **`bt_e5_sim`** — VI→EN back-translation (opus-mt-vi-en), then e5 sim vs original EN (round-trip fidelity)

Quality verdict criteria (research-use approval):
- A: `e5_sim` mean ≥ 0.88
- B: `bt_e5_sim` mean ≥ 0.92
- C: no item below `e5_sim` 0.70 (no catastrophic translations)

### Spider Phase 2 results (✅ APPROVED)

| Metric | Mean | p50 | ≥ 0.90 | ≥ 0.85 | < 0.75 |
|---|---|---|---|---|---|
| `e5_sim` | 0.9002 | 0.9051 | 57.3% | 94.4% | 0% |
| `bt_e5_sim` | 0.9426 | 0.9490 | 84.8% | 97.0% | 0% |

VI/EN length ratio: mean 1.265 (97.6% of sentences in 0.8–2.0 range).
Quality consistent across all 10 sql_classes (e5: 0.890–0.911) and 4 hardness levels.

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

---

## Phase 3 — GPT Translation  ✅ COMPLETE (Spider) / ⏳ BIRD

**Goal:** GPT-5.4-nano translates the **dev set** at each round k = 0…5, using `L_k_vi.json` as few-shot context (BKD-Select, k=3 exemplars). Per-round dev translations serve as the primary evidence for RQ1 and RQ2 via back-translation similarity evaluation.

### Round breakdown

| Round | Seed (manual) | Few-shot source | Dev items translated |
|---|---|---|---|
| 0 (baseline) | 0% | none — zero-shot | 1,034 |
| **0.5 (control)** | 0% | **GPT-translated L1** (no human input) | 1,034 |
| 1 | L1 (5%) | L1_vi | 1,034 |
| 2 | L2 (10%) | L2_vi | 1,034 |
| 3 | L3 (15%) | L3_vi | 1,034 |
| 4 | L4 (20%) | L4_vi | 1,034 |
| 5 | L5 (25%) | L5_vi | 1,034 |

> **Round 0.5 — GPT Control Group:**
> L1 items (433) are zero-shot translated by GPT → used as BKD exemplars for dev set translation.
> This isolates whether improvement from R0→R1 comes from (a) human quality specifically, or (b) any few-shot examples regardless of source.
>
> Three-condition structure for RQ1:
> - R0: zero-shot → R0.5: GPT exemplars 5% → R1: Human exemplars 5%
> - Gap (R0 → R0.5): benefit of any few-shot context
> - Gap (R0.5 → R1): benefit of human quality specifically
>
> Output: `data/spider/gpt/dev_rounds/round_0_5/translations.json`
> GPT seed: `data/spider/gpt/round_0_5/gpt_L1_vi.json` (433 items, zero-shot)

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
data/{dataset}/gpt/dev_rounds/round_{k}/translations.json  # dev set translations (Phase 3 eval)
data/{dataset}/gpt/round_0_5/gpt_L1_vi.json               # control: L1 items translated zero-shot by GPT
data/{dataset}/gpt/dev_rounds/round_0_5/translations.json  # control group dev translation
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

> **Separation of concerns:** Dev translations are a clean held-out evaluation track,
> fully independent of the manual seed and the 75% remaining corpus.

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
                               # --control flag: zero-shot GPT translate L1 → use as exemplars (Round 0.5)
    05_backtranslation.py      # back-translate vi→en, compute bt_e5_sim per round
                               # --include-control: also process round_0_5
    06_prove_improvement.py    # ceiling-corrected Wilcoxon, saturation curve, per-class
                               # --include-control: R0 vs R0.5 vs R1 comparison
```

**Outputs:**
```
data/spider/gpt/dev_rounds/
    round_{k}/translations.json    # per-item: {id, question_vi, similarity_score, flagged}
    round_0_5/translations.json    # control group: GPT-exemplar few-shot at 5%

data/spider/gpt/round_0_5/
    gpt_L1_vi.json                 # zero-shot GPT translations of L1 items (control seed)

data/spider/gpt/analysis/
    backtrans_report.json          # per-round bt_e5_sim mean/std, trend Spearman
    backtrans_items.json           # per-item × per-round back-translation scores (incl. round_0_5)
    improvement_report.json        # Wilcoxon results, saturation curve params, per-class
    improvement_summary.txt        # human-readable summary of key findings
```

---

## Phase 4 — Fine-tune Open-Source Model  ⏳ TODO

**Goal:** After Phase 3 identifies k*, use the best exemplar set (L_k*_vi) as few-shot context to GPT-translate the Remaining 75%. Then fine-tune Qwen2.5-7B-Instruct + QLoRA on the resulting augmented training set.

### Step 1 — Translate Remaining 75% with GPT at k*

GPT-5.4-nano translates all 6,494 remaining items (Spider) using L_k*_vi as BKD exemplars.
This is a **single run** at the optimal round — no per-round variable volume.

```
Input : data/{dataset}/extracted/seeds/remaining.json   (75%)
Output: data/{dataset}/gpt/remaining_vi.json            (75%)
```

### Step 2 — Fine-tune OSS model

Training data = L5_vi (Pool 25%, human) ∪ GPT remaining (75%) = 100% of train.

```
Fine-tune input = L5_vi (2,165)  ∪  remaining_vi (6,494)  =  8,659 items
```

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
data/{dataset}/gpt/remaining_vi.json              # 75% remaining, GPT-translated at k*
data/{dataset}/oss/dev_vi_oss.json                # dev set, translated by fine-tuned OSS model
```

### Dev set translation — OSS model

After fine-tuning, the OSS model also translates the dev set once.
This provides a second Vietnamese dev reference to compare against GPT:

| Dev translation | Produced by | When |
|---|---|---|
| `dev_vi_round{k}.json` | GPT-5.4-nano with L_k exemplars | Phase 3, one per round |
| `dev_vi_oss.json` | Fine-tuned OSS model | Phase 4, once |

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

### Translation quality evaluation

Script: `scripts/{dataset}/phase4_finetune/03_evaluate.py`

Measures **multilingual-e5-large similarity score** for each `(EN, VI)` pair in `remaining_vi.json`.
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
