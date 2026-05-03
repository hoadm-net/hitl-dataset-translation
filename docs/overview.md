# Research Overview

## What We Are Building

A **Human-in-the-Loop (HITL) pipeline** for translating English Text-to-SQL
benchmarks into Vietnamese (extensible to other low-resource languages).

Target datasets: **Spider** (EMNLP 2018) and **BIRD** (NeurIPS 2023).

---

## Why This Matters

Large-scale Text-to-SQL datasets exist only in English, blocking research in
low-resource settings. Two naïve approaches both fail:

| Approach | Problem |
|---|---|
| Fully manual | Prohibitively expensive (Spider: 8,659 samples) |
| Fully automated (LLM zero-shot) | No quality control; errors propagate into training |

Our approach: use a **small human-annotated seed** as few-shot context to guide
LLM translation, then fine-tune an open-source model to reduce API dependency.

---

## Three Research Questions

| # | Question | Answered by |
|---|---|---|
| RQ1 | Does HITL seed translation outperform zero-shot LLM? | Phase 3: bt_sim + LLR pairwise comparison R1 vs R2 vs R3–R7 (Wilcoxon); EN retention rate as EC-bias indicator |
| RQ2 | What is the **minimum seed ratio** to bootstrap quality? | Phase 3: bt_sim saturation curve across k=0–25%; k* = saturation point |
| RQ3 | Can a hybrid pipeline (15% human + 25% GPT + 60% OSS) match full-GPT quality at lower cost? | Phase 4: bt_sim + LLR (OSS vs human held-out gold, TOST); Phase 5: bt_sim + LLR + EA zero-shot (OSS hybrid vs GPT R5, TOST) |

---

## Evaluation Metrics

### bt_sim — Back-Translation Semantic Similarity

A translation hypothesis $h$ is back-translated from Vietnamese → English using `Helsinki-NLP/opus-mt-vi-en`, producing $h'$. Similarity is measured against the original English question $q$ using `intfloat/multilingual-e5-large`:

$$\text{bt\_sim}(h, q) = \cos\!\left(\text{E5}(h'),\; \text{E5}(q)\right)$$

- **Range:** [0, 1]. Higher = more semantically faithful.
- **Interpretation:** A model-agnostic proxy for meaning preservation. Does not require reference translations.
- **Ceiling effect:** ~91% of Spider dev items reach bt_sim ≥ 0.95 at R1 (zero-shot). Ceiling-corrected Wilcoxon is used to isolate genuine gains on the remaining 9% of items.

---

### LLR — Lexical Localization Rate

LLR measures how naturally a translation renders common database-domain English nouns into Vietnamese. It captures a failure mode specific to LLM translation of technical benchmarks: **code-switching**, where the model keeps English terms (e.g. "salary", "student") instead of translating them.

**Formula:**

$$\text{LLR} = 1 - \frac{\text{retained\_en\_terms}}{\text{total\_localizable\_terms}}$$

where `total_localizable_terms` is the count of terms from a fixed vocabulary of 42 common domain nouns appearing in the English question, and `retained_en_terms` is the count of those same terms that still appear verbatim (case-insensitive) in the Vietnamese translation.

- **LLR = 1.0:** all localizable terms were translated into Vietnamese.
- **LLR = 0.0:** all localizable terms were kept as English.
- **Computed on:** items that contain at least one localizable term (`n_valid`). Items with no localizable terms are excluded.

**Localizable vocabulary (42 terms):**

> `address`, `age`, `area`, `birth`, `budget`, `cities`, `city`, `countries`, `country`, `date`, `dates`, `department`, `description`, `email`, `first`, `gender`, `height`, `language`, `languages`, `last`, `name`, `names`, `phone`, `population`, `position`, `price`, `rank`, `salary`, `score`, `scores`, `sex`, `singer`, `singers`, `state`, `student`, `students`, `teacher`, `teachers`, `title`, `weight`, `year`, `years`

**Rationale for this vocabulary:** These terms are (a) common in both Spider and BIRD schemas, (b) have established, unambiguous Vietnamese equivalents (`salary` → `lương`, `student` → `học sinh`, `city` → `thành phố`), and (c) are frequently code-switched by LLMs that learned from English-heavy corpora.

**Hedging rate** (complementary signal): the fraction of items containing the pattern `EnglishWord (Vietnamese explanation)` — a GPT hallucination artifact where the model keeps the English term and adds a parenthetical gloss instead of fully localizing it. Lower is better.

**Why LLR is the key differentiator in this study:**

| Condition | LLR (Spider) | Interpretation |
|---|---|---|
| MADLAD (MT baseline) | 0.987 | Machine translation fully localizes domain vocabulary |
| GPT R1 (zero-shot) | 0.872 | LLM retains ~13% of domain terms in English |
| GPT R2 (GPT exemplars) | 0.694 | GPT exemplars use EN field names → LLM copies style → **degrades** |
| GPT R5 (15% human) | 0.925 | Human exemplars propagate Vietnamese terminology |
| OSS Hybrid | 0.974 | Fine-tuned on human pairs → near-MT naturalness |

The R2 anomaly (LLR drops below R1 when GPT exemplars are used) is the strongest evidence that human annotation quality — not just few-shot format — drives localization. This finding directly motivates the HITL seed collection in Phase 2.

---

## Core Design Decisions (Locked)

### D1 — Pool = L5 (25%), human-annotated
Annotators translate exactly the 25% greedy seed (L5). Subsets L1–L4 are derived by ID filter.
GPT does **not** translate any pool items in Phase 3 — its only role is translating the dev set at each round k to measure quality. This eliminates the confound where GPT translating fewer items per round would artificially reduce error rates.

### D2 — Single stratum: `sql_class` (10 classes)
Original plan used `(db_id, hardness, sql_pattern)` triples — infeasible because
BIRD has 720 pattern combinations but L1 only has ~472 samples (65% coverage).

`sql_class` alone: 10 structural classes, fully covered even at L1 (verified).

| Class | Description |
|---|---|
| `SET_OP` | UNION / INTERSECT / EXCEPT |
| `NESTED` | Subquery inside SELECT |
| `GROUP_HAVING` | GROUP BY + HAVING |
| `GROUP_BY` | GROUP BY without HAVING |
| `JOIN_ORDER` | JOIN + ORDER BY or LIMIT |
| `JOIN` | JOIN only |
| `ORDER_LIMIT` | ORDER BY / LIMIT, no JOIN |
| `AGG_ONLY` | Aggregates (COUNT, SUM …), no JOIN |
| `SELECT_WHERE` | SELECT + WHERE, no join/agg |
| `SIMPLE` | Bare SELECT |

### D3 — Translate L5 once, derive L1–L4 by ID filter
L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5 (verified). Annotators translate `L5_greedy.json` once.
`scripts/utils/filter_level.py --all-levels` slices Lk subsets automatically.

### D4 — Greedy primary, Random baseline (3 runs)
Greedy = maximize `sql_class` coverage, tie-break by rarest db_id.
Random = uniform shuffle, seeds 42 / 123 / 456.
Comparison tests whether **selection strategy** matters beyond raw quantity.

### D5 — Phase 4 hybrid corpus strategy (locked Apr 2026)
Cost-optimal pipeline: annotate 15% (L3, 1,299 items) → GPT translates 25% (2,165 items, R5+L3 exemplars) → fine-tune Qwen2.5-7B-Instruct on 40% (3,464 items) → OSS translates remaining 60% train (5,195) + full dev (1,034).

L5_vi \ L3_vi (866 items, human gold) serves as held-out validation — not used in fine-tune.

### D6 — Downstream NL2SQL eval: Qwen2.5-Coder-7B-Instruct zero-shot
Phase 5 uses **zero-shot** Qwen2.5-Coder-7B-Instruct (4-bit NF4) as NL2SQL judge — identical setup to Phase 3 — so both runs are directly comparable (Spider numbers below; BIRD follows the same design):
- Run A (hybrid): zero-shot on OSS-translated dev (L3+GPT25+OSS) → EX=0.7050
- Run B (GPT R5): zero-shot on Phase 3 GPT-only dev (already in ea_items.json) → EX=0.7427
- TOST ε=0.03: gap=−3.77pp, p≈0 → **EQUIVALENT ✓** → cost claim validated

Note: fine-tuning on VI corpus is out of scope — Phase 3 already showed zero-shot Qwen2.5-Coder understands VI natively.

### D7 — Two parallel pipelines, shared utils
`scripts/spider/` and `scripts/bird/` mirror each other.
`scripts/utils/` is shared: `sampler`, `sql_validator`, `gpt_client`, `similarity`
(wraps `intfloat/multilingual-e5-large` for cross-lingual similarity),
`schema_loader`, `filter_level`.

### D8 — TAT-QA transfer setting: translate question only
TAT-QA is used as **cross-task transfer validation** (not a replacement benchmark for Spider/BIRD).
To stay aligned with the core HITL hypothesis and avoid task-specific confounds:
- Translate only `question` into Vietnamese
- Keep `table` and `paragraphs` in English
- Evaluate whether models can bridge VI question to EN evidence/table context

This mirrors the same language-alignment challenge as NL2SQL (question vs schema),
while testing portability to a narrow domain where full manual corpus creation is expensive.

---

## Out of Scope

- Test set translation (Spider/BIRD test gold SQL not fully public)
- Translating database content (table/column names stay in English)
- Multi-language experiments (Vietnamese only in this paper)
- Schema linking improvements — evaluation is on translation quality and
  downstream NL2SQL accuracy only
