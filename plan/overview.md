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
| RQ1 | Does HITL seed translation outperform zero-shot LLM? | Phase 3: back-translation similarity + ceiling-corrected Wilcoxon (R0 vs R0.5 vs R1–R5); Phase 5: EX on fine-tuned model |
| RQ2 | What is the **minimum seed ratio** to bootstrap quality? | Phase 3: back-translation saturation curve (k*=R4, 20% seed); Phase 5: EX(k) ablation |
| RQ3 | Can a fine-tuned open-source model replace commercial APIs for the remaining 75%? | Phase 4 OSS model vs GPT-5.4-nano |

> **RQ1 experimental design (locked):**
> Three-condition comparison isolates the source of improvement:
> - R0: zero-shot (no exemplars)
> - R0.5: few-shot with **GPT-translated** exemplars at 5% — control group
> - R1: few-shot with **human-translated** exemplars at 5%
>
> If bt_sim(R0.5) ≈ bt_sim(R0): improvement requires human-quality exemplars
> If bt_sim(R0.5) ≈ bt_sim(R1): any few-shot examples suffice (human vs GPT similar)
> Either finding is publishable and strengthens the RQ1 answer.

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

### D5 — Downstream eval: Qwen2.5-Coder-7B-Instruct
Fine-tuned on EN and VI train separately, identical hyperparameters.
Evaluate on dev set. Metrics:
- Spider: EM + EX, breakdown by hardness (computed on-the-fly from SQL structure)
- BIRD: EX + VES, breakdown by difficulty (read from `difficulty` field in dev.json)

VI downstream models are evaluated on Vietnamese dev translation at k*:
- `dev_vi_round{k}.json` — GPT translation of dev set at round k (Phase 3)
- `dev_vi_oss.json` — fine-tuned OSS model translation of dev set (Phase 4)

EN baseline is evaluated on the original English dev (no translation).

### D6 — Two parallel pipelines, shared utils
`scripts/spider/` and `scripts/bird/` mirror each other.
`scripts/utils/` is shared: `sampler`, `sql_validator`, `gpt_client`, `similarity`
(wraps `intfloat/multilingual-e5-large` for cross-lingual similarity),
`schema_loader`, `filter_level`.

---

## Out of Scope

- Test set translation (Spider/BIRD test gold SQL not fully public)
- Translating database content (table/column names stay in English)
- Multi-language experiments (Vietnamese only in this paper)
- Schema linking improvements — evaluation is on translation quality and
  downstream NL2SQL accuracy only
