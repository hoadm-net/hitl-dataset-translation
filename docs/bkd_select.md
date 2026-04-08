# BKD-Select: Exemplar Selection Algorithm

## Overview

**BKD-Select** (Balanced KNN + Diversity) selects $k=3$ exemplars from the human-annotated seed pool for each target dev item. The selected exemplars form the `EXAMPLES:` block in the GPT few-shot translation prompt.

Current implementation: **QF-BKD** (Quality-Filtered BKD), an extension that incorporates per-exemplar translation quality scores from Phase 2.

**Script:** `scripts/spider/phase3_gpt/02_translate_dev.py` → `select_bkd()`

---

## Hyper-parameters

| Parameter | Value | Description |
|---|---|---|
| `few_shot_k` | 3 | Number of exemplars selected per target item |
| `MMR_ALPHA` | 0.7 | Weight for relevance (similarity to target) |
| `MMR_BETA` | 0.3 | Weight for diversity (dissimilarity from already-selected) |
| `DB_PENALTY` | 0.1 | Score penalty for DB collision (same `db_id` as a selected item) |
| `QUALITY_THRESHOLD` | 0.85 | Minimum Phase 2 `e5_sim` to be considered a "quality candidate" |
| `quality_w` range | [0.7, 1.2] | Multiplicative boost/penalty on relevance based on quality score |

---

## Algorithm

### Step 1 — Candidate pool construction (class-aware + quality-first)

For target item $q$ with `sql_class` $c$:

```
same_class     = seed items with sql_class == c
quality_same   = same_class filtered to e5_sim >= QUALITY_THRESHOLD (0.85)

if len(quality_same) >= k:
    candidates = quality_same          # quality-only pool (best case)
elif len(same_class) >= k:
    candidates = same_class            # all same-class items
else:
    # Cross-class fallback: expand to adjacent classes by complexity distance
    candidates = same_class
    for each adjacent class cls (sorted by |rank(c) − rank(cls)|):
        prefer quality items from cls first, then all items from cls
        stop when len(candidates) >= 3k
```

Class complexity order (priority 1–10, used for distance):

```
SET_OP > NESTED > GROUP_HAVING > GROUP_BY > JOIN_ORDER >
JOIN > ORDER_LIMIT > AGG_ONLY > SELECT_WHERE > SIMPLE
```

Adjacent-class fallback ensures that even rare classes (e.g., `SIMPLE` in BIRD with only 6 train items) always get $k$ exemplars.

---

### Step 2 — Quality-weighted MMR selection

Greedy Maximal Marginal Relevance over the candidate pool:

$$
\text{score}(x_i) =
  \underbrace{\alpha \cdot \text{sim}(x_i, q) \cdot w_q(x_i)}_{\text{quality-weighted relevance}}
  - \underbrace{\beta \cdot \max_{s \in S} \text{sim}(x_i, s)}_{\text{diversity}}
  - \underbrace{\lambda \cdot \mathbf{1}[\text{db}(x_i) \in \text{DB}(S)]}_{\text{DB penalty}}
$$

Where:
- $\text{sim}(\cdot, \cdot)$ = cosine similarity on `intfloat/multilingual-e5-large` embeddings (prefix `query:`, L2-normalised)
- $S$ = set of already-selected exemplars
- $w_q(x_i) = \text{clip}\!\left(\frac{\text{sim}(x_i)}{0.85},\ 0.7,\ 1.2\right)$ — translation quality multiplier
- $\lambda = 0.1$ subtracted only when $x_i$ shares a `db_id` with any item in $S$

The algorithm runs $k=3$ greedy iterations. At each step the highest-scoring remaining candidate is added to $S$.

---

### Step 3 — DB penalty

After each selection, the selected item's `db_id` is recorded. Subsequent candidates sharing that DB receive a $-0.1$ score penalty. This prevents all three exemplars from coming from the same database schema, promoting cross-schema generalisation in the prompt.

---

## Quality Weighting

Each seed item's quality score comes from `data/spider/manual/annotations_with_scores.json` (Phase 2 output field `e5_sim`).

| `e5_sim` | `quality_w` | Effect |
|---|---|---|
| 1.00 | 1.18 | +18% boost on relevance |
| 0.92 | 1.08 | +8% boost |
| 0.85 | 1.00 | neutral (threshold) |
| 0.75 | 0.88 | −12% penalty |
| 0.60 | 0.71 → clipped to 0.70 | −30% penalty |

If `annotations_with_scores.json` is not found, quality weighting is disabled (all `quality_w = 1.0`, equivalent to vanilla BKD).

---

## Embedding Cache

Embeddings are computed once and cached as `.npz` files:

| File | Content |
|---|---|
| `data/spider/extracted/dev_embeddings_e5.npz` | 1,034 dev item embeddings |
| `data/spider/manual/seed_embeddings_e5.npz` | L5 seed embeddings (up to 2,165 items) |
| `data/spider/gpt/round_2/gpt_L1_emb_e5.npz` | GPT control seed embeddings (433 items, R2 only) |

Cache is updated incrementally — only items with missing embeddings are recomputed when a new seed level is processed.

---

## Why QF-BKD over alternatives?

| Approach | Problem |
|---|---|
| Pure KNN (top-k by similarity) | Redundant exemplars — all 3 may be paraphrases of each other or from the same DB |
| Max-min diversity | Maximises pairwise distance but ignores relevance — may select structurally diverse but semantically distant questions |
| Stratified random | No relevance signal; quality-blind |
| **QF-BKD (current)** | MMR balances relevance + diversity; quality weighting favours higher-fidelity translations; DB penalty prevents schema collapse |

**Monotonic improvement guarantee:** As the seed pool grows across rounds (R3→R7), more quality candidates per `sql_class` become available. The candidate pool at round R7 is a strict superset of R3's pool, so exemplar quality can only improve or stay the same across rounds — a necessary condition for a monotone bt_sim trend.

---

## BIRD extension

For BIRD, each exemplar block includes an additional `Evidence` field:

```
English: <question>
Evidence: <evidence>
SQL: <sql_query>
Vietnamese: <question_vi>
Evidence (VI): <evidence_vi>
```

Both `question` and `evidence` are jointly embedded (concatenated with a separator) for similarity computation. Selection logic is otherwise identical.
