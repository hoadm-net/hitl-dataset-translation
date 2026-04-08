# Phase 2 — Manual Annotation & Quality Assurance

## 1. Overview

Phase 2 produces the human-translated seed pool (`L5_vi.json`) that drives all of Phase 3 GPT translation. Human translators work from the L5 seed extracted in Phase 1. Quality assurance is analysis-only — no translations are filtered out.

**Status:** ✅ Complete (Spider) / ⏳ Pending (BIRD)

---

## 2. What needs to be translated

| Dataset | Input file | Items | Fields to translate |
|---|---|---|---|
| Spider | `data/spider/extracted/seeds/L5_greedy.json` | 2,165 | `question` only |
| BIRD | `data/bird/extracted/seeds/L5_greedy.json` | 2,357 | `question` + `evidence` |

Each item already contains `id`, `db_id`, `question`, `query`, `sql_class`, `hardness`. Translators add the Vietnamese text; everything else is preserved as-is.

---

## 3. Annotation tool: Label Studio

Annotations are managed in [Label Studio](https://labelstud.io/). The labeling interface presents the English question (and SQL query for context) alongside a `question_vi_edit` textarea for the translator's final output.

### Export format

Label Studio exports a JSON array. Each task has:
- `data.*` — original item fields
- `annotations[0].result[from_name='question_vi_edit'].value.text[0]` — the translator's final text

`question_vi_edit` is always authoritative. `data.question_vi` (a pre-filled suggestion from an older GPT pass) is used only as fallback when the annotation result is missing.

### Design decision: no filtering

Phase 2 does **not** filter. All 2,165 parsed items appear in `L5_vi.json` regardless of quality score. The QA pipeline (Section 4) demonstrates fitness for research use — it does not gate inclusion.

---

## 4. QA pipeline

Three scripts run in sequence after export from Label Studio:

```
data/spider/manual/
├── project-10-at-2026-04-05-14-26-789abeb0.json   ← Label Studio export
│
├─── 01_parse_label_studio.py ──►  raw_annotations.json
│                                  L5_vi.json           ← seed for Phase 3
│
├─── 02_compute_embeddings.py ──►  annotations_with_scores.json
│                                  (adds e5_sim; adds bt_e5_sim + bt_text
│                                   with --with-backtrans)
│
└─── 03_analyze_quality.py ────►  quality_report.json
                                   analysis_summary.txt
```

### Script 1 — `01_parse_label_studio.py`

Parses the Label Studio export and writes two identical files:

| Output | Purpose |
|---|---|
| `raw_annotations.json` | Full records with all source fields + `question_vi` |
| `L5_vi.json` | Canonical seed for Phase 3 (same content) |

```bash
python scripts/spider/phase2_manual/01_parse_label_studio.py
# or with a custom export path:
python scripts/spider/phase2_manual/01_parse_label_studio.py \
    --input data/spider/manual/my_export.json
```

Record schema (same as `L5_greedy.json` + `question_vi`):

```json
{
  "id": "...",
  "db_id": "...",
  "question": "...",
  "query": "...",
  "sql_patterns": [...],
  "sql_class": "...",
  "source": "spider",
  "hardness": "...",
  "question_vi": "..."
}
```

### Script 2 — `02_compute_embeddings.py`

Computes two quality metrics for every (EN, VI) pair:

| Metric | Description | Model |
|---|---|---|
| `e5_sim` | Cosine similarity between EN source and VI translation in cross-lingual embedding space | `intfloat/multilingual-e5-large` |
| `bt_e5_sim` | Back-translate VI → EN, then cosine similarity between back-translated EN and original EN | `intfloat/multilingual-e5-large` + `Helsinki-NLP/opus-mt-vi-en` |

`e5_sim` measures cross-lingual alignment. `bt_e5_sim` measures meaning preservation independently of the cross-lingual embedding gap — a high bt score confirms the Vietnamese carries the same meaning as the English source.

**Known limitation of `e5_sim`:** short questions (≤ 8 tokens) score lower due to the geometry of cross-lingual embeddings, not due to translation error. The analysis controls for this via length stratification.

```bash
# Fast mode: e5_sim only (~2 min on GPU)
python scripts/spider/phase2_manual/02_compute_embeddings.py

# Full mode: e5_sim + bt_e5_sim (recommended for quality approval)
python scripts/spider/phase2_manual/02_compute_embeddings.py --with-backtrans
```

Output: `annotations_with_scores.json` — same records as `raw_annotations.json` with `e5_sim` (and optionally `bt_e5_sim`, `bt_text`) added.

### Script 3 — `03_analyze_quality.py`

Produces a structured quality report and a human-readable summary:

```bash
python scripts/spider/phase2_manual/03_analyze_quality.py
```

Report sections:
- Overall statistics for `e5_sim` and `bt_e5_sim` (mean, p25/p50/p75, distribution)
- **Length-stratified** `e5_sim` (short / medium / long) — controls for the short-sentence bias
- Per `sql_class` and per `hardness` level breakdown
- VI/EN word-count ratio (confirms translators wrote full sentences, not truncated output)
- **Quality verdict** — pass/fail against three criteria

Quality verdict criteria for research-use approval:

| Criterion | Threshold |
|---|---|
| A — `e5_sim` mean | ≥ 0.88 |
| B — `bt_e5_sim` mean | ≥ 0.92 |
| C — minimum `e5_sim` | ≥ 0.70 (no catastrophic translations) |

---

## 5. Spider Phase 2 results ✅ APPROVED

### Overall metrics

| Metric | Mean | p50 | p25 | p75 | ≥ 0.90 | ≥ 0.85 | < 0.75 |
|---|---|---|---|---|---|---|---|
| `e5_sim` | 0.9002 | 0.9051 | 0.8832 | 0.9211 | 57.3% | 94.4% | 0% |
| `bt_e5_sim` | 0.9426 | 0.9490 | 0.9176 | 0.9751 | 84.8% | 97.0% | 0% |

**Verdict:** All three criteria passed — translations approved for research use.

### Distribution (e5_sim, n=2,165)

| Band | Count | % |
|---|---|---|
| ≥ 0.90 | 1,240 | 57.3% |
| 0.85 – 0.90 | 804 | 37.1% |
| 0.75 – 0.85 | 121 | 5.6% |
| < 0.75 | 0 | 0.0% |

### Length stratification (e5_sim)

| Length tier | n | Mean e5_sim |
|---|---|---|
| Short (≤ 8 words) | 580 | 0.8970 |
| Medium (9–14 words) | 1,117 | 0.8999 |
| Long (≥ 15 words) | 468 | 0.9051 |

Short sentences score slightly lower but remain above 0.88 — consistent with the known e5 geometry effect, not with translation errors.

### Per sql_class

| Class | n | e5_sim mean | bt_e5_sim mean |
|---|---|---|---|
| SELECT_WHERE | 410 | 0.9107 | 0.9442 |
| JOIN | 256 | 0.9094 | 0.9399 |
| GROUP_HAVING | 73 | 0.9065 | 0.9519 |
| SET_OP | 60 | 0.9027 | 0.9338 |
| NESTED | 96 | 0.9000 | 0.9256 |
| AGG_ONLY | 473 | 0.8972 | 0.9578 |
| GROUP_BY | 239 | 0.8988 | 0.9393 |
| JOIN_ORDER | 45 | 0.8960 | 0.9261 |
| ORDER_LIMIT | 302 | 0.8898 | 0.9302 |
| SIMPLE | 211 | 0.8902 | 0.9409 |

Quality is consistent across all 10 classes (e5 range: 0.890 – 0.911); no class is an outlier.

### Per hardness

| Hardness | n | e5_sim mean | bt_e5_sim mean |
|---|---|---|---|
| easy | 621 | 0.9037 | 0.9431 |
| medium | 1,474 | 0.8987 | 0.9428 |
| hard | 10 | 0.9032 | 0.9485 |
| extra | 60 | 0.9027 | 0.9338 |

### Length ratio

VI/EN word-count ratio: mean 1.265 (97.6% of sentences in the normal range 0.8–2.0). Consistent expansion confirms translators wrote full Vietnamese sentences rather than truncated or literal output.

---

## 6. Derive seed levels after annotation

L1–L4 are subsets of L5, derived automatically by `filter_level.py`:

```bash
# Spider
python scripts/utils/filter_level.py \
    --dataset spider \
    --input data/spider/manual/L5_vi.json \
    --all-levels \
    --output-dir data/spider/manual/

# BIRD
python scripts/utils/filter_level.py \
    --dataset bird \
    --input data/bird/manual/L5_vi.json \
    --all-levels \
    --output-dir data/bird/manual/
```

Produces `L1_greedy_vi.json` through `L5_greedy_vi.json`. No re-annotation required.

---

## 7. Output files

| File | Description |
|---|---|
| `data/spider/manual/raw_annotations.json` | Parsed Label Studio export (2,165 items + `question_vi`) |
| `data/spider/manual/L5_vi.json` | Canonical Phase 3 seed — identical to `raw_annotations.json` |
| `data/spider/manual/annotations_with_scores.json` | L5_vi records + `e5_sim`, `bt_e5_sim`, `bt_text` |
| `data/spider/manual/quality_report.json` | Full structured quality statistics |
| `data/spider/manual/analysis_summary.txt` | Human-readable quality report |
| `data/spider/manual/flagged.json` | Items with `e5_sim` < threshold (informational only; not excluded) |
| `data/spider/manual/L1_greedy_vi.json` | Subset: 5% seed (derived) |
| `data/spider/manual/L2_greedy_vi.json` | Subset: 10% seed (derived) |
| `data/spider/manual/L3_greedy_vi.json` | Subset: 15% seed (derived) |
| `data/spider/manual/L4_greedy_vi.json` | Subset: 20% seed (derived) |

---

## 8. BIRD extension

BIRD Phase 2 follows the same pipeline with two differences:

1. **Both `question` and `evidence` are translated.** `evidence` is a domain-specific hint (e.g., unit definitions, domain vocabulary) required to interpret the SQL query correctly.
2. `02_compute_embeddings.py` computes similarity for both (EN question, VI question) and (EN evidence, VI evidence); the combined score is the minimum of the two.

Script: `scripts/bird/phase2_manual/02_compute_embeddings.py` (stub — to be implemented using `scripts/utils/similarity.py`).
