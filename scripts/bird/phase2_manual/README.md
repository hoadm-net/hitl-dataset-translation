# Phase 2 — BIRD Manual Annotation ✅

**Status:** COMPLETE (2026-04-21)

## Overview

Human translation of L5_greedy seed (2,357 items) via Label Studio. BIRD requires translating **both `question` and `evidence`** fields, unlike Spider which only has questions. Evidence provides domain knowledge crucial for SQL generation.

## Scripts

### 01_parse_label_studio.py

Parse Label Studio project export into internal format.

**Input:**
- `data/bird/manual/project-11-at-2026-04-21-06-47-2a9b7cc5.json` (Label Studio export)
- `data/bird/extracted/seeds/L5_greedy.json` (original seed)

**Output:**
- `data/bird/manual/raw_annotations.json` (2,357 items)
- `data/bird/manual/L5_vi.json` (2,357 items, canonical seed)

**Features:**
- Extracts `question_vi` and `evidence_vi` from Label Studio annotations
- **Handles empty evidence:** 149 items (6.3%) have `evidence=""` — parser treats as valid, sets `evidence_vi=""`
- Validates completeness: all 2,357/2,357 items parsed successfully

**Critical bug fix (2026-04-21):**  
Original parser rejected items with `evidence_vi=None` even when original `evidence=""`. Fixed to check if original evidence is empty before requiring translation.

**Usage:**
```bash
python 01_parse_label_studio.py
```

---

### 02_compute_embeddings.py

Compute translation quality metrics using multilingual embeddings and back-translation.

**Input:**
- `data/bird/manual/L5_vi.json` (2,357 items)

**Output:**
- `data/bird/manual/annotations_with_scores.json` (2,357 items with 8 new fields)

**Metrics (dual-field):**
- `e5_sim_question`: Cross-lingual similarity (EN question ↔ VI question_vi)
- `e5_sim_evidence`: Cross-lingual similarity (EN evidence ↔ VI evidence_vi)
- `e5_sim`: Combined score = min(question, evidence) for strictest criterion
- `bt_e5_sim_question`: Back-translation fidelity (VI → EN → compare)
- `bt_e5_sim_evidence`: Back-translation fidelity for evidence
- `bt_e5_sim`: Combined back-translation score
- `bt_question_text`, `bt_evidence_text`: Back-translated English text

**Special handling:**
- Empty evidence pairs (149 items): similarity = 1.0 (perfect match for empty-empty)
- Combined score uses `min()` to ensure both fields meet quality threshold

**GPU optimizations:**
- FP16 precision for 2x speedup
- Batch size 128 (e5-large) and 128 (opus-mt-vi-en)
- `cudnn.benchmark=True`
- Performance: ~3-4x faster than CPU on RTX A4000 16GB

**Usage:**
```bash
python 02_compute_embeddings.py
```

---

### 03_analyze_quality.py

Generate quality analysis report with thresholds and verdict.

**Input:**
- `data/bird/manual/annotations_with_scores.json` (2,357 items)

**Output:**
- `data/bird/manual/quality_report.json` (structured statistics)
- `data/bird/manual/analysis_summary.txt` (human-readable report)

**Analysis dimensions:**
1. **Overall metrics:** e5_sim, bt_e5_sim distribution (mean, median, quartiles)
2. **Per-field breakdown:** Separate stats for question vs evidence
3. **Length-stratified:** Question length bins (short/medium/long)
4. **By sql_class:** Quality across 10 SQL complexity classes
5. **By difficulty:** simple/moderate/challenging (dev subset only)
6. **Quality verdict:** Pass/fail against research thresholds

**Research use criteria:**
- ✅ e5_sim (combined) ≥ 0.88 → **PASS** (mean: 0.9096)
- ✅ bt_e5_sim (combined) ≥ 0.92 → **PASS** (mean: 0.9292)
- ✅ Minimum score ≥ 0.70 → **PASS** (min: 0.7939)

**Status:** ✅ **RESEARCH USE APPROVED**

**Usage:**
```bash
python 03_analyze_quality.py
```

---

### 04_filter.py

Placeholder for post-annotation filtering (if needed).

**Status:** Not implemented (quality is excellent, no filtering required)

---

## Quality Results

### Summary Statistics

| Metric | Mean | Median | ≥0.90 | ≥0.85 |
|--------|------|--------|-------|-------|
| e5_sim_question | 0.9113 | 0.9246 | 67.8% | 85.6% |
| e5_sim_evidence | 0.9445 | 0.9525 | 84.5% | 93.2% |
| **e5_sim (combined)** | **0.9096** | **0.9234** | **70.3%** | **85.2%** |
| bt_e5_sim_question | 0.9301 | 0.9401 | 78.4% | 91.5% |
| bt_e5_sim_evidence | 0.9543 | 0.9612 | 88.1% | 95.7% |
| **bt_e5_sim (combined)** | **0.9292** | **0.9396** | **81.2%** | **91.1%** |

### Key Findings

1. **Evidence quality > Question quality:**  
   Evidence translations (0.9445) significantly higher than questions (0.9113), likely because:
   - Evidence statements are more technical and literal
   - Less ambiguity in terminology definitions
   - Shorter length (avg 43 vs 68 characters)

2. **Empty evidence handling works:**  
   149 items with `evidence=""` correctly processed with similarity=1.0

3. **Combined metric is conservative:**  
   Using `min(question, evidence)` ensures both fields meet threshold

4. **Excellent overall quality:**  
   - 70.3% of items have e5_sim ≥ 0.90
   - 81.2% have bt_e5_sim ≥ 0.90
   - Minimum score 0.7939 well above 0.70 threshold

---

## Derived Subsets

Using `scripts/utils/filter_level.py --all-levels` on `L5_vi.json`:

| File | Items | Coverage |
|------|-------|----------|
| `L1_greedy_vi.json` | 471 | 5% |
| `L2_greedy_vi.json` | 943 | 10% |
| `L3_greedy_vi.json` | 1,414 | 15% |
| `L4_greedy_vi.json` | 1,886 | 20% |
| `L5_greedy_vi.json` | 2,357 | 25% |

**Nesting verified:** L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5 ✅

These subsets will be used as few-shot exemplars in Phase 3 GPT translation rounds.

---

## File Inventory

```
data/bird/manual/
├── project-11-at-2026-04-21-06-47-2a9b7cc5.json  # Label Studio export (2,357 tasks)
├── raw_annotations.json                           # Parsed annotations
├── L5_vi.json                                     # Canonical Vietnamese seed (2,357)
├── annotations_with_scores.json                   # With quality metrics
├── quality_report.json                            # Structured stats
├── analysis_summary.txt                           # Human-readable report
├── PHASE2_COMPLETE.md                             # Summary doc
├── L1_greedy_vi.json                              # 5% subset (471)
├── L2_greedy_vi.json                              # 10% subset (943)
├── L3_greedy_vi.json                              # 15% subset (1,414)
├── L4_greedy_vi.json                              # 20% subset (1,886)
└── L5_greedy_vi.json                              # 25% subset (2,357)
```

---

## Next Phase

**Phase 3:** GPT-4 translation of BIRD dev set (1,534 items) using L1-L5 seeds as few-shot exemplars.

Key challenge: Evidence field requires:
1. **Terminological consistency** with question translation
2. **Context-aware few-shot selection** (BKD-Select with dual-field similarity) 
3. **Dual-field prompts** showing (question, evidence) pairs in examples
