## BIRD Phase 2 — Manual Annotation: COMPLETE ✅

**Date completed:** 2026-04-21

### Summary

- **Total items annotated:** 2,357 (L5_greedy seed)
- **Fields translated:** `question` + `evidence`
- **Quality metrics:**
  - e5_sim combined: 0.9096 (70.3% ≥ 0.90)
  - bt_e5_sim combined: 0.9292 (81.2% ≥ 0.90)
  - Evidence quality: 0.9445 mean (excellent)
- **Status:** ✅ RESEARCH USE APPROVED

### Output Files

| File | Items | Description |
|------|-------|-------------|
| `raw_annotations.json` | 2,357 | Parsed Label Studio export |
| `L5_vi.json` | 2,357 | Canonical Vietnamese seed (identical to raw_annotations) |
| `annotations_with_scores.json` | 2,357 | With e5_sim, bt_e5_sim, back-translation texts |
| `quality_report.json` | - | Full quality statistics (JSON) |
| `analysis_summary.txt` | - | Human-readable quality report |
| `L1_greedy_vi.json` | 471 | 5% seed subset |
| `L2_greedy_vi.json` | 943 | 10% seed subset |
| `L3_greedy_vi.json` | 1,414 | 15% seed subset |
| `L4_greedy_vi.json` | 1,886 | 20% seed subset |
| `L5_greedy_vi.json` | 2,357 | 25% seed (same as L5_vi.json) |

**Nesting verified:** L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5 ✅

### Scripts Implemented

1. **`01_parse_label_studio.py`** — Parse Label Studio export
   - Handles empty evidence field (149 items)
   - Extracts question_vi and evidence_vi from annotations
   
2. **`02_compute_embeddings.py`** — Compute quality metrics
   - GPU-optimized (FP16, batch=128)
   - Separate scores for question and evidence
   - Back-translation fidelity with opus-mt-vi-en
   
3. **`03_analyze_quality.py`** — Quality analysis and report
   - Per-field and combined metrics
   - Length-stratified analysis
   - By sql_class and difficulty breakdown

### Key Findings

1. **Empty evidence handling:** BIRD has 149 items (6.3%) with empty evidence field — parser correctly treats these as valid rather than errors

2. **Evidence translation quality:** Significantly higher than questions (0.9445 vs 0.9113), possibly because evidence statements are more literal and technical

3. **GPU optimization:** FP16 + batch size 128 achieves 3-4x speedup on RTX A4000 (16GB)

### Next Steps (Phase 3)

- Implement GPT-4 translation for remaining 75% of train set
- Use L5_vi.json as few-shot examples
- Target: full BIRD train set Vietnamese translation
