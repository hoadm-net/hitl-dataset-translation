# Phase 3 — BIRD GPT Translation ⏳ IN PROGRESS

**Status:** Implementation complete, ready for execution

## Overview

Translate BIRD dev set (1,534 items) using evidence-aware BKD-Select few-shot learning across 7 rounds (R1-R7) to validate research hypotheses about translation quality and downstream utility.

## Key Innovation: Evidence-Aware BKD-Select

Unlike Spider (question-only), BIRD requires translating both `question` and `evidence` fields. Our approach:

1. **Combined embeddings**: Compute e5-large embeddings over `(question + evidence)` concatenation
2. **Dual-field prompts**: Show paired (question_vi, evidence_vi) examples for terminological consistency
3. **Empty evidence handling**: 6.3% of items have `evidence=""` — handled gracefully in embeddings and prompts
4. **Quality filtering**: Use Phase 2's `e5_sim` (combined = min(question, evidence)) for QF-BKD

See: [docs/bird_phase3_evidence_strategy.md](../../../docs/bird_phase3_evidence_strategy.md)

---

## Scripts

### 01_translate_dev.py

Main translation script with 7 rounds.

**Rounds:**
- R1: Zero-shot (baseline)
- R2: GPT-control (GPT-translated L1, isolates few-shot format effect)
- R3-R7: Human L1-L5 seeds (5%-25%)

**Features:**
- Evidence-aware BKD-Select (k=3 exemplars per dev item)
- Quality-Filtered candidate pool (e5_sim ≥ 0.85)
- MMR diversity (α=0.7 relevance, β=0.3 diversity, λ=0.1 DB penalty)
- Dual-field parsing: question_vi + evidence_vi from GPT response
- Checkpoint/resume support

**Usage:**
```bash
# Single round
python 01_translate_dev.py --round 1                # Zero-shot
python 01_translate_dev.py --round 5                # L3 seed (15%)

# All rounds sequentially
python 01_translate_dev.py --all

# Control round (GPT exemplars)
python 01_translate_dev.py --control

# Dry-run (exemplar stats without GPT calls)
python 01_translate_dev.py --round 5 --dry-run

# Smoke test
python 01_translate_dev.py --round 1 --n 10 --out-suffix _test
```

**Outputs:**
- `data/bird/gpt/dev_rounds/round_{k}/translations.json` (1,534 items)
- Fields: id, question_vi, evidence_vi, similarity_score, num_exemplars, etc.

---

### 02_evaluate.py

Execution Accuracy (EX) evaluation using Qwen2.5-Coder-7B-Instruct.

**Key differences from Spider:**
- Input to NL2SQL model: `"Question: {question_vi}\nEvidence: {evidence_vi}"`
- Uses BIRD dev databases (SQLite)
- Difficulty breakdown: simple/moderate/challenging (manual labels)

**Usage:**
```bash
# All rounds
python 02_evaluate.py

# Specific rounds
python 02_evaluate.py --rounds 1 3 5

# With English baseline
python 02_evaluate.py --en-baseline

# Force re-evaluation
python 02_evaluate.py --force
```

**Outputs:**
- `data/bird/gpt/eval/ea_items_r{k}.json` per-item results
- `data/bird/gpt/eval/ea_summary.json` per-round EA, by_sql_class, by_difficulty
- `data/bird/gpt/eval/ea_tests.json` statistical tests (Wilcoxon R1 vs Rk)

---

### 03_backtranslation.py

Dual-field back-translation fidelity analysis.

**Metrics:**
- `bt_e5_sim_question`: VI question → EN back-translation similarity
- `bt_e5_sim_evidence`: VI evidence → EN back-translation similarity
- `bt_e5_sim` (combined): min(question, evidence) for conservative gate

**Special handling:**
- Empty evidence → bt_e5_sim_evidence = 1.0 (perfect match)
- Uses Helsinki-NLP/opus-mt-vi-en for VI→EN
- Batch processing with GPU acceleration

**Usage:**
```bash
python 03_backtranslation.py
python 03_backtranslation.py --rounds 1 3 5 --batch-size 128
python 03_backtranslation.py --force
```

**Outputs:**
- `data/bird/gpt/analysis/backtrans_items.json` per-item dual-field scores
- `data/bird/gpt/analysis/backtrans_report.json` aggregate + Wilcoxon tests

---

### 04_lexical_localization.py

Lexical Localization Rate (LLR) for naturalness measurement.

**Metrics:**
- `llr_question`: % of localizable EN terms translated in question_vi
- `llr_evidence`: % of localizable EN terms translated in evidence_vi
- `llr_combined`: average(llr_question, llr_evidence) weighted by length

**Features:**
- BIRD-specific localizable terms (account, balance, transaction, customer, etc.)
- Excludes SQL keywords from analysis
- Empty evidence → llr_evidence = 1.0

**Usage:**
```bash
python 04_lexical_localization.py
```

**Outputs:**
- `data/bird/gpt/analysis/llr_items.json` per-item dual-field LLR
- `data/bird/gpt/analysis/llr_report.json` aggregate + statistical tests

---

### 05_prove_improvement.py

Hypothesis testing and saturation analysis.

**Hypotheses:**
- **H1 (Semantic Fidelity)**: Few-shot > zero-shot for bt_e5_sim
- **H2 (Naturalness)**: Few-shot > zero-shot for LLR
- **H3 (Saturation)**: Quality saturates at k* (optimal seed %)
- **H4 (EX Equivalence)**: All rounds ≈ R1 for downstream EA

**Methods:**
- Wilcoxon signed-rank tests (R1 vs R3-R7)
- TOST equivalence tests (margin = ±3 p.p. for EX)
- Saturation detection (slope-based elbow finding)

**Usage:**
```bash
python 05_prove_improvement.py
```

**Outputs:**
- `data/bird/gpt/analysis/hypothesis_report.json` structured results
- `data/bird/gpt/analysis/hypothesis_summary.txt` human-readable

---

## Expected Results

Based on Spider Phase 3 findings, we expect:

1. **bt_e5_sim improvements**: R3-R7 > R1 by ~2-4% (both question and evidence)
2. **LLR improvements**: R3-R7 > R1 by ~5-10% (more natural translations)
3. **Saturation at k***: ~15% (L3) is sufficient, diminishing returns beyond
4. **EX equivalence**: All rounds within ±3 p.p. → naturalness is "free" for SQL correctness

**BIRD-specific question**: Does evidence quality matter for EX?
- If EX varies → evidence translation critical for SQL generation
- If EX equivalent → evidence quality doesn't impact downstream (same as question)

---

## Execution Plan

1. **Smoke test** (R1, n=10):
   ```bash
   python 01_translate_dev.py --round 1 --n 10 --out-suffix _smoke
   ```

2. **Full R1** (zero-shot baseline):
   ```bash
   python 01_translate_dev.py --round 1
   ```

3. **R3-R7** (human seeds):
   ```bash
   python 01_translate_dev.py --all   # Runs R1, R3, R4, R5, R6, R7
   ```

4. **Evaluation**:
   ```bash
   python 02_evaluate.py --en-baseline
   ```

5. **Analysis**:
   ```bash
   python 03_backtranslation.py
   python 04_lexical_localization.py
   python 05_prove_improvement.py
   ```

---

## File Inventory

```
scripts/bird/phase3_gpt/
├── 01_translate_dev.py           # Main translation with evidence-aware BKD
├── 02_evaluate.py                 # EX evaluation with Qwen
├── 03_backtranslation.py          # Dual-field bt_e5_sim analysis
├── 04_lexical_localization.py     # Dual-field LLR analysis
├── 05_prove_improvement.py        # Hypothesis testing + saturation
└── prompts/
    ├── system.txt                 # Few-shot system prompt
    ├── system_zeroshot.txt        # Zero-shot system prompt
    ├── user.txt                   # Few-shot user template
    ├── user_zeroshot.txt          # Zero-shot user template
    └── example_block.txt          # Few-shot example format (dual-field)
```

---

## Next Steps

After Phase 3 completion:
- **Phase 4**: Hybrid corpus (L3 human + 25% GPT) → fine-tune OSS translator
- **Phase 5**: Downstream evaluation on BIRD Text-to-SQL benchmark
