# BIRD Phase 3 — Evidence Field Strategic Design

**Date:** 2026-04-21  
**Context:** Planning GPT translation of BIRD dev set with evidence-aware BKD-Select

---

## 1. Evidence Field Analysis

### 1.1 What is Evidence?

The `evidence` field in BIRD provides **external domain knowledge** that bridges the gap between natural language questions and SQL queries. Unlike Spider (which has no such field), BIRD requires models to leverage evidence for correct SQL generation.

**Types of evidence content:**

1. **Arithmetic formulas** (most common):
   - `"Eligible free rate for K-12 = Free Meal Count (K-12) / Enrollment (K-12)"`
   - `"percentage = DIVIDE(COUNT(name where age > 15), COUNT(name)) * 100"`

2. **Terminology mappings**:
   - `"released in the year 1945 refers to movie_release_year = 1945"`
   - `"LAM' stands for large account management"`

3. **Filtering conditions**:
   - `"abandoned houses refers to status = 'abandoned'"`
   - `"undergraduate students refers to degree_type IN ('BA', 'BS')"`

4. **Domain constraints**:
   - `"same region means region_id are identical"`
   - `"valid transaction requires status = 'completed' AND amount > 0"`

5. **Empty evidence** (6.3% in L5_greedy):
   - Valid when question is self-explanatory from schema alone

---

### 1.2 Evidence vs Question: Key Differences

| Property | Question | Evidence |
|----------|----------|----------|
| **Complexity** | Natural, conversational | Technical, literal |
| **Ambiguity** | Often ambiguous | Precise definitions |
| **Length** | Avg 68 chars | Avg 43 chars |
| **Translation quality** | 0.9113 mean | 0.9445 mean |
| **Empty allowed** | No | Yes (6.3%) |
| **Role in SQL** | Intent | Grounding |

**Key insight:** Evidence is **easier to translate** (higher quality) because it's more literal and technical. However, it's **critical for SQL correctness** — a bad evidence translation can cause SQL generation failures even if the question is perfect.

---

### 1.3 Evidence in Downstream NL2SQL Models

Standard BIRD evaluation protocol:
```python
# Input to model
prompt = f"Question: {question}\nEvidence: {evidence}\nGenerate SQL for database {db_id}"

# NOT separate fields
```

Evidence is **concatenated with question** as context. Therefore:
- ✅ Evidence translation **directly impacts** model's ability to generate correct SQL
- ✅ **Terminological consistency** between question and evidence is critical
- ❌ Models **cannot** distinguish "good question, bad evidence" — failure in either field causes SQL errors

---

## 2. Strategic Design Decisions for Phase 3

### 2.1 Problem: How to Leverage Evidence in BKD-Select?

**Three approaches considered:**

#### Option A: Ignore Evidence (Spider-style)
- Compute similarity only on `question` field
- Translate `question` and `evidence` independently in GPT prompt
- **Pros:** Simple, minimal code changes
- **Cons:** ❌ Misses 40% of semantic content, ❌ No terminological consistency guarantee

#### Option B: Concatenate for Similarity (Simplest Evidence-Aware)
- Compute similarity over `combined = question + " " + evidence`
- Select exemplars based on combined similarity
- Show both fields in few-shot examples
- **Pros:** ✅ Simple, ✅ Captures full semantic context, ✅ Ensures consistent examples
- **Cons:** Empty evidence items need special handling

#### Option C: Dual-Field Weighted Similarity (Complex)
- Compute separate similarities: `sim_q` for questions, `sim_e` for evidence
- Weighted score: `alpha * sim_q + beta * sim_e` (e.g., α=0.6, β=0.4)
- **Pros:** Fine-grained control
- **Cons:** ❌ More complex, ❌ Requires tuning α/β, ❌ Empty evidence still problematic

**DECISION: Option B — Concatenate for Similarity**

**Rationale:**
1. **Semantic completeness:** BKD-Select retrieves examples where BOTH question and evidence are similar
2. **Simplicity:** No hyperparameter tuning, clean implementation
3. **Evidence quality:** Phase 2 shows evidence quality (0.9445) > question quality (0.9113), so evidence contributes positively
4. **Downstream alignment:** Matches how NL2SQL models consume the data (concatenated context)

---

### 2.2 Implementation Details

#### 2.2.1 Embedding Computation

```python
# For each item
if item["evidence"].strip():
    combined_text = f"query: {item['question']} {item['evidence']}"
else:
    combined_text = f"query: {item['question']}"  # Empty evidence → skip

embedding = e5_model.encode(combined_text, normalize_embeddings=True)
```

**Key points:**
- Use `query:` prefix (e5-multilingual best practice)
- Handle empty evidence gracefully
- Normalize embeddings for cosine similarity

---

#### 2.2.2 Few-Shot Prompt Template

**System prompt:**
```
You are a professional translator specializing in technical text-to-SQL questions and domain knowledge.

TASK: Translate the English question AND evidence into natural Vietnamese.

RULES:
1. Preserve exact meaning and intent of both question and evidence
2. Keep ALL technical terms in English (table names, column names, operators)
3. Maintain terminology consistency between question and evidence
4. If evidence is empty, output empty evidence (do not hallucinate)
5. Use natural Vietnamese phrasing that sounds native
```

**Few-shot example block:**
```
--- Example 1 ---
Database: {schema_1}
Question EN: How many heads of departments are older than 56?
Evidence EN: departments refers to department table
SQL: SELECT count(*) FROM head WHERE age > 56

Question VI: Có bao nhiêu trưởng phòng ban lớn hơn 56 tuổi?
Evidence VI: phòng ban nghĩa là bảng department

--- Example 2 ---
{...}
```

**Zero-shot template:**
```
Database: {schema}
Question EN: {question}
Evidence EN: {evidence}
SQL: {sql}

Translate to Vietnamese (output JSON with question_vi and evidence_vi fields):
```

**Why this design:**
- ✅ Shows paired translations → GPT learns terminological consistency
- ✅ Empty evidence examples included → GPT learns to handle both cases
- ✅ Schema + SQL provides grounding context (same as Spider)
- ✅ JSON output format ensures structured response

---

#### 2.2.3 Empty Evidence Handling

**Challenge:** 149/2,357 items (6.3%) have `evidence=""`

**Solution 1 (Preferred): Include Empty Evidence Examples**
- BKD-Select pool includes both empty and non-empty evidence items
- Few-shot examples naturally show both cases
- GPT learns pattern: empty input → empty output

**Solution 2 (Fallback): Filter Empty Evidence from Pool**
- Exclude 149 items from BKD candidate pool
- Only use 2,208 items with non-empty evidence
- **Problem:** Loses 6.3% of training signal, misses cross-class coverage

**DECISION: Solution 1**

**Implementation:**
```python
def select_bkd_evidence_aware(target, target_emb, seed_pool, seed_embs, quality_scores):
    # target_emb computed over (question + evidence) or just question if empty
    # seed_embs computed same way
    # MMR proceeds normally — no special case needed
    
    candidates = seed_pool  # Include ALL 2,357 items (empty + non-empty)
    # ... standard QF-BKD logic from Spider Phase 3 ...
```

**Prompt rendering:**
```python
def render_example(item):
    evidence_text = item["evidence"] if item["evidence"].strip() else "(no evidence provided)"
    evidence_vi   = item["evidence_vi"] if item["evidence_vi"].strip() else ""
    
    return f"""
Question EN: {item['question']}
Evidence EN: {evidence_text}
SQL: {item['SQL']}

Question VI: {item['question_vi']}
Evidence VI: {evidence_vi}
"""
```

---

### 2.3 Quality Filtering for Evidence

**Phase 2 quality metrics available:**
- `e5_sim_question`: Cross-lingual similarity for question field
- `e5_sim_evidence`: Cross-lingual similarity for evidence field
- `e5_sim`: Combined = min(question, evidence) ← **Use this for QF-BKD**

**Quality threshold:** 0.85 (same as Spider)

**Rationale:**
- Combined score ensures BOTH fields meet quality bar
- Prevents examples with "good question, bad evidence" or vice versa
- Conservative but safe for downstream SQL generation

---

## 3. Expected Benefits Over Spider-Style Translation

### 3.1 Terminological Consistency

**Spider:** Only translates questions → no multi-field consistency needed  
**BIRD (our approach):** Paired translation ensures:
```
Question VI: "Có bao nhiêu sinh viên đại học?"
Evidence VI: "sinh viên đại học nghĩa là degree_type IN ('BA', 'BS')"
                    ^^^^^^^^ (same term used consistently)
```

Without paired translation:
```
Question VI: "Có bao nhiêu sinh viên đại học?"
Evidence VI: "học viên bậc cử nhân nghĩa là degree_type..."
                    ^^^^^^^^ (different term, confusing)
```

---

### 3.2 Domain Knowledge Grounding

BKD-Select with combined similarity ensures selected examples have:
1. Similar **intent** (via question similarity)
2. Similar **domain knowledge pattern** (via evidence similarity)

Example: Target question about "percentage calculation"
- ✅ Good exemplar: Also has percentage formula in evidence
- ❌ Bad exemplar: Similar question but different evidence type (terminology mapping)

Combined similarity naturally selects good exemplars for BOTH aspects.

---

### 3.3 Empty Evidence Coverage

By including empty evidence items in BKD pool:
- GPT sees examples where `evidence=""` → learns not to hallucinate
- Prevents: `evidence=""` input → GPT invents fake evidence → SQL errors

---

## 4. Implementation Checklist

### Phase 3 Script: `01_translate_dev.py`

- [ ] **Embedding computation:**
  - [ ] Load/compute e5-large embeddings for dev set (combined question+evidence)
  - [ ] Load/compute e5-large embeddings for L1-L5 seeds (combined)
  - [ ] Handle empty evidence: use question-only for embedding

- [ ] **Quality-Filtered BKD-Select (QF-BKD):**
  - [ ] Load Phase 2 quality scores: `annotations_with_scores.json`
  - [ ] Use `e5_sim` (combined score) for quality filtering
  - [ ] Threshold: 0.85 (prefer quality same-class, fallback to full pool)
  - [ ] MMR parameters: α=0.7, β=0.3, λ=0.1 (same as Spider)
  - [ ] k=3 exemplars per dev item

- [ ] **Prompt engineering:**
  - [ ] System prompt: mention BOTH fields, terminological consistency
  - [ ] Example block: show (question_en, evidence_en, question_vi, evidence_vi)
  - [ ] Handle empty evidence in examples: "(no evidence provided)" for EN, "" for VI
  - [ ] Zero-shot: same dual-field structure

- [ ] **GPT API calls:**
  - [ ] Model: gpt-4-turbo or gpt-4o
  - [ ] Temperature: 0.3 (low for consistency)
  - [ ] JSON mode for structured output: `{"question_vi": "...", "evidence_vi": "..."}`
  - [ ] Checkpoint every 10 items

- [ ] **Output format:**
  - [ ] `dev_rounds/round_{k}/translations.json` (1,534 items)
  - [ ] Fields: id, question, evidence, question_vi, evidence_vi, db_id, SQL, etc.

### Phase 3 Evaluation: `02_evaluate.py`

- [ ] **Input preparation:**
  - [ ] Load translations for each round
  - [ ] **Concatenate question_vi + evidence_vi** for NL2SQL model input
  - [ ] Format: `"Question: {question_vi}\nEvidence: {evidence_vi}"`

- [ ] **EX metric:**
  - [ ] Use Qwen2.5-Coder-7B-Instruct (4-bit) as NL2SQL judge
  - [ ] Execute predicted SQL vs gold SQL on BIRD databases
  - [ ] Compare result sets (order-insensitive, 30s timeout)

- [ ] **Analysis:**
  - [ ] Per-round EA: R1 (zero-shot) vs R3-R7 (human seeds)
  - [ ] TOST equivalence tests (margin ε=0.03)
  - [ ] Breakdown by difficulty (simple/moderate/challenging)
  - [ ] Breakdown by sql_class

### Phase 3 Analysis Scripts

- [ ] **03_backtranslation.py:**
  - [ ] Back-translate question_vi → EN
  - [ ] Back-translate evidence_vi → EN
  - [ ] Compute bt_e5_sim for BOTH fields
  - [ ] Combined bt_e5_sim = min(question, evidence)

- [ ] **04_lexical_localization.py:**
  - [ ] Compute LLR for question field
  - [ ] Compute LLR for evidence field (NEW for BIRD)
  - [ ] Combined LLR or separate analysis?

- [ ] **05_prove_improvement.py:**
  - [ ] Saturation analysis: bt_e5_sim vs seed % (5%-25%)
  - [ ] Find k* (optimal seed size)
  - [ ] Wilcoxon tests: R1 vs R3-R7
  - [ ] Hypothesis: "Human seeds improve naturalness at zero EA cost"

---

## 5. Research Questions

### RQ1: Does evidence translation benefit from human seeds?

**Hypothesis:** Yes, evidence quality improves with human seeds due to terminological grounding.

**Metrics:**
- `bt_e5_sim_evidence`: R1 (zero-shot) vs R5 (k*=L3)
- Evidence-specific LLR: R1 vs R5

**Expected:** Similar to question improvements in Spider (2-3% bt_e5_sim gain)

---

### RQ2: Does evidence quality impact downstream EX?

**Hypothesis:** No significant impact (same as Spider RQ2 — naturalness is "free").

**Metrics:**
- EA per round: R1 vs R3-R7
- TOST equivalence tests

**Expected:** All rounds equivalent (Δ < 3 p.p.)

**Interpretation:**
- If EX is equivalent → evidence translation quality doesn't matter for SQL correctness
- If EX varies → evidence is critical (misaligned terminology causes SQL errors)

---

### RQ3: Does combined (question+evidence) similarity improve exemplar selection?

**Ablation study (optional):**
- Run R5 twice:
  - R5a: BKD-Select with combined similarity (our approach)
  - R5b: BKD-Select with question-only similarity (Spider-style)

**Metrics:**
- Compare bt_e5_sim_evidence: R5a vs R5b
- Compare LLR_evidence: R5a vs R5b

**Expected:** R5a has higher evidence quality (better terminological consistency)

---

## 6. Risks and Mitigations

### Risk 1: GPT hallucinates evidence when empty

**Mitigation:**
- Include empty evidence examples in few-shot prompts
- Explicit instruction: "If evidence is empty, output empty evidence"
- Post-processing check: if input evidence="", enforce output evidence_vi=""

---

### Risk 2: Terminology inconsistency between question and evidence

**Mitigation:**
- Paired few-shot examples show correct consistency
- System prompt emphasizes "maintain terminology consistency"
- Quality check: compute term overlap between question_vi and evidence_vi

---

### Risk 3: Combined similarity dilutes question signal

**Mitigation:**
- Evidence is shorter (43 chars) vs question (68 chars) → question still dominates
- Quality analysis: If R1-R7 have similar bt_e5_sim_question, then evidence doesn't hurt

---

## 7. Success Criteria

### Phase 3 Complete When:
- ✅ All 7 rounds translated (R1-R7, 1,534 items each)
- ✅ EX evaluation complete (per-round EA computed)
- ✅ Back-translation analysis complete (bt_e5_sim for question + evidence)
- ✅ LLR analysis complete (lexical naturalization metrics)
- ✅ Statistical tests complete (TOST, Wilcoxon)

### Quality Thresholds:
- bt_e5_sim_evidence (R5) ≥ 0.92 (same as Phase 2 human quality)
- bt_e5_sim_question (R5) ≥ 0.90 (same as Spider Phase 3)
- EA equivalence: All rounds within ±3 p.p. of R1

---

## 8. Next Steps

1. ✅ Review Spider Phase 3 implementation (completed above)
2. ✅ Strategic planning for evidence field (this document)
3. ⏳ Implement `01_translate_dev.py` with evidence-aware BKD-Select
4. ⏳ Create prompts/ directory with dual-field templates
5. ⏳ Test run R1 (zero-shot) on 10-item sample
6. ⏳ Test run R3 (L1 seed) on 10-item sample
7. ⏳ Full R1-R7 execution
8. ⏳ Evaluation + analysis

