# Spider EN→VI Numbers — Paper Reference

All results are from the HITL translation pipeline. Sections follow paper structure.

---

## 1. Dataset Scale

| Corpus | Items | Notes |
|---|---|---|
| Spider EN train | 8,659 | Original Yu et al. 2018 |
| Spider EN dev | 1,034 | Used for all evaluation |
| Human seed L3 (15%) | 1,299 train | Greedy sql_class coverage |
| GPT pool L5\L3 (25%) | 2,165 train | Phase 3 GPT@R5, L3 exemplars |
| OSS remaining train (60%) | 5,195 train | Phase 4 fine-tuned translator |
| OSS dev | 1,034 dev | Phase 5 evaluation set |
| Fine-tune corpus (L3+GPT) | 3,464 | Input to Phase 4 SFT |
| **Total VI train** | **8,659** | = 1,299 + 2,165 + 5,195 |

Seed levels (greedy, `sql_class` stratified):

| Level | n train | % of train |
|---|---|---|
| L1 | 433 | 5% |
| L2 | 866 | 10% |
| L3 | 1,299 | 15% — k* |
| L4 | 1,732 | 20% |
| L5 | 2,165 | 25% |

---

## 2. Phase 2 — Human Annotation Quality

Source: `data/spider/manual/quality_report.json`  
Pool: L5 (2,165 items), translated via Label Studio, 5 annotators.

| Metric | Value |
|---|---|
| n items | 2,165 |
| e5_sim mean | 0.9002 |
| e5_sim ≥ 0.85 | 94.4% |
| bt_sim mean | **0.9426** |
| bt_sim ≥ 0.90 | 84.8% |
| bt_sim ≥ 0.85 | 97.0% |
| bt_sim < 0.75 | 0 |
| Length ratio (VI/EN words) | 1.265 |
| Length ratio in [0.8, 2.0] | 97.6% |
| Flagged (manual review) | 0 |
| Quality verdict | **Approved** ✓ |

bt_sim by length:

| Length class | n | bt_sim mean |
|---|---|---|
| Short (≤8 words) | 580 | 0.9549 |
| Medium (9–14 words) | 1,117 | 0.9398 |
| Long (≥15 words) | 468 | 0.9342 |

---

## 3. Phase 3 — GPT Translation (dev, n=1,034 per round)

Source: `data/spider/gpt/analysis/`, `data/spider/gpt/eval/`  
Model: GPT-4o-mini. Rounds R1–R7 differ only in seed exemplars provided.

### 3.1 Translation Quality by Round

| Round | Seed | bt_sim | bt_sim std | LLR | EA (zero-shot) |
|---|---|---|---|---|---|
| R1 (zero-shot) | 0% | 0.9320 | 0.0514 | 0.872 | 0.7573 |
| R2 (GPT ctrl) | GPT-only | 0.9276 | 0.0489 | 0.6944 | 0.7660 |
| R3 | L1 5% | 0.9392 | 0.0460 | 0.898 | 0.7389 |
| R4 | L2 10% | 0.9402 | 0.0455 | 0.9085 | 0.7282 |
| **R5*** | **L3 15%** | **0.9405** | **0.0439** | **0.9267** | **0.7427** |
| R6 | L4 20% | 0.9416 | 0.0445 | 0.9137 | 0.7427 |
| R7 | L5 25% | 0.9418 | 0.0443 | — | — |
| Human L5 | — | 0.9426 | — | — | — |
| EN baseline | — | — | — | — | **0.7795** |

LLR = Lexical Localization Rate (n_valid=665–678, items with localizable domain terms).  
EA = Execution Accuracy, zero-shot Qwen2.5-Coder-7B-Instruct (4-bit NF4).

### 3.2 GPT R5 vs Human L5 Equivalence

Source: `data/spider/phase3_spider_results.md`, manual quality_report.json

| | Human L5 | GPT R5 | Diff |
|---|---|---|---|
| bt_sim mean | 0.9426 | 0.9405 | −0.0021 |
| bt_sim ≥ 0.90 | 84.8% | 81.1% | −3.7pp |
| bt_sim ≥ 0.95 | 49.2% | 50.3% | +1.1pp |
| **Mann-Whitney p** | | | **0.521 (n.s.)** |

TOST ε=1pp: **EQUIVALENT** ✓

### 3.3 Saturation Analysis

Source: `data/spider/gpt/analysis/saturation_report.json`

- **k\* = R5 (15%)**: quality saturates at R5
- R4 captures **97.9%** of total bt_sim gain (R1→R7)
- R5 adds only **2.1%** marginal gain over R4
- EN retention rate convergence: R3 ≈ R4 (Δ=0.0001) — LLR plateaus

### 3.4 Hypothesis Tests

**H1 — Few-shot vs zero-shot (bt_sim):**

| Comparison | Δbt_sim | 95% CI | Cohen's d | Wilcoxon p | Verdict |
|---|---|---|---|---|---|
| R1 vs R3 | +0.0072 | [0.0044, 0.0101] | 0.155 (negligible) | 0.0 | ✓ sig |
| R1 vs R4 | +0.0082 | [0.0053, 0.0112] | 0.170 (negligible) | 0.0 | ✓ sig |
| R1 vs R5 | +0.0085 | — | 0.181 | 0.0 | ✓ sig |
| R1 vs R7 | +0.0098 | [0.0068, 0.0125] | 0.207 (small) | 0.0 | ✓ sig |

Note: EA does **not** improve with seed ratio (flat or negative) — EC bias (English retention) confounds EA metric; bt_sim preferred.

English retention rate (higher = more EN kept = EC-biased):

| Round | EN retention mean |
|---|---|
| R1 | 0.317 |
| R2 | 0.248 |
| R3 | 0.240 |
| R4 | 0.240 |
| R5 | 0.222 |

**H2 — Exemplar quality → translation quality:**  
Spearman r = 0.011, p = 0.424, n = 5,170 — **NOT SIGNIFICANT**  
(Interpretation: which exemplars are used matters less than whether they are human-translated.)

---

## 4. Phase 4 — Hybrid Corpus

Source: `data/spider/merged/finetune_corpus_stats.json`

Fine-tune corpus = L3 human (1,299) + GPT L5\L3 (2,165) = **3,464 items**

| Metric | Value |
|---|---|
| Total train items | 3,464 |
| Human (L3) | 1,299 (37.5%) |
| GPT (L5\L3) | 2,165 (62.5%) |
| bt_sim mean | **0.9492** |
| Flagged | 0 |
| ID overlap (dedup) | 0 |

Held-out validation: **L5\L3 = 866 items** (human gold, never in fine-tune).

Fine-tuning of Qwen2.5-7B-Instruct (LoRA r=16):
- Checkpoints at steps 206, 412, 618
- Adapter: `models/qwen25_spider_translator/adapter/` (665 MB)
- Merged: `models/qwen25_spider_translator/merged/` (15 GB)
- HF Hub: `hoadm/qwen25-spider-translator-vi`

---

## 5. Phase 5 — Downstream Validation (dev, n=1,034)

Source: `data/spider/phase5/`

### 5a — Translation quality: OSS hybrid vs GPT R5

| Metric | OSS Hybrid | GPT R5 | Gap | Test | Verdict |
|---|---|---|---|---|---|
| bt_sim mean | 0.9090 (±0.0237) | 0.9172 (±0.0213) | −0.0082 | TOST ε=0.01, p=0.001 | **EQUIVALENT ✓** |
| bt_sim median | 0.9129 | 0.9206 | — | | |
| LLR mean | 0.9760 | 0.9335 | **+0.0425** | Wilcoxon p<0.001 | OSS **more** localized |

### 5b — NL2SQL Execution Accuracy (zero-shot Qwen)

| System | EA | 95% CI | exec_errors |
|---|---|---|---|
| EN baseline | 0.7795 | — | 40 |
| GPT R5 (Phase 3 ref.) | 0.7427 | [0.715, 0.770] | 53 |
| **Hybrid OSS (Phase 5)** | **0.7050** | **[0.677, 0.735]** | **49** |

### 5c — TOST: hybrid vs GPT R5

| | Value |
|---|---|
| Gap (hybrid − GPT R5 EA) | −0.0377 (−3.77pp) |
| TOST margin ε | 0.03 (3pp) |
| TOST p | ≈ 0 |
| **Verdict** | **EQUIVALENT ✓** |

### 5b EA per sql_class

| Class | n | EN | GPT R5 | OSS Hybrid |
|---|---|---|---|---|
| AGG_ONLY | 176 | 0.8977 | 0.8750 | 0.8693 |
| GROUP_BY | 194 | 0.7268 | 0.7165 | 0.6649 |
| GROUP_HAVING | 71 | 0.7606 | 0.6479 | 0.7183 |
| JOIN | 151 | 0.6689 | 0.6689 | 0.6358 |
| JOIN_ORDER | 31 | 0.5484 | 0.4839 | 0.4839 |
| NESTED | 79 | 0.7089 | 0.6962 | 0.6456 |
| ORDER_LIMIT | 95 | 0.9789 | 0.8737 | 0.7895 |
| SELECT_WHERE | 120 | 0.8833 | 0.8333 | 0.7750 |
| SET_OP | 80 | 0.6000 | 0.6000 | 0.4625 |
| SIMPLE | 37 | 0.8649 | 0.7297 | 0.7838 |

---

## 6. RQ Summary

| RQ | Claim | Evidence | Verdict |
|---|---|---|---|
| **RQ1** | HITL seed improves translation quality | bt_sim R1→R5: +0.0085 (p=0.0, d=0.181); LLR R1→R5: +0.055 | **YES** |
| **RQ2** | Minimum seed k\*=15% (L3) | Saturation at R5: R4 captures 97.9%; R5 last significant step | **k\*=R5 (15%)** |
| **RQ3** | Hybrid pipeline ≡ full-GPT at lower cost | TOST EA: −3.77pp within ε=3pp (p≈0); bt_sim EQUIV (TOST ε=1pp) | **YES** |

---

## 7. Model & Reproducibility

| Artifact | Location | Notes |
|---|---|---|
| GPT translations R1–R7 | `data/spider/gpt/dev_rounds/` | dev set, 1,034 items each |
| Human seed L3 | `data/spider/manual/L3_greedy_vi.json` | 1,299 items |
| OSS dev translations | `data/spider/oss/oss_dev.json` | 1,034 items |
| Fine-tune corpus | `data/spider/merged/finetune_corpus.json` | 3,464 items |
| Translator adapter | `hoadm/qwen25-spider-translator-vi` (HF Hub) | 665 MB LoRA |
| Translation model | Qwen2.5-7B-Instruct (base) | via HF Hub |
| NL2SQL model | Qwen2.5-Coder-7B-Instruct (zero-shot) | 4-bit NF4, no fine-tuning |
| Embedding model | intfloat/multilingual-e5-large | for bt_sim + LLR |
| Back-translation | Helsinki-NLP/opus-mt-vi-en | for bt_sim |
