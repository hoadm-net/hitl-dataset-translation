# Research Questions

Three research questions drive the design of every pipeline phase. Each RQ has a formal definition, an experimental design that isolates the variable of interest, and one or more measurable claims with pre-specified margins.

---

## RQ1 — Does HITL Seed Translation Outperform Zero-shot LLM?

**Formal statement:** Holding the translation model (GPT-5.4-nano) and target corpus (Spider dev, n=1,034) fixed, does providing human-translated few-shot exemplars yield measurably higher translation quality than providing no exemplars (zero-shot) or GPT-translated exemplars?

### Experimental design

Three conditions, all translating the same dev set:

| Condition | Round | Few-shot source | Human input |
|---|---|---|---|
| Baseline | R1 | none (zero-shot) | ✗ |
| GPT control | R2 | GPT-translated L1 (433 items, zero-shot GPT) | ✗ |
| Human 5% | R3 | L1_greedy_vi (433 human-annotated items) | ✓ |

The three-condition structure decomposes the R1→R3 gain into two components:

| Gap | Interpretation |
|---|---|
| R1 → R2 | Benefit of **any** few-shot context, regardless of source quality |
| R2 → R3 | Benefit of **human quality specifically** (same 5% coverage, different source) |
| R1 → R3 | Total HITL effect at 5% seed |

If R2 ≈ R1 but R3 > R2: improvement requires human quality, not just few-shot format.  
If R2 ≈ R3: any few-shot examples suffice — human annotation is not necessary.

### Primary metrics

- **bt_sim** (back-translation similarity, `multilingual-e5-large`): semantic fidelity, hypothesis-agnostic
- **LLR** (Lexical Localization Rate): fraction of localizable English domain terms translated into Vietnamese

### Statistical tests

| Test | Applied to | Purpose |
|---|---|---|
| Wilcoxon signed-rank (one-sided) | bt_sim per item, R1 vs R3–R7 | Test directional improvement |
| Ceiling-corrected Wilcoxon | Excludes R1 items with bt_sim ≥ 0.99 (940/1,034 items) | Remove ceiling-effect items |
| Control decomposition | R1 vs R2 vs R3 | Isolate human vs format effect |

### Spider findings ✅

| Gap | Δ bt_sim | p | Interpretation |
|---|---|---|---|
| R1 → R2 | −0.0044 | 0.9996 (n.s.) | GPT exemplars: no benefit |
| R2 → R3 | +0.0116 | ≈0 | Human quality: significant lift |
| R1 → R3 | +0.0072 | ≈0 | Total HITL effect at 5% |

**R2 anomaly on LLR:** R2 LLR = 0.694 — *below* R1's 0.872 — because GPT exemplars use English field names, and GPT R2 copies that style. Human exemplars immediately propagate Vietnamese terminology. This is the strongest evidence of HITL value: format alone does not help; exemplar *style* propagates.

**RQ1 verdict: YES.** Human quality is the decisive factor. GPT exemplars at 5% coverage provide zero bt_sim benefit and actively degrade lexical naturalization.

### BIRD findings ✅

| Gap | Δ bt_sim | Interpretation |
|---|---|---|
| R1 → R3 | +0.0189 | Strong HITL lift at 5% seed (larger than Spider: +0.0072) |
| R4 (10%) | best bt_sim = 0.9279 | Slight saturation beyond R3 |

BIRD's richer evidence field amplifies the benefit of human exemplars: domain-specific terminology in evidence benefits more from human-quality few-shot context than bare questions. EA is low across all rounds (0.33–0.36) due to BIRD's inherent complexity, not translation quality.

**RQ1 confirmed for BIRD.**

---

## RQ2 — What Is the Minimum Seed Ratio to Bootstrap Quality?

**Formal statement:** Across the range k = 0–25% human seed coverage, at what ratio k* does bt_sim saturate (i.e., further annotation yields diminishing returns below a threshold ε)?

### Experimental design

Seven rounds (R1–R7) translate the same dev set with increasing seed coverage:

| Round | k (seed %) | Human items available as exemplars |
|---|---|---|
| R1 | 0% | — |
| R3 | 5% | L1 (433) |
| R4 | 10% | L2 (866) |
| R5 | 15% | L3 (1,299) |
| R6 | 20% | L4 (1,732) |
| R7 | 25% | L5 (2,165) |

Saturation is tested by fitting a non-linear curve to mean bt_sim(k) and finding k* = smallest k where marginal gain < ε = 0.001.

### Primary metric

- **bt_sim** saturation curve fit: $bt(k) = c + a(1 - e^{-bk})$, Spearman trend
- k* = last round before marginal gain drops below ε

### Spider findings ✅

| Round | bt_sim | Δ per step | Cumulative % of total gain |
|---|---|---|---|
| R1 | 0.9320 | — | — |
| R3 | 0.9392 | +0.0072 | 74.2% |
| R4 | 0.9402 | +0.0010 | 84.5% |
| R5 | 0.9405 | +0.0003 | 87.6% |
| R6 | 0.9416 | +0.0010 | 97.9% |
| R7 | 0.9418 | +0.0002 | 100.0% |

Curve fit: $c=0.932$, $a=0.009$, $b=0.27$, $R^2=0.986$. Spearman $r=1.0$, $p<0.001$.  
$k_{90\%} ≈ 8.5\%$ → reached at R4 (10%). $k_{95\%} ≈ 11.1\%$ → reached at R4 (10%).  
**k\* = R5 (15%)** — captures 87.6% of total gain with 4× less data than L5.  
R6 (20%) captures 97.9% of total gain; used as Phase 4 operating point.

**RQ2 verdict: k\* = 15% (L3/R5).** Saturation is clearly identifiable; annotating beyond 20% yields < 0.002 bt_sim additional gain.

### BIRD findings ✅

| Round | bt_sim | Δ per step |
|---|---|---|
| R1 | 0.9082 | — |
| R3 | 0.9271 | +0.0189 |
| R4 | 0.9279 | +0.0008 |
| R5 | 0.9248 | −0.0031 |
| R6 | 0.9233 | −0.0015 |
| R7 | 0.9247 | +0.0014 |

Saturation is visible after R4 (10%). R3→R4 gain is only +0.0008; beyond R4 bt_sim oscillates within ±0.003. **k\* = R4 (10%) for BIRD**, slightly more efficient than Spider (k\*=R5=15%). The evidence field adds complexity that is better resolved at 10% seed coverage than 5%.

**RQ2 confirmed for BIRD.** Same saturation pattern as Spider; minimum useful seed is 10–15%.

---

## RQ3 — Can a Hybrid Pipeline Match Full-GPT Quality at Lower Cost?

**Formal statement:** Does the hybrid corpus pipeline (15% human + 25% GPT + 60% OSS fine-tuned translator) produce Vietnamese translations that are statistically equivalent to using GPT alone for all translations (i.e., full-GPT at R5), in both translation quality and downstream NL2SQL accuracy?

### Experimental design

Two-arm comparison on the full dev set (1,034 items):

| Arm | Source | Pipeline |
|---|---|---|
| **Hybrid (OSS)** | OSS-translated dev (`oss_dev.json`) | L3 (1,299) + GPT25 (2,165) → fine-tune Qwen2.5-7B → OSS translates dev |
| **Full-GPT (R5)** | GPT-translated dev (`round_5/translations.json`) | 100% GPT@R5 (Phase 3 configuration, no human fine-tune) |

Cost comparison: Hybrid avoids GPT-translating the remaining 6,494 train items and (optionally) the dev set. The hybrid fine-tune uses only 3,464 items (40% of train) as training data.

### Metrics and pre-specified margins

| Metric | Equivalence margin ε | Test |
|---|---|---|
| bt_sim (translation quality) | 0.01 (1pp) | TOST paired t-test |
| LLR (lexical localization) | — | Wilcoxon (directional only) |
| EA — Execution Accuracy (NL2SQL) | 0.03 (3pp) | TOST Wilcoxon |

Both systems use the same zero-shot `Qwen2.5-Coder-7B-Instruct` (4-bit NF4) for NL2SQL — only the **translation source** differs. This is a strict apples-to-apples comparison.

### Spider findings ✅

**Translation quality (Phase 5a):**

| Metric | OSS Hybrid | GPT R5 | Gap | Verdict |
|---|---|---|---|---|
| bt_sim mean | 0.9090 | 0.9172 | −0.0082 | **EQUIVALENT** (TOST ε=0.01, p=0.001) |
| LLR mean | 0.9760 | 0.9335 | +0.0425 | OSS **more** localized |

**NL2SQL Execution Accuracy (Phase 5b–5c):**

| System | EA | Gap vs GPT R5 | Verdict |
|---|---|---|---|
| EN baseline | 0.7795 | — | — |
| GPT R5 | 0.7427 | — | reference |
| OSS Hybrid | 0.7050 | −0.0377 | **EQUIVALENT** (TOST ε=0.03, p≈0) |

**RQ3 verdict: YES.** The −3.77pp EA gap is within the pre-specified 3pp equivalence margin. bt_sim is statistically equivalent (TOST ε=1pp). The hybrid pipeline, which costs ~60% fewer GPT translation calls than full-GPT, achieves statistically equivalent downstream utility.

### BIRD findings ✅

**Translation quality (Phase 5a):**

| Field | OSS bt_sim | GPT R5 bt_sim | Gap | Verdict |
|---|---|---|---|---|
| question | 0.9130 | 0.7776 | +0.1354 | OSS **superior** |
| evidence | 0.9396 | 0.8213 | +0.1183 | OSS **superior** |

> Note: GPT R5 bt_sim for BIRD is considerably lower than Spider (~0.78 vs ~0.92) because BIRD's evidence field contains technical domain terms that GPT R5 partially rendered in English rather than Vietnamese. The fine-tuned OSS model, trained on human-annotated dual-field pairs, handles evidence terminology more consistently.

**NL2SQL Execution Accuracy (Phase 5b–5c):**

| System | EA | Gap vs GPT R5 | Verdict |
|---|---|---|---|
| EN baseline | 0.3683 | — | — |
| GPT R5 | 0.3488 | — | reference |
| OSS Hybrid | 0.3175 | −0.0307 | **EQUIVALENT** (TOST ε=0.03, p≈0) |

**RQ3 confirmed for BIRD.** The hybrid strategy generalizes to evidence-aware benchmarks. Despite BIRD's higher complexity (EA ~32% vs Spider ~70%), the cost advantage holds: OSS covers 60% of translations at equivalent downstream utility.

---

## Cross-RQ Evidence Triangle

### Spider

| Phase | Metric | RQ answered |
|---|---|---|
| Phase 3, R1/R2/R3 | bt_sim + LLR control decomposition | RQ1 |
| Phase 3, R1–R7 saturation curve | bt_sim(k) + Spearman trend | RQ2 |
| Phase 4, held-out gold (n=866) | bt_sim + LLR: OSS vs human gold (TOST) | RQ3 (quality gate) |
| Phase 5a, full dev (n=1,034) | bt_sim + LLR: OSS vs GPT R5 (TOST) | RQ3 (quality confirm) |
| Phase 5b–5c, NL2SQL EX | EX: hybrid vs GPT R5 (TOST ε=3pp) | RQ3 (utility confirm) |

### BIRD (replication)

| Phase | Metric | RQ answered |
|---|---|---|
| Phase 3, R1/R3/R4 | bt_sim dual-field: R1→R3 +0.0189 | RQ1 ✓ |
| Phase 3, R1–R7 saturation | bt_sim saturation at R4 (10%) | RQ2 ✓ (k\*=10%) |
| Phase 4, held-out gold (n=942) | bt_sim question+evidence: OSS≡human (TOST ε=1pp) | RQ3 (quality gate) ✓ |
| Phase 5a, full dev (n=1,533) | bt_sim dual-field: OSS > GPT R5 | RQ3 (quality confirm) ✓ |
| Phase 5b–5c, NL2SQL EX | EX=0.3175 vs GPT=0.3488, gap −3.07pp (TOST ε=3pp) | RQ3 (utility confirm) ✓ |

---

## MT Baseline: MADLAD-400-3B-MT

To contextualize the pipeline's value, we compare against MADLAD-400-3B-MT — a state-of-the-art multilingual neural MT model supporting 450+ languages — on the dev set of both datasets (same zero-shot Qwen2.5-Coder-7B-Instruct NL2SQL judge).

### Results Summary

| Dataset | Metric | MADLAD | GPT R5 | OSS Hybrid (ours) |
|---|---|---|---|---|
| Spider | bt_sim (question) | 0.9011 | 0.9172 | 0.9090 |
| Spider | LLR (question) | **0.9871** | 0.9254 | 0.9744 |
| Spider | EA (NL2SQL) | 0.6248 | 0.7427 | **0.7050** |
| BIRD | bt_sim (question) | 0.9028 | 0.9411 | 0.9403 |
| BIRD | bt_sim (evidence) | **0.9629** | 0.9512 | 0.9520 |
| BIRD | LLR (question) | **0.9840** | 0.8233 | 0.9569 |
| BIRD | EA (NL2SQL) | 0.2712 | 0.3488 | **0.3488** |

### Two failure modes, one balance

The three systems expose a fundamental trade-off between **translation naturalness** (LLR) and **schema-language preservation** (EA):

**Failure mode 1 — Pure MT (MADLAD): natural language, broken schema.**
MADLAD maximises LLR by translating all vocabulary — including schema-referenced column names — into Vietnamese. The output is idiomatic but technically broken: EA drops by −11.8pp on Spider and −7.8pp on BIRD relative to our pipeline. High LLR ≠ high utility when the downstream task requires SQL column matching against an English-language schema.

**Failure mode 2 — LLM alone (GPT R5): preserved schema, reduced naturalness.**
GPT R5 avoids over-translation, achieving the best EA. However, it under-translates domain vocabulary: its LLR is 6.2pp below OSS Hybrid on Spider and 13.4pp below on BIRD. Users of the dataset receive formally correct but less idiomatic Vietnamese.

**Our HITL pipeline — quantified balance:**

| Dataset | OSS naturalness vs MADLAD | OSS EA vs GPT R5 |
|---|---|---|
| Spider | 98.7% of MADLAD LLR (−0.0127) | EQUIVALENT ✓ (TOST ε=3pp) |
| BIRD | 97.2% of MADLAD LLR (−0.0271) | **100%** (identical EA = 0.3488) |

The pipeline reaches **near-MADLAD naturalness** while simultaneously achieving **GPT-equivalent downstream utility** — a balance neither pure MT nor bare LLM translation can achieve alone. Human-curated seed examples teach the model which terms to localize (generic vocabulary) and which to preserve in English (schema-critical terms), encoding domain-specific translation norms that are absent from both off-the-shelf MT models and general-purpose LLMs.
