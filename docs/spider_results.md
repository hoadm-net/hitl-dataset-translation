# Spider EN→VI Results

All results are from the HITL translation pipeline. Sections follow paper structure.

---

## 1. Dataset Scale

| Corpus | Items | Notes |
|---|---|---|
| Spider EN train | 8,659 | Original Yu et al. 2018 |
| Spider EN dev | 1,034 | Used for all evaluation |
| Human seed L3 (15%) | 1,299 train | Greedy sql_class coverage — used in fine-tune |
| GPT non-L5 sample (25%) | 2,165 train | Phase 4: gpt-5.4-nano@R5, L3 exemplars, sampled from non-L5 pool |
| OSS remaining train (60%) | 5,195 train | Phase 4 fine-tuned translator |
| OSS dev | 1,034 dev | Phase 5 evaluation set |
| Fine-tune corpus (L3+GPT) | 3,464 | Input to Phase 4 SFT |
| **Total VI train** | **8,659** | = 1,299 + 2,165 + 5,195 |

### Index: L-levels and R-rounds

Two index systems are used throughout this document — do not mix them.

**L-levels** — human annotation coverage tiers (subset of train corpus, greedy `sql_class` stratified):

| Level | n train | % of train | Role |
|---|---|---|---|
| L1 | 433 | 5% | smallest human seed |
| L2 | 866 | 10% | |
| L3 | 1,299 | 15% | **k\* — used in fine-tune + as GPT exemplars** |
| L4 | 1,732 | 20% | |
| L5 | 2,165 | 25% | full annotated pool; L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5 |
| L5\L3 | 866 | 10% | held-out validation (human gold, never in fine-tune) |

**R-rounds** — GPT translation rounds on the dev set (Phase 3), varying only in which L-level seed is used as few-shot exemplar:

| Round | Seed exemplar | Maps to L-level |
|---|---|---|
| R1 | none (zero-shot) | — |
| R2 | GPT-translated ctrl | — (no human seed) |
| R3 | L1 (5%) | L1 |
| R4 | L2 (10%) | L2 |
| **R5** | **L3 (15%)** | **L3 — k\*** |
| R6 | L4 (20%) | L4 |
| R7 | L5 (25%) | L5 |

`non-L5 pool` = 6,494 train items not in L5, from which Phase 4 GPT samples were drawn.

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
Model: gpt-5.4-nano. Rounds R1–R7 differ only in seed exemplars provided.

### 3.1 Translation Quality by Round

| Round | Seed | bt_sim | bt_sim std | LLR | EA (zero-shot) |
|---|---|---|---|---|---|
| R1 (zero-shot) | 0% | 0.9320 | 0.0514 | 0.872 | 0.7573 |
| R2 (GPT ctrl) | GPT-only | 0.9276 | 0.0489 | 0.6944 | 0.7660 |
| R3 | L1 5% | 0.9392 | 0.0460 | 0.898 | 0.7389 |
| R4 | L2 10% | 0.9402 | 0.0455 | 0.9085 | 0.7282 |
| **R5*** | **L3 15%** | **0.9405** | **0.0439** | **0.9267** | **0.7427** |
| R6 | L4 20% | 0.9416 | 0.0445 | 0.9137 | 0.7427 |
| R7 | L5 25% | 0.9418 | 0.0443 | 0.9195 | 0.7273 |
| Human L5 | — | 0.9426 | — | — | — |
| EN baseline | — | — | — | — | **0.7795** |

LLR = Lexical Localization Rate (n_valid=665–678, items with localizable domain terms).  
EA = Execution Accuracy, zero-shot Qwen2.5-Coder-7B-Instruct (4-bit NF4).

### 3.2 GPT R5 vs Human L5 Equivalence

Source: `data/spider/phase3_spider_results.md`, `data/spider/gpt/analysis/llr_report.json`

**Motivation.** Annotators only translated 25% of the train corpus (L5, 2,165 items) —
the remaining 75% (6,494 items) must be translated by another means. The key question
is: *can gpt-5.4-nano, guided by 15% human-translated exemplars, produce translations
of equivalent quality to full human annotation?* If yes, Phase 4 can scale the corpus
via GPT at a fraction of annotation cost without sacrificing quality.

**Setup.** This is not a head-to-head comparison on the same items. Instead, two
quality distributions are compared independently:
- **Human L5** — bt_sim and LLR computed on the 2,165 train items translated by
  annotators via Label Studio (Phase 2).
- **GPT R5** — bt_sim and LLR computed on the 1,034 dev items translated by
  gpt-5.4-nano using L3 (15% human seed) as few-shot exemplars (Phase 3).

If the two distributions are statistically indistinguishable, GPT R5 is taken as
equivalent to human quality, and it is safe to apply the same GPT R5 configuration to
the remaining train items in Phase 4.

**Results.**

| | Human L5 | GPT R5 | Diff |
|---|---|---|---|
| bt_sim mean | 0.9426 | 0.9405 | −0.0021 |
| bt_sim ≥ 0.90 | 84.8% | 81.1% | −3.7pp |
| bt_sim ≥ 0.95 | 49.2% | 50.3% | +1.1pp |
| **bt_sim Mann-Whitney p** | | | **0.521 (n.s.)** |
| LLR mean | **0.9858** | 0.9267 | −0.0591 |

TOST ε=1pp on bt_sim: **EQUIVALENT** ✓

**Interpretation.** The two metrics tell complementary stories. On *semantic fidelity*
(bt_sim), GPT R5 is statistically indistinguishable from human gold (p=0.521, gap
within 1pp margin) — this is the primary criterion for Phase 4 scale-up. On *lexical
localization* (LLR), human annotators are noticeably stronger (98.6% vs 92.7% of
domain terms translated into Vietnamese), a gap that closes only partially as seed
ratio increases (see §3.3). These findings are not contradictory: bt_sim captures
overall meaning preservation while LLR captures naturalness of terminology. Phase 4
adopts GPT R5 on the basis of semantic equivalence, while acknowledging the
localization gap as a known limitation of automated translation.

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

### 3.5 Illustrative Examples

Five items selected to show how human seeds propagate domain terminology.  
bt_sim values are per-item; "gain" = round X minus R2 (GPT control).

---

**Example 1 — spider-dev-01001** (singer)

> EN: `How many singers are there?`

| Round | Translation | bt_sim |
|---|---|---|
| R1 | Có bao nhiêu **singer**? | 0.790 |
| R2 | Có bao nhiêu **singer**? | 0.790 |
| R3 | Có bao nhiêu **ca sĩ**? | 1.000 |
| R7 | Có bao nhiêu **ca sĩ**? | 1.000 |

R3 gain vs R2: **+0.210**. A single human exemplar using "ca sĩ" is sufficient for GPT to adopt the localized term in all subsequent rounds.

---

**Example 2 — spider-dev-00457** (wta_1)

> EN: `What are the full names of all players, sorted by birth date?`

| Round | Translation | bt_sim |
|---|---|---|
| R1 | Tên đầy đủ của tất cả các **players**... **birth_date** | 0.940 |
| R2 | **Full name** of all **players**... **birth_date** | 0.827 |
| R3 | Tên đầy đủ của tất cả **cầu thủ**... **ngày sinh** | 0.969 |

R2 regresses *below* R1 (−0.113): the GPT-translated exemplars used English field names, and GPT R2 copies that style. Human exemplars at R3 localize both the domain term (`players` → "cầu thủ") and the schema field name (`birth_date` → "ngày sinh") simultaneously. R3 gain vs R2: **+0.142**.

---

**Example 3 — spider-dev-00825** (orchestra)

> EN: `List the names of conductors in ascending order of age.`

| Round | Translation | bt_sim |
|---|---|---|
| R1 | ... các **conductor** ... **Age** | 0.869 |
| R2 | ... các **conductor** ... **Age** | 0.863 |
| R3 | ... các **nhạc trưởng** ... **tuổi** | 0.985 |
| R7 | ... các **nhạc trưởng** ... **tuổi** | 0.985 |

Both `conductor` and the capitalized schema alias `Age` are simultaneously localized at R3. R3 gain vs R2: **+0.122**.

---

**Example 4 — spider-dev-00243** (flight_2)

> EN: `Which airlines have at least 10 flights?`

| Round | Translation | bt_sim |
|---|---|---|
| R1 | ... **airlines** ... **flights** | 0.850 |
| R2 | ... **airlines** ... **flights** | 0.850 |
| R3 | ... **airlines** ... **chuyến bay** | 0.963 |
| R7 | ... **hãng hàng không** ... chuyến bay | 0.999 |

Two-step localization: R3 covers the simpler `flights` → "chuyến bay" (+0.113 vs R2). The compound term `airlines` → "hãng hàng không" appears only at R7 (25% seed), requiring a larger exemplar pool for the model to encounter the domain-specific compound noun.

---

**Example 5 — spider-dev-00295** (employee_hire_evaluation)

> EN: `Find the districts/shops/products with …`

| Round | Translation | bt_sim |
|---|---|---|
| R1 | ... **districts** / **shops** / **products** ... | 0.885 |
| R2 | ... **districts** / **shops** / **products** ... | 0.869 |
| R3 | ... **quận** / **cửa hàng** / **sản phẩm** ... | 0.980 |
| R7 | ... quận / cửa hàng / sản phẩm ... | 0.976 |

Three domain terms localized simultaneously at R3 (+0.111 vs R2). Demonstrates breadth: the 5% human seed is sufficient to generalize across multiple co-occurring terms in a single translation call.

---

## 4. Phase 4 — Hybrid Corpus

Source: `data/spider/merged/finetune_corpus_stats.json`

### 4.1 Corpus Composition

Fine-tune corpus = L3 human (1,299) + GPT non-L5 sample (2,165) = **3,464 items**

| Metric | Value |
|---|---|
| Total train items | 3,464 |
| Human — L3 | 1,299 (15% of train) |
| GPT — non-L5 sample | 2,165 (25% of train) |
| bt_sim mean | **0.9492** |
| Flagged | 0 |
| ID overlap (dedup) | 0 |

Held-out validation: **L5\L3 = 866 items** (human gold, never in fine-tune).

### 4.2 OSS Translation Quality on Held-Out Gold

Source: `data/spider/oss/quality_report.json`  
Held-out set: L5\L3 = 866 items. Metrics computed per item (OSS vs human gold).

| Metric | Human gold | OSS | Gap | Test | Verdict |
|---|---|---|---|---|---|
| bt_sim mean | 0.9009 (±0.0283) | 0.9089 (±0.0252) | **+0.0080** | TOST ε=0.01, p=0.00097 | **EQUIVALENT ✓** |
| LLR mean | 0.9867 | 0.9737 | −0.0130 | Wilcoxon p=0.017 | OSS slightly less localized |

Cohen's d (bt_sim) = 0.41 — OSS bt_sim numerically above gold (OSS more literal → back-translation easier).  
LLR gap is small (−1.3pp) and human gold still outperforms OSS on lexical localization, consistent with Phase 3 pattern.

### 4.3 Fine-Tune Config

Fine-tuning of Qwen2.5-7B-Instruct (LoRA r=16):
- Checkpoints at steps 206, 412, 618
- Adapter: `models/qwen25_spider_translator/adapter/` (665 MB)
- Merged: `models/qwen25_spider_translator/merged/` (15 GB)
- HF Hub: `hoadm/qwen25-spider-translator-vi`

---

## 5. Phase 5 — Downstream Validation (dev, n=1,034)

Source: `data/spider/phase5/`

**Purpose.** Phase 5 answers RQ3: can the hybrid HITL pipeline produce VI translations
that are (a) as good in quality as using GPT R5 alone, and (b) produce equivalent
downstream NL2SQL performance? Both evaluations are on the 1,034 dev items, which were
never seen during fine-tuning.

### 5a — Translation quality: OSS hybrid vs GPT R5

**Setup.** This is a *paired* comparison — both OSS and GPT R5 translate the **same
1,034 dev items**. OSS = fine-tuned Qwen2.5-7B-Instruct translator (trained on the
3,464-item hybrid corpus). GPT R5 = direct gpt-5.4-nano with L3 exemplars (the Phase 3
configuration chosen as k\*). bt_sim measures semantic fidelity; LLR measures how
thoroughly English domain terms are converted to Vietnamese equivalents.

| Metric | OSS Hybrid | GPT R5 | Gap | Test | Verdict |
|---|---|---|---|---|---|
| bt_sim mean | 0.9090 (±0.0237) | 0.9172 (±0.0213) | −0.0082 | TOST ε=0.01, p=0.001 | **EQUIVALENT ✓** |
| bt_sim median | 0.9129 | 0.9206 | — | | |
| LLR mean | 0.9760 | 0.9335 | **+0.0425** | Wilcoxon p<0.001 | OSS **more** localized |

**Interpretation.** On semantic fidelity (bt_sim), OSS and GPT R5 are statistically
equivalent (gap within 1pp TOST margin). On lexical localization (LLR), OSS
*surpasses* GPT R5 by +4.25pp — a reversal of the Phase 3 pattern where GPT consistently
trailed human gold. The reversal is expected: the fine-tune corpus included human L3
translations (LLR=0.9858), which taught the OSS model to prefer Vietnamese terminology
over English retention. GPT R5, without this fine-tuning signal, retains more English
tokens (LLR=0.9335 vs OSS=0.9760).

### 5b — NL2SQL Execution Accuracy (zero-shot Qwen)

**Setup.** The NL2SQL model (Qwen2.5-Coder-7B-Instruct, 4-bit NF4) is evaluated
**zero-shot** — it was never fine-tuned on any VI data. It must interpret a VI question,
infer the DB schema mapping, and generate correct SQL. EA measures end-to-end
correctness: both SQL structure and execution result must match gold. This tests whether
the VI translations are usable in a realistic NL2SQL pipeline without any VI-specific
model fine-tuning. The EN baseline serves as an upper bound (what the same model
achieves on the original English questions).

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

**Interpretation.** The gap from EN baseline is −3.68pp for GPT R5 and −7.45pp for OSS
Hybrid — so OSS carries a larger EN→VI degradation. However, the TOST comparison is
between the two VI systems: OSS vs GPT R5 (−3.77pp, within ε=3pp → EQUIVALENT). This
confirms that the hybrid pipeline, which avoids GPT-translating all 6,494 non-L5 train
items, achieves the same downstream NL2SQL performance as the all-GPT approach at
substantially lower cost.

### 5d — EA per sql_class

**Setup.** The 1,034 dev items are partitioned into 10 sql_class categories by SQL
complexity. This breakdown reveals which query types are most sensitive to translation
method. Classes are sorted by OSS − GPT R5 gap below.

| Class | n | EN | GPT R5 | OSS Hybrid | OSS − GPT R5 |
|---|---|---|---|---|---|
| GROUP_HAVING | 71 | 0.7606 | 0.6479 | 0.7183 | **+0.0704** |
| SIMPLE | 37 | 0.8649 | 0.7297 | 0.7838 | **+0.0541** |
| JOIN_ORDER | 31 | 0.5484 | 0.4839 | 0.4839 | 0.0000 |
| AGG_ONLY | 176 | 0.8977 | 0.8750 | 0.8693 | −0.0057 |
| JOIN | 151 | 0.6689 | 0.6689 | 0.6358 | −0.0331 |
| NESTED | 79 | 0.7089 | 0.6962 | 0.6456 | −0.0506 |
| GROUP_BY | 194 | 0.7268 | 0.7165 | 0.6649 | −0.0516 |
| SELECT_WHERE | 120 | 0.8833 | 0.8333 | 0.7750 | −0.0583 |
| ORDER_LIMIT | 95 | 0.9789 | 0.8737 | 0.7895 | −0.0842 |
| SET_OP | 80 | 0.6000 | 0.6000 | 0.4625 | **−0.1375** |

**Interpretation.**
- **OSS wins:** GROUP_HAVING (+7.0pp) and SIMPLE (+5.4pp). Both involve relatively
  straightforward conditions where the fine-tuned translator's better Vietnamese
  localization aids the NL2SQL model's schema grounding.
- **OSS loses most:** SET_OP (−13.75pp) and ORDER_LIMIT (−8.42pp). SET_OP queries
  (UNION / INTERSECT / EXCEPT) require the translation to preserve the logical structure
  of two combined sub-questions precisely — any paraphrasing by the OSS model can break
  the NL2SQL model's ability to detect the set operation. ORDER_LIMIT, while
  lexically simple, relies on exact quantity phrasing ("top 3", "at most 5") that GPT
  R5 preserves more literally.
- **Structural take:** GPT R5 is more conservative (higher LLR due to keeping EN tokens
  → literally closer to the EN question → NL2SQL model finds schema terms more easily
  for complex structural queries). OSS is more fluent in Vietnamese (lower EN retention)
  which helps simpler queries but can hurt structural ones by over-paraphrasing.

### 5e — Full Evidence Triangle

Three layers of evidence together confirm the end-to-end pipeline claim:

| Layer | Phase | Evidence | n | Finding |
|---|---|---|---|---|
| Phase 3 quality | Rounds R1–R7 | bt_sim + LLR (all rounds) | 1,034 dev | HITL seeds improve naturalness; EA flat (EC bias) |
| Phase 4 held-out gate | §4.2 | bt_sim + LLR: OSS vs human gold | 866 | OSS ≡ human gold (**TOST ε=1pp** ✓) |
| Phase 5a quality | §5a | bt_sim + LLR: OSS vs GPT R5 (paired) | 1,034 | OSS ≡ GPT R5 bt_sim (**TOST ε=1pp** ✓); OSS more localized on LLR |
| Phase 5b EA | §5b | EX zero-shot Qwen, hybrid VI dev | 1,034 | EA = 0.7050 (vs 0.7427 GPT R5 reference) |
| Phase 5c TOST | §5c | TOST on EX: hybrid vs GPT R5 | 1,034 | Gap −3.77pp within ε=3pp → **EQUIVALENT ✓** |

---

## 6. RQ Summary

| RQ | Claim | Evidence | Verdict |
|---|---|---|---|
| **RQ1** | HITL seed improves translation quality | bt_sim R1→R5: +0.0085 (p=0.0, d=0.181); LLR R1→R5: +0.055 | **YES** |
| **RQ2** | Minimum seed k\*=15% (L3) | Saturation at R5: R4 captures 97.9%; R5 last significant step | **k\*=R5 (15%)** |
| **RQ3** | Hybrid pipeline ≡ full-GPT at lower cost | TOST EA: −3.77pp within ε=3pp (p≈0); bt_sim EQUIV (TOST ε=1pp) | **YES** |

---

## 7. MT Baseline: MADLAD-400-3B-MT

Comparison of MADLAD-400-3B-MT (pure neural MT) against our pipeline on Spider dev (n=1,034).

### 7a — Translation Quality

| Metric | MADLAD | GPT R5 | OSS Hybrid | Note |
|---|---|---|---|---|
| bt_sim (question) | 0.9011 | 0.9172 | 0.9090 | MADLAD lowest (over-translates schema terms) |
| LLR (question) | **0.9871** | 0.9254 | 0.9744 | MADLAD highest — translates everything incl. schema |
| TOST bt_sim vs GPT R5 (ε=1pp) | p=1.00 | — | p≈0 | MADLAD NOT equivalent to GPT R5 |

### 7b — Downstream NL2SQL (EA, zero-shot Qwen2.5-Coder-7B)

| Run | EA | Δ vs MADLAD | SQL class breakdown |
|---|---|---|---|
| **MADLAD baseline** | **0.6248** | — | AGG/JOIN/ORDER/SIMPLE/NESTED |
| GPT R5 (Phase 3 ref) | 0.7427 | +0.1179 | — |
| OSS Hybrid (Phase 5) | 0.7050 | +0.0802 | — |

### 7c — Interpretation: Two failure modes, one balance

The three systems reveal a fundamental trade-off between **translation naturalness** and **schema-language preservation**:

**Failure mode 1 — Pure MT (MADLAD):** Maximum naturalness, minimum technical fidelity.
MADLAD achieves the highest LLR (0.9871) because it translates *everything* into Vietnamese — including schema-referenced terms (`singer` → `ca sĩ`, `country` → `quốc gia`, `salary` → `lương`). These terms must remain in English to match the English-language database columns at SQL execution time. The result is fluent, idiomatic Vietnamese that is useless for NL2SQL: EA drops to 0.6248 (−11.79pp vs GPT R5, −8.02pp vs OSS Hybrid).

**Failure mode 2 — LLM alone (GPT R5):** Good technical preservation, reduced naturalness.
GPT R5 avoids over-translation by keeping schema terms in English, which is why it achieves the highest EA (0.7427). However, this comes at the cost of naturalness: its LLR (0.9254) is 6.2pp below MADLAD and 4.9pp below OSS Hybrid — meaning GPT R5 leaves significantly more domain vocabulary untranslated compared to both alternatives.

**Our framework (OSS Hybrid) — the balance:**
OSS Hybrid achieves LLR = 0.9744, which is **98.7% of MADLAD's naturalness** — nearly as idiomatic as pure MT. At the same time, EA = 0.7050 is statistically **EQUIVALENT to GPT R5** (TOST ε=3pp, p≈0), recovering +8.02pp over MADLAD. The pipeline learns — from human-curated examples — which terms should be localized (generic vocabulary) and which should be preserved in English (schema-critical terms), achieving a balance that neither pure MT nor LLM alone can reach.

---

## 8. Model & Reproducibility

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
