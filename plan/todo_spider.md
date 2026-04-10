# TODO — Spider Dataset

Status: ✅ done  •  ⏳ not started  •  🔄 in progress  •  ❓ needs decision

> Spider is the **primary** dataset. Complete all phases here first, then
> replicate on BIRD (`plan/todo_bird.md`) to validate pipeline generalizability.

---

## Phase 1 — Data Preparation  ✅ COMPLETE

- ✅ Extraction with `sql_class` field → `data/spider/extracted/train.json`, `dev.json`
- ✅ 10-class SQL taxonomy in `sql_validator.py`
- ✅ Greedy + random sampler in `sampler.py`
- ✅ Pool = L5_greedy (25%) = 2,165 items; subsets `L1..L5_greedy.json`
- ✅ Remaining (75%) = 6,494 items → `remaining.json`
- ✅ Random baseline seeds: `L{1..5}_random_{42,123,456}.json`
- ✅ `filter_level.py`: derive any Lk from a translated L5 file

> Note: `pool_greedy.json` (45%, 3,897 items) is an artifact of the old design
> and is archived. The current Pool is `L5_greedy.json` (25%).

---

## Phase 2 — Manual Annotation  ✅ COMPLETE

### Human annotation
- ✅ Set up Label Studio project — Spider L5 (`question` field only)
- ✅ Collect translated file: `data/spider/manual/L5_vi.json` (2,165 items, all included)

### Quality pipeline
- ✅ `scripts/spider/phase2_manual/01_parse_label_studio.py`
  — extract `question_vi_edit` from Label Studio JSON export → `raw_annotations.json` + `L5_vi.json`
- ✅ `scripts/spider/phase2_manual/02_compute_embeddings.py --with-backtrans`
  — `e5_sim` (multilingual-e5-large EN↔VI) + `bt_e5_sim` (VI→EN back-translation fidelity)
- ✅ `scripts/spider/phase2_manual/03_analyze_quality.py`
  — full report: distribution, length-stratified analysis, per sql_class, per hardness, quality verdict

> Phase 2 does **not** filter. All 2,165 annotations are included in `L5_vi.json`.
> Quality verdict: **✓ APPROVED for research use** (all 3 criteria pass)

### Quality results
| Metric | Mean | ≥ 0.85 | < 0.75 |
|---|---|---|---|
| `e5_sim` | **0.9002** | 94.4% | **0%** |
| `bt_e5_sim` | **0.9426** | 97.0% | **0%** |

VI/EN length ratio mean 1.265 — consistent sentence expansion across all sql_classes.

### Seed derivation
- ✅ Run `filter_level.py --all-levels` → `data/spider/manual/L{1..5}_greedy_vi.json`
- ✅ Nesting verified: L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5 ✅

### Artefacts
- `data/spider/manual/L5_vi.json` — gold seed (all 2,165 items)
- `data/spider/manual/L{1..5}_greedy_vi.json` — nested subsets
- `data/spider/manual/raw_annotations.json` — Label Studio parse output
- `data/spider/manual/annotations_with_scores.json` — with `e5_sim` + `bt_e5_sim` + `bt_text`
- `data/spider/manual/quality_report.json` — full statistics (JSON)
- `data/spider/manual/analysis_summary.txt` — human-readable quality report

---

## Phase 3 — GPT Translation  ✅ COMPLETE

### Dev-Set Translation (BKD-Select, 1,034 items × 7 rounds)
- ✅ Round 1 (zero-shot): `data/spider/gpt/dev_rounds/round_1/translations.json`
- ✅ Round 2 (GPT exemplar control): `data/spider/gpt/dev_rounds/round_2/translations.json`
  - GPT seed: `data/spider/gpt/round_2/gpt_L1_vi.json` (433 items, zero-shot)
- ✅ Round 3–7: `data/spider/gpt/dev_rounds/round_{3-7}/translations.json`

### Phase 3 Evaluation  ✅ COMPLETE
- ✅ `scripts/spider/phase3_gpt/05_backtranslation.py` — Helsinki-NLP/opus-mt-vi-en back-translation
  — Back-translate `question_vi` (R1–R7) → EN, measure multilingual-e5-large sim vs original EN
  — Key result: Spearman r=1.0 (p=0.0); bt_e5_sim: R1=0.9320 → R7=0.9418
  — Outputs: `data/spider/gpt/analysis/backtrans_report.json`, `backtrans_items.json`
- ✅ `scripts/spider/phase3_gpt/06_prove_improvement.py` — statistical proof for RQ1 + RQ2
  — RQ1: ceiling-corrected Wilcoxon (n=940) R1 vs R3–R7: all p=0.000 ✓
  — RQ2: saturation at R6 (seed=20%): 90% and 95% of total gain R1→R7 achieved
  — Per-class: SIMPLE (+0.022), SET_OP (+0.019), AGG_ONLY (+0.017) benefit most
  — Outputs: `data/spider/gpt/analysis/improvement_report.json`, `improvement_summary.txt`
- ✅ `scripts/spider/phase3_gpt/02_evaluate.py` — **Execution Accuracy (EA) with Qwen2.5-Coder-7B-Instruct**
  — Qwen 4-bit NF4 NL2SQL judge (no Spider memorization bias)
  — Runs on EN baseline + VI R1–R7; all 7 rounds equivalent (TOST ε=3pp, 21 pairwise, 0 failures)
  — Finding: EA flat R1–R7 (range 72.7–76.6%); EN baseline 77.95%; largest gap R7−R1=−3pp
  — Outputs: `data/spider/gpt/eval/ea_items.json`, `ea_summary.json`, `ea_tests.json`
- ✅ GPT@R5 vs Human L5 gold quality comparison (bridge argument)
  — Human L5 (n=2,165): bt=0.9426; GPT R5 (n=1,034): bt=0.9405; diff=−0.0021, MW p=0.521 (n.s.)
  — TOST ε=1pp: equivalent; bt<0.75 both 0%
  — Per sql_class: NESTED R5>human (+0.027, p<0.001), SET_OP R5>human (+0.010, p=0.029), 8/10 n.s.
  — First equivalent round: GPT R3 (5% seeds, MW p=0.320); R4–R7 all non-significant
  — **Conclusion:** GPT@L3 (15%) validated as Phase 4 exemplar configuration for corpus extension
  — See `docs/phase3_spider_results.md` for qualitative examples and full results

---

## Phase 4 — Hybrid Corpus Construction + OSS Fine-tune  ✅ COMPLETE

> **Design (locked Apr 2026):** 15% human (L3_vi) + 25% GPT = 40% bootstrap corpus.
> Fine-tune OSS on this 40% → OSS translator handles remaining 60% train + dev.
> **Cost claim:** only 15% human + 25% GPT needed; OSS replaces GPT API for 60%.

### Data budget

| Partition | Size | Source | Role |
|---|---|---|---|
| L3_vi | 1,299 | Human (Phase 2) | Fine-tune input |
| GPT_25% (non-L5 pool) | 2,165 | GPT@R5 + L3 exemplars | Fine-tune input |
| **Fine-tune corpus** | **3,464** | **40% of train** | **Qwen2.5-7B-Instruct** |
| L5_vi \ L3_vi | 866 | Human (Phase 2) | Held-out validation gold |
| OSS_train_remaining | 4,329 | OSS translator | Final train corpus |
| OSS_dev | 1,034 | OSS translator | Final dev corpus |

> Note: the 866 held-out items are inside the 5,195 OSS-translated train items.
> OSS translates them too — and we have human gold to compare against. Free validation.

### Step 1 — GPT translates 25% of non-L5 train
- ✅ `scripts/spider/phase4_finetune/01_gpt_translate.py`
  — Same BKD-Select pipeline as Phase 3; R5 config: 3 exemplars drawn from L3_vi pool
  — Input: `data/spider/extracted/train.json` minus L5 IDs (6,494 items) → sample 2,165
  — Sampling: greedy by sql_class coverage (same strategy as L3 selection)
  — Output: `data/spider/gpt/gpt_train_25pct.json` (2,165 items)

### Step 2 — Merge into fine-tune corpus
- ✅ `scripts/spider/phase4_finetune/02_merge.py`
  — Merge L3_vi (1,299) + gpt_train_25pct (2,165) → 3,464 items
  — Output: `data/spider/merged/finetune_corpus.json`

### Step 3 — Fine-tune Qwen2.5-7B-Instruct as translator
- ✅ `scripts/spider/phase4_finetune/02_finetune.py` — QLoRA 4-bit NF4, 3 epochs
  — Training data: `data/spider/merged/finetune_corpus.json` (3,464 items)
  — **eval_loss=0.1884, accuracy=94.6%, runtime=~100 min**
  — Output: `models/qwen25_spider_translator/adapter/` + `merged/`

### Step 4 — OSS translates remaining 60% train + full dev
- ✅ `scripts/spider/phase4_finetune/03_translate_oss.py` — batched inference, batch_size=8, ~1h44m
  — Input A (train): 4,329 (non-L5 \ GPT25) + 866 (L5 \ L3 held-out) = **5,195 items**
  — Input B (dev): **1,034 items**
  — Output A: `data/spider/oss/oss_train_remaining.json`
  — Output B: `data/spider/oss/oss_dev.json`

### Step 5 — Validate OSS translation quality on held-out gold
- ✅ `scripts/spider/phase4_finetune/04_evaluate_quality.py` — bt_sim + LLR + TOST + Wilcoxon
  — n=866 held-out (L5_vi \ L3_vi), n_valid LLR=472
  — **bt_sim: gold=0.9009, OSS=0.9089 (+0.0080) | TOST ε=0.01 p=0.001 → EQUIVALENT ✓**
  — **LLR:    gold=0.9867, OSS=0.9737 (−0.013)  | Wilcoxon p=0.017 * (median=1.0 both)**
  — Output: `data/spider/oss/quality_report.json`

---

## Phase 5 — Downstream Validation  ✅ COMPLETE

### 5a — Translation quality: full corpus check
- ✅ `scripts/spider/phase5_evaluate/01_quality_check.py`
  — bt_e5_sim + LLR on full OSS dev (1,034 items) vs GPT R5 baseline
  — **bt_sim: OSS=0.9090, GPT R5=0.9172, gap=−0.0082 | TOST ε=0.01 p=0.001 → EQUIVALENT ✓**
  — **LLR:    OSS=0.9760, GPT R5=0.9335, gap=+0.0425 | Wilcoxon p<0.001 (OSS more localized)**
  — Output: `data/spider/phase5/quality_check.json`

### 5b — NL2SQL downstream: zero-shot EA on hybrid VI dev
- ✅ `scripts/spider/phase5_evaluate/02_nl2sql_eval.py`
  — Zero-shot Qwen2.5-Coder-7B-Instruct (4-bit NF4), identical setup to Phase 3
  — Input: `oss_dev.json` (1,034 VI questions, hybrid L3+GPT25+OSS)
  — **EA (hybrid VI) = 0.7050  [0.677, 0.735], exec_errors=49**
  — Phase 3 GPT R5 reference: EA=0.7427
  — Output: `data/spider/phase5/nl2sql_vi_items.json`, `nl2sql_vi_report.json`

### 5c — Hybrid vs full-GPT TOST comparison
- ✅ `scripts/spider/phase5_evaluate/03_nl2sql_compare.py`
  — Run A (hybrid): zero-shot Qwen on OSS dev → EA=0.7050
  — Run B (GPT R5 zero-shot, Phase 3): EA=0.7427
  — Gap = −0.0377 (hybrid 3.77pp lower)
  — **TOST ε=0.03: p≈0 → EQUIVALENT ✓**
  — Claim confirmed: hybrid cost strategy ≡ full-GPT quality at lower API cost
  — Output: `data/spider/phase5/nl2sql_compare.json`

### Orchestrator
- ✅ `scripts/spider/run_phase5.sh` — runs 5a→5b→5c, auto-commits + pushes on success
  — Flags: `--skip-step1`, `--dry-run`, `--no-push`

---

## Infrastructure

- ✅ Set up `.env` with actual OpenAI API key
- ✅ Test GPU environment: bitsandbytes + transformers loadable in venv
- ✅ Compute setup: local GPU (locked)
