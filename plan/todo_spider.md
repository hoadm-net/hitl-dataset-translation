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

## Phase 4 — Fine-tune OSS Model  ⏳

> **Validated config (from Phase 3):** GPT@L3 (15% seeds, L3_vi exemplars). First equivalent round to human = R3 (5%); operating point for bt saturation = R6 (20%). Using **R6 + L4_vi exemplars** to maximize bt quality for Phase 4 corpus.

### Step 1 — Translate remaining 75% (6,494 train items)
- ⏳ Implement `scripts/spider/phase4_finetune/01_translate_remaining.py` *(new)*
  — GPT same prompt pipeline as Phase 3, but applied to train items not in L5 seed pool
  — Exemplar config: R6 (k=20%), use L4_vi (1,732 items) as BKD exemplars pool
  — Input: `data/spider/extracted/train.json` (8,659 items) minus L5 IDs (2,165)
  — Output: `data/spider/gpt/remaining_vi.json` (6,494 items)

### Step 2 — Merge seed + GPT into training corpus
- ⏳ Implement `scripts/spider/phase4_finetune/01_merge_and_split.py` *(stub exists, needs filling)*
  — Merge L5_vi (2,165 human gold) + remaining_vi (6,494 GPT) → full corpus (8,659)
  — Gold L5 takes priority on any ID overlap
  — Output: `data/spider/merged/train.json` + optional stats

### Step 3 — Fine-tune
- ⏳ Implement `scripts/spider/phase4_finetune/02_finetune.py` *(stub exists)*
  — QLoRA fine-tune Qwen2.5-7B-Instruct on merged corpus (8,659 items)
  — Output: `models/qwen25_spider/`
  — After fine-tune: translate dev → `data/spider/oss/dev_vi_oss.json`

### Step 4 — Evaluate translation quality of remaining_vi
- ⏳ Implement `scripts/spider/phase4_finetune/03_evaluate.py` *(stub exists)*
  — multilingual-e5-large bt_e5_sim on `remaining_vi.json`; output mean score + flagged list

---

## Phase 5 — Downstream Evaluation  ⏳

### Implementation
- ⏳ `scripts/spider/phase5_evaluate/` — Python eval pipeline
  - Structural EM: normalize SQL (aliases, keywords, clause order)
  - Execution accuracy (EX): compare result sets on live DBs
  - Hardness breakdown: computed on-the-fly from SQL structure (no field in dev.json)
- ⏳ `experiments/run_ablation.py` — orchestrate ablation matrix (skeleton exists)

### Execution
- ⏳ EN baseline: fine-tune + eval on English dev
- ⏳ VI Rounds 1–7 (greedy): fine-tune + eval on `dev_vi_gpt.json`
- ⏳ VI Rounds 3–7 (random, 3 seeds): after greedy runs complete
- ⏳ Secondary eval on `dev_vi_oss_round{k}.json` (supplementary analysis)

---

## Infrastructure

- ⏳ Set up `.env` with actual OpenAI API key
- ⏳ Test GPU environment: bitsandbytes + transformers loadable in venv?
- ✅ Compute setup: local GPU (locked)
