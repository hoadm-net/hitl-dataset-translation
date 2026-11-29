# Analysis plan v1 — es / tr extension

Status: frozen 2026-11-29 (git tag `prereg-v1`), before any EA / LLR / BtSim of es or tr was computed.

## Data
- Benchmark: Spider (train 8,659 / dev 1,034). Seed ids L1–L5, GPT-25% ids and dev ids identical to vi.
- Human translations: es = MultiSpider; tr = TURSpider.
- Two seed/dev variants per language: `A` original human translation; `B` DB values restored to English.
  Both are run end-to-end; neither is designated primary.
- Exclusions (fixed): tr rows with `aligned=False` (SQL skeleton ≠ Spider) are removed from the seed
  pool and from the human-dev condition; no other exclusions. Empty model outputs are kept and
  scored as produced (EA from whatever SQL is generated; LLR on the empty string).

## Systems per language (dev)
EN, MT (MADLAD-400-3B), R1 (zero-shot), R2 (GPT-control: GPT zero-shot L1 as exemplars), R3–R7
(L1–L5 human exemplars, QF-BKD k=3), hybrid-Qwen, hybrid-Llama, human dev.

## Hypotheses
- H1 (RQ1, quality effect): BtSim and LLR of R3 > R2.  H1b (format effect): R2 vs R1, two-sided.
- H2 (RQ2): saturation of BtSim and LLR over k ∈ {0,5,10,15,20,25}.
- H3 (RQ3, estimation): EA(hybrid) − EA(GPT R5), with LLR(hybrid) − LLR(GPT R5).
- H3-NI (secondary): hybrid non-inferior to GPT R5 on EA with margin
  δ = 0.5 × (EA_GPT_R5 − EA_MT) on the same language's dev set.

## Metrics
- EA: zero-shot Qwen2.5-Coder-7B-Instruct (4-bit NF4), Spider evaluation as in vi.
- BtSim: opus-mt-{es,tr}-en back-translation + multilingual-e5-large (secondary: NLLB-200-600M).
- LLR: `scripts/utils/llr.py`, inventory spider42, variants A and B (schema exclusion); retention
  check on ASCII words only.

## Tests (`scripts/utils/paired_stats.py`)
- EA differences: paired difference with Newcombe (method 10) 95% CI — primary;
  bootstrap (10,000, seed 42) and 90% intervals reported alongside. McNemar for H0: diff = 0.
- H3-NI: one-sided α = 0.025, i.e. lower bound of the 95% Newcombe CI > −δ.
- BtSim / LLR between rounds: paired Wilcoxon signed-rank; H1 one-sided (greater), others two-sided;
  Holm over R3–R7 vs R1 within each language × metric.
- BtSim equivalence (hybrid vs GPT R5): paired-t TOST, ε = 0.01.
- Saturation: k* = first k whose next step gain < 0.002 (primary), 0.001 and 0.005 reported;
  exponential fit with item-bootstrap CI for k90.

## Reporting rule
All conditions above are reported regardless of outcome. Anything not listed here is labelled
exploratory.
