# Analysis plan v2 — addendum: prompt rule 2 (A) and 1% / 2% seeds (B)

Status: frozen 2026-12-06 (git tag `prereg-v2`), before any translation for experiments A or B was
generated. Plan v1 (`prereg/analysis_plan_v1.md`, tag `prereg-v1`) stays in force. This addendum
only adds systems, hypotheses and tests.

## Shared settings (unchanged from v1)
- Benchmark: Spider dev (1,034 items). Languages: vi, es, tr. For es/tr, only seed variant `A`
  (original human translation) is run.
- Teacher: gpt-5.4-nano through OpenRouter, reasoning effort "none", same client
  (`scripts/utils/gpt_client.py`) and runner (`scripts/revision/c13_translate_spider_ml.py`).
- Exemplar selection: QF-BKD, k = 3, quality weights as in v1.
- Exclusions: none beyond v1 (tr seed rows with `aligned=False` are dropped). Empty outputs are
  kept and scored as produced.
- Pairing: by EN question text (`systems.qkey`). Every new system must have n = 1,034. A system
  with fewer items is completed by re-running (resume) before analysis. If items still fail, the
  analysis is run on the common keys and the count is reported.

## Experiment A — neutral prompt (rule 2 removed)
Change: `--prompt-variant neutral` deletes the line
`2. Keep ALL technical terms in English (table names, column names, database names)` from both
system prompts (few-shot and zero-shot) and renumbers the later rules (3→2, 4→3). The user
prompt, the example block, the schema/SQL context and the exemplars are unchanged.

Systems (per language, 4 × 3 = 12): `r1_neutral`, `r2_neutral`, `r3_neutral`, `r5_neutral`
(es/tr: `r3_A_neutral`, `r5_A_neutral`). `r2_neutral` uses its own GPT-control seed: the L1
items translated zero-shot with the neutral prompt. Each is compared with the original-prompt system
of the same round and language (vi: phase-3 rounds; es/tr: v1 systems, variant A).

Hypotheses:
- **HA1 (primary).** LLR(rk_neutral) vs LLR(rk), k ∈ {1, 2, 3, 5}. Paired Wilcoxon signed-rank,
  two-sided; Holm over the 4 rounds within each language × LLR variant. Expected direction:
  neutral ≥ original (more localisation). The test is two-sided anyway.
- **HA2 (primary, estimation).** EA(rk_neutral) − EA(rk), same rounds. Paired difference with
  Newcombe 95% CI; McNemar; Holm over the 4 rounds within each language.
- **HA3.** H1 and H1b of v1 under the neutral prompt: LLR(r3_neutral) > LLR(r2_neutral) (Wilcoxon
  one-sided greater), and LLR(r2_neutral) vs LLR(r1_neutral) (two-sided). EA for the same
  pairs is reported as an estimate (Newcombe, McNemar).
- **HA4 (secondary, estimation).** Hybrid student (from v1, not retrained) vs r5_neutral on EA
  (Newcombe, McNemar) and LLR (Wilcoxon two-sided). The student-vs-r5 comparison of v1 is
  not replaced by this one.

Decision rule for the write-up (fixed now): the description of GPT "schema leakage" is rewritten as
partly instruction-driven if, in at least 2 of the 3 languages, LLR(r1_neutral) − LLR(r1) > 0
with the Holm-adjusted HA1 p < 0.05 (LLR variant A, inventory spider42). Otherwise it stays as is.

## Experiment B — 1% and 2% human seeds
Pools: the first 87 (1% of 8,659) and the first 173 (2%) items of L1 in greedy selection order,
i.e. the file order of `data/spider/extracted/seeds/L1_greedy.json`. Greedy cover is deterministic
and prefix-consistent, so these pools are nested: 1% ⊂ 2% ⊂ L1 (5%). The original prompt is used.
For tr, `aligned=False` rows are dropped after the prefix is taken. The resulting pool size is
reported.

Systems (per language, 2 × 3 = 6): `seed87`, `seed173` (es/tr: `seed87_A`, `seed173_A`).

Hypotheses:
- **HB1.** LLR(seed87), LLR(seed173) vs LLR(r1): Wilcoxon one-sided greater, Holm over the two.
  They are also compared with LLR(r3) (5%): Wilcoxon two-sided, Holm over the two.
- **HB2.** Equivalence to 5%: paired-t TOST of LLR(seedN) − LLR(r3) with ε = 0.02. This margin is
  below half the smallest R3−R2 quality effect seen on any v1 language and benchmark (0.085).
  The paper's statement "5% is the lowest tested level" is replaced by the smallest N that is
  equivalent at this margin, if there is one.
- **HB3 (estimation).** EA(seedN) − EA(r1) and EA(seedN) − EA(r3): Newcombe 95% CI, McNemar.
- **HB4 (descriptive).** The LLR and EA curves over k ∈ {0, 1, 2, 5, 10, 15, 20, 25}%. The v1
  step-rule k\* stays defined on the v1 grid (5% steps) and is not recomputed on this uneven grid.

## Metrics
- EA: Qwen2.5-Coder-7B-Instruct, 4-bit NF4, zero-shot, G6 protocol
  (`scripts/revision/nl2sql_eval.py --backend qwen`).
- LLR: `scripts/utils/llr.py` through `c5b_llr_registry.py`. Primary: inventory spider42,
  variant A (all) and B (schema names excluded). The es/tr automatic inventories are reported as
  secondary.
- Not run for the new systems: the GPT and Llama evaluators, BtSim, COMET, human or LLM-judge
  ratings. If any of these is added later, it is exploratory.

## Checks before analysis
1. Prompt identity: with `--prompt-variant orig`, the runner's templates are byte-identical to
   the phase-3 templates (vi) and to the v1 es/tr templates. The neutral system prompts differ
   from the original only by the removed line and the renumbering. Both are checked automatically
   by `scripts/revision/addendum_checks.py`.
2. Reproduction: R1 vi is re-run on the first 50 dev items with the original prompt
   (`--tag-suffix _repro50`). The exact-match rate and the LLR difference against the stored R1
   are reported. The teacher is sampled, so this is descriptive and not a gate.
3. n = 1,034 for every new system in both EA and LLR outputs.

## Analyses on existing data (CPU, no new generations)
These complete or extend v1 and are labelled as follows:
- **BtSim tests for es/tr (completes v1).** Using the BtSim (opus, NLLB) values from C19:
  H1 r3 > r2, H1b r2 vs r1, rk vs r1 with Holm, ceiling-corrected versions as for vi, and the v1
  BtSim TOST (hybrid vs r5, ε = 0.01).
- **C30 gap decomposition (exploratory).** For every student − GPT R5 pair of the RQ3 table, split
  the EA gap between items whose gold SQL has a string literal and items whose gold SQL has none.
  A second split uses only literals that occur verbatim in the EN question. For each stratum:
  its share of items, the stratum gap with Newcombe 95% CI, and its contribution to the overall gap.

## Reporting rule
Everything listed above is reported regardless of outcome. Anything else is labelled exploratory.
