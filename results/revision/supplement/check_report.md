# Supplement check: generated tables vs numbers printed in the PDF

Cells compared: 1352. Non-rounding mismatches: 0. Rounding-only differences (±1 in the last printed digit, or sign of a rounded zero): 6.

Generated values are never adjusted to match the PDF. Rows marked [PDF text layer only] are present in the PDF's text but fall below the printed page area (Table S2, BIRD).

## Mismatches

None.

## Rounding

| Table | Row | Column | PDF | Generated |
|---|---|---|---|---|
| S1 | Evaluator: Qwen2.5-Coder-7B / Spider tr, orig-val | QF-BKD | 66.0 | 66.1 |
| S2 | Spider es, en-val / Student (Qwen) | Qwen2.5-Coder-7B | 72.0 | 72.1 |
| S2 | Spider tr, orig-val / R5 full-GPT | Qwen2.5-Coder-7B | 66.0 | 66.1 |
| S2 | Spider tr, en-val / Student (Llama) | gpt-5.4-nano | 60.2 | 60.3 |
| S9 | Spider es (orig-val) / LLR no-schema | 95% CI (hi) | [−0.033,+0.000] | [−0.033, −0.000] |
| S9 | BIRD vi (question) / BtSim opus | 95% CI (lo) | [+0.000,+0.004] | [−0.000, +0.004] |
