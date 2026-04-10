# HITL Dataset Translation

A Human-in-the-Loop (HITL) pipeline for translating English Text-to-SQL benchmarks
into Vietnamese, using a small human-annotated seed as few-shot context to guide
LLM-based translation, then fine-tuning an open-source model to reduce API dependency.

Target datasets: **Spider** (EMNLP 2018) and **BIRD** (NeurIPS 2023).

## Motivation

Large-scale Text-to-SQL datasets exist only in English, blocking research in low-resource
language settings. Two naïve approaches both fail:

| Approach | Problem |
|---|---|
| Fully manual | Prohibitively expensive (Spider: 8,659 samples) |
| Fully automated (LLM zero-shot) | No quality control; errors propagate into training |

Our approach: use a small human-translated seed as few-shot context to guide LLM
translation, then fine-tune an open-source model to cover the remaining data.

## Research Questions

| # | Question | Verdict |
|---|---|---|
| RQ1 | Does HITL seed translation outperform zero-shot LLM? | **YES** — bt_sim +0.0085, d=0.181, p≈0 |
| RQ2 | What is the minimum seed ratio to bootstrap quality? | **k\*=15% (L3/R5)** — saturation at R5, R4 captures 97.9% of gain |
| RQ3 | Can a hybrid pipeline (15% human + 25% GPT + 60% OSS) match full-GPT quality at lower cost? | **YES** — EA gap −3.77pp within TOST ε=3pp; bt_sim EQUIVALENT |

See [`plan/overview.md`](plan/overview.md) for full design rationale and locked decisions.

## Pipeline

| Phase | Status | Description |
|---|---|---|
| Phase 1 | ✅ Complete | Data extraction, SQL taxonomy, seed sampling |
| Phase 2 | ✅ Complete | Human annotation — L5 (2,165 items) via Label Studio; bt_sim=0.9426 |
| Phase 3 | ✅ Complete | GPT dev translation R1–R7; k\*=R5 (15%); GPT≡human on bt_sim (TOST ε=1pp) |
| Phase 4 | ✅ Complete | Fine-tune Qwen2.5-7B-Instruct (LoRA r=16) on hybrid corpus; OSS≡human gold (TOST ε=1pp) |
| Phase 5 | ✅ Complete | Downstream NL2SQL eval; OSS hybrid EA=0.705, within TOST ε=3pp of GPT R5 — RQ3 ✓ |

See [`plan/pipeline.md`](plan/pipeline.md) for full phase-by-phase plan, [`plan/todo.md`](plan/todo.md) for implementation checklist, and [`docs/spider_numbers.md`](docs/spider_numbers.md) for all paper-ready numbers.

## Datasets

| Dataset | Paper | Split |
|---|---|---|
| [Spider](https://yale-lily.github.io/spider) | Yu et al., EMNLP 2018 | train (8,659) / dev (1,034) / test (2,147) |
| [BIRD](https://bird-bench.github.io/) | Li et al., NeurIPS 2023 | train (9,428) / dev (1,534) |

See [`docs/spider.md`](docs/spider.md) and [`docs/bird.md`](docs/bird.md) for full dataset documentation.

## Models & Artifacts

| Role | Model / Location |
|---|---|
| LLM translation (Phase 3) | `gpt-5.4-nano` (OpenAI) |
| Open-source translator (Phase 4) | `Qwen2.5-7B-Instruct` + LoRA r=16, fine-tuned on 3,464-item hybrid corpus |
| Translator adapter (HF Hub) | [`hoadm/qwen25-spider-translator-vi`](https://huggingface.co/hoadm/qwen25-spider-translator-vi) (665 MB) |
| Downstream NL2SQL eval (Phase 5) | `Qwen2.5-Coder-7B-Instruct`, zero-shot, 4-bit NF4 |

## Project Structure

```
data/                        raw and processed datasets (Spider, BIRD)
  spider/
    manual/                  human-annotated L5 seed (2,165 items)
    gpt/                     GPT translations R1–R7 + analysis reports
    merged/                  fine-tune corpus (3,464 items, L3+GPT)
    oss/                     OSS dev/train translations + quality report
    phase5/                  downstream NL2SQL evaluation results
  bird/extracted/            unified format + sql_class + partitioned seeds
docs/
  spider_numbers.md          all paper-ready numbers (Phase 2–5)
  spider.md / bird.md        dataset documentation
plan/
  overview.md                research motivation, RQs, locked design decisions
  pipeline.md                phase-by-phase plan with Mermaid dependency graph
  todo.md                    full implementation checklist
scripts/
  utils/                     shared utilities (sampler, sql_validator, gpt_client,
                               similarity, schema_loader, filter_level)
  spider/phase1_prepare/     extraction + seed sampling
  spider/phase2_manual/      Label Studio parsing, quality analysis, filtering
  spider/phase3_gpt/         GPT translation rounds, saturation + hypothesis tests
  spider/phase4_finetune/    hybrid corpus merge, LoRA fine-tune,
                               OSS translation (03_translate_oss.py),
                               quality evaluation (04_evaluate_quality.py)
  spider/phase5_evaluate/    downstream NL2SQL evaluation
  bird/                      BIRD-specific phase scripts (phase1–5)
  push_to_hub.py             upload fine-tuned adapter to Hugging Face Hub
```

## Setup

```bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

## Requirements

- Python 3.10+
- GPU with CUDA (Phases 4 and 5)
- OpenAI API key (Phase 3)

## License

Spider is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). BIRD follows its [original license](https://bird-bench.github.io/). Vietnamese translations produced by this project are provided for research purposes only.
