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
| RQ3 | Can a hybrid pipeline (15% human + 25% GPT + 60% OSS) match full-GPT quality at lower cost? | **YES** — EA gap within TOST ε=3pp; bt_sim EQUIVALENT (both Spider & BIRD) |

See [`plan/overview.md`](plan/overview.md) for full design rationale and locked decisions.

## Pipeline

| Phase | Status | Description |
|---|---|---|
| Phase 1 | ✅ Complete | Data extraction, SQL taxonomy, seed sampling |
| Phase 2 | ✅ Complete | Human annotation (Spider: 2,165 items; BIRD: 2,357 items dual-field) |
| Phase 3 | ✅ Complete | GPT dev translation R1–R7; k\*=R5 (15%); GPT≡human on bt_sim (TOST ε=1pp) |
| Phase 4 | ✅ Complete | Fine-tune Qwen2.5-7B-Instruct (LoRA r=16) on hybrid corpus; OSS≡human gold (TOST ε=1pp) |
| Phase 5 | ✅ Complete | Downstream NL2SQL eval; hybrid EA within TOST ε=3pp of GPT R5 — RQ3 ✓ (Spider + BIRD) |

See [`plan/pipeline.md`](plan/pipeline.md) for full phase-by-phase plan and [`plan/todo.md`](plan/todo.md) for implementation checklist.

## Datasets

| Dataset | Paper | Split | HF Hub |
|---|---|---|---|
| [Spider](https://yale-lily.github.io/spider) | Yu et al., EMNLP 2018 | train (8,659) / dev (1,034) / test (2,147) | [hoadm/vispider](https://huggingface.co/datasets/hoadm/vispider) |
| [BIRD](https://bird-bench.github.io/) | Li et al., NeurIPS 2023 | train (9,428) / dev (1,534) | [hoadm/vibird](https://huggingface.co/datasets/hoadm/vibird) |

See [`docs/spider.md`](docs/spider.md) and [`docs/bird.md`](docs/bird.md) for full dataset documentation.

## Models & Artifacts

| Role | Model / Location |
|---|---|
| LLM translation (Phase 3) | `gpt-4o-mini` (OpenAI) |
| Spider translator (Phase 4) | `Qwen2.5-7B-Instruct` + LoRA r=16 → [`hoadm/qwen25-spider-translator-vi`](https://huggingface.co/hoadm/qwen25-spider-translator-vi) |
| BIRD translator (Phase 4) | `Qwen2.5-7B-Instruct` + LoRA r=16 (dual-field) → [`hoadm/qwen25-bird-translator-vi`](https://huggingface.co/hoadm/qwen25-bird-translator-vi) |
| NL2SQL judge (Phase 5) | `Qwen2.5-Coder-7B-Instruct`, zero-shot, 4-bit NF4 |

## Key Results

### Spider

| Metric | OSS Hybrid | GPT R5 | Gap | Verdict |
|---|---|---|---|---|
| bt_sim | 0.9090 | 0.9172 | −0.0082 | **EQUIVALENT** (TOST ε=0.01) |
| EA (NL2SQL) | 0.7050 | 0.7427 | −0.0377 | **EQUIVALENT** (TOST ε=0.03) |

### BIRD

| Metric | OSS Hybrid | GPT R5 | Gap | Verdict |
|---|---|---|---|---|
| bt_sim (question) | 0.9130 | 0.7776 | +0.1354 | OSS **superior** |
| EA (NL2SQL) | 0.3175 | 0.3488 | −0.0307 | **EQUIVALENT** (TOST ε=0.03) |

## Project Structure

```
data/
  spider/
    manual/       human-annotated L5 seed (2,165 items)
    gpt/          GPT translations R1–R7 + analysis reports
    merged/       fine-tune corpus (3,464 items, L3+GPT)
    oss/          OSS dev/train translations + quality report
    phase5/       downstream NL2SQL evaluation results
  bird/
    manual/       human-annotated L5 seed (2,357 items, dual-field)
    gpt/          GPT translations R1–R7 (dual-field) + analysis
    merged/       fine-tune corpus (3,772 items)
    oss/          OSS train/dev translations + quality report
    phase5/       downstream NL2SQL evaluation results
  vispider/       final ViSpider dataset (train/dev/test) + README
  vibird/         final ViBIRD dataset (train/dev) + README
docs/
  spider_results.md   all paper-ready numbers (Spider Phase 2–5)
  spider.md / bird.md dataset documentation
  research_questions.md  RQ definitions, experimental design, findings
  phase1–5.md     phase-by-phase documentation
plan/
  overview.md     research motivation, RQs, locked design decisions
  pipeline.md     phase-by-phase plan with Mermaid dependency graph
  todo.md         top-level checklist index
  todo_spider.md  Spider implementation checklist (✅ complete)
  todo_bird.md    BIRD implementation checklist (✅ complete)
scripts/
  utils/          shared utilities (sampler, sql_validator, gpt_client,
                   similarity, schema_loader, filter_level)
  spider/         Spider-specific phase scripts (phase1–5)
  bird/           BIRD-specific phase scripts (phase1–5)
  push_to_hub.py  upload fine-tuned adapters to Hugging Face Hub
models/
  qwen25_spider_translator/  Spider LoRA adapter + merged model
  qwen25_bird_translator/    BIRD LoRA adapter + merged model
```

## Setup

```bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API keys
cp .env.example .env
# Edit .env and set OPENAI_API_KEY and HF_TOKEN
```

## Requirements

- Python 3.10+
- GPU with CUDA (Phases 4 and 5)
- OpenAI API key (Phase 3)

## License

Spider is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). BIRD follows its [original license](https://bird-bench.github.io/). Vietnamese translations produced by this project are provided for research purposes only.
