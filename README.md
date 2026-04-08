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

| # | Question |
|---|---|
| RQ1 | Does HITL seed translation outperform zero-shot LLM? |
| RQ2 | What is the minimum seed ratio to bootstrap quality? |
| RQ3 | Can a fine-tuned open-source model replace commercial APIs for the remaining 55%? |

See [`plan/overview.md`](plan/overview.md) for full design rationale and locked decisions.

## Pipeline

| Phase | Status | Description |
|---|---|---|
| Phase 1 | ✅ Complete | Data extraction, SQL taxonomy, seed sampling |
| Phase 2 | ✅ Complete | Manual annotation — L5 gold seed (Label Studio), quality analysis pipeline |
| Phase 3 | ✅ Complete | GPT dev-set translation at each round (R1–R7); back-translation similarity proves RQ1/RQ2 |
| Phase 4 | ⏳ | QLoRA fine-tune on pool, translate remaining 55% |
| Phase 5 | ⏳ | Downstream Text-to-SQL evaluation (EN vs VI) |

See [`plan/pipeline.md`](plan/pipeline.md) for full phase-by-phase plan and [`plan/todo.md`](plan/todo.md) for implementation checklist.

## Datasets

| Dataset | Paper | Split |
|---|---|---|
| [Spider](https://yale-lily.github.io/spider) | Yu et al., EMNLP 2018 | train (8,659) / dev (1,034) / test (2,147) |
| [BIRD](https://bird-bench.github.io/) | Li et al., NeurIPS 2023 | train (9,428) / dev (1,534) |

See [`docs/spider.md`](docs/spider.md) and [`docs/bird.md`](docs/bird.md) for full dataset documentation.

## Models

| Role | Model |
|---|---|
| LLM translation (Phase 3) | GPT-5.4-nano (OpenAI, latest at time of research) |
| Open-source translator (Phase 4) | Qwen2.5-7B-Instruct + QLoRA |
| Downstream Text-to-SQL eval (Phase 5) | Qwen2.5-Coder-7B-Instruct |

## Project Structure

```
data/                   raw and processed datasets (Spider, BIRD)
  spider/extracted/     unified format + sql_class + partitioned seeds
  bird/extracted/       unified format + sql_class + partitioned seeds
docs/                   dataset documentation
experiments/
  configs/ablation.yaml central config for all Phase 5 experiments
  run_ablation.py       ablation orchestration script (skeleton)
plan/
  overview.md           research motivation, RQs, locked design decisions
  pipeline.md           phase-by-phase plan with Mermaid dependency graph
  todo.md               full implementation checklist
scripts/
  utils/                shared utilities (sampler, sql_validator, gpt_client,
                          similarity, schema_loader, filter_level)
  spider/               Spider-specific phase scripts (phase1–5)
  bird/                 BIRD-specific phase scripts (phase1–5)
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
