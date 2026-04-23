# HITL Dataset Translation

A Human-in-the-Loop (HITL) pipeline for translating English Text-to-SQL benchmarks
into Vietnamese, using a small human-annotated seed as few-shot context to guide
LLM-based translation, then fine-tuning an open-source model to reduce API dependency.

Target datasets: **Spider** (EMNLP 2018), **BIRD** (NeurIPS 2023), and **TAT-QA** (ACL 2021, cross-task generalization).

## Motivation

Large-scale Text-to-SQL datasets exist only in English, blocking research in low-resource
language settings. Two naïve approaches both fail:

| Approach | Problem |
|---|---|
| Fully manual | Prohibitively expensive (Spider: 8,659 samples) |
| Fully automated (LLM zero-shot) | No quality control; errors propagate into training |
| Neural MT (e.g. MADLAD-400-3B-MT) | Over-translates schema-referenced terms → breaks downstream SQL generation (−11.8pp EA on Spider vs our pipeline) |

Our approach: use a **small human-annotated seed** as few-shot context to guide LLM
translation, then fine-tune an open-source model to cover the remaining data.

## Research Questions

| # | Question |
|---|---|
| RQ1 | Does HITL seed translation outperform zero-shot LLM? |
| RQ2 | What is the minimum seed ratio to bootstrap quality? |
| RQ3 | Can a hybrid pipeline (15% human + 25% GPT + 60% OSS) match full-GPT quality at lower cost? |

See [`docs/overview.md`](docs/overview.md) for full design rationale and [`docs/research_questions.md`](docs/research_questions.md) for experimental design and findings.

## Pipeline

| Phase | Description |
|---|---|
| Phase 1 | Data extraction, SQL taxonomy classification, stratified seed sampling |
| Phase 2 | Human annotation of the L5 seed via Label Studio |
| Phase 3 | GPT few-shot translation across increasing seed ratios; saturation analysis to identify optimal seed size |
| Phase 4 | Fine-tune Qwen2.5-7B-Instruct (LoRA) on hybrid corpus; OSS model translates remaining data |
| Phase 5 | Downstream NL2SQL evaluation comparing hybrid pipeline against full-GPT baseline |

See [`docs/pipeline.md`](docs/pipeline.md) for full phase-by-phase plan.

## Datasets

| Dataset | Paper | Role |
|---|---|---|
| [Spider](https://yale-lily.github.io/spider) | Yu et al., EMNLP 2018 | Primary benchmark (question only) → [hoadm/vispider](https://huggingface.co/datasets/hoadm/vispider) |
| [BIRD](https://bird-bench.github.io/) | Li et al., NeurIPS 2023 | Replication benchmark (question + evidence dual-field) → [hoadm/vibird](https://huggingface.co/datasets/hoadm/vibird) |
| [TAT-QA](https://github.com/NExTCrawl/TAT-QA) | Zhu et al., ACL 2021 | Cross-task generalization (question only; table and paragraphs kept in English) |

See [`docs/spider.md`](docs/spider.md) and [`docs/bird.md`](docs/bird.md) for full dataset documentation.

## Models & Artifacts

| Role | Model / Location |
|---|---|
| LLM translation (Phase 3) | `gpt-5.4-nano` (OpenAI) |
| Spider translator (Phase 4) | `Qwen2.5-7B-Instruct` + LoRA → [`hoadm/qwen25-spider-translator-vi`](https://huggingface.co/hoadm/qwen25-spider-translator-vi) |
| BIRD translator (Phase 4) | `Qwen2.5-7B-Instruct` + LoRA (dual-field) → [`hoadm/qwen25-bird-translator-vi`](https://huggingface.co/hoadm/qwen25-bird-translator-vi) |
| NL2SQL judge (Phase 5) | `Qwen2.5-Coder-7B-Instruct`, zero-shot, 4-bit NF4 |
| MT baseline | `google/madlad400-3b-mt` (MADLAD-400-3B) — strong neural MT baseline; highest LLR but lowest EA due to over-translating schema terms |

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
