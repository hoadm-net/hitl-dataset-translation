---
language:
- vi
- en
license: cc-by-sa-4.0
task_categories:
- table-question-answering
- text-generation
tags:
- text-to-sql
- vietnamese
- bird
- nl2sql
pretty_name: ViBIRD
size_categories:
- 10K<n<100K
---

# ViBIRD — Vietnamese BIRD Benchmark

ViBIRD is a Vietnamese translation of the [BIRD](https://bird-bench.github.io/) (BIg bench for laRge-scale Database grounded text-to-SQL) benchmark (Li et al., NeurIPS 2023), produced using a Human-in-the-Loop (HITL) translation pipeline.

BIRD is a large-scale Text-to-SQL benchmark emphasizing **database value comprehension** — the ability to reason over actual database contents. A key feature is the `evidence` field: external knowledge that bridges natural language and schema/values. ViBIRD translates **both** the question and evidence fields into Vietnamese.

## Dataset Description

| Split | Items |
|-------|-------|
| Train | 9,428 |
| Dev | 1,534 |
| **Total** | **10,962** |

## Schema

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique item identifier (`bird-{split}-XXXXX`) |
| `db_id` | string | Database identifier |
| `question` | string | Original English natural language question |
| `evidence` | string | Original English evidence (domain knowledge) |
| `SQL` | string | Gold SQL query |
| `sql_class` | string | SQL complexity class |
| `difficulty` | string | `simple` / `moderate` / `challenging` (dev only) |
| `question_vi` | string | Vietnamese translation of the question |
| `evidence_vi` | string | Vietnamese translation of the evidence |
| `translation_method` | string | Translation provenance: `human`, `gpt`, or `oss` |

## Translation Methods

| Method | Items (train) | Description |
|--------|--------------|-------------|
| `human` | 1,415 | Phase 2 human annotation — highest quality L3 gold |
| `gpt` | 2,357 | Phase 3/4 GPT few-shot with human exemplars |
| `oss` | 5,656 | Phase 4 fine-tuned Qwen2.5-7B-Instruct dual-field translator |

## Translation Pipeline

ViBIRD was produced by the HITL (Human-in-the-Loop) pipeline, extended for BIRD's dual-field structure:

1. **Phase 2 — Human annotation (seed):** 1,415 items annotated via Label Studio with quality filtering. Both `question` and `evidence` are translated in the same API call for terminological consistency.
2. **Phase 3 — GPT few-shot translation:** Remaining items translated with GPT using human seed as few-shot exemplars; iterative rounds to find optimal seed ratio (k\*=15%).
3. **Phase 4 — Fine-tuned OSS translation:** `Qwen2.5-7B-Instruct` fine-tuned with QLoRA on the hybrid corpus for dual-field translation; translates remaining 5,656 train items + all 1,534 dev items.
4. **Phase 5 — Downstream validation:** Zero-shot `Qwen2.5-Coder-7B-Instruct` NL2SQL evaluation confirms hybrid translations are statistically equivalent to full-GPT translations (TOST ε=3pp, p≈0).

## Quality

**Translation quality (Phase 5a)** — `multilingual-e5-large` back-translation similarity vs GPT R5 baseline:

| Field | OSS Hybrid bt_sim | GPT R5 bt_sim | Gap |
|-------|------------------|--------------|-----|
| question | 0.9130 | 0.7776 | +0.1354 (OSS superior) |
| evidence | 0.9396 | 0.8213 | +0.1183 (OSS superior) |

**Downstream NL2SQL evaluation (Phase 5c)** — zero-shot `Qwen2.5-Coder-7B-Instruct`:

| System | Execution Accuracy |
|--------|-------------------|
| Full-GPT translations (GPT R5, 15% human seed) | 0.3488 |
| Hybrid OSS translations (ViBIRD dev) | 0.3175 |
| Gap | −0.0307 — **EQUIVALENT** (TOST ε=0.03, p≈0) |

## Related Resources

- **ViBIRD translator model:** [hoadm/qwen25-bird-translator-vi](https://huggingface.co/hoadm/qwen25-bird-translator-vi)
- **ViBIRD sister dataset:** [hoadm/vispider](https://huggingface.co/datasets/hoadm/vispider)
- **Original BIRD:** [bird-bench.github.io](https://bird-bench.github.io/)
- **Source code:** [hoadm-net/hitl-dataset-translation](https://github.com/hoadm-net/hitl-dataset-translation)

## Citation

If you use ViBIRD in your work, please cite both this dataset and the original BIRD benchmark:

```bibtex
@dataset{dinh2026vibird,
  author    = {Hòa Đinh},
  title     = {{ViBIRD}: Vietnamese Translation of the BIRD Text-to-SQL Benchmark},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/hoadm/vibird}
}

@article{li2024bird,
  title     = {Can LLM Already Serve as a Database Interface? A Big Bench for Large-Scale Database Grounded Text-to-SQLs},
  author    = {Li, Jinyang and Hui, Binyuan and Qu, Ge and Yang, Jiaxi and Li, Binhua and Li, Bowen and Wang, Bailin and Qin, Bowen and Geng, Ruiying and Huo, Nan and others},
  journal   = {Advances in Neural Information Processing Systems},
  volume    = {36},
  year      = {2024},
  url       = {https://arxiv.org/abs/2305.03111}
}
```

## License

This dataset is released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), following the license of the original BIRD benchmark.
